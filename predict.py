#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""O1 爆品早知道 · LightGBM 排序 + 代价决策方案

接口（与终评 predict.py 一致）:
    python3 solution.py --data-dir <数据目录> --out submission.csv
        [--train-name train.csv] [--test-name test.csv]

策略:
    - 特征: 结构化字段 + 时间序列 target encoding(仅用更早批次, 严格无泄漏) + attr_vals 文本 TF-IDF
    - 排序: LightGBM 多分类(5 档) -> score = Σ p(tier)·GAIN[tier] / 15
    - 决策: 放行 iff gap > thresh（全托管/非全托管分池阈值）
    - 确定性: 固定 seed、固定线程数、固定树数
"""
import argparse
import os
from collections import defaultdict
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer

TIERS = ["S", "A", "B", "C", "D"]
GAIN = np.array([15.0, 7.0, 3.0, 1.0, 0.0])
GAIN_VAL = {"S": 15.0, "A": 7.0, "B": 3.0, "C": 1.0, "D": 0.0}
TIER2IDX = {t: i for i, t in enumerate(TIERS)}


def _enc(col):
    codes, _ = pd.factorize(col)
    return codes + 1


def _time_te(full, col, batch_col, y_col, m=20.0):
    """时间序列 target encoding：每个样本只用 batch 严格更早的有标签样本统计。"""
    prior = full[y_col].mean()
    res = np.full(len(full), prior, dtype=np.float32)
    acc_sum, acc_cnt = {}, {}
    for b in sorted(full[batch_col].unique()):
        mask = full[batch_col] == b
        cats = full.loc[mask, col].values
        te = np.array([(acc_sum.get(c, 0.0) + prior * m) / (acc_cnt.get(c, 0) + m) for c in cats],
                      dtype=np.float32)
        res[mask.to_numpy()] = te
        yv = full.loc[mask, y_col].values
        for c, v in zip(cats, yv):
            if pd.notna(v):
                acc_sum[c] = acc_sum.get(c, 0.0) + float(v)
                acc_cnt[c] = acc_cnt.get(c, 0) + 1
    return res


def build_features(train_df, test_df, shop, shm, ct):
    n_tr = len(train_df)
    full = pd.concat([train_df, test_df], axis=0, ignore_index=True)

    shm_k = shm[["shop_id", "batch", "cum_sku", "hit_rate_band", "gmv_band"]]
    full = full.merge(shm_k, left_on=["shop_id", "listing_batch"],
                      right_on=["shop_id", "batch"], how="left", suffixes=("", "_shm"))
    ct_k = ct[["cate_code", "batch", "demand_index", "supply_count"]]
    full = full.merge(ct_k, left_on=["cate_code", "listing_batch"],
                      right_on=["cate_code", "batch"], how="left", suffixes=("", "_ct"))
    full = full.merge(shop[["shop_id", "register_batch"]], on="shop_id", how="left")

    num_cols = []
    full["price_log"] = np.log1p(pd.to_numeric(full["price"], errors="coerce"))
    num_cols.append("price_log")
    full["has_price_ref"] = pd.to_numeric(full["has_price_ref"], errors="coerce")
    num_cols.append("has_price_ref")

    n_attr = pd.to_numeric(full["n_attr_rows"], errors="coerce")
    full["is_attr_missing"] = (n_attr == -1).astype(float)
    full["n_attr_rows_n"] = n_attr
    full["n_attr_types_n"] = pd.to_numeric(full["n_attr_types"], errors="coerce")
    num_cols += ["is_attr_missing", "n_attr_rows_n", "n_attr_types_n"]

    full["cum_sku"] = pd.to_numeric(full["cum_sku"], errors="coerce")
    full["gmv_band"] = pd.to_numeric(full["gmv_band"], errors="coerce")
    full["demand_index"] = pd.to_numeric(full["demand_index"], errors="coerce")
    full["supply_log"] = np.log1p(pd.to_numeric(full["supply_count"], errors="coerce"))
    num_cols += ["cum_sku", "gmv_band", "demand_index", "supply_log"]

    # 时间序列 target encoding
    full["_y"] = full["item_id"].map(
        train_df.set_index("item_id")["tier"].map(GAIN_VAL))
    for col in ["cate_code", "shop_id", "supplier_id", "shop_main_cate", "cate_group"]:
        full[col + "_te"] = _time_te(full, col, "listing_batch", "_y", m=20.0)
        num_cols.append(col + "_te")

    cat_cols = ["cate_code", "cate_group", "shop_main_cate", "supplier_region",
                "fulfillment_mode", "supplier_layer", "shop_level",
                "score_band", "onsale_band", "follow_band",
                "is_old_shop", "is_fashion_shop", "is_quality_shop",
                "is_potential_shop", "is_kol_shop", "is_mid_price_shop",
                "is_complete", "register_batch", "hit_rate_band"]
    for c in cat_cols:
        full[c + "_c"] = _enc(full[c].astype(str))
    cat_feat_cols = [c + "_c" for c in cat_cols]

    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                            max_features=500, min_df=3, sublinear_tf=True)
    X_text = tfidf.fit_transform(full["attr_vals"].fillna("").astype(str)).toarray().astype(np.float32)

    X_num = full[num_cols].to_numpy(dtype=np.float32)
    X_cat = full[cat_feat_cols].to_numpy(dtype=np.int32)
    X = np.hstack([X_cat, X_num, X_text])
    cat_idx = list(range(X_cat.shape[1]))

    return X[:n_tr], X[n_tr:], full, cat_idx


def _lgb_params(seed):
    return dict(
        objective="multiclass", num_class=5, metric="multi_logloss",
        learning_rate=0.05, num_leaves=63, min_child_samples=20,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
        num_threads=1, seed=seed, verbosity=-1,
    )


def fit_predict(train_df, test_df, shop, shm, ct, seeds=(42, 2024, 2026), num_round=400):
    """多 seed 集成：特征只算一次，各 seed 训练后平均概率。"""
    X_tr, X_te, full, cat_idx = build_features(train_df, test_df, shop, shm, ct)
    y = train_df["tier"].map(TIER2IDX).to_numpy()
    proba = np.zeros((X_te.shape[0], 5), dtype=np.float64)
    for seed in seeds:
        params = _lgb_params(seed)
        dtr = lgb.Dataset(X_tr, label=y, categorical_feature=cat_idx, free_raw_data=False)
        model = lgb.train(params, dtr, num_boost_round=num_round)
        proba += model.predict(X_te)
    proba /= len(seeds)
    return proba, test_df


def proba_to_output(test_df, proba, thresh_full=-2.0, thresh_other=-1.0):
    score = proba @ GAIN / 15.0
    p = proba
    e_allow = 2 * p[:, 2] + 3 * p[:, 3] + 4 * p[:, 4]
    e_reject = 12 * p[:, 0] + 8 * p[:, 1] + 2 * p[:, 2]
    gap = e_reject - e_allow
    is_full = (test_df["fulfillment_mode"].to_numpy() == "全托管")
    thresh = np.where(is_full, thresh_full, thresh_other)
    decision = np.where(gap > thresh, "放行", "驳回")
    return pd.DataFrame({
        "item_id": test_df["item_id"],
        "score": np.clip(score, 0.0, 1.0),
        "decision": decision,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--train-name", default="train.csv")
    ap.add_argument("--test-name", default="test.csv")
    ap.add_argument("--num-round", type=int, default=400)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--thresh-full", type=float, default=-2.0)
    ap.add_argument("--thresh-other", type=float, default=-1.0)
    a = ap.parse_args()

    d = a.data_dir
    train_df = pd.read_csv(os.path.join(d, a.train_name), dtype=str, keep_default_na=False)
    test_df = pd.read_csv(os.path.join(d, a.test_name), dtype=str, keep_default_na=False)
    shop = pd.read_csv(os.path.join(d, "shop.csv"), dtype=str, keep_default_na=False)
    shm = pd.read_csv(os.path.join(d, "shop_hist_monthly.csv"), dtype=str, keep_default_na=False)
    ct = pd.read_csv(os.path.join(d, "category_trend.csv"), dtype=str, keep_default_na=False)

    seeds = tuple(int(s) for s in a.seeds.split(",") if s.strip())
    proba, test_df = fit_predict(train_df, test_df, shop, shm, ct, seeds, a.num_round)
    out = proba_to_output(test_df, proba, a.thresh_full, a.thresh_other)
    out.to_csv(a.out, index=False, encoding="utf-8")
    print("已写入 %s（%d 行，seeds=%s）" % (a.out, len(out), seeds))


if __name__ == "__main__":
    main()
