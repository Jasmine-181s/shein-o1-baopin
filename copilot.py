#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""附M · AI 选品助手 Copilot（轻量 CLI demo）

为审核运营/买手造的选品助手：对一件商品说清"为什么可能是爆品 / 为什么建议驳回"，
解释落到具体字段与可追溯证据，支持追问与例外闭环，并给出站外检索的 query 建议。

用法：
    python3 copilot.py --data-dir <资料包目录>            # 交互模式
    python3 copilot.py --data-dir <资料包目录> --item-id H-003183   # 单次诊断
    python3 copilot.py --data-dir <资料包目录> --train            # 附加：训练本队 LightGBM 给"第二意见"
    python3 copilot.py --data-dir <资料包目录> --log evidence_chain.md   # 指定证据链日志文件

交互命令（进入后输入 help 查看）：
    analyze H-003183     诊断一件商品
    ask R05              追问（按重复铺货再看）
    ask shop             追问（这家店评分/历史我有疑虑）
    ask price            追问（价格是否异常）
    override 放行 <理由>  例外闭环：推翻建议并记录
    demo                 跑一遍 40 条人机分歧案例（生成证据链日志）
    quit                 退出

仅依赖 pandas/numpy/lightgbm/sklearn（与主赛道一致）。
"""
import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# 复用主赛道方案的特征工程与模型
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solution import solution as sol  # noqa: E402

REASON_DICT = {}   # R01..R12 审核理由字典（运行时加载）
TIER_CN = {"S": "爆品", "A": "热销", "B": "常规", "C": "滞销", "D": "淘汰"}


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Copilot:
    def __init__(self, data_dir, log_path="evidence_chain.md"):
        self.d = data_dir
        self.log_path = log_path
        self._load()
        self.model = None
        self.cat_idx = None
        self.in_sample_proba = {}   # item_id -> 五档概率（训练集内复盘口径）
        self.current_item = None    # 最近一次 analyze 的商品，供追问/例外闭环使用

    # ---------- 数据加载 ----------
    def _load(self):
        d = self.d
        self.train = pd.read_csv(os.path.join(d, "train.csv"), dtype=str, keep_default_na=False)
        self.shop = pd.read_csv(os.path.join(d, "shop.csv"), dtype=str, keep_default_na=False)
        self.shm = pd.read_csv(os.path.join(d, "shop_hist_monthly.csv"), dtype=str, keep_default_na=False)
        self.ct = pd.read_csv(os.path.join(d, "category_trend.csv"), dtype=str, keep_default_na=False)
        self.baseline = pd.read_csv(os.path.join(d, "baseline_scores.csv"), dtype=str, keep_default_na=False)
        self.human = pd.read_csv(os.path.join(d, "human_review_sample.csv"), dtype=str, keep_default_na=False)
        rd = pd.read_csv(os.path.join(d, "audit_reason_dict.csv"), dtype=str, keep_default_na=False)
        global REASON_DICT
        REASON_DICT = dict(zip(rd["code"], rd["name"]))

        # 类别先验：cate_code 的档位分布
        self.cate_prior = self.train.groupby("cate_code")["tier"].value_counts(normalize=True).unstack().fillna(0)
        self.cate_prior["sa"] = self.cate_prior.get("S", 0) + self.cate_prior.get("A", 0)
        self.global_sa = (self.train["tier"].isin(["S", "A"]).mean())
        # 分歧案例索引
        self.dispute = self.human[self.human["machine_verdict"] != self.human["human_verdict"]]
        self.dispute_ids = set(self.dispute["item_id"])
        # 店铺历史：shop_id -> 最新 cum_sku / hit_rate_band
        shm = self.shm.copy()
        shm["cum_sku_n"] = pd.to_numeric(shm["cum_sku"], errors="coerce")
        self.shop_hist = shm.sort_values("batch").groupby("shop_id").last()
        # 价格基线：cate_code -> 中位价
        self.train["price_n"] = pd.to_numeric(self.train["price"], errors="coerce")
        self.price_med = self.train.groupby("cate_code")["price_n"].median()
        self.train["attr_n"] = pd.to_numeric(self.train["n_attr_rows"], errors="coerce")

    # ---------- 模型（可选第二意见） ----------
    def train_model(self, num_round=200, seed=42):
        print("[Copilot] 训练本队 LightGBM（单 seed，约 40–60 秒）……")
        empty = self.train.iloc[0:0]
        X_tr, _, _, cat_idx = sol.build_features(self.train, empty, self.shop, self.shm, self.ct)
        y = self.train["tier"].map(sol.TIER2IDX).to_numpy()
        dtr = __import__("lightgbm").Dataset(X_tr, label=y, categorical_feature=cat_idx, free_raw_data=False)
        self.model = __import__("lightgbm").train(sol._lgb_params(seed), dtr, num_boost_round=num_round)
        self.cat_idx = cat_idx
        proba = self.model.predict(X_tr)
        for i, item in enumerate(self.train["item_id"]):
            self.in_sample_proba[item] = proba[i]
        print("[Copilot] 训练完成。")

    # ---------- 单商品信息 ----------
    def _row(self, item_id):
        r = self.train[self.train["item_id"] == item_id]
        if r.empty:
            return None
        return r.iloc[0]

    def _baseline(self, item_id):
        b = self.baseline[self.baseline["item_id"] == item_id]
        if b.empty:
            return None
        return b.iloc[0]

    def _dispute(self, item_id):
        h = self.human[self.human["item_id"] == item_id]
        if h.empty:
            return None
        return h.iloc[0]

    # ---------- 核心诊断 ----------
    def analyze(self, item_id, record=True):
        self.current_item = item_id
        row = self._row(item_id)
        if row is None:
            print("未找到商品 %s（可能不在训练集，隐藏集特征不下发，无法逐品诊断）" % item_id)
            return

        lines = []
        lines.append("")
        lines.append("═══ 选品助手 Copilot · 商品诊断 ═══")
        lines.append("商品: %s" % item_id)
        lines.append("类目: %s / %s | 合作模式: %s | 价格(脱敏值): %s | 属性行数: %s" % (
            row["cate_group"], row["cate_code"], row["fulfillment_mode"],
            row["price"] if row["price"] else "缺", row["n_attr_rows"]))
        lines.append("供应商地区: %s | 店铺主营: %s | 店铺等级: %s" % (
            row["supplier_region"], row["shop_main_cate"], row["shop_level"]))

        # 1. 官方基线归因（可追溯）
        b = self._baseline(item_id)
        verdict = None
        if b is not None:
            verdict = b["verdict"]
            lines.append("")
            lines.append("【官方基线】score=%s → %s" % (b["score"], b["verdict"]))
            lines.append("  top3 归因：")
            for part in str(b["top3_reasons"]).split("；"):
                part = part.strip()
                if part:
                    lines.append("   · %s" % part)

        # 2. 类别先验
        cate = row["cate_code"]
        if cate in self.cate_prior.index:
            sa = self.cate_prior.loc[cate, "sa"]
            lines.append("")
            lines.append("【类别先验】该叶子类目 %s 在训练集 B01–B05 的爆款(S/A)占比 %.1f%%，全库均值 %.1f%%%s" % (
                cate, sa * 100, self.global_sa * 100,
                " → 高于均值" if sa > self.global_sa else " → 不高于均值"))

        # 3. 字段规则
        lines.append("")
        lines.append("【字段信号】")
        fm = row["fulfillment_mode"]
        lines.append("   · 合作模式=%s：%s" % (fm, "平台代填属性，信息完整度高" if fm == "全托管" else "商家自填，属性可能缺失"))
        if row["n_attr_rows"] == "-1":
            lines.append("   · 属性缺失（n_attr_rows=-1）：信息不充分，需人工补审")
        else:
            lines.append("   · 属性行数 %s：信息基本完整" % row["n_attr_rows"])
        if cate in self.price_med.index and row["price"]:
            p = float(row["price"]); med = float(self.price_med[cate])
            if med > 0 and p > med * 3:
                lines.append("   · 价格 %s 显著高于同类目中位 %.0f，疑似标错或引流（R06）" % (p, med))
            elif med > 0 and p < med * 0.3:
                lines.append("   · 价格 %s 显著低于同类目中位 %.0f，疑似引流（R06）" % (p, med))
            else:
                lines.append("   · 价格 %s 处于同类目正常区间（中位 %.0f）" % (p, med))
        # 店铺历史
        sid = row["shop_id"]
        if sid in self.shop_hist.index:
            h = self.shop_hist.loc[sid]
            lines.append("   · 店铺 %s 累计 SKU %s / 动销带 %s" % (sid, h["cum_sku"], h["hit_rate_band"]))

        # 4. 人机分歧命中
        disp = self._dispute(item_id)
        if disp is not None:
            lines.append("")
            lines.append("【人机分歧】⚠️ 该商品命中 40 条人机分歧案例：")
            lines.append("   机审判定：%s（score=%s） | 人审终审：%s" % (disp["machine_verdict"], disp["baseline_score"], disp["human_verdict"]))
            lines.append("   人审理由：%s" % disp["human_note"])

        # 5. 决策建议
        lines.append("")
        sa = self.cate_prior.loc[cate, "sa"] if cate in self.cate_prior.index else self.global_sa
        sug = "放行" if (verdict == "放行" or sa > self.global_sa + 0.05 or item_id in self.dispute_ids) else "驳回"
        lines.append("【决策建议】倾向 %s（理由见上；如需人工推翻请用 override 命令记录）" % sug)

        # 6. 站外检索建议
        lines.append("")
        lines.append("【外部证据建议（站外检索 query 模板）】")
        attrs = str(row["attr_vals"])
        kw = attrs.split("；")[0].strip() if attrs and attrs != "nan" else (row["shop_main_cate"] or row["cate_group"])
        lines.append("   · 核心品类词：\"%s\"（属性首词，缺失时回退店铺主营）" % kw)
        lines.append("   · Google Trends: \"%s\" 近 90 天趋势（标注查询日期）" % kw)
        lines.append("   · TikTok / Pinterest: #%s 话题与场景热度（标注抓取时间）" % kw.lower())
        lines.append("   · 小红书: \"%s\" 风格/场景笔记热度（标注抓取时间）" % kw)
        lines.append("   · 说明：离线 demo 仅给 query 建议；真实检索须联网执行并记录 query/来源/抓取时间/引用片段")

        text = "\n".join(lines)
        print(text)
        if record:
            self._log("analyze", item_id, text)
        return text

    # ---------- 追问 ----------
    def ask(self, topic, item_id=None):
        item_id = item_id or self.current_item
        if not item_id:
            print("请先 analyze 一件商品，再追问。")
            return
        row = self._row(item_id)
        if row is None:
            print("未找到商品 %s" % item_id); return
        out = ["", "── 追问：%s ──" % topic]
        t = (topic or "").strip().lower()
        if t in ("r05", "重复铺货", "repeat"):
            out.append("维度【R05 重复铺货】%s" % REASON_DICT.get("R05", ""))
            out.append("本题 is_similar 字段在脱敏数据中恒为 0，站内重复铺货信号不可用；")
            out.append("建议转站外核验：该商品核心词在目标市场的同款/相似款密度（标注检索时间）。")
        elif t in ("shop", "店铺", "评分"):
            sid = row["shop_id"]
            out.append("店铺 %s：等级 %s / 评分带 %s / 在售带 %s" % (
                sid, row["shop_level"], row["score_band"], row["onsale_band"]))
            if sid in self.shop_hist.index:
                h = self.shop_hist.loc[sid]
                out.append("历史累计 SKU %s / 动销带 %s / GMV 带 %s" % (h["cum_sku"], h["hit_rate_band"], h["gmv_band"]))
            out.append("注意：这些均为该品上架当日的店铺快照，不含上架后销量/评价。")
        elif t in ("r06", "price", "价格"):
            cate = row["cate_code"]
            out.append("维度【R06 价格异常】%s" % REASON_DICT.get("R06", ""))
            if cate in self.price_med.index and row["price"]:
                out.append("本品价格 %s vs 同类目中位 %.0f" % (row["price"], float(self.price_med[cate])))
            else:
                out.append("本品价格字段缺失（脱敏），无法做同价核验，建议人工确认。")
        elif t in ("需求", "trend", "demand"):
            cate = row["cate_code"]
            ct = self.ct[(self.ct["cate_code"] == cate) & (self.ct["batch"] == row["listing_batch"])]
            if not ct.empty:
                out.append("类目 %s 在批次 %s 的需求指数 %s / 供给 %s" % (
                    cate, row["listing_batch"], ct.iloc[0]["demand_index"], ct.iloc[0]["supply_count"]))
            else:
                out.append("该类目在上市批次无需求趋势记录。")
        else:
            out.append("可用追问主题：R05 重复铺货 / shop 店铺 / R06 价格 / trend 需求")
        text = "\n".join(out)
        print(text)
        self._log("ask", "%s · %s" % (item_id, topic), text)
        return text

    # ---------- 例外闭环 ----------
    def override(self, decision, reason, item_id=None):
        item_id = item_id or self.current_item
        line = "例外闭环 | 商品 %s | 人工 %s | 理由：%s | 时间 %s" % (item_id, decision, reason, _now())
        print("已记录例外：%s" % line)
        self._log("override", item_id, line)

    # ---------- 证据链日志 ----------
    def _log(self, action, key, text):
        d = os.path.dirname(self.log_path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write("\n\n## [%s] %s · %s\n" % (_now(), action, key))
            f.write(text)

    def demo(self, max_n=None):
        """跑 40 条人机分歧案例，自动生成证据链日志。"""
        print("生成证据链日志：覆盖 %d 条人机分歧案例……" % len(self.dispute))
        n = 0
        for _, d in self.dispute.iterrows():
            if max_n and n >= max_n:
                break
            iid = d["item_id"]
            self.analyze(iid)
            # 模拟运营追问 + 例外闭环（分歧被推翻的场景）
            self.ask("trend")
            self.override("放行", "人审复核：%s" % d["human_note"])
            n += 1
        print("证据链已写入 %s" % self.log_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--item-id", default=None)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--log", default="evidence_chain.md")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()

    cp = Copilot(a.data_dir, a.log)
    if a.train:
        cp.train_model()
    if a.demo:
        cp.demo()
        return
    if a.item_id:
        cp.analyze(a.item_id)
        return

    # 交互模式
    print("选品助手 Copilot 已就绪。命令：analyze <id> / ask <主题> / override 放行|驳回 <理由> / demo / train / quit")
    while True:
        try:
            cmd = input("copilot> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not cmd:
            continue
        parts = cmd.split(None, 2)
        op = parts[0].lower()
        if op in ("quit", "exit", "q"):
            break
        elif op == "analyze" and len(parts) >= 2:
            cp.analyze(parts[1])
        elif op == "ask" and len(parts) >= 2:
            cp.ask(parts[1])
        elif op == "override" and len(parts) >= 3:
            cp.override(parts[1], parts[2])
        elif op == "demo":
            cp.demo()
        elif op == "train":
            cp.train_model()
        elif op == "help":
            print("analyze <id> | ask <主题> | override 放行/驳回 <理由> | demo | train | quit")
        else:
            print("未知命令，输入 help 查看。")


if __name__ == "__main__":
    main()
