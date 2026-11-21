#!/usr/bin/env python3
"""给 6,640 本书打能源领域 taxonomy 标签（回填到 manifest 的旁挂表）。

七层来自 `notes/domain-scope-20261105.md`：

  market    电力市场、碳市场、交易、价格机制
  system    综合智慧能源、源网荷储、微网、区域能源
  source    风、光、水、氢、氨、醇（源端）
  terminal  冷、热、电、气（终端）
  domain    能源、化工、电气、动力（学科归属）
  method    规划设计、可行性、仿真、优化、调度、控制
  particle  颗粒系统 / DEM / 流化床

判定方式：标题（中英文关键词）为主，`category` 作为兜底，正文抽样只在前两者
都空时用（避免把每本书都打成 domain）。**多标签**，另给一个 primary。

输出（不回写原 manifest，旁挂）：
  corpus/taxonomy-20261113/books-taxonomy.jsonl
  corpus/taxonomy-20261113/taxonomy-stats.json

用法：
  .venv/bin/python scripts/70_taxonomy.py
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

BOOKS = Path("/home/ai4e-hermes/corpus/books-merged/manifest.jsonl")
OUT = Path("/home/ai4e-hermes/corpus/taxonomy-20261113")

# 关键词表：中英文都收，大小写不敏感（英文按词边界匹配）
RULES = {
    "market": [
        "电力市场", "碳市场", "碳排放权", "碳交易", "交易市场", "出清", "辅助服务",
        "电价", "价格机制", "market", "market design", "auction", "clearing",
        "carbon market", "emission trading", "electricity market", "tariff",
        "deregulation", "bidding",
    ],
    "system": [
        "综合能源", "智慧能源", "源网荷储", "微网", "微电网", "区域能源", "能源系统",
        "多能互补", "能源互联网", "分布式能源", "园区能源", "integrated energy",
        "microgrid", "micro-grid", "smart grid", "energy system", "energy hub",
        "district energy", "virtual power plant", "multi-energy",
    ],
    "source": [
        "风力", "风电", "光伏", "太阳能", "光热", "水力", "水电", "氢能", "制氢",
        "电解水", "氨", "甲醇", "生物质", "地热", "核能", "核电", "潮汐", "海浪",
        "燃煤", "燃气", "天然气", "石油", "页岩气", "wind power", "wind energy",
        "solar", "photovoltaic", "pv ", "csp", "concentrated solar", "hydro",
        "hydrogen", "ammonia", "methanol", "biomass", "geothermal", "nuclear",
        "fossil", "natural gas", "coal", "petroleum", "shale",
    ],
    "terminal": [
        "供热", "供暖", "制冷", "空调", "热泵", "冷热电", "热电联产", "储能",
        "电池", "蓄能", "充电", "负荷", "需求响应", "建筑节能", "暖通",
        "heating", "cooling", "hvac", "heat pump", "chp", "combined heat and power",
        "energy storage", "battery", "thermal storage", "demand response",
        "building energy",
    ],
    "domain": [
        "热力学", "传热", "流体", "燃烧", "化工", "化学", "电气", "电力系统",
        "电机", "控制理论", "材料", "机械", "环境", "反应工程", "分离",
        "thermodynamics", "heat transfer", "fluid", "combustion", "chemical",
        "electrical", "power system", "machine", "materials", "reaction engineering",
        "separation", "mass transfer", "transport phenomena",
    ],
    "method": [
        "规划", "可行性", "优化", "仿真", "模拟", "调度", "控制", "预测", "评估",
        "建模", "算法", "人工智能", "机器学习", "数字孪生", "生命周期",
        "planning", "feasibility", "optimization", "optimisation", "simulation",
        "dispatch", "control", "forecast", "predict", "assessment", "modelling",
        "modeling", "machine learning", "artificial intelligence", "digital twin",
        "life cycle", "algorithm", "mpc", "model predictive",
    ],
    "particle": [
        "颗粒", "粉体", "流化床", "气固", "两相流", "多相流", "离散元", "dem",
        "particle", "granular", "fluidized bed", "fluidised bed", "powder",
        "two-phase", "multiphase", "discrete element", "cfd-dem", "packed bed",
    ],
}

CATEGORY_HINT = {
    "origin-books": None,      # 未分类，靠标题
    "01-基础理论": "domain",
    "02-能源技术": "source",
    "03-能源系统": "system",
    "04-数字化与智能化": "method",
    "06-方法与工具": "method",
}

# primary 的优先级：越具体越优先
PRIORITY = ["particle", "market", "system", "source", "terminal", "method", "domain"]

# 反例："particle swarm optimization" 是优化算法，不是颗粒系统
NEGATIVE = {
    "particle": [r"\bparticle swarm\b", r"\bswarm optimi[sz]ation\b", r"\bparticle filter\b"],
}


def compile_rules():
    out = {}
    for layer, kws in RULES.items():
        pats = []
        for k in kws:
            k = k.strip()
            if re.search(r"[A-Za-z]", k):
                # 英文按词边界，允许词尾复数
                pats.append(re.compile(r"\b" + re.escape(k) + r"(?:s|es)?\b", re.I))
            else:
                pats.append(re.compile(re.escape(k)))
        out[layer] = pats
    return out


NEG = {k: [re.compile(p, re.I) for p in v] for k, v in NEGATIVE.items()}


def classify(title: str, category: str, pats) -> tuple[list[str], dict]:
    tags, hits = [], {}
    for layer, ps in pats.items():
        if any(n.search(title) for n in NEG.get(layer, [])):
            continue
        m = [p.pattern for p in ps if p.search(title)]
        if m:
            tags.append(layer)
            hits[layer] = m[:4]
    if not tags:
        hint = CATEGORY_HINT.get(category)
        if hint:
            tags = [hint]
            hits = {hint: [f"category:{category}"]}
        else:
            tags = ["domain"]
            hits = {"domain": ["fallback"]}
    primary = next((p for p in PRIORITY if p in tags), tags[0])
    return tags, {"primary": primary, "hits": hits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pats = compile_rules()

    n = 0
    tag_counts = Counter()
    primary_counts = Counter()
    cat_by_primary = Counter()
    f = (out / "books-taxonomy.jsonl").open("w", encoding="utf-8")
    with BOOKS.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            title = str(r.get("title") or "")
            author = str(r.get("author") or "")
            cat = str(r.get("category") or "")
            tags, det = classify(title, cat, pats)
            for t in tags:
                tag_counts[t] += 1
            primary_counts[det["primary"]] += 1
            cat_by_primary[(cat, det["primary"])] += 1
            f.write(json.dumps({
                "book_id": r.get("book_id"),
                "title": title,
                "author": author,
                "category": cat,
                "tags": tags,
                "primary": det["primary"],
                "hits": det["hits"],
                "has_text": r.get("has_text"),
                "has_ocr": r.get("has_ocr"),
            }, ensure_ascii=False) + "\n")
    f.close()

    # 每个 primary 下类别分布 top，用于抽检
    top = {}
    for (cat, prim), c in sorted(cat_by_primary.items(), key=lambda kv: -kv[1]):
        top.setdefault(prim, []).append([cat, c])
    for k in top:
        top[k] = top[k][:5]

    summary = {
        "books": n,
        "tag_counts": dict(tag_counts.most_common()),
        "tag_rates": {k: round(v / max(1, n), 4) for k, v in tag_counts.most_common()},
        "primary_counts": dict(primary_counts.most_common()),
        "category_by_primary": top,
        "multi_tag_books": sum(1 for _ in ()),
    }
    # 统计多标签
    multi = Counter()
    with (out / "books-taxonomy.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            multi[len(r["tags"])] += 1
    summary["tags_per_book"] = dict(sorted(multi.items()))
    (out / "taxonomy-stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("books", "primary_counts", "tag_counts", "tags_per_book")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
