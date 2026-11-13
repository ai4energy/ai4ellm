#!/usr/bin/env python3
"""公式编号↔公式配对、图题↔图块配对（按 bbox 几何）。

两件事一起做，因为都要读同一批 `_res.json`：

1. **公式编号配对**：`parsing_res_list` 里 `formula_number` 块（如 `(3-17)`）
   与同行的 `formula` 块配对。判据：两者 bbox 垂直有交叠（或中心线距离小于
   行高的一半），取水平距离最近的一条编号。编号通常在公式右侧。
2. **图题配对**：`image`/`chart` 与 `figure_title` 配对。旧规则是 block 顺序 ±2，
   会出现"图题在图上方"（负 gap）也算配对的情况。这里改用 bbox：
   候选图题的垂直中心到图块边界距离最小者；记录 `relation` = below|above。
   同时保留 block 顺序 ±2 作为强约束（超出 ±3 不配）。

输入：页目录清单（每行一个 path，来自索引筛出的有 formula_number/图 的页）
输出：
  `formula-number-pairs.jsonl`  每条：book_id page number_text formula_index
                                paired(bool) distance dx dy relation confidence
  `figure-pairs.jsonl`          每条：book_id page label title_index distance
                                relation paired confidence
  `pair-summary.json`

用法：
  .venv/bin/python scripts/67_pair_blocks.py \
      --page-list runs/2026-11-13-pages-pairing.txt --workers 8
"""
import argparse
import json
import os
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

OUT = Path("/home/ai4e-hermes/corpus/structured-pairs-20261113")
NUM_RE = re.compile(r"[（(]\s*([0-9]+(?:[-–.][0-9]+)+)\s*[)）]")
WS = re.compile(r"\s+")


def bbox(b):
    v = b.get("block_bbox") or []
    if len(v) != 4:
        return None
    try:
        return [int(float(x)) for x in v]  # [x0, y0, x1, y1]
    except (TypeError, ValueError):
        return None


def v_overlap(a, b) -> int:
    """垂直交叠像素数。"""
    top = max(a[1], b[1])
    bot = min(a[3], b[3])
    return max(0, bot - top)


def h_gap(a, b) -> int:
    """水平间隙（相交则为 0）。"""
    if a[0] <= b[2] and b[0] <= a[2]:
        return 0
    return min(abs(a[0] - b[2]), abs(b[0] - a[2]))


def v_gap(a, b) -> int:
    """垂直间隙（相交则为 0）。"""
    if a[1] <= b[3] and b[1] <= a[3]:
        return 0
    return min(abs(a[1] - b[3]), abs(b[1] - a[3]))


def pair_formula_numbers(blocks):
    """formula_number ↔ formula，按同行 + 水平最近。"""
    formulas = [(i, bbox(b), b) for i, b in enumerate(blocks)
                if b.get("block_label") == "formula" and bbox(b)]
    numbers = [(i, bbox(b), b) for i, b in enumerate(blocks)
               if b.get("block_label") == "formula_number" and bbox(b)]
    used = set()
    out = []
    for ni, nb, nblk in numbers:
        text = WS.sub(" ", (nblk.get("block_content") or "")).strip()
        m = NUM_RE.search(text)
        num = m.group(1) if m else text[:40]
        best = None
        for fi, fb, fblk in formulas:
            if fi in used:
                continue
            ov = v_overlap(nb, fb)
            h = nb[3] - nb[1]      # 编号高度
            # 同行：交叠超过自身高度一半，或者垂直间隙 < 行高
            same_line = ov >= max(1, h // 2) or v_gap(nb, fb) <= h
            if not same_line:
                continue
            d = h_gap(nb, fb)
            if best is None or d < best[0]:
                best = (d, fi, fb, fblk)
        if best is None:
            out.append({"number": num, "number_text": text[:40],
                        "number_index": ni, "paired": False,
                        "formula_index": None, "distance": None})
            continue
        d, fi, fb, fblk = best
        used.add(fi)
        out.append({"number": num, "number_text": text[:40],
                    "number_index": ni, "paired": True, "formula_index": fi,
                    "distance": d,
                    "formula_text": WS.sub(" ", (fblk.get("block_content") or ""))[:200]})
    return out


def pair_figures(blocks, max_order=3):
    """image/chart ↔ figure_title，按 bbox 最近 + block 顺序约束。"""
    figs = [(i, bbox(b), b) for i, b in enumerate(blocks)
            if b.get("block_label") in ("image", "chart") and bbox(b)]
    titles = [(i, bbox(b), b) for i, b in enumerate(blocks)
              if b.get("block_label") == "figure_title" and bbox(b)]
    used = set()
    out = []
    for fi, fb, fblk in figs:
        best = None
        for ti, tb, tblk in titles:
            if ti in used or abs(ti - fi) > max_order:
                continue
            if fb[3] <= tb[1]:          # 图题在图下方
                rel, dist = "below", tb[1] - fb[3]
            elif tb[3] <= fb[1]:        # 图题在图上方
                rel, dist = "above", fb[1] - tb[3]
            else:
                rel, dist = "overlap", 0
            # 水平必须大体对齐
            if h_gap(fb, tb) > 200:
                continue
            if best is None or dist < best[0]:
                best = (dist, ti, rel, tblk)
        if best is None:
            out.append({"formula_index": None, "block_index": fi,
                        "label": fblk.get("block_label"), "paired": False,
                        "title_index": None, "relation": None,
                        "distance": None, "title": ""})
            continue
        dist, ti, rel, tblk = best
        used.add(ti)
        out.append({"block_index": fi, "label": fblk.get("block_label"),
                    "paired": True, "title_index": ti, "relation": rel,
                    "distance": dist,
                    "title": WS.sub(" ", (tblk.get("block_content") or ""))[:300]})
    return out


def parse_page(p: str):
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        return {"error": repr(e), "path": p}
    base = Path(p).parent
    book = base.parent.parent.name
    page = base.parent.name.split("_")[0]
    blocks = d.get("parsing_res_list") or []
    fn = pair_formula_numbers(blocks) if any(
        b.get("block_label") == "formula_number" for b in blocks) else []
    fg = pair_figures(blocks) if any(
        b.get("block_label") in ("image", "chart") for b in blocks) else []
    for x in fn + fg:
        x["book_id"] = book
        x["page"] = page
    return {"fn": fn, "fg": fg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page-list", required=True)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pages = [line.strip() for line in open(args.page_list, encoding="utf-8") if line.strip()]
    print(f"pages: {len(pages)}", flush=True)
    files = [os.path.join(p, Path(p).name + "_res.json") for p in pages]

    fn_f = (out / "formula-number-pairs.jsonl").open("w", encoding="utf-8")
    fg_f = (out / "figure-pairs.jsonl").open("w", encoding="utf-8")
    st = Counter()
    fn_dist = []
    fg_dist = []
    fg_rel = Counter()
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(parse_page, files, chunksize=20), 1):
            if r is None or "error" in r:
                st["page_errors"] += 1
                continue
            st["pages"] += 1
            for x in r["fn"]:
                st["numbers"] += 1
                if x["paired"]:
                    st["numbers_paired"] += 1
                    fn_dist.append(x["distance"])
                else:
                    st["numbers_unpaired"] += 1
                fn_f.write(json.dumps(x, ensure_ascii=False) + "\n")
            for x in r["fg"]:
                st["figures"] += 1
                if x["paired"]:
                    st["figures_paired"] += 1
                    fg_dist.append(x["distance"])
                    fg_rel[x["relation"]] += 1
                else:
                    st["figures_unpaired"] += 1
                fg_f.write(json.dumps(x, ensure_ascii=False) + "\n")
            if i % 20000 == 0:
                print(f"progress pages={i}", flush=True)
    fn_f.close(); fg_f.close()

    def pct(v):
        v = sorted(v)
        if not v:
            return {}
        n = len(v)
        return {"p10": v[int(n * .1)], "p50": v[n // 2], "p90": v[int(n * .9)],
                "p99": v[int(n * .99)], "max": v[-1]}

    summary = {
        "pages": st["pages"], "page_errors": st["page_errors"],
        "formula_numbers": st["numbers"],
        "formula_numbers_paired": st["numbers_paired"],
        "formula_numbers_unpaired": st["numbers_unpaired"],
        "formula_number_pair_rate": round(st["numbers_paired"] / max(1, st["numbers"]), 4),
        "formula_number_distance_px": pct(fn_dist),
        "figures": st["figures"], "figures_paired": st["figures_paired"],
        "figures_unpaired": st["figures_unpaired"],
        "figure_pair_rate": round(st["figures_paired"] / max(1, st["figures"]), 4),
        "figure_relation": dict(fg_rel),
        "figure_distance_px": pct(fg_dist),
    }
    (out / "pair-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
