#!/usr/bin/env python3
"""把统一命名后仍明显不属于能源/化工/电气/PSE 的文件移出语料。

只处理文件名明确的类别：农业产地环境、SCM/软件行业、纯经管政策/证券报告等。
默认 dry-run；--apply 移到 imported-out-of-scope-20261103。
"""
import argparse
import json
import re
import shutil
from pathlib import Path

PATTERNS = [
    r"产地环境条件", r"无公害食品",
    r"SCM软件行业研究报告", r"数字化转型基础技术介绍",
    r"证券.*报告", r"中期策略报告", r"中信证券",
    r"政策变迁视角下创新生态系统", r"基于市场机制的节能减排理论实践与政策",
    r"全国碳市场建设对清洁能源行业发展的影响", r"十四五时期电力市场建设及促进新能源消纳机制",
    r"储能技术应用潜力与经济性研究", r"非常规类电厂建设与运营管理政策文件选编",
]
RE = re.compile("|".join(PATTERNS), re.I)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/ai4e-hermes/imported-processed-20261103")
    ap.add_argument("--out", default="/home/ai4e-hermes/imported-out-of-scope-20261103")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    rows = []
    for p in sorted(root.iterdir()):
        if p.is_file() and RE.search(p.name):
            rows.append({"path": str(p), "name": p.name})
    if args.apply:
        out.mkdir(parents=True, exist_ok=True)
        for r in rows:
            src, dst = Path(r["path"]), out / Path(r["path"]).name
            if dst.exists():
                dst = dst.with_name(f"{dst.stem}-{abs(hash(str(src))) % 10**8:08d}{dst.suffix}")
            shutil.move(str(src), str(dst))
            r["moved_to"] = str(dst)
        (out / "excluded.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8")
    print(json.dumps({"apply": args.apply, "matched": len(rows),
                      "out": str(out), "files": [r["name"] for r in rows]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
