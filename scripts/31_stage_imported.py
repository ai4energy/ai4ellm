#!/usr/bin/env python3
"""为重新提取挑选搬入资产，生成唯一命名的 symlink staging。

原则：
- 只收技术内容：原书目 PDF、01–04/06 的教材/论文/报告/课件。
- 排除试卷/考试/答案/习题/课程设计/毕业设计/学生成绩等。
- 排除 03 运行管理、06 教育教学（行政/学生材料）。
- 不混入 corpus-books / corpus-lib / meidianhuaxin（代码与模型库，另行保存）。
默认 dry-run；--apply 创建 staging 与 manifest。
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

CATS = ["01-基础理论", "02-能源技术", "03-能源系统", "04-数字化与智能化", "06-方法与工具"]
DOC_EXTS = {".pdf", ".docx", ".pptx", ".doc", ".ppt"}
SKIP_DIRS = {
    "试卷", "试题", "考试", "答案", "习题", "题库", "期末", "期中",
    "运行管理", "教育教学", "课程设计", "毕业设计", "学生", "成绩", "名单",
}
SKIP_RE = re.compile(
    r"试卷|试题|考试|答案|习题|题库|期末|期中|课程设计|毕业设计|毕业论文|"
    r"考研|真题|题解|考题|\d+题|"
    r"学生|学号|成绩|名单|简历|作业|quiz|exam",
    re.I,
)
SENSITIVE_RE = re.compile(
    r"合同书|合同文件|采购合同|销售合同|劳动合同|合同编号|协议书?|发票|开票信息|"
    r"报销单|付款单|结算单|预算表|报价单|投标文件|中标通知|招标文件|采购订单|"
    r"验收报告|验收材料|验收单|申报书|结题报告|项目申请|简历|个人简历|身份证|"
    r"护照|银行账号|工资表|薪酬|保密协议|内部资料|内部文件|会议纪要|人员名单|"
    r"通讯录|成绩单|学号|签字盖章|审批表|\bcontract\b|\binvoice\b|\bquotation\b|"
    r"\btender\b|\bpurchase[ _-]?order\b|\bpayment\b|\bpayroll\b|\bsalary\b|"
    r"\bresume\b|\bpassport\b|\bconfidential\b|\bnda\b",
    re.I,
)


def selected(rel: Path) -> bool:
    parts = set(rel.parts)
    if parts & SKIP_DIRS:
        return False
    if SKIP_RE.search(rel.name) or SENSITIVE_RE.search(rel.name):
        return False
    return True


def safe_name(idx: int, p: Path) -> str:
    stem = p.stem
    stem = re.sub(r"[\x00-\x1f/\\]+", "_", stem)
    stem = stem.strip(" .") or "doc"
    # UTF-8 byte cap, leave room for prefix + suffix
    raw = stem.encode("utf-8")
    if len(raw) > 120:
        stem = raw[:120].decode("utf-8", "ignore")
    digest = hashlib.sha256(str(p).encode("utf-8")).hexdigest()[:8]
    return f"{idx:05d}-{digest}-{stem}{p.suffix.lower()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/ai4e-hermes/ai4ellm-data/imported-20261103")
    ap.add_argument("--out", default="/home/ai4e-hermes/corpus/imported-20261103/staging")
    ap.add_argument("--manifest", default="/home/ai4e-hermes/corpus/imported-20261103/staging-manifest.jsonl")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    manifest = Path(args.manifest)

    rows: list[dict] = []
    skipped = 0
    seen_names: set[str] = set()

    def add(p: Path, category: str) -> None:
        nonlocal skipped
        rel = p.relative_to(root)
        if not selected(rel):
            skipped += 1
            return
        if p.suffix.lower() not in DOC_EXTS:
            return
        name = safe_name(len(rows) + 1, p)
        while name in seen_names:
            name = f"{len(rows) + 1:05d}-{hashlib.sha256((str(p)+name).encode()).hexdigest()[:8]}-{p.stem[:60]}{p.suffix.lower()}"
        seen_names.add(name)
        rows.append({"staged": str(out / name), "source": str(p), "rel": str(rel),
                     "category": category, "ext": p.suffix.lower(), "size": p.stat().st_size})

    for p in (root / "origin-files-organized").rglob("*"):
        if p.is_file() and p.suffix.lower() == ".pdf":
            add(p, "origin-books")

    for cat in CATS:
        for p in (root / "corpus-organized-v2" / cat).rglob("*"):
            if not p.is_file() or p.suffix.lower() not in DOC_EXTS:
                continue
            add(p, cat)

    summary = {
        "apply": args.apply, "root": str(root), "out": str(out),
        "files": len(rows), "skipped": skipped,
        "bytes": sum(r["size"] for r in rows),
        "by_ext": {e: sum(1 for r in rows if r["ext"] == e) for e in sorted(DOC_EXTS)},
        "by_category": {c: sum(1 for r in rows if r["category"] == c)
                        for c in ["origin-books"] + CATS},
    }
    if args.apply:
        out.mkdir(parents=True, exist_ok=True)
        tsv = manifest.with_suffix(".tsv")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("w", encoding="utf-8") as mf, tsv.open("w", encoding="utf-8") as tf:
            tf.write("staged\tsource\text\n")
            for r in rows:
                src, dst = Path(r["source"]), Path(r["staged"])
                if dst.exists() or dst.is_symlink():
                    continue
                os.symlink(src, dst)
                mf.write(json.dumps(r, ensure_ascii=False) + "\n")
                tf.write(f"{dst}\t{src}\t{r['ext']}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
