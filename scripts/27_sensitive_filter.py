#!/usr/bin/env python3
"""私密文件过滤器：合同/发票/财务/人事/证件/客户等，禁止进入语料。

用法:
  python3 -I scripts/27_sensitive_filter.py --input /home/ai4e-hermes/books-processed
  python3 -I scripts/27_sensitive_filter.py --input <dir> --out sensitive.jsonl
"""
import argparse
import json
import re
from pathlib import Path

PATTERNS = [
    # 中文：强私密短语（避免“合同法”“施工与验收”这类书名的宽泛命中）
    r"合同书", r"合同文件", r"采购合同", r"销售合同", r"劳动合同", r"合同编号",
    r"协议书?", r"发票", r"开票信息", r"报销单", r"付款单", r"结算单",
    r"预算表", r"报价单", r"投标文件", r"中标通知", r"招标文件", r"采购订单",
    r"验收报告", r"验收材料", r"验收单", r"申报书", r"结题报告", r"项目申请",
    r"简历", r"个人简历", r"身份证", r"护照", r"银行账号", r"工资表", r"薪酬",
    r"保密协议", r"内部资料", r"内部文件", r"会议纪要", r"人员名单", r"通讯录",
    r"成绩单", r"学号", r"签字盖章", r"审批表",
    # 英文：加词边界，避免 Fundamentals 命中 nda
    r"\bcontract\b", r"\binvoice\b", r"\bquotation\b", r"\btender\b",
    r"\bpurchase[ _-]?order\b", r"\bpayment\b", r"\bpayroll\b", r"\bsalary\b",
    r"\bresume\b", r"\bpassport\b", r"\bconfidential\b", r"\bnda\b",
]
RE = re.compile("|".join(PATTERNS), re.I)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/corpus-index/sensitive_files.jsonl")
    args = ap.parse_args()
    src = Path(args.input)
    files = [src] if src.is_file() else [p for p in src.rglob("*") if p.is_file()]
    hits = []
    for p in files:
        if RE.search(p.name):
            hits.append({"path": str(p), "name": p.name,
                         "size": p.stat().st_size if p.exists() else None,
                         "reason": "sensitive_filename"})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for h in hits:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    print(json.dumps({"input": str(src), "files_scanned": len(files),
                      "sensitive_hits": len(hits), "out": args.out,
                      "samples": [h["name"] for h in hits[:20]]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
