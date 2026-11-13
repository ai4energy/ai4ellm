#!/usr/bin/env python3
"""索引 esml-books 的 gate/test_results，抽取可验证 case（只读）。"""
import json
import re
from collections import Counter
from pathlib import Path

SRC = Path("/home/ai4e-hermes/esml-repos/esml-books")
OUT = Path("/home/ai4e-hermes/corpus/verified-20261107/gates")
STATUS_KEYS = ("build_model", "parser", "solve_retcode", "status", "valid", "result",
               "retcode", "parse_ok", "load_ok", "flatir_ok", "run_ok", "simulate_ok")
PASS = {"PASS", "pass", "Success", "success", "true", "True", "ok", "OK", "0", "0.0"}
FAIL = {"FAIL", "fail", "Error", "error", "false", "False"}


def walk(obj, trail=()):
    if isinstance(obj, dict):
        if "path" in obj and any(k in obj for k in STATUS_KEYS):
            yield obj, trail
        for k, v in obj.items():
            yield from walk(v, trail + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, trail + (str(i),))


def case_status(c):
    vals = [str(c.get(k)) for k in STATUS_KEYS if k in c]
    if any(v in FAIL for v in vals):
        return "FAIL"
    if c.get("retcode") not in (None, "", 0, "0", "Success", "success"):
        return "FAIL"
    if any(v in PASS for v in vals):
        return "PASS"
    if c.get("valid") is True:
        return "PASS"
    if c.get("valid") is False:
        return "FAIL"
    return "UNKNOWN"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    local_models = {}
    for p in SRC.rglob("*.esml"):
        local_models.setdefault(p.name, []).append(str(p.relative_to(SRC)))
    files = []
    for p in SRC.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in (".json", ".txt", ".md", ".csv"):
            continue
        s = str(p)
        if ("test_results" in p.parts or "results" in p.parts
                or "gate" in p.name.lower()):
            files.append(p)
    fout = (OUT / "gates.jsonl").open("w", encoding="utf-8")
    cout = (OUT / "gate-cases.jsonl").open("w", encoding="utf-8")
    stats = Counter()
    books = set()
    for p in files:
        rel = str(p.relative_to(SRC))
        book = rel.split("/")[0]
        books.add(book)
        size = p.stat().st_size
        cases = []
        if p.suffix.lower() == ".json":
            try:
                d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                d = None
            if d is not None:
                for c, trail in walk(d):
                    st = case_status(c)
                    name = Path(str(c.get("path") or "")).name
                    locals_ = local_models.get(name, [])
                    rec = {"source_file": rel, "book": book,
                           "path": c.get("path"), "status": st,
                           "local_path": locals_[0] if len(locals_) == 1 else None,
                           "trail": "/".join(trail)[:300],
                           "keys": sorted(c.keys())[:20]}
                    cases.append(rec)
        elif p.suffix.lower() in (".txt", ".md", ".log"):
            txt = p.read_text(encoding="utf-8", errors="replace")[:200000]
            stats["text_pass"] += len(re.findall(r"\bPASS\b", txt))
            stats["text_fail"] += len(re.findall(r"\bFAIL\b", txt))
        npass = sum(1 for c in cases if c["status"] == "PASS")
        nfail = sum(1 for c in cases if c["status"] == "FAIL")
        fout.write(json.dumps({"source_file": rel, "book": book,
                               "kind": p.suffix.lower(), "bytes": size,
                               "cases": len(cases), "pass": npass, "fail": nfail},
                              ensure_ascii=False) + "\n")
        for c in cases:
            cout.write(json.dumps(c, ensure_ascii=False) + "\n")
        stats["files"] += 1
        stats["cases"] += len(cases)
        stats["pass"] += npass
        stats["fail"] += nfail
        if p.suffix.lower() == ".json":
            stats["json_files"] += 1
        if npass and nfail:
            stats["mixed_files"] += 1
    fout.close(); cout.close()
    out = {"books": len(books), "files": stats["files"], "json_files": stats["json_files"],
           "cases": stats["cases"], "pass": stats["pass"], "fail": stats["fail"],
           "mixed_files": stats["mixed_files"],
           "text_pass_tokens": stats["text_pass"], "text_fail_tokens": stats["text_fail"],
           "out": str(OUT)}
    (OUT / "gate-stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
