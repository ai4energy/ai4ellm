#!/usr/bin/env python3
"""把 esml-repos 的 canonical 源追加进 W2 manifest（只读扫描，不动原仓库）。"""
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path("/home/ai4e-hermes/esml-repos")
OUT = Path("/home/ai4e-hermes/ai4ellm/corpus/verified-20261107")
EXCLUDE = {".git", "target", "build", "dist", ".venv", "venv", "node_modules",
           "__pycache__", ".pytest_cache", ".mypy_cache", ".cargo", ".cache"}
REPOS = ["esml-language", "esml-libraries", "esml-solve", "esml-numeric",
         "ESMLKit.jl", "esml-julia", "ems-platform", "ems-product", "esml-books"]
SKIP = {"esml-engine-julia": "dirty: 2 modified files",
        "esml-libraries-archived": "archived; use esml-libraries"}


def walk_files(root):
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in EXCLUDE]
        for fn in fns:
            p = Path(dp) / fn
            try:
                yield p, p.stat().st_size
            except OSError:
                pass


def detect_lang(root):
    for f, lang in [("Cargo.toml", "rust"), ("pyproject.toml", "python"),
                    ("Project.toml", "julia"), ("package.json", "node")]:
        if (root / f).exists():
            return lang
    return "mixed"


def test_command(root, lang):
    return {"rust": "cargo test", "python": "python -m pytest -q",
            "julia": "julia --project=. -e 'using Pkg; Pkg.test()'",
            "node": "npm test"}.get(lang)


def scan_repo(root):
    ext = Counter()
    total = tests = gates = 0
    for p, size in walk_files(root):
        total += size
        ext[p.suffix.lower() or "<none>"] += 1
        s = str(p).lower()
        if "/tests/" in s or "/test/" in s or p.name.startswith("test_") \
                or p.name.endswith("_test.rs"):
            tests += 1
        if p.suffix.lower() in (".json", ".csv", ".tsv") and \
                any(h in s for h in ("test", "perf", "acceptance", "result", "gate")):
            gates += 1
    lang = detect_lang(root)
    return {
        "id": f"repo-release:{root.name}", "kind": "repo", "path": str(root),
        "source_origin": "esml-repos", "source_variant": "canonical", "read_only": True,
        "language": lang, "files": sum(ext.values()), "bytes": total,
        "test_files": tests, "gate_files": gates, "test_command": test_command(root, lang),
        "license": "owned/internal", "execution_verified": False,
        "top_ext": ext.most_common(8),
    }


def scan_books(root):
    rows = []
    if not root.is_dir():
        return rows
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name == "scripts":
            continue
        files = total = 0
        docs = Counter()
        for p, size in walk_files(d):
            files += 1
            total += size
            if p.suffix.lower() in (".md", ".pdf", ".docx", ".tex", ".txt"):
                docs[p.suffix.lower()] += 1
        if docs:
            rows.append({"id": f"book-release:{d.name}", "kind": "book", "path": str(d),
                         "source_origin": "esml-repos", "source_variant": "canonical",
                         "read_only": True, "files": files, "bytes": total,
                         "doc_files": sum(docs.values()), "doc_ext": dict(docs),
                         "test_command": None, "license": "owned/internal",
                         "execution_verified": False})
    return rows


def main():
    mp = OUT / "manifest.jsonl"
    rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing = {r["id"] for r in rows}
    added_books = scan_books(ROOT / "esml-books")
    added_repos = [scan_repo(ROOT / n) for n in REPOS if (ROOT / n).is_dir()]
    added = [r for r in added_books + added_repos if r["id"] not in existing]
    rows.extend(added)
    mp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                  encoding="utf-8")
    inv = json.loads((OUT / "inventory.json").read_text(encoding="utf-8"))
    inv["canonical_sources"] = {
        "root": str(ROOT), "books": len(added_books), "repos": len(added_repos),
        "added_rows": len(added), "skipped": SKIP,
        "repo_ids": [r["id"] for r in added_repos],
    }
    inv["total_manifest_rows"] = len(rows)
    inv["updated_at"] = datetime.now().isoformat(timespec="seconds")
    (OUT / "inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(json.dumps({"added_books": len(added_books), "added_repos": len(added_repos),
                      "added_rows": len(added), "total_rows": len(rows),
                      "repos": [r["id"] for r in added_repos],
                      "skipped": SKIP}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
