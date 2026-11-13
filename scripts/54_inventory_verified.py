#!/usr/bin/env python3
"""W2 盘点：扫描自有 ESML/MDHX 书稿、引擎/客户端/gate 仓库，生成 verified manifest。

只读扫描，不复制、不修改原目录。execution_verified 先标 false，
后续跑通测试/轨迹后再更新为 true。
"""
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

HOME = Path("/home/ai4e-hermes")
OUT = HOME / "ai4ellm/corpus/verified-20261107"
EXCLUDE = {".git", "target", "build", "dist", ".venv", "venv", "node_modules",
           "__pycache__", ".pytest_cache", ".mypy_cache", ".cargo", ".cache"}

BOOKS = HOME / "esml-books-work"
REPOS = [
    HOME / "esml-engine-user3",
    HOME / "esml-julia",
    HOME / "esml-python",
    HOME / "esml-task-runner",
    HOME / "esml-libraries-merge",
    HOME / "n-gatespeed",
    HOME / "esml-studio-ws",
    HOME / "esml-tutorials",
    HOME / "meidianhuaxin/mdhx",
    HOME / "work/mdhx-rust",
]
GATE_HINTS = ("test", "tests", "perf", "acceptance", "result", "gate", "check")


def walk_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE]
        for fn in filenames:
            if fn in ("temp.bin",):
                continue
            p = Path(dirpath) / fn
            try:
                yield p, p.stat().st_size
            except OSError:
                continue


def is_test_file(p: Path) -> bool:
    s = str(p).lower()
    n = p.name.lower()
    return ("/tests/" in s or "/test/" in s or n.startswith("test_")
            or n.endswith("_test.rs") or n.endswith(".test.ts")
            or n.endswith(".test.js") or n == "conftest.py")


def detect_lang(root: Path) -> str:
    if (root / "Cargo.toml").exists():
        return "rust"
    if (root / "pyproject.toml").exists() or (root / "setup.py").exists():
        return "python"
    if (root / "Project.toml").exists():
        return "julia"
    if (root / "package.json").exists():
        return "node"
    return "mixed"


def test_command(root: Path, lang: str):
    if lang == "rust":
        return "cargo test"
    if lang == "python":
        return "python -m pytest -q"
    if lang == "julia":
        return "julia --project=. -e 'using Pkg; Pkg.test()'"
    if lang == "node":
        try:
            pkg = json.loads((root / "package.json").read_text(encoding="utf-8"))
            if pkg.get("scripts", {}).get("test"):
                return "npm test"
        except Exception:
            pass
    return None


def scan_repo(root: Path):
    ext = Counter()
    total = 0
    tests = 0
    gates = 0
    for p, size in walk_files(root):
        total += size
        ext[p.suffix.lower() or "<none>"] += 1
        if is_test_file(p):
            tests += 1
        low = str(p).lower()
        if p.suffix.lower() in (".json", ".csv", ".tsv") and any(h in low for h in GATE_HINTS):
            gates += 1
    lang = detect_lang(root)
    return {
        "id": f"repo:{root.name}",
        "kind": "repo",
        "path": str(root),
        "language": lang,
        "files": sum(ext.values()),
        "bytes": total,
        "test_files": tests,
        "gate_files": gates,
        "test_command": test_command(root, lang),
        "license": "owned/internal",
        "execution_verified": False,
        "top_ext": ext.most_common(8),
    }


def scan_books():
    rows = []
    if not BOOKS.is_dir():
        return rows
    for d in sorted(BOOKS.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or d.name in ("scripts",):
            continue
        files = 0
        total = 0
        doc_ext = Counter()
        for p, size in walk_files(d):
            files += 1
            total += size
            if p.suffix.lower() in (".md", ".pdf", ".docx", ".tex", ".txt"):
                doc_ext[p.suffix.lower()] += 1
        if files == 0 or not doc_ext:
            continue
        rows.append({
            "id": f"book:{d.name}",
            "kind": "book",
            "path": str(d),
            "files": files,
            "bytes": total,
            "doc_files": sum(doc_ext.values()),
            "doc_ext": dict(doc_ext),
            "test_command": None,
            "license": "owned/internal",
            "execution_verified": False,
        })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    books = scan_books()
    manifest.extend(books)
    repos = []
    for r in REPOS:
        if r.is_dir():
            repos.append(scan_repo(r))
    manifest.extend(repos)

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "out": str(OUT),
        "books": len(books),
        "book_bytes": sum(x["bytes"] for x in books),
        "repos": len(repos),
        "repo_bytes": sum(x["bytes"] for x in repos),
        "total_manifest_rows": len(manifest),
        "verified_rows": sum(1 for x in manifest if x["execution_verified"]),
        "tests": sum(x.get("test_files", 0) for x in repos),
        "gate_files": sum(x.get("gate_files", 0) for x in repos),
        "by_language": dict(Counter(x["language"] for x in repos)),
    }
    (OUT / "manifest.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in manifest),
        encoding="utf-8")
    (OUT / "inventory.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", OUT / "manifest.jsonl")


if __name__ == "__main__":
    main()
