#!/usr/bin/env python3
"""按 SHA-256 索引去重搬入资产。

- 已存在于主索引 contents 的 → 重复
- 搬入资产内部同 SHA → 重复
- 重复文件移到 <root>/duplicates-excluded/，不进入语料
- 唯一文件写入主索引（status=imported）
默认 dry-run；--apply 执行移动/入库。
"""
import argparse
import hashlib
import json
import shutil
import sqlite3
import time
from pathlib import Path

DB = Path("/home/ai4e-hermes/ai4ellm/data/corpus-index/corpus.sqlite")
SKIP_DIRS = {
    "duplicates-excluded", "manifests", "sensitive-quarantine", "adapters",
    # 代码/ESML 模型库不是文本语料，保持仓库完整，不做跨包去重
    "corpus-books", "corpus-lib", "meidianhuaxin-corpus", "pretrain",
}


def sha256(path: Path, buf: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/ai4e-hermes/ai4ellm-data/imported-20261103")
    ap.add_argument("--dup-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    dup_dir = Path(args.dup_dir) if args.dup_dir else root / "duplicates-excluded"
    out_path = Path(args.out) if args.out else root / "manifests" / "import-duplicates.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(files)")]
    for col in ("in_scope", "processed_path", "out_of_scope_path", "deleted_at"):
        if col not in cols:
            conn.execute(f"ALTER TABLE files ADD COLUMN {col}")
    seen: dict[str, str] = {
        sha: path for sha, path in conn.execute("SELECT sha256, path FROM files")
    }
    print(f"existing index contents: {len(seen)}", flush=True)

    files = []
    for p in root.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        files.append(p)

    dup = []
    unique = []
    t0 = time.time()
    for i, p in enumerate(files, 1):
        try:
            st = p.stat()
            sha = sha256(p)
        except Exception as exc:  # noqa: BLE001
            print("skip", p, exc, flush=True)
            continue
        if sha in seen:
            dup.append({"path": str(p), "sha256": sha, "size": st.st_size,
                        "duplicate_of": seen[sha]})
        else:
            seen[sha] = str(p)
            unique.append({"path": str(p), "sha256": sha, "size": st.st_size,
                           "mtime": int(st.st_mtime)})
        if i % 500 == 0:
            print(f"{i}/{len(files)} dup={len(dup)}", flush=True)

    result = {
        "apply": args.apply, "root": str(root), "files": len(files),
        "unique": len(unique), "duplicates": len(dup),
        "duplicate_bytes": sum(d["size"] for d in dup),
        "out": str(out_path), "dup_dir": str(dup_dir),
        "samples": [d["path"] for d in dup[:20]],
    }
    if args.apply:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        dup_dir.mkdir(parents=True, exist_ok=True)
        for d in dup:
            src = Path(d["path"])
            dst = dup_dir / src.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst = dst.with_name(f"{dst.stem}-{d['sha256'][:8]}{dst.suffix}")
            shutil.move(str(src), str(dst))
            d["moved_to"] = str(dst)
        for u in unique:
            conn.execute(
                "INSERT OR IGNORE INTO contents(sha256,size,status,first_seen,updated_at) "
                "VALUES(?,?,'imported',?,?)",
                (u["sha256"], u["size"], ts, ts),
            )
            conn.execute(
                "INSERT OR IGNORE INTO files(path,sha256,name,size,mtime,duplicate_of,"
                "first_seen,last_seen,in_scope,processed_path) "
                "VALUES(?,?,?,?,?,NULL,?,?,1,?)",
                (u["path"], u["sha256"], Path(u["path"]).name, u["size"],
                 u["mtime"], ts, ts, u["path"]),
            )
        conn.commit()
        with out_path.open("w", encoding="utf-8") as f:
            for d in dup:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    conn.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
