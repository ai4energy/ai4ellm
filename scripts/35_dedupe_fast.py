#!/usr/bin/env python3
"""按“大小分组 + SHA-256”快速去重搬入语料区。

原理：内容相同的文件大小必然相同。大小在主索引和候选集中都唯一的文件
不可能重复，无需读取内容；只对大小可能碰撞的文件计算 SHA-256。
这样结论与全量 SHA 去重一致，但只读约 15GB 而不是 90GB。

默认 dry-run；--apply 移动重复文件并写入唯一（已哈希）文件索引。
"""
import argparse
import collections
import hashlib
import json
import shutil
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DB = Path("/home/ai4e-hermes/ai4ellm/data/corpus-index/corpus.sqlite")
SKIP_DIRS = {
    "duplicates-excluded", "manifests", "sensitive-quarantine", "adapters",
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
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    dup_dir = Path(args.dup_dir) if args.dup_dir else root / "duplicates-excluded"
    out_path = Path(args.out) if args.out else root / "manifests" / "import-duplicates.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB)
    existing_sizes: dict[int, set[str]] = collections.defaultdict(set)
    existing_shas: set[str] = set()
    for table in ("contents", "files"):
        for sha, size in conn.execute(f"SELECT sha256,size FROM {table}"):
            if sha and size is not None:
                existing_sizes[int(size)].add(sha)
                existing_shas.add(sha)

    files: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        if {x for x in p.relative_to(root).parts} & SKIP_DIRS:
            continue
        files.append(p)
    groups: dict[int, list[Path]] = collections.defaultdict(list)
    for p in files:
        try:
            groups[p.stat().st_size].append(p)
        except OSError:
            pass
    for ps in groups.values():
        ps.sort()

    need_hash: list[Path] = []
    unique_no_hash: list[Path] = []
    for size, ps in groups.items():
        if size not in existing_sizes and len(ps) == 1:
            unique_no_hash.append(ps[0])
        else:
            need_hash.extend(ps)
    print(json.dumps({"files": len(files), "groups": len(groups),
                      "hash_files": len(need_hash), "no_hash_unique": len(unique_no_hash),
                      "hash_bytes": sum(p.stat().st_size for p in need_hash),
                      "workers": args.workers}, ensure_ascii=False), flush=True)

    hashes: dict[str, str] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(sha256, p): p for p in need_hash}
        for fut in as_completed(futs):
            p = futs[fut]
            try:
                hashes[str(p)] = fut.result()
            except Exception as exc:  # noqa: BLE001
                print("hash failed", p, exc, flush=True)
            done += 1
            if done % 200 == 0:
                print(f"hashed {done}/{len(need_hash)}", flush=True)

    first_path: dict[str, str] = {}
    dup: list[dict] = []
    unique: list[dict] = []
    for size, ps in groups.items():
        if size not in existing_sizes and len(ps) == 1:
            # 大小唯一，不读内容
            unique.append({"path": str(ps[0]), "sha256": None, "size": size,
                           "why": "unique_size"})
            continue
        for p in ps:
            sha = hashes.get(str(p))
            if not sha:
                continue
            if sha in existing_shas or sha in first_path:
                dup.append({"path": str(p), "sha256": sha, "size": size,
                            "duplicate_of": first_path.get(sha) or "existing_index"})
            else:
                first_path[sha] = str(p)
                existing_shas.add(sha)
                unique.append({"path": str(p), "sha256": sha, "size": size,
                               "why": "hashed"})

    result = {
        "apply": args.apply, "root": str(root), "files": len(files),
        "unique": len(unique), "unique_no_hash": len(unique_no_hash),
        "unique_hashed": sum(1 for u in unique if u["sha256"]),
        "duplicates": len(dup),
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
            try:
                shutil.move(str(src), str(dst))
                d["moved_to"] = str(dst)
            except Exception as exc:  # noqa: BLE001
                d["move_error"] = f"{type(exc).__name__}: {exc}"
        for u in unique:
            if not u["sha256"]:
                continue
            conn.execute(
                "INSERT OR IGNORE INTO contents(sha256,size,status,first_seen,updated_at) "
                "VALUES(?,?,'imported',?,?)", (u["sha256"], u["size"], ts, ts))
            conn.execute(
                "INSERT OR IGNORE INTO files(path,sha256,name,size,mtime,duplicate_of,"
                "first_seen,last_seen,in_scope,processed_path) "
                "VALUES(?,?,?,?,?,NULL,?,?,1,?)",
                (u["path"], u["sha256"], Path(u["path"]).name, u["size"],
                 int(Path(u["path"]).stat().st_mtime), ts, ts, u["path"]))
        conn.commit()
        with out_path.open("w", encoding="utf-8") as f:
            for d in dup:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        unhashed = root / "manifests" / "import-unhashed.jsonl"
        with unhashed.open("w", encoding="utf-8") as f:
            for u in unique:
                if not u["sha256"]:
                    f.write(json.dumps(u, ensure_ascii=False) + "\n")
    conn.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
