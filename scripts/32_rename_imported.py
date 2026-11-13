#!/usr/bin/env python3
"""把搬入的技术文档统一重命名为 年-第一作者-题目-出版社.ext（无空格）。

- 复用 31 的筛选规则（排除试卷/考试/行政/学生材料）
- 复用 14 的年份/作者/题目/出版社启发式
- unique PDF/DOCX/PPTX 移到 ~/imported-processed-20261103/
- 同名冲突追加 sha8；写 plan/moves，更新主索引 processed_path
默认 dry-run；--apply 执行。
"""
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import time
from pathlib import Path

REPO = Path("/home/ai4e-hermes/ai4ellm")
DB = REPO / "data/corpus-index/corpus.sqlite"
MOVES = REPO / "data/corpus-index/moves.jsonl"
DEFAULT_ROOT = Path("/home/ai4e-hermes/ai4ellm-data/imported-20261103")
DEFAULT_OUT = Path("/home/ai4e-hermes/imported-processed-20261103")
GENERIC_TITLES = {
    "powerpoint presentation", "powerpoint 演示文稿", "microsoft word",
    "microsoft word 文档", "untitled", "document", "presentation", "slide",
    "slides", "chapter", "章节", "无标题",
}
GENERIC_AUTHORS = {
    "unknown", "untitled", "author", "administrator", "user", "windows 用户",
    "microsoft office user", "mc_system", "hh",
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


stage = load_module("stage31", REPO / "scripts/31_stage_imported.py")
rename = load_module("rename14", REPO / "scripts/14_plan_rename.py")


def sha256(path: Path, buf: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def meta_for(p: Path) -> dict:
    ext = p.suffix.lower()
    meta: dict = {}
    try:
        if ext == ".pdf":
            import pymupdf
            doc = pymupdf.open(p)
            raw = doc.metadata or {}
            doc.close()
            meta = {
                "title": raw.get("title"),
                "author": raw.get("author"),
                "producer": raw.get("producer"),
                "creator": raw.get("creator"),
                "creation_date": raw.get("creationDate") or raw.get("creation_date")
                                 or raw.get("CreationDate"),
                "mod_date": raw.get("modDate"),
            }
        elif ext == ".docx":
            import docx
            cp = docx.Document(p).core_properties
            meta = {"title": cp.title, "author": cp.author,
                    "producer": cp.last_modified_by,
                    "creation_date": cp.created.isoformat() if cp.created else None}
        elif ext == ".pptx":
            import pptx
            cp = pptx.Presentation(p).core_properties
            meta = {"title": cp.title, "author": cp.author,
                    "producer": cp.last_modified_by,
                    "creation_date": cp.created.isoformat() if cp.created else None}
    except Exception as exc:  # noqa: BLE001
        print("meta failed", p, type(exc).__name__, exc, flush=True)
    # 清理 datetime
    for k, v in list(meta.items()):
        if isinstance(v, dt.datetime):
            meta[k] = v.isoformat()
    return meta


def source_type(p: Path, category: str) -> str:
    """无出版社时的来源类型：图书/教材/论文/报告/课件/标准/文档。"""
    parts = set(p.parts)
    for t in ("标准", "课件", "报告", "论文", "教材"):
        if t in parts:
            return t
    return "图书" if category == "origin-books" else "文档"


def clean_field(s) -> str | None:
    if not s:
        return None
    s = rename.clean_text(str(s))
    s = re.sub(r"\(\s*0\s*\)", "", s)
    s = re.sub(r"[-_ ]*(z-?library|1lib|libgen)[^ ]*", "", s, flags=re.I)
    s = re.sub(r"\(\s*z-lib\.org\s*\)", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip(" ._-")
    if re.search(r"[0-9A-Fa-f]{32,}", s):
        return None
    if s.lower() in GENERIC_AUTHORS or s.lower() in {"0", "(0)"}:
        return None
    return s or None


def author_ok(s: str | None) -> str:
    if not s:
        return "Unknown"
    if s.lower() in GENERIC_AUTHORS:
        return "Unknown"
    # 两三个小写字母/缩写多半是 PDF 元数据噪音
    if len(s) <= 3 and s.isascii() and s.islower():
        return "Unknown"
    return s


def parse_clean_name(stem: str, strict: bool = False):
    """优先解析已有的 年-作者-标题-出版社 文件名。

    strict 用于非图书资料：作者段必须像人名/机构，不能是带下划线、
    数字的长标题片段，避免把论文标题误当作者。
    """
    m = re.match(r"^((?:19|20)\d{2})-(.+?)-(.+)-([^-]+)$", stem)
    if not m:
        return None
    year, author, title, publisher = m.group(1), *[clean_field(x) for x in m.groups()[1:]]
    if not (author and title and publisher):
        return None
    if author.lower() in {"unknown", "untitled"} or publisher.lower() in {"unknown", "untitled"}:
        return None
    if title.lower() in GENERIC_TITLES or len(title) < 2:
        return None
    if strict:
        if len(author) > 40 or "_" in author or "/" in author or any(c.isdigit() for c in author):
            return None
        if len(publisher) > 80:
            return None
    return int(year), author, title, publisher


def title_from_stem(stem: str) -> str:
    s = clean_field(stem) or stem
    # 去掉开头的日期/编号：20200806、2009-、2.17、00-
    s = re.sub(r"^\s*(?:19|20)\d{6}[._-]?\s*", "", s)
    s = re.sub(r"^\s*\d{1,2}[._-]\d{1,2}[._-]?\s*", "", s)
    s = re.sub(r"^\s*\d{1,8}[._-]?\s*", "", s)
    s = re.sub(r"\s+", " ", s).strip(" ._-")
    return (s or stem)[:120]


def year_from_leading_digits(stem: str) -> int | None:
    m = re.match(r"^((?:19|20)\d{2})(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])", stem)
    if m:
        return int(m.group(1))
    m = re.match(r"^((?:19|20)\d{2})(?=[^0-9]|$)", stem)
    if m:
        return int(m.group(1))
    return None


def plan_row(p: Path, category: str, sha: str, size: int, sha_source: str = "content") -> dict:
    stem = p.stem
    # PDF 元数据噪音大且读取慢；书名优先用文件名，Office 才读 core properties。
    meta = ({k: clean_field(v) for k, v in meta_for(p).items()}
            if p.suffix.lower() in {".docx", ".pptx"} else {})
    parsed = parse_clean_name(stem, strict=(category != "origin-books"))
    if parsed:
        year, author, title, publisher = parsed
        year_name = author_meta = title_meta = pub_name = False
    else:
        year, year_name = rename.pick_year(stem, meta)
        if not year:
            year = year_from_leading_digits(stem)
            year_name = bool(year)
        # 非规范文件名不再猜作者，避免把标题片段当作者
        author_meta = bool(clean_field(meta.get("author")))
        author = author_ok(clean_field(meta.get("author")))
        title_meta = bool(clean_field(meta.get("title")))
        title = clean_field(meta.get("title")) or title_from_stem(stem)
        if title.lower() in GENERIC_TITLES:
            title = title_from_stem(stem)
        publisher, pub_name = rename.pick_publisher(stem, title, meta)
    stype = source_type(p, category)
    if not publisher or publisher == "Unknown":
        publisher = stype
        pub_name = False
    base = f"{year or '0000'}-{author}-{title}-{publisher}{p.suffix.lower()}"
    return {
        "original_path": str(p), "sha256": sha, "sha_source": sha_source,
        "size": size, "category": category, "source_type": stype,
        "year": year, "author": author,
        "title": title, "publisher": publisher,
        "new_name": rename.sanitize(base),
        "flags": {"year_from_name": year_name, "author_from_meta": author_meta,
                  "title_from_meta": title_meta, "publisher_from_name": pub_name},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--plan", default="/home/ai4e-hermes/corpus/imported-20261103/rename_plan.jsonl")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    plan_path = Path(args.plan)
    plan_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB)
    sha_by_path = {path: sha for path, sha in conn.execute("SELECT path, sha256 FROM files")}

    selected: list[tuple[Path, str]] = []
    for p in (root / "origin-files-organized").rglob("*.pdf"):
        if p.is_file() and stage.selected(p.relative_to(root)):
            selected.append((p, "origin-books"))
    for cat in stage.CATS:
        for p in (root / "corpus-organized-v2" / cat).rglob("*"):
            if not p.is_file() or p.suffix.lower() not in stage.DOC_EXTS:
                continue
            if stage.selected(p.relative_to(root)):
                selected.append((p, cat))

    rows = []
    for i, (p, cat) in enumerate(selected, 1):
        try:
            size = p.stat().st_size
            sha = sha_by_path.get(str(p))
            sha_source = "content" if sha else "path"
            if not sha:
                # 大小唯一的文件未做内容哈希；用稳定路径 ID 命名/防冲突即可
                sha = hashlib.sha256(str(p).encode("utf-8")).hexdigest()
        except Exception as exc:  # noqa: BLE001
            print("skip", p, exc, flush=True)
            continue
        rows.append(plan_row(p, cat, sha, size, sha_source))
        if i % 200 == 0:
            print(f"plan {i}/{len(selected)}", flush=True)

    # 同名冲突：稳定追加 sha8
    used: dict[str, int] = {}
    for r in rows:
        key = r["new_name"].lower()
        used[key] = used.get(key, 0) + 1
        if used[key] > 1:
            stem, dot, ext = r["new_name"].rpartition(".")
            r["new_name"] = rename.sanitize(f"{stem}-{r['sha256'][:8]}.{ext}")

    with plan_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "apply": args.apply, "selected": len(selected), "planned": len(rows),
        "out": str(out), "plan": str(plan_path),
        "by_ext": {e: sum(1 for r in rows if Path(r["original_path"]).suffix.lower() == e)
                   for e in sorted(stage.DOC_EXTS)},
        "year_known": sum(1 for r in rows if r["year"]),
        "author_known": sum(1 for r in rows if r["author"] != "Unknown"),
        "publisher_known": sum(1 for r in rows if r["publisher"] != "Unknown"),
        "samples": [r["new_name"] for r in rows[:12]],
    }

    if args.apply:
        out.mkdir(parents=True, exist_ok=True)
        conn.execute("CREATE TABLE IF NOT EXISTS moves("
                     "sha256 TEXT, original_path TEXT, new_path TEXT, kind TEXT, moved_at TEXT)")
        moved = []
        for r in rows:
            src, dst = Path(r["original_path"]), out / r["new_name"]
            if not src.exists():
                continue
            if dst.exists():
                r["new_name"] = rename.sanitize(
                    f"{dst.stem}-{r['sha256'][:8]}{dst.suffix}")
                dst = out / r["new_name"]
                if dst.exists():
                    continue
            try:
                os.rename(src, dst)
            except OSError:
                shutil.move(str(src), str(dst))
            ts = time.strftime("%Y-%m-%dT%H:%M:%S")
            moved.append({"sha256": r["sha256"], "original_path": str(src),
                          "new_path": str(dst), "kind": "imported_processed",
                          "moved_at": ts})
            conn.execute("UPDATE files SET processed_path=? WHERE path=?", (str(dst), str(src)))
            conn.execute("INSERT INTO moves VALUES(?,?,?,?,?)",
                         (r["sha256"], str(src), str(dst), "imported_processed", ts))
            if len(moved) % 200 == 0:
                conn.commit()
                print(f"move {len(moved)}", flush=True)
        conn.commit()
        with MOVES.open("a", encoding="utf-8") as f:
            for m in moved:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        summary["moved"] = len(moved)
    conn.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
