#!/usr/bin/env python3
"""构建 SFT 数据集：verified 轨迹 + gate 轨迹，剔除 ESML-Bench 污染。

输入（只读）：
  corpus/verified-20261107/trajectories-all.train.jsonl  380 条
  corpus/verified-20261107/trajectories-all.val.jsonl     35 条
  corpus/verified-20261107/trajectories-gate.jsonl       120 条（gate PASS 复跑）

去污染：
  ESML-Bench v0 的 30 个 broken_model + hidden/reference/*.esml 做 sha256 集合，
  任何 model_sha256 命中的轨迹剔除（实测 train 20 条、val 1 条）。

输出：
  data/sft-20261111/train.jsonl
  data/sft-20261111/val.jsonl
  data/sft-20261111/stats.json
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path("/home/ai4e-hermes/ai4ellm")
V = Path("/home/ai4e-hermes/corpus/verified-20261107")
BENCH = ROOT / "eval" / "esml-bench-v0"
OUT = ROOT / "data" / "sft-20261111"
TOK = "/data/models/llm/Qwen3.8-27B-AWQ-INT4/tokenizer.json"


def bench_hashes() -> tuple[set[str], set[str]]:
    broken, ref = set(), set()
    for p in sorted((BENCH / "tasks").glob("*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        broken.add(hashlib.sha256((t.get("broken_model") or "").encode()).hexdigest())
    for p in sorted((BENCH / "hidden" / "reference").glob("*.esml")):
        ref.add(hashlib.sha256(p.read_bytes()).hexdigest())
    return broken, ref


def render(msgs: list[dict]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)


def load(path: Path):
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


def main() -> None:
    broken, ref = bench_hashes()
    bad = broken | ref
    print(f"bench: broken={len(broken)} reference={len(ref)}")

    out_rows = {"train": [], "val": []}
    stats = Counter()
    dropped = []

    for split, path in (("train", V / "trajectories-all.train.jsonl"),
                        ("val", V / "trajectories-all.val.jsonl")):
        for r in load(path):
            sha = r["meta"].get("model_sha256")
            if sha in bad:
                stats[f"{split}_dropped_bench"] += 1
                dropped.append({"split": split, "id": r["meta"]["id"],
                                "source_file": r["meta"].get("source_file")})
                continue
            out_rows[split].append(r)
            stats[f"{split}_kept"] += 1

    # gate 轨迹按 9:1 切分（按 id 排序后取模，稳定可复现）
    gate = sorted(load(V / "trajectories-gate.jsonl"), key=lambda r: r["meta"]["id"])
    for i, r in enumerate(gate):
        split = "val" if i % 10 == 0 else "train"
        out_rows[split].append(r)
        stats[f"gate_{split}"] += 1

    # 去重（同一 model sha256 只留一条，优先 verify_solve）
    prio = {"verify_solve": 0, "gate_verify": 1, "fix_check": 2, "gate_check": 3}
    for split in ("train", "val"):
        seen = {}
        keep = []
        for r in out_rows[split]:
            sha = r["meta"].get("model_sha256")
            if sha is None:
                keep.append(r)
                continue
            key = (sha, r["meta"].get("task_type"))
            if key in seen:
                stats[f"{split}_dedup"] += 1
                continue
            seen[key] = True
            keep.append(r)
        keep.sort(key=lambda r: prio.get(r["meta"].get("task_type"), 9))
        out_rows[split] = keep

    OUT.mkdir(parents=True, exist_ok=True)
    tok = None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(TOK)
    except Exception as e:  # tokenizer 只是统计，不阻塞
        print("tokenizer unavailable, skip token stats:", e)

    all_stats = {"files": {}, "dropped_bench": dropped}
    for split, rows in out_rows.items():
        p = OUT / f"{split}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tt = Counter(r["meta"].get("task_type") for r in rows)
        src = Counter(r["meta"].get("source") for r in rows)
        entry = {"rows": len(rows), "task_type": dict(tt), "source": dict(src)}
        if tok:
            L = sorted(len(tok.encode(render(r["messages"])).ids) for r in rows)
            entry.update({"tokens": sum(L), "tok_p50": L[len(L) // 2],
                          "tok_p90": L[int(len(L) * 0.9)], "tok_max": L[-1],
                          "over_4096": sum(1 for x in L if x > 4096)})
        all_stats["files"][split] = entry
        print(split, entry)

    all_stats["counts"] = dict(stats)
    (OUT / "stats.json").write_text(json.dumps(all_stats, ensure_ascii=False, indent=2),
                                    encoding="utf-8")
    print("counts", dict(stats))
    print("out", OUT)


if __name__ == "__main__":
    main()
