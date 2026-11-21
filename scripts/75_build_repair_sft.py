#!/usr/bin/env python3
"""生成 ESML 修复类 SFT 轨迹：缺 name / 引用错误。

背景：Bench 显示 model-ref、port-type 全过，但 root-name 0/7、nested-name 5/7。
SFT 原始轨迹是 verify/solve 风格，几乎没有"输出完整修复模型"的样本。
这里从 held-out 的 ESML 源文件合成修复轨迹（排除 Bench 用过的模型）。

规则（与 eval/esml-bench-v0/build_tasks.py 一致）：
- model-ref : 第一个 modelType 的 name 加 "X"
- port-type : 第一个 portType 的 name 加 "X"
- root-name : 删除第一个 name 属性（根元素）
- nested-name: 删除第 2/3/4 个 name 属性

只使用 <= --max-bytes 的小模型，保证 broken + fixed 能放进 2048 token。
输出 data/sft-repair-20261113/{train,val}.jsonl + stats.json
"""
import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

SRC = Path("/home/ai4e-hermes/esml-repos/esml-language")
ENGINE_ROOT = Path("/home/ai4e-hermes/esml-engine-user3")
ENGINE = Path("/home/ai4e-hermes/ai4ellm/tools/esml-rust/esml")
BENCH = Path("/home/ai4e-hermes/ai4ellm/eval/esml-bench-v0")
OUT = Path("/home/ai4e-hermes/ai4ellm/data/sft-repair-20261113")

SYSTEM = ("你是能源系统建模与仿真助手，熟悉 ESML/MDHX。只使用真实存在的 ESML 语法和命令；"
          "回答必须给出可验证的检查/求解步骤，不要编造 API。")
USER = ("下面这个 ESML 模型 `esml check` 失败。请定位错误并修复，"
        "只输出一个完整的 ```esml 代码块。\n\n```esml\n{model}\n```")


def check(path: Path):
    p = subprocess.run([str(ENGINE), "check", str(path), "--json"],
                       capture_output=True, text=True, timeout=60)
    try:
        d = json.loads(p.stdout)
        summary = (d[0].get("summary") if isinstance(d, list) and d else {}) or {}
        findings = (d[0].get("findings") if isinstance(d, list) and d else []) or []
    except Exception:
        summary, findings = {}, []
    return p.returncode, int(summary.get("errors") or 0), findings


def mutations(text: str):
    out = []
    m = re.search(r'(<modelType\b[^>]*\bname=")([^"]+)"', text)
    if m:
        out.append(("model-ref", "rename_modelType",
                    text[:m.start(2)] + m.group(2) + "X" + text[m.end(2):],
                    f"恢复 modelType 名称 `{m.group(2)}`。"))
    m = re.search(r'(<portType\b[^>]*\bname=")([^"]+)"', text)
    if m:
        out.append(("port-type", "rename_portType",
                    text[:m.start(2)] + m.group(2) + "X" + text[m.end(2):],
                    f"恢复 portType 名称 `{m.group(2)}`。"))
    names = list(re.finditer(r'\sname="([^"]*)"', text))
    if names:
        m = names[0]
        out.append(("root-name", "drop_name[0]",
                    text[:m.start()] + text[m.end():],
                    f'根元素缺少 name，恢复 `name="{m.group(1)}"`。'))
    for k in (1, 2, 3):
        if k < len(names):
            m = names[k]
            out.append(("nested-name", f"drop_name[{k}]",
                        text[:m.start()] + text[m.end():],
                        f'缺少嵌套 name，恢复 `name="{m.group(1)}"`。'))
    return out


def bench_shas():
    shas = set()
    ref = BENCH / "hidden" / "reference"
    if ref.exists():
        for p in ref.glob("*.esml"):
            shas.add(hashlib.sha256(p.read_bytes()).hexdigest())
    for p in (BENCH / "tasks").glob("*.json"):
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        shas.add(hashlib.sha256(t["broken_model"].encode()).hexdigest())
    return shas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-bytes", type=int, default=1500)
    ap.add_argument("--val-mod", type=int, default=10,
                    help="file sha %% val_mod == 0 进 val")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bad_shas = bench_shas()
    files = []
    for root in (SRC, ENGINE_ROOT):
        for p in sorted(root.rglob("*.esml")):
            try:
                b = p.read_bytes()
            except OSError:
                continue
            if len(b) > args.max_bytes:
                continue
            sha = hashlib.sha256(b).hexdigest()
            if sha in bad_shas:
                continue
            files.append((p, b, sha))
    print(f"candidate files: {len(files)}", flush=True)

    stats = Counter()
    train, val = [], []
    import tempfile
    with tempfile.TemporaryDirectory(prefix="repair-") as td:
        td = Path(td)
        for i, (path, blob, sha) in enumerate(files, 1):
            text = blob.decode("utf-8", errors="replace")
            orig = td / "orig.esml"
            orig.write_text(text, encoding="utf-8")
            rc, errs, _ = check(orig)
            if rc != 0 or errs != 0:
                stats["skip_orig_invalid"] += 1
                continue
            split = val if int(sha[:8], 16) % args.val_mod == 0 else train
            for cat, mut, broken, fix in mutations(text):
                bp = td / "broken.esml"
                bp.write_text(broken, encoding="utf-8")
                brc, berrs, _ = check(bp)
                if brc == 0 and berrs == 0:
                    stats[f"skip_{cat}_not_broken"] += 1
                    continue
                rec = {
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": USER.format(model=broken)},
                        {"role": "assistant",
                         "content": f"{fix}\n\n```esml\n{text}\n```"},
                    ],
                    "meta": {
                        "id": f"repair-{sha[:12]}-{cat}-{mut}",
                        "source": "repair-synth-20261113",
                        "source_file": str(path),
                        "task_type": "repair",
                        "category": cat,
                        "mutation": mut,
                        "model_sha256": sha,
                        "model_chars": len(text),
                    },
                }
                split.append(rec)
                stats[cat] += 1
            if i % 100 == 0:
                print(f"[{i}/{len(files)}] train={len(train)} val={len(val)}", flush=True)

    for name, rows in (("train", train), ("val", val)):
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"files": len(files), "train": len(train), "val": len(val),
               "by_category": dict(stats)}
    (out / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
