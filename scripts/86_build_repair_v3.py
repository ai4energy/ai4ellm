#!/usr/bin/env python3
"""SFT v3 数据：数值型修复（param/eq/unit）+ 双语法错误。

源文件排除：
- ESML-Bench v0 的 reference / broken
- ESML-Bench v1 的全部源文件（测试集）
输出 data/sft-v3-20261114/{train,val}.jsonl
"""
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

SRC = Path("/home/ai4e-hermes/esml-repos/esml-language")
ENGINE_ROOT = Path("/home/ai4e-hermes/esml-engine-user3")
ENGINE = Path("/home/ai4e-hermes/ai4ellm/tools/esml-rust/esml")
V0 = Path("/home/ai4e-hermes/ai4ellm/eval/esml-bench-v0")
V1 = Path("/home/ai4e-hermes/ai4ellm/eval/esml-bench-v1")
OUT = Path("/home/ai4e-hermes/ai4ellm/data/sft-v3-20261114")

SYSTEM = ("你是能源系统建模与仿真助手，熟悉 ESML/MDHX。只使用真实存在的 ESML 语法和命令；"
          "回答必须给出可验证的检查/求解步骤，不要编造 API。")
MAX_BYTES = 3500
QUOTAS = {"param-value": 600, "eq-value": 600, "unit-value": 100, "multi-syntax": 700}


def norm_sha(t):
    return hashlib.sha256(re.sub(r"\s+", "", t).encode()).hexdigest()


def run(text, cmd):
    with tempfile.NamedTemporaryFile("w", suffix=".esml", delete=False) as f:
        f.write(text)
        path = f.name
    r = subprocess.run([str(ENGINE), cmd, path, "--json"],
                       capture_output=True, text=True, timeout=90)
    try:
        d = json.loads(r.stdout)
    except Exception:
        d = None
    return r.returncode, d


def values_of(d):
    return {v["path"]: float(v["value"]) for v in (d.get("values") or [])
            if isinstance(v.get("value"), (int, float))} if isinstance(d, dict) else {}


def differ(a, b):
    if set(a) != set(b):
        return True
    return any(abs(a[k] - b[k]) > 1e-6 * max(1.0, abs(a[k]), abs(b[k])) for k in a)


def pick_expected(vals):
    items = sorted(((p, v) for p, v in vals.items() if abs(v) > 1e-9), key=lambda x: abs(x[1]))
    return dict(items[:3]) if items else dict(list(vals.items())[:3])


def exclusions():
    shas = set()
    for p in (V0 / "hidden" / "reference").glob("*.esml"):
        shas.add(norm_sha(p.read_text(encoding="utf-8")))
    for p in (V0 / "tasks").glob("*.json"):
        t = json.loads(p.read_text(encoding="utf-8"))
        shas.add(norm_sha(t["broken_model"]))
    for p in (V1 / "tasks").glob("*.json"):
        t = json.loads(p.read_text(encoding="utf-8"))
        shas.add(t.get("source_sha256") or norm_sha(t["broken_model"]))
    return shas


def variants_param(text):
    out = []
    for m in list(re.finditer(r'(<parameter[^>]*\bdefault=")([0-9]+(?:\.[0-9]+)?)(")', text))[:3]:
        x = float(m.group(2))
        out.append(text[:m.start(2)] + str(x * 1.5) + text[m.end(2):])
    return out


def variants_eq(text):
    out = []
    for m in list(re.finditer(r"<equation>(.*?)</equation>", text, re.S))[:6]:
        eq = m.group(1)
        m3 = re.search(r"(?<![A-Za-z_0-9.])(\d+(?:\.\d+)?)(?![A-Za-z_0-9.])", eq)
        if not m3:
            continue
        out.append(text[:m.start(1)] + eq[:m3.start(1)] + str(float(m3.group(1)) + 1)
                   + eq[m3.end(1):] + text[m.end(1):])
        if len(out) >= 3:
            break
    return out


def variants_unit(text):
    out = []
    for m in list(re.finditer(r'(<unit[^>]*\bscale=")([0-9]+(?:\.[0-9]+)?)(")', text))[:3]:
        out.append(text[:m.start(2)] + str(float(m.group(2)) * 1000) + text[m.end(2):])
    return out


def variants_multi(text):
    out = []
    m = re.search(r'(<modelType\b[^>]*\bname=")([^"]+)"', text)
    if m:
        t = text[:m.start(2)] + m.group(2) + "X" + text[m.end(2):]
        n = re.search(r'\sname="[^"]*"', t)
        if n:
            out.append(t[:n.start()] + t[n.end():])
    m = re.search(r'(<portType\b[^>]*\bname=")([^"]+)"', text)
    if m:
        t = text[:m.start(2)] + m.group(2) + "X" + text[m.end(2):]
        names = list(re.finditer(r'\sname="[^"]*"', t))
        if len(names) > 1:
            n = names[-1]
            out.append(t[:n.start()] + t[n.end():])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bad = exclusions()
    print("excluded", len(bad), flush=True)

    files = []
    for root in (SRC, ENGINE_ROOT):
        for p in sorted(root.rglob("*.esml")):
            try:
                if p.stat().st_size > MAX_BYTES:
                    continue
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if norm_sha(text) in bad:
                continue
            files.append((p, text))
    print("candidates", len(files), flush=True)

    quotas = dict(QUOTAS)
    stats = Counter()
    train, val = [], []
    for i, (path, text) in enumerate(files, 1):
        if not any(quotas.values()):
            break
        rc, _ = run(text, "check")
        if rc != 0:
            continue
        rc, d = run(text, "solve")
        if not d or not (d.get("meta") or {}).get("converged"):
            continue
        base = values_of(d)
        exp = pick_expected(base)
        if not exp:
            continue
        for cat, fn in (("param-value", variants_param), ("eq-value", variants_eq),
                        ("unit-value", variants_unit), ("multi-syntax", variants_multi)):
            for broken in fn(text):
                if quotas[cat] <= 0:
                    break
                rc2, d2 = run(broken, "check")
                if cat == "multi-syntax":
                    if rc2 == 0:
                        continue
                    prompt = ("下面这个 ESML 模型 `esml check` 失败。请定位错误并修复，"
                              "只输出一个完整的 ```esml 代码块。\n\n```esml\n" + broken + "\n```")
                else:
                    if rc2 != 0:
                        continue
                    rc3, d3 = run(broken, "solve")
                    if not d3 or not (d3.get("meta") or {}).get("converged"):
                        continue
                    if not differ(base, values_of(d3)):
                        continue
                    lines = "\n".join(f"- {k} = {v:g}" for k, v in exp.items())
                    prompt = ("下面这个 ESML 模型 `esml check` 通过，但 `esml solve` 的结果与预期不符。\n\n"
                              f"预期输出（部分）：\n{lines}\n\n请定位并修复模型，使求解结果与预期一致。"
                              "只输出一个完整的 ```esml 代码块。\n\n```esml\n" + broken + "\n```")
                rec = {"messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "已修复。\n\n```esml\n" + text + "\n```"},
                ], "meta": {"id": f"v3-{norm_sha(text)[:12]}-{cat}-{stats[cat]}",
                            "source": "repair-v3", "source_file": str(path),
                            "category": cat, "model_sha256": norm_sha(text)}}
                (val if int(norm_sha(text)[:8], 16) % 10 == 0 else train).append(rec)
                quotas[cat] -= 1
                stats[cat] += 1
        if i % 100 == 0:
            print(f"[{i}/{len(files)}] train={len(train)} val={len(val)} ", flush=True)
    for name, rows in (("train", train), ("val", val)):
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"files": len(files), "train": len(train), "val": len(val),
               "by_category": dict(stats)}
    (OUT / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
