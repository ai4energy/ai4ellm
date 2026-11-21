#!/usr/bin/env python3
"""SFT v4：数值修复强化版。

与 v3 的区别：
- param 变异多样化（×1.5 / ×0.5 / +10 / ×2），覆盖多个参数；
- assistant 目标带诊断（明确指出哪个参数/常量/单位错了），教模型先定位再修；
- 数据量更大，重点补 param-value（Bench v1 的短板）。

源文件排除 Bench v0/v1。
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
OUT = Path("/home/ai4e-hermes/ai4ellm/data/sft-v4-20261114")

SYSTEM = ("你是能源系统建模与仿真助手，熟悉 ESML/MDHX。只使用真实存在的 ESML 语法和命令；"
          "回答必须给出可验证的检查/求解步骤，不要编造 API。")
MAX_BYTES = 3500
QUOTAS = {"param-value": 1200, "eq-value": 400, "unit-value": 60}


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
        shas.add(norm_sha(json.loads(p.read_text(encoding="utf-8"))["broken_model"]))
    for p in (V1 / "tasks").glob("*.json"):
        t = json.loads(p.read_text(encoding="utf-8"))
        shas.add(t.get("source_sha256") or norm_sha(t["broken_model"]))
    return shas


def param_variants(text):
    """返回 [(broken, diagnosis)]，覆盖多个参数和多种倍率。"""
    out = []
    for m in re.finditer(r'<parameter\b[^>]*>', text):
        tag = m.group(0)
        nm = re.search(r'\bname="([^"]+)"', tag)
        dm = re.search(r'\bdefault="([0-9]+(?:\.[0-9]+)?)"', tag)
        if not nm or not dm:
            continue
        name, orig = nm.group(1), float(dm.group(1))
        for factor, fn in ((1.5, lambda x: x * 1.5), (0.5, lambda x: x * 0.5),
                           (2.0, lambda x: x * 2), (None, lambda x: x + 10.0)):
            new = fn(orig)
            if abs(new - orig) < 1e-9:
                continue
            broken_tag = tag[:dm.start(1)] + f"{new:g}" + tag[dm.end(1):]
            broken = text[:m.start()] + broken_tag + text[m.end():]
            out.append((broken, f"参数 `{name}` 的默认值应为 {orig:g}（当前 {new:g}）。"))
            if len(out) >= 8:
                return out
    return out


def eq_variants(text):
    out = []
    for m in re.finditer(r"<equation>(.*?)</equation>", text, re.S):
        eq = m.group(1)
        for m3 in re.finditer(r"(?<![A-Za-z_0-9.])(\d+(?:\.\d+)?)(?![A-Za-z_0-9.])", eq):
            orig = float(m3.group(1))
            for new in (orig + 1, orig * 2 + 1):
                if abs(new - orig) < 1e-9:
                    continue
                eq2 = eq[:m3.start(1)] + f"{new:g}" + eq[m3.end(1):]
                broken = text[:m.start(1)] + eq2 + text[m.end(1):]
                out.append((broken, f"方程中的数值常量应为 {orig:g}（当前 {new:g}）。"))
                if len(out) >= 8:
                    return out
    return out


def unit_variants(text):
    out = []
    for m in re.finditer(r'<unit\b[^>]*>', text):
        tag = m.group(0)
        nm = re.search(r'\bname="([^"]+)"', tag)
        sm = re.search(r'\bscale="([0-9]+(?:\.[0-9]+)?)"', tag)
        if not nm or not sm:
            continue
        orig = float(sm.group(1))
        for new in (orig * 1000, orig * 0.001):
            if abs(new - orig) < 1e-12:
                continue
            tag2 = tag[:sm.start(1)] + f"{new:g}" + tag[sm.end(1):]
            broken = text[:m.start()] + tag2 + text[m.end():]
            out.append((broken, f"单位 `{nm.group(1)}` 的 scale 应为 {orig:g}（当前 {new:g}）。"))
            if len(out) >= 4:
                return out
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bad = exclusions()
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
        for cat, fn in (("param-value", param_variants), ("eq-value", eq_variants),
                        ("unit-value", unit_variants)):
            if quotas[cat] <= 0:
                continue
            for broken, diag in fn(text):
                if quotas[cat] <= 0:
                    break
                rc2, _ = run(broken, "check")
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
                    {"role": "assistant", "content": diag + "\n\n```esml\n" + text + "\n```"},
                ], "meta": {"id": f"v4-{norm_sha(text)[:12]}-{cat}-{stats[cat]}",
                            "source": "repair-v4", "source_file": str(path),
                            "category": cat, "model_sha256": norm_sha(text)}}
                (val if int(norm_sha(text)[:8], 16) % 10 == 0 else train).append(rec)
                quotas[cat] -= 1
                stats[cat] += 1
        if i % 100 == 0:
            print(f"[{i}/{len(files)}] train={len(train)} val={len(val)}", flush=True)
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
