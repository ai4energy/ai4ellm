#!/usr/bin/env python3
"""构建 ESML-Bench v1：语义/数值级修复任务。

四类：
- param-value : 改参数默认值（check 仍通过，solve 数值变）
- eq-value    : 改方程里的数值常量（check 通过，solve 数值变）
- unit-value  : 改 unit scale（check 通过，solve 数值变）
- multi-syntax: 同时注入两处语法错误（check 失败，要一次修两处）

题面会给出"预期输出"的若干 path=value，hidden test 运行 solve 比对数值。
源文件排除 v0 的 reference/broken 以及所有 SFT 训练用过的模型。
"""
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

SRC = Path("/home/ai4e-hermes/esml-repos/esml-language")
ENGINE_ROOT = Path("/home/ai4e-hermes/esml-engine-user3")
ENGINE = Path("/home/ai4e-hermes/ai4ellm/tools/esml-rust/esml")
V0 = Path("/home/ai4e-hermes/ai4ellm/eval/esml-bench-v0")
ROOT = Path("/home/ai4e-hermes/ai4ellm/eval/esml-bench-v1")
SFT_DIRS = [Path("/home/ai4e-hermes/ai4ellm/data/sft-20261111"),
            Path("/home/ai4e-hermes/ai4ellm/data/sft-repair-20261113")]

QUOTAS = {"param-value": 14, "eq-value": 14, "unit-value": 5, "multi-syntax": 7}
MAX_BYTES = 3000
MAX_CANDIDATES = 500


def norm_sha(t: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", t).encode()).hexdigest()


def run(text: str, cmd: str):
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
    out = {}
    if isinstance(d, dict):
        for v in d.get("values") or []:
            p, x = v.get("path"), v.get("value")
            if isinstance(x, (int, float)):
                out[p] = float(x)
    return out


def differ(a, b):
    if set(a) != set(b):
        return True
    for k in a:
        x, y = a[k], b[k]
        if abs(x - y) > 1e-6 * max(1.0, abs(x), abs(y)):
            return True
    return False


def excluded_shas():
    shas = set()
    ref = V0 / "hidden" / "reference"
    for p in ref.glob("*.esml"):
        shas.add(norm_sha(p.read_text(encoding="utf-8")))
    for p in (V0 / "tasks").glob("*.json"):
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        shas.add(norm_sha(t["broken_model"]))
    # SFT 训练用过的模型（assistant 里的 esml 代码块）
    for d in SFT_DIRS:
        for p in d.glob("*.jsonl"):
            if "all" not in p.name and "train" not in p.name and "val" not in p.name:
                continue
            for line in p.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                text = "".join(m.get("content") or "" for m in r.get("messages", [])
                               if m.get("role") == "assistant")
                for b in re.findall(r"```(?:esml|xml)?\s*\n(.*?)```", text, re.S):
                    shas.add(norm_sha(b))
    return shas


def pick_expected(vals: dict):
    items = [(p, v) for p, v in vals.items() if abs(v) > 1e-9]
    items.sort(key=lambda x: abs(x[1]))
    return dict(items[:3]) if items else dict(list(vals.items())[:3])


def mutate_param(text):
    m = re.search(r'(<parameter[^>]*\bdefault=")([0-9]+(?:\.[0-9]+)?)(")', text)
    if not m:
        return None
    x = float(m.group(2))
    return text[:m.start(2)] + str(x * 1.5) + text[m.end(2):]


def mutate_eq(text):
    m = re.search(r"<equation>(.*?)</equation>", text, re.S)
    if not m:
        return None
    eq = m.group(1)
    m3 = re.search(r"(?<![A-Za-z_0-9.])(\d+(?:\.\d+)?)(?![A-Za-z_0-9.])", eq)
    if not m3:
        return None
    x = float(m3.group(1))
    new = str(x + 1)
    return text[:m.start(1)] + eq[:m3.start(1)] + new + eq[m3.end(1):] + text[m.end(1):]


def mutate_unit(text):
    m = re.search(r'(<unit[^>]*\bscale=")([0-9]+(?:\.[0-9]+)?)(")', text)
    if not m:
        return None
    x = float(m.group(2))
    return text[:m.start(2)] + str(x * 1000) + text[m.end(2):]


def mutate_multi(text):
    out = text
    m = re.search(r'(<modelType\b[^>]*\bname=")([^"]+)"', out)
    if m:
        out = out[:m.start(2)] + m.group(2) + "X" + out[m.end(2):]
    n = re.search(r'\sname="[^"]*"', out)
    if n:
        out = out[:n.start()] + out[n.end():]
    return out if out != text else None


def main():
    for d in (ROOT / "tasks", ROOT / "hidden", ROOT / "hidden" / "reference"):
        d.mkdir(parents=True, exist_ok=True)
    for p in list((ROOT / "tasks").glob("*.json")) + list((ROOT / "hidden").glob("*.json")) \
            + list((ROOT / "hidden" / "reference").glob("*.esml")):
        p.unlink()

    bad = excluded_shas()
    print(f"excluded shas: {len(bad)}", flush=True)

    cands = []
    for root in (SRC, ENGINE_ROOT):
        for p in sorted(root.rglob("*.esml")):
            try:
                if p.stat().st_size > MAX_BYTES:
                    continue
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            sha = norm_sha(text)
            if sha in bad:
                continue
            cands.append((p, text, sha))
            if len(cands) >= MAX_CANDIDATES:
                break
        if len(cands) >= MAX_CANDIDATES:
            break
    print(f"candidates: {len(cands)}", flush=True)

    quotas = dict(QUOTAS)
    tasks, stats = [], Counter()
    seen_broken = set()
    for path, text, sha in cands:
        if not any(quotas.values()):
            break
        rc, d = run(text, "check")
        if rc != 0:
            continue
        rc, d = run(text, "solve")
        if not d or not (d.get("meta") or {}).get("converged"):
            continue
        base_vals = values_of(d)
        if not base_vals:
            continue
        expected = pick_expected(base_vals)
        if not expected:
            continue
        order = sorted(("param-value", "eq-value", "unit-value", "multi-syntax"),
                       key=lambda c: quotas[c] / QUOTAS[c])
        fns = {"param-value": mutate_param, "eq-value": mutate_eq,
               "unit-value": mutate_unit, "multi-syntax": mutate_multi}
        for cat in order:
            fn = fns[cat]
            if quotas[cat] <= 0:
                continue
            broken = fn(text)
            if not broken or norm_sha(broken) in seen_broken:
                continue
            rc2, d2 = run(broken, "check")
            if cat == "multi-syntax":
                if rc2 == 0:
                    continue
                tests = [{"name": "check", "cmd": "check",
                          "args": ["{model}", "--json"], "expect_errors": 0}]
                prompt_body = ("下面这个 ESML 模型 `esml check` 失败。请定位错误并修复，"
                               "只输出一个完整的 ```esml 代码块。")
            else:
                if rc2 != 0:
                    continue
                rc3, d3 = run(broken, "solve")
                if not d3 or not (d3.get("meta") or {}).get("converged"):
                    continue
                if not differ(base_vals, values_of(d3)):
                    continue
                tests = [{"name": "solve", "cmd": "solve",
                          "args": ["{model}", "--json"],
                          "expect_values": expected, "value_tol": 0.005}]
                exp_lines = "\n".join(f"- {k} = {v:g}" for k, v in expected.items())
                prompt_body = ("下面这个 ESML 模型 `esml check` 通过，但 `esml solve` 的结果"
                               f"与预期不符。\n\n预期输出（部分）：\n{exp_lines}\n\n"
                               "请定位并修复模型，使求解结果与预期一致。"
                               "只输出一个完整的 ```esml 代码块。")
            seen_broken.add(norm_sha(broken))
            tid = f"v1-{len(tasks)+1:03d}"
            task = {
                "id": tid, "category": cat,
                "hidden": (len(tasks) + 1) % 5 == 0,
                "prompt": prompt_body + "\n\n```esml\n" + broken + "\n```",
                "broken_model": broken,
                "model_filename": path.name,
                "fixture": "",
                "visible_test": tests[0],
                "timeout_s": 120,
                "max_turns": 1,
                "source_file": str(path),
                "source_sha256": sha,
            }
            hid = {"id": tid, "tests": tests}
            (ROOT / "tasks" / f"{tid}.json").write_text(
                json.dumps(task, ensure_ascii=False, indent=1), encoding="utf-8")
            (ROOT / "hidden" / f"{tid}.json").write_text(
                json.dumps(hid, ensure_ascii=False, indent=1), encoding="utf-8")
            (ROOT / "hidden" / "reference" / f"{tid}.esml").write_text(
                text, encoding="utf-8")
            tasks.append(task)
            stats[cat] += 1
            quotas[cat] -= 1
            print(f"{tid} {cat} {path.name} expected={expected}", flush=True)
            break
    (ROOT / "task-index.json").write_text(json.dumps(
        {"tasks": len(tasks), "by_category": dict(stats),
         "hidden": sum(1 for t in tasks if t["hidden"])},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"tasks": len(tasks), "by_category": dict(stats),
                      "hidden": sum(1 for t in tasks if t["hidden"])}), flush=True)


if __name__ == "__main__":
    main()
