#!/usr/bin/env python3
"""把 gate PASS case 的本地模型复跑 Rust 引擎，生成 verified 轨迹（只读原仓库）。"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

SRC = Path("/home/ai4e-hermes/esml-repos/esml-books")
GATES = Path("/home/ai4e-hermes/corpus/verified-20261107/gates/gate-cases.jsonl")
OUT = Path("/home/ai4e-hermes/corpus/verified-20261107/trajectories-gate.jsonl")
ENGINE = Path("/home/ai4e-hermes/ai4ellm/tools/esml-rust/esml")
MAX_CHARS = 30000
SYSTEM = ("你是能源系统建模与仿真助手，熟悉 ESML/MDHX。"
          "只使用真实 ESML 语法和命令；回答必须给出可验证的检查/求解步骤，不要编造 API。")


def run(args, cwd):
    try:
        p = subprocess.run([str(ENGINE)] + args, cwd=str(cwd), capture_output=True,
                           text=True, timeout=120)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -9, "", "timeout"


def parse(out):
    try:
        return json.loads(out)
    except Exception:
        return None


def pick_values(values, n=3):
    prefer = (".W", ".m", ".p", ".T_out", ".cp", ".r", ".T")
    out = []
    for v in values:
        p = str(v.get("path", ""))
        if any(p.endswith(s) for s in prefer) and v.get("value") is not None:
            out.append(v)
        if len(out) >= n:
            break
    if len(out) < n:
        for v in values:
            if v not in out and v.get("value") is not None:
                out.append(v)
            if len(out) >= n:
                break
    return out


def main():
    cases = {}
    for line in GATES.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("status") == "PASS" and r.get("local_path"):
            cases.setdefault(r["local_path"], r)
    existing_sha = set()
    allp = OUT.parent / "trajectories-all.jsonl"
    if allp.exists():
        for line in allp.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if r["meta"].get("model_sha256"):
                    existing_sha.add(r["meta"]["model_sha256"])
            except Exception:
                pass
    stats = {"candidates": len(cases), "missing": 0, "too_big": 0, "check_fail": 0,
             "duplicate": 0, "check_only": 0, "solve": 0, "trajectories": 0}
    rows = []
    for rel, case in sorted(cases.items()):
        p = SRC / rel
        if not p.exists():
            stats["missing"] += 1
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        if len(text) > MAX_CHARS:
            stats["too_big"] += 1
            continue
        sha = hashlib.sha256(text.encode()).hexdigest()
        if sha in existing_sha:
            stats["duplicate"] += 1
            continue
        rc, out, err = run(["check", str(p), "--json"], p.parent)
        d = parse(out)
        summary = {}
        if isinstance(d, list) and d:
            summary = d[0].get("summary") or {}
        if rc != 0 or summary.get("errors"):
            stats["check_fail"] += 1
            continue
        rc2, out2, _ = run(["solve", str(p), "--json"], p.parent)
        s = parse(out2)
        meta = (s or {}).get("meta") or {}
        converged = bool(meta.get("converged"))
        vals = pick_values((s or {}).get("values") or [], 3)
        val_lines = "\n".join(
            f"- `{v.get('path')}` = {float(v.get('value')):.6g} {v.get('unit', '')}".rstrip()
            for v in vals)
        check_cmd = f"esml check {rel}"
        if converged:
            stats["solve"] += 1
            task_type = "gate_verify"
            assistant = (
                f"已用 **ESML v1.9.3** 验证并求解 `{p.name}`。\n\n"
                f"1. `{check_cmd}` → ok；errors={summary.get('errors', 0)}，"
                f"warnings={summary.get('warnings', 0)}，systems={summary.get('systems', '?')}。\n"
                f"2. `esml solve --json` → converged=true；iterations={meta.get('iterations')}，"
                f"residual={float(meta.get('residual') or 0):.6g}，unknowns={s.get('unknowns')}。\n\n"
                f"关键输出（节选）：\n{val_lines}\n\n结论：模型通过校验并收敛。"
            )
        else:
            stats["check_only"] += 1
            task_type = "gate_check"
            assistant = (
                f"已用 **ESML v1.9.3** 验证 `{p.name}`。\n\n"
                f"`{check_cmd}` → ok；errors={summary.get('errors', 0)}，"
                f"warnings={summary.get('warnings', 0)}，systems={summary.get('systems', '?')}。\n\n"
                f"结论：模型通过前端校验（当前引擎未收敛求解，可能是库/初值依赖）。"
            )
        user = (
            "请检查并求解下面这个 ESML 模型。要求：\n"
            "1) 用 `esml check` 做前端校验；\n"
            "2) 尽可能用 `esml solve --json` 求解；\n"
            "3) 报告 errors/warnings、是否收敛、unknowns/残差和关键输出。\n\n"
            f"```esml\n{text}\n```"
        )
        rows.append({
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}],
            "meta": {"id": "gate-" + sha[:12], "source": "esml-books/gates",
                     "source_file": rel, "gate_source": case.get("source_file"),
                     "gate_status": "PASS", "task_type": task_type,
                     "engine": "ESML v1.9.3", "engine_copy": str(ENGINE),
                     "verified": True, "model_sha256": sha, "model_chars": len(text),
                     "check": {"errors": summary.get("errors"), "warnings": summary.get("warnings"),
                               "systems": summary.get("systems")},
                     "solve": {"converged": converged,
                               "iterations": meta.get("iterations"),
                               "residual": meta.get("residual"),
                               "unknowns": (s or {}).get("unknowns")}}})
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["trajectories"] = len(rows)
    (OUT.parent / "trajectory-gate-stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
