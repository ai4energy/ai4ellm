#!/usr/bin/env python3
"""用 Rust ESML 引擎副本，把已收敛 examples 变成 execution-verified SFT 轨迹。

只读 examples；执行用 ~/ai4ellm/tools/esml-rust/esml，不写原仓库。
输出 messages JSONL（train/train_qlora_a800.py 可直接读）。
"""
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path("/home/ai4e-hermes/esml-engine-user3")
ENGINE = Path("/home/ai4e-hermes/ai4ellm/tools/esml-rust/esml")
OUT = Path("/home/ai4e-hermes/ai4ellm/corpus/verified-20261107")
CHECKS = OUT / "rust-engine-checks.jsonl"
SOLVES = OUT / "rust-engine-solves.jsonl"
MAX_MODEL_CHARS = 30000
SYSTEM = ("你是能源系统建模与仿真助手，熟悉 ESML/MDHX。"
          "只使用真实存在的 ESML 语法和命令；回答必须给出可验证的检查/求解步骤，不要编造 API。")


def load_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def fmt(v):
    try:
        x = float(v)
    except Exception:
        return str(v)
    return f"{x:.6g}"


def pick_values(values, n=3):
    prefer = (".W", ".m", ".p", ".T_out", ".cp", ".r", ".T")
    out = []
    for v in values:
        path = str(v.get("path", ""))
        if any(path.endswith(s) for s in prefer) and v.get("value") is not None:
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
    OUT.mkdir(parents=True, exist_ok=True)
    checks = {r["file"]: r for r in load_jsonl(CHECKS)} if CHECKS.exists() else {}
    solves = load_jsonl(SOLVES)
    rows = []
    for s in solves:
        if not s.get("ok"):
            continue
        rel = s["file"]
        model_path = ROOT / rel
        if not model_path.exists() or model_path.stat().st_size > MAX_MODEL_CHARS:
            continue
        text = model_path.read_text(encoding="utf-8", errors="replace")
        cwd = str(model_path.parent)
        # 重新执行，拿到完整 values（确保轨迹不是只抄旧摘要）
        p = subprocess.run([str(ENGINE), "solve", str(model_path), "--json"],
                           cwd=cwd, capture_output=True, text=True, timeout=120)
        try:
            d = json.loads(p.stdout)
        except Exception:
            continue
        meta = d.get("meta") or {}
        if p.returncode != 0 or not meta.get("converged"):
            continue
        chk = checks.get(rel) or {}
        chk_sum = (chk.get("stdout") or "")[:0]  # check summary not stored structured; rerun
        cp = subprocess.run([str(ENGINE), "check", str(model_path), "--json"],
                            cwd=cwd, capture_output=True, text=True, timeout=60)
        try:
            cd = json.loads(cp.stdout)
            csum = (cd[0].get("summary") if isinstance(cd, list) and cd else {}) or {}
        except Exception:
            csum = {}
        if cp.returncode != 0 or csum.get("errors"):
            continue
        vals = pick_values(d.get("values") or [], 3)
        val_lines = "\n".join(
            f"- `{v.get('path')}` = {fmt(v.get('value'))} {v.get('unit', '')}".rstrip()
            for v in vals)
        check_cmd = f"esml check {rel}"
        solve_cmd = f"esml solve {rel} --json"
        assistant = (
            f"已用 **ESML v1.9.3** 验证并求解 `{os.path.basename(rel)}`。\n\n"
            f"1. `{check_cmd}` → ok；errors={csum.get('errors', 0)}，"
            f"warnings={csum.get('warnings', 0)}，systems={csum.get('systems', '?')}。\n"
            f"2. `{solve_cmd}` → converged=true；iterations={meta.get('iterations')}，"
            f"residual={fmt(meta.get('residual'))}，unknowns={d.get('unknowns')}。\n\n"
            f"关键输出（节选）：\n{val_lines}\n\n"
            f"结论：模型通过前端校验，稳态求解收敛。"
        )
        user = (
            "请检查并求解下面这个 ESML 模型。要求：\n"
            "1) 用 `esml check` 做前端校验；\n"
            "2) 用 `esml solve --json` 求解；\n"
            "3) 报告是否收敛、unknowns、残差，并给出至少 3 个关键输出。\n\n"
            f"```esml\n{text}\n```"
        )
        rec = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "meta": {
                "id": "rust-example-" + hashlib.sha1(rel.encode()).hexdigest()[:12],
                "source": "esml-engine-user3/examples",
                "source_file": rel,
                "task_type": "verify_solve",
                "engine": "ESML v1.9.3",
                "engine_copy": str(ENGINE),
                "verified": True,
                "model_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "model_chars": len(text),
                "check": {"errors": csum.get("errors"), "warnings": csum.get("warnings"),
                          "systems": csum.get("systems")},
                "solve": {"converged": meta.get("converged"),
                          "iterations": meta.get("iterations"),
                          "residual": meta.get("residual"),
                          "unknowns": d.get("unknowns"),
                          "values": len(d.get("values") or [])},
                "commands": [check_cmd, solve_cmd],
            },
        }
        rows.append(rec)

    out = OUT / "trajectories.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "out": str(out),
        "count": len(rows),
        "sources": sorted({r["meta"]["source_file"] for r in rows}),
        "total_model_chars": sum(r["meta"]["model_chars"] for r in rows),
        "verified": sum(1 for r in rows if r["meta"]["verified"]),
    }
    (OUT / "trajectory-stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
