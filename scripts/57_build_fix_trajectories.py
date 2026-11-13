#!/usr/bin/env python3
"""从 esml-language 语法 examples 生成 write/fix 轨迹（多类型硬错误）。

变异：改 modelType/portType 名称、删 systemRef.src、删 name 属性。
在临时目录执行 Rust 引擎 check；失败→还原→通过。只读原仓库。
"""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SRC = Path("/home/ai4e-hermes/esml-repos/esml-language")
ENGINE = Path("/home/ai4e-hermes/ai4ellm/tools/esml-rust/esml")
OUT = Path("/home/ai4e-hermes/ai4ellm/corpus/verified-20261107")
MAX_CHARS = 12000
TARGET = 80
SYSTEM = ("你是能源系统建模与仿真助手，熟悉 ESML/MDHX。"
          "只使用真实 ESML 语法；修复模型后必须用 esml check 验证，不要编造 API。")


def check(path: Path, cwd: Path):
    p = subprocess.run([str(ENGINE), "check", str(path), "--json"],
                       cwd=str(cwd), capture_output=True, text=True, timeout=60)
    try:
        d = json.loads(p.stdout)
    except Exception:
        d = None
    findings = (d[0].get("findings") if isinstance(d, list) and d else []) or []
    summary = (d[0].get("summary") if isinstance(d, list) and d else {}) or {}
    return p.returncode, findings, int(summary.get("errors") or 0)


def candidates(text: str):
    out = []
    m = re.search(r'(<modelType\b[^>]*\bname=")([^"]+)"', text)
    if m:
        broken = text[:m.start(2)] + m.group(2) + "X" + text[m.end(2):]
        out.append(("rename_modelType", broken, f'恢复 modelType 名称 `{m.group(2)}`。'))
    m = re.search(r'(<systemRef\b[^>]*?)\ssrc="([^"]*)"', text)
    if m:
        broken = text[:m.start()] + m.group(1) + text[m.end():]
        out.append(("drop_systemref_src", broken, f'补回 `systemRef` 的 `src="{m.group(2)}"`。'))
    m = re.search(r'(<portType\b[^>]*\bname=")([^"]+)"', text)
    if m:
        broken = text[:m.start(2)] + m.group(2) + "X" + text[m.end(2):]
        out.append(("rename_portType", broken, f'恢复 portType 名称 `{m.group(2)}`。'))
    names = list(re.finditer(r'\sname="([^"]*)"', text))
    for k in (2, 1, 3, 0):
        if k < len(names):
            m = names[k]
            broken = text[:m.start()] + text[m.end():]
            out.append((f"drop_name_attribute[{k}]", broken,
                        f'恢复被删除的 `name="{m.group(1)}"` 属性。'))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.rglob("*.esml"))
    rows = []
    idx = 0
    for src in files:
        if len(rows) >= TARGET:
            break
        if src.stat().st_size > MAX_CHARS:
            continue
        text = src.read_text(encoding="utf-8", errors="replace")
        cands = candidates(text)
        if not cands:
            continue
        # 按文件轮换变异顺序，避免全是 modelType
        cands = cands[idx % len(cands):] + cands[:idx % len(cands)]
        idx += 1
        with tempfile.TemporaryDirectory(prefix="esml-fix-") as td:
            td = Path(td)
            shutil.copytree(src.parent, td, dirs_exist_ok=True)
            work = td / src.name
            work.write_text(text, encoding="utf-8")
            rc0, f0, e0 = check(work, td)
            if rc0 != 0 or e0:
                continue
            picked = None
            for name, broken, fix_desc in cands:
                work.write_text(broken, encoding="utf-8")
                rc1, f1, e1 = check(work, td)
                if rc1 == 0 and e1 == 0:
                    continue
                msg = (f1[0].get("message") if f1 else "") or "esml check 失败"
                msg = msg.replace(str(td), "<work>").strip()
                work.write_text(text, encoding="utf-8")
                rc2, f2, e2 = check(work, td)
                if rc2 != 0 or e2:
                    continue
                picked = (name, fix_desc, msg, rc1, rc2)
                break
            if picked is None:
                continue
        name, fix_desc, msg, rc1, rc2 = picked
        assistant = (
            f"`esml check` 发现错误：\n\n> {msg}\n\n"
            f"修复：{fix_desc}\n\n"
            f"修复后的模型：\n\n```esml\n{text}\n```\n\n"
            f"验证：`esml check` → ok（errors=0）。"
        )
        user = (
            "下面这个 ESML 模型 `esml check` 失败。请定位错误并修复，"
            "使 `esml check` 通过；修复后给出完整模型并说明验证结果。\n\n"
            f"```esml\n{[c[1] for c in cands if c[0] == name][0]}\n```"
        )
        rows.append({
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "meta": {
                "id": "rust-fix-" + re.sub(r"[^a-zA-Z0-9]+", "-", str(src.relative_to(SRC))).strip("-")[:80],
                "source": "esml-language",
                "source_file": str(src.relative_to(SRC)),
                "task_type": "fix_check",
                "mutation": name,
                "engine": "ESML v1.9.3",
                "engine_copy": str(ENGINE),
                "verified": True,
                "model_chars": len(text),
                "error": msg[:500],
                "commands": ["esml check <model>"],
                "exit_codes": [rc1, rc2],
            },
        })
    out = OUT / "trajectories-fix.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    stats = {"out": str(out), "count": len(rows),
             "sources": len({r["meta"]["source_file"] for r in rows}),
             "mutations": Counter(r["meta"]["mutation"] for r in rows).most_common(),
             "task_type": "fix_check"}
    (OUT / "trajectory-fix-stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
