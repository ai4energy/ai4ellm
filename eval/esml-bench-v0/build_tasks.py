#!/usr/bin/env python3
"""构建 ESML-Bench v0:30 个 held-out repair 任务(4 类,20% hidden)。

任务源：esml-language 中未进入 415 条训练轨迹的 examples。
判分：Rust 引擎 esml check；hidden 测试单独存。
"""
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

SRC = Path("/home/ai4e-hermes/esml-repos/esml-language")
ENGINE_ROOT = Path("/home/ai4e-hermes/esml-engine-user3")
ENGINE = Path("/home/ai4e-hermes/ai4ellm/tools/esml-rust/esml")
ROOT = Path("/home/ai4e-hermes/ai4ellm/eval/esml-bench-v0")
TRAIN = Path("/home/ai4e-hermes/ai4ellm/corpus/verified-20261107")
QUOTAS = {"model-ref": 8, "port-type": 8, "root-name": 7, "nested-name": 7}
MAX_CHARS = 12000
SOURCE_ROOTS = [SRC, ENGINE_ROOT]

SYSTEM = ("你是 ESML 能源系统建模助手。只使用真实 ESML 语法；"
          "修复模型后必须能通过 esml check，不要编造 API。")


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
        out.append({"category": "model-ref", "mutation": "rename_modelType",
                    "broken": text[:m.start(2)] + m.group(2) + "X" + text[m.end(2):],
                    "fix": f'恢复 modelType 名称 `{m.group(2)}`。'})
    m = re.search(r'(<portType\b[^>]*\bname=")([^"]+)"', text)
    if m:
        out.append({"category": "port-type", "mutation": "rename_portType",
                    "broken": text[:m.start(2)] + m.group(2) + "X" + text[m.end(2):],
                    "fix": f'恢复 portType 名称 `{m.group(2)}`。'})
    names = list(re.finditer(r'\sname="([^"]*)"', text))
    if names:
        m = names[0]
        out.append({"category": "root-name", "mutation": "drop_name[0]",
                    "broken": text[:m.start()] + text[m.end():],
                    "fix": f'恢复根元素 `name="{m.group(1)}"`。'})
    for k in (1, 2, 3):
        if k < len(names):
            m = names[k]
            out.append({"category": "nested-name", "mutation": f"drop_name[{k}]",
                        "broken": text[:m.start()] + text[m.end():],
                        "fix": f'恢复被删除的 `name="{m.group(1)}"` 属性。'})
    return out


def used_sources():
    """返回训练轨迹覆盖的源文件：绝对路径集合 + 内容 sha256 集合。

    只按路径排除不够：同一批 example 在 esml-language 和
    esml-engine-user3/examples 下各有一份拷贝，路径不同、内容相同。
    2026-11-11 实测有 20 题因此泄漏（参考模型逐字节出现在训练轨迹里），
    所以再加一层按模型内容 hash 的排除。
    """
    used = set()
    used_sha = set()
    for fn in ("trajectories-fix.jsonl", "trajectories.jsonl", "trajectories-all.jsonl"):
        p = TRAIN / fn
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            sf = r["meta"].get("source_file")
            if not sf:
                continue
            if r["meta"].get("source") == "esml-language":
                used.add((SRC / sf).resolve())
            else:
                used.add((ENGINE_ROOT / sf).resolve())
            sha = r["meta"].get("model_sha256")
            if sha:
                used_sha.add(sha)
    return used, used_sha


def main():
    for d in (ROOT / "tasks", ROOT / "hidden", ROOT / "hidden" / "reference",
              ROOT / "hidden" / "fixtures"):
        d.mkdir(parents=True, exist_ok=True)
    for p in list((ROOT / "tasks").glob("*.json")) + list((ROOT / "hidden").glob("*.json")) \
            + list((ROOT / "hidden" / "reference").glob("*.esml")):
        p.unlink()
    used, used_sha = used_sources()
    files = []
    for root in SOURCE_ROOTS:
        for p in sorted(root.rglob("*.esml")):
            try:
                if p.stat().st_size > MAX_CHARS or p.resolve() in used:
                    continue
                if hashlib.sha256(p.read_bytes()).hexdigest() in used_sha:
                    continue
                files.append((p, root))
            except OSError:
                pass
    quotas = dict(QUOTAS)
    tasks = []
    n = 0
    for src, sroot in files:
        if all(v <= 0 for v in quotas.values()):
            break
        text = src.read_text(encoding="utf-8", errors="replace")
        cands = candidates(text)
        if not cands:
            continue
        with tempfile.TemporaryDirectory(prefix="esml-bench-") as td:
            td = Path(td)
            shutil.copytree(src.parent, td, dirs_exist_ok=True)
            work = td / src.name
            work.write_text(text, encoding="utf-8")
            rc0, f0, e0 = check(work, td)
            if rc0 != 0 or e0:
                continue
            for c in cands:
                if quotas[c["category"]] <= 0:
                    continue
                work.write_text(c["broken"], encoding="utf-8")
                rc1, f1, e1 = check(work, td)
                if rc1 == 0 and e1 == 0:
                    continue
                msg = (f1[0].get("message") if f1 else "") or "esml check 失败"
                msg = msg.replace(str(td), "<work>").strip()
                work.write_text(text, encoding="utf-8")
                rc2, f2, e2 = check(work, td)
                if rc2 != 0 or e2:
                    continue
                task_id = f"bench-v0-{n+1:03d}"
                n += 1
                quotas[c["category"]] -= 1
                prompt = (
                    "下面这个 ESML 模型 `esml check` 失败。请定位错误并修复，"
                    "只输出一个完整的 ```esml 代码块。\n\n"
                    f"```esml\n{c['broken']}\n```"
                )
                task = {
                    "id": task_id, "category": c["category"],
                    "difficulty": "easy" if c["category"] in ("root-name", "nested-name") else "medium",
                    "hidden": False,
                    "prompt": prompt, "broken_model": c["broken"],
                    "model_filename": src.name,
                    "fixture": f"hidden/fixtures/{task_id}",
                    "visible_test": {"cmd": "check", "expect_errors": 0},
                    "timeout_s": 120, "max_turns": 1,
                }
                hidden = {
                    "id": task_id,
                    "tests": [{"name": "check", "cmd": "check",
                               "args": ["{model}", "--json"],
                               "expect_errors": 0}],
                }
                (ROOT / "tasks" / f"{task_id}.json").write_text(
                    json.dumps(task, ensure_ascii=False, indent=2), encoding="utf-8")
                (ROOT / "hidden" / f"{task_id}.json").write_text(
                    json.dumps(hidden, ensure_ascii=False, indent=2), encoding="utf-8")
                (ROOT / "hidden" / "reference" / f"{task_id}.esml").write_text(
                    text, encoding="utf-8")
                fixdir = ROOT / "hidden" / "fixtures" / task_id
                shutil.copytree(src.parent, fixdir, dirs_exist_ok=True)
                tasks.append({"id": task_id, "category": c["category"],
                              "source_root": sroot.name,
                              "source": str(src.relative_to(sroot))})
                break
            else:
                continue

    # 20% hidden：均匀挑 6 题
    idxs = [0, 5, 10, 15, 20, 25] if len(tasks) >= 30 else list(range(0, len(tasks), max(1, len(tasks)//6)))[:6]
    for i in idxs:
        if i >= len(tasks):
            continue
        tid = tasks[i]["id"]
        p = ROOT / "tasks" / f"{tid}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["hidden"] = True
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        tasks[i]["hidden"] = True

    index = {"built_at": "2026-11-07", "total": len(tasks), "hidden": sum(1 for x in tasks if x.get("hidden")),
             "categories": {k: sum(1 for x in tasks if x["category"] == k) for k in QUOTAS},
             "tasks": tasks}
    (ROOT / "task-index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps({k: index[k] for k in ("total", "hidden", "categories")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
