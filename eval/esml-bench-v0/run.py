#!/usr/bin/env python3
"""ESML-Bench v0 runner.

- --reference: 用 hidden/reference 的标准模型自测 harness（不是模型基线）。
- 否则调用 OpenAI 兼容 /v1/chat/completions，单轮修复，提取 ```esml``` 代码块，
  在 fixture 副本里用 Rust 引擎跑 hidden tests，记录轨迹。
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SYSTEM = ("你是 ESML 能源系统建模助手。只使用真实 ESML 语法；"
          "修复模型后必须能通过 esml check，不要编造 API。只输出一个完整的 ```esml 代码块。")


def chat(base_url: str, model: str, prompt: str, api_key: str, max_tokens: int):
    base = base_url.rstrip("/")
    url = base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")
    body = json.dumps({"model": model, "temperature": 0,
                       "max_tokens": max_tokens,
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + (api_key or "not-needed")})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]["content"], data.get("usage") or {}


def extract_model(text: str):
    blocks = re.findall(r"```(?:esml|xml)?\s*\n(.*?)```", text or "", re.S)
    for b in blocks:
        if "<esml" in b:
            return b.strip()
    if "<esml" in (text or ""):
        return text.strip()
    return None


def run_hidden(task, model_text, hidden_dir: Path, engine: Path):
    hid = json.loads((hidden_dir / f"{task['id']}.json").read_text(encoding="utf-8"))
    fx = task.get("fixture") or ""
    fixture = (ROOT / fx) if fx else None
    with tempfile.TemporaryDirectory(prefix="bench-v0-") as td:
        td = Path(td)
        if fixture is not None and fixture.is_dir():
            shutil.copytree(fixture, td, dirs_exist_ok=True)
        model_path = td / task.get("model_filename", "model.esml")
        model_path.write_text(model_text, encoding="utf-8")
        tests = []
        for t in hid.get("tests", []):
            args = [str(model_path) if a == "{model}" else a for a in t.get("args", [])]
            cmd = [str(engine), t["cmd"]] + args
            t0 = time.perf_counter()
            try:
                p = subprocess.run(cmd, cwd=str(td), capture_output=True,
                                   text=True, timeout=task.get("timeout_s", 120))
                rc, out, err = p.returncode, p.stdout, p.stderr
            except subprocess.TimeoutExpired:
                rc, out, err = -9, "", "timeout"
            elapsed = round(time.perf_counter() - t0, 2)
            errors = warnings = None
            converged = None
            values = {}
            try:
                d = json.loads(out)
                if isinstance(d, list) and d:
                    su = d[0].get("summary") or {}
                    errors, warnings = su.get("errors"), su.get("warnings")
                elif isinstance(d, dict):
                    converged = (d.get("meta") or {}).get("converged")
                    for v in d.get("values") or []:
                        values[v.get("path")] = v.get("value")
            except Exception:
                pass
            ok = rc == 0
            if "expect_errors" in t:
                ok = ok and errors == t["expect_errors"]
            if "expect_warnings" in t:
                ok = ok and warnings == t["expect_warnings"]
            if "expect_converged" in t:
                ok = ok and converged is t["expect_converged"]
            if "expect_values" in t:
                tol = float(t.get("value_tol", 0.005))
                for path, exp in t["expect_values"].items():
                    got = values.get(path)
                    if not isinstance(got, (int, float)) or \
                            abs(got - exp) > tol * max(1.0, abs(exp)):
                        ok = False
                        break
            tests.append({"name": t.get("name", t["cmd"]), "rc": rc, "elapsed_s": elapsed,
                          "errors": errors, "warnings": warnings, "converged": converged,
                          "passed": bool(ok), "stdout_head": out[:300],
                          "stderr_head": err[:200]})
    return tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(ROOT / "tasks"))
    ap.add_argument("--hidden", default=str(ROOT / "hidden"))
    ap.add_argument("--engine", default=str(Path.home() / "ai4ellm/tools/esml-rust/esml"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "reference"))
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default="not-needed")
    ap.add_argument("--responses", default="",
                    help="预生成的 responses JSONL（含 task_id/response），跳过 API 调用")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--task", default="")
    args = ap.parse_args()
    if not args.reference and not args.responses and not (args.base_url and args.model):
        raise SystemExit("specify --reference, --responses, or --base-url + --model")
    responses = {}
    if args.responses:
        with open(args.responses, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                responses[r["task_id"]] = r.get("response") or ""

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(p.read_text(encoding="utf-8"))
             for p in sorted(Path(args.tasks).glob("*.json"))]
    if args.task:
        tasks = [t for t in tasks if t["id"] == args.task]
    if args.limit:
        tasks = tasks[:args.limit]

    results = []
    for t in tasks:
        t0 = time.perf_counter()
        tokens_in = tokens_out = 0
        if args.reference:
            ref = Path(args.hidden) / "reference" / f"{t['id']}.esml"
            model_text = ref.read_text(encoding="utf-8")
            response = "```esml\n" + model_text + "\n```"
            tokens_in = len(t["prompt"]) // 4
            tokens_out = len(response) // 4
            err = None
        elif args.responses:
            response = responses.get(t["id"], "")
            err = None if response else "missing response"
            tokens_in = len(t["prompt"]) // 4
            tokens_out = len(response) // 4
            model_text = extract_model(response)
        else:
            try:
                response, usage = chat(args.base_url, args.model, t["prompt"],
                                       args.api_key, args.max_tokens)
                tokens_in = int(usage.get("prompt_tokens") or 0)
                tokens_out = int(usage.get("completion_tokens") or 0)
                err = None
            except Exception as e:
                response, err = "", repr(e)
            model_text = extract_model(response)
        if not model_text:
            tests = [{"name": "extract", "passed": False, "error": err or "no esml block"}]
        else:
            tests = run_hidden(t, model_text, Path(args.hidden), Path(args.engine))
        score = 1 if tests and all(x.get("passed") for x in tests) else 0
        rec = {"task_id": t["id"], "category": t["category"], "hidden": bool(t.get("hidden")),
               "mode": "reference" if args.reference else "api",
               "model": "reference" if args.reference else args.model,
               "response": response[:20000], "model_chars": len(model_text or ""),
               "tests": tests, "score": score, "turns": 1,
               "tokens_in": tokens_in, "tokens_out": tokens_out,
               "elapsed_s": round(time.perf_counter() - t0, 2), "error": err}
        results.append(rec)
        print(json.dumps({k: rec[k] for k in ("task_id", "category", "hidden", "score", "elapsed_s")}), flush=True)

    with (out / "results.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    run = {"mode": "reference" if args.reference else "api", "model": args.model,
           "tasks": len(tasks), "passed": sum(r["score"] for r in results),
           "engine": args.engine}
    (out / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(run, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
