#!/usr/bin/env python3
"""从自有书稿 + HQ 结构语料 + 中英文专业教材批量生成能源领域知识型 SFT 数据，并与 SFT v4 合并为 SFT v5。

特性：
1. 多源分层抽样（按书限额，保证覆盖广度）：
   - esml_books: 自有 75 本能源系统建模/ESML 书稿（books-clean + books-code）
   - zh_struct:  HQ 结构化语料（带回填编号的公式 LaTeX / 清洗后表格）
   - zh_books:   中文能源/动力/电气/化工/储能教材段落
   - en_books:   英文经典能源动力教材段落 -> 提炼为中文专业工程问答（保留标准符号/术语）
2. 高并发调用本地多卡 vLLM（默认 18121/18122/18123），断点续跑（raw.jsonl 增量落盘）。
3. 严格质检过滤：
   - 剔除“根据原文/上述材料/文中/本节/如图所示”等阅读理解泄露词，确保独立知识问答；
   - 校验问答长度、公式定界符配对、非空与去重；
   - 按 book_id 哈希切分 train/val，杜绝同书同页泄漏。
4. 合并 SFT v4 全量可执行 ESML 轨迹（3,668 train / 328 val）+ 补充 variableTypes/typesDimensionless 保守修改样本（修复 bench-v0-028 回归，严格排除 Bench v0/v1）。
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LEAK_Q_RE = re.compile(
    r"原文|上述|这段|本文|该段|材料|资料|给定|请根据|根据书|书中|本节|本章|前文|上文|"
    r"如图|见图|图\s*\d|表\s*\d|下表|上表|式\s*\(\s*\d|公式\s*\(\s*\d|作者|教材中"
)
LEAK_A_RE = re.compile(
    r"根据原文|根据上述|根据给定|根据资料|由原文|材料中提到|资料显示|原文指出|文中提到|"
    r"本节介绍|本章讨论|如图所示|见图\s*\d|如表\s*\d\s*所示"
)
SKIP_TEXT_RE = re.compile(
    r"^(目录|目\s*录|contents|table of contents|preface|前言|序言|参考文献|references|bibliography|index|索引)\b",
    re.I,
)
TOC_DOTS_RE = re.compile(r"\.{4,}|…{3,}")

SYS_PROMPTS = [
    "你是能源与动力工程领域的专业建模与技术助手，精通热能动力、电气工程、新能源、储能及 ESML/MDHX 系统建模。回答应物理概念准确、公式与量纲严谨、工程参数具体。",
    "你是能源系统建模与仿真助手，熟悉能源工程原理与 ESML/MDHX。请给出结构清晰、物理意义明确、工程上可操作的专业解答。",
]

GEN_SYS = (
    "你是能源与动力工程、电气系统与系统仿真领域的资深教授。"
    "你的任务是把教材片段转化为【完全独立、不依赖上下文背景】的高质量专业技术问答（SFT 训练样本）。\n"
    "硬性规则：\n"
    "1. 问题与答案必须完全自包含（Self-contained）：用户在提问时看不到参考资料，所以问题必须写明具体设备、工况、物理过程或物理量，"
    "绝不能出现“原文”“上述材料”“文中”“本节”“如图所示”“表X-X”“式(3-5)”等任何指向外部文本的字眼。\n"
    "2. 若资料包含核心公式、守恒律、本构关系或关键工程参数，请在答案中完整写出标准 LaTeX 公式（行内 $...$，独立 $$...$$），"
    "说明各符号物理意义与典型单位/取值范围、适用条件及工程/建模要点。\n"
    "3. 无论参考资料是中文还是英文，生成的【问题】与【答案】一律使用流畅、严谨的中文（专业缩写如 SOFC、PEMFC、IGCC、NPSH、PID、DAE 及物理符号保留标准英文）。\n"
    "4. 若该片段只是目录、版权页、纯文献列表、残缺乱码或缺乏实质工程知识，请只输出 SKIP。\n"
    "5. 输出严格采用 JSON 对象格式：{\"question\": \"...\", \"answer\": \"...\", \"topic\": \"...\"}，不要输出代码块以外的寒暄。"
)


def cjk_ratio(s: str) -> float:
    if not s:
        return 0.0
    return len(CJK_RE.findall(s)) / len(s)


def looks_clean_passage(text: str, min_len: int = 350, max_len: int = 2400) -> bool:
    t = (text or "").strip()
    if len(t) < min_len or len(t) > max_len:
        return False
    first_line = t.splitlines()[0].strip("#* \t")
    if SKIP_TEXT_RE.search(first_line):
        return False
    if len(TOC_DOTS_RE.findall(t)) >= 3:
        return False
    if "[表格：结构识别质量不足" in t and len(t) < 600:
        return False
    digits = sum(c.isdigit() for c in t)
    if digits / len(t) > 0.35:
        return False
    return True


def sample_candidates(target_total: int, seed: int = 20261121):
    rng = random.Random(seed)
    # 预留 ~25% 过滤余量
    q_esml = int(target_total * 0.25)
    q_struct = int(target_total * 0.30)
    q_zh = int(target_total * 0.25)
    q_en = int(target_total * 0.20)

    items = []

    # 1. 自有 75 本 ESML/能源建模书稿
    esml_pool = []
    for p in (
        Path("/home/ai4e-hermes/corpus/verified-20261107/books/books-clean.jsonl"),
        Path("/home/ai4e-hermes/corpus/verified-20261107/books/books-code.jsonl"),
    ):
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                r = json.loads(line)
                t = r.get("text") or ""
                m = r.get("meta") or {}
                if not looks_clean_passage(t, 320, 2600):
                    continue
                cid = f"esmlbook:{p.stem}:{idx}"
                esml_pool.append({
                    "cid": cid,
                    "source_group": "esml_books",
                    "book_id": str(m.get("book") or "esml-book"),
                    "section": str(m.get("section") or ""),
                    "text": t,
                })
    rng.shuffle(esml_pool)
    by_book = Counter()
    for x in esml_pool:
        if len([i for i in items if i["source_group"] == "esml_books"]) >= int(q_esml * 1.25):
            break
        if by_book[x["book_id"]] >= 35:
            continue
        by_book[x["book_id"]] += 1
        items.append(x)

    # 2. HQ 结构化语料（优先含公式 $$ 或高质量中文专业段落）
    struct_path = Path("/home/ai4e-hermes/corpus/cpt-hq-20261113/pretrain.structure.jsonl")
    struct_pool = []
    if struct_path.exists():
        with struct_path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx % 3 != 0:  # 1/3 步进加速扫描 400 万行，仍覆盖 >130 万块
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                t = r.get("text") or ""
                if "$$" not in t and "<table" not in t:
                    continue
                if cjk_ratio(t) < 0.22:
                    continue
                if not looks_clean_passage(t, 380, 2200):
                    continue
                m = r.get("meta") or {}
                bid = str(m.get("book_id") or m.get("source_file") or f"struct_{idx}")
                if "课件" in bid or "笔记-" in bid:
                    continue
                struct_pool.append({
                    "cid": f"zhstruct:{idx}",
                    "source_group": "zh_struct",
                    "book_id": bid,
                    "section": str(m.get("category") or ""),
                    "text": t,
                })
                if len(struct_pool) >= q_struct * 8:
                    break
    rng.shuffle(struct_pool)
    by_book.clear()
    cnt = 0
    for x in struct_pool:
        if cnt >= int(q_struct * 1.25):
            break
        if by_book[x["book_id"]] >= 4:
            continue
        by_book[x["book_id"]] += 1
        items.append(x)
        cnt += 1

    # 3. 中文教材库 rag-zh
    zh_path = Path("/home/ai4e-hermes/ai4ellm/data/rag-zh-20261116/passages.jsonl")
    zh_pool = []
    if zh_path.exists():
        with zh_path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx % 5 != 0:
                    continue
                r = json.loads(line)
                t = r.get("text") or ""
                bid = str(r.get("book_id") or "")
                if "课件" in bid or not looks_clean_passage(t, 400, 1800):
                    continue
                if cjk_ratio(t) < 0.35:
                    continue
                zh_pool.append({
                    "cid": f"ragzh:{idx}",
                    "source_group": "zh_books",
                    "book_id": bid,
                    "section": str(r.get("page") or ""),
                    "text": t,
                })
                if len(zh_pool) >= q_zh * 10:
                    break
    rng.shuffle(zh_pool)
    by_book.clear()
    cnt = 0
    for x in zh_pool:
        if cnt >= int(q_zh * 1.25):
            break
        if by_book[x["book_id"]] >= 3:
            continue
        by_book[x["book_id"]] += 1
        items.append(x)
        cnt += 1

    # 4. 英文经典教材库 rag-en -> 中文专业问答
    en_path = Path("/home/ai4e-hermes/ai4ellm/data/rag-en-dedup-20261116/passages.jsonl")
    en_pool = []
    if en_path.exists():
        with en_path.open(encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx % 25 != 0:
                    continue
                r = json.loads(line)
                t = r.get("text") or ""
                bid = str(r.get("book_id") or "")
                if not looks_clean_passage(t, 500, 1900):
                    continue
                if cjk_ratio(t) > 0.05:
                    continue
                en_pool.append({
                    "cid": f"ragen:{idx}",
                    "source_group": "en_books",
                    "book_id": bid,
                    "section": str(r.get("page") or ""),
                    "text": t,
                })
                if len(en_pool) >= q_en * 10:
                    break
    rng.shuffle(en_pool)
    by_book.clear()
    cnt = 0
    for x in en_pool:
        if cnt >= int(q_en * 1.25):
            break
        if by_book[x["book_id"]] >= 3:
            continue
        by_book[x["book_id"]] += 1
        items.append(x)
        cnt += 1

    rng.shuffle(items)
    return items


NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call_vllm(port: int, api_key: str, model: str, user_prompt: str, timeout: int = 120) -> str:
    body = json.dumps({
        "model": model,
        "temperature": 0.35,
        "max_tokens": 1100,
        "messages": [
            {"role": "system", "content": GEN_SYS},
            {"role": "user", "content": user_prompt},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers=headers,
    )
    with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def parse_and_validate(raw: str):
    if not raw or raw.strip().upper() == "SKIP":
        return None, "skip"
    txt = raw.strip()
    # 剥离偶发的 ```json 包裹
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    i, j = txt.find("{"), txt.rfind("}")
    if i < 0 or j <= i:
        return None, "no_json"
    try:
        obj = json.loads(txt[i:j + 1])
    except Exception:
        return None, "bad_json"
    q = (obj.get("question") or "").strip()
    a = (obj.get("answer") or "").strip()
    topic = (obj.get("topic") or "").strip()
    if len(q) < 14 or len(q) > 350:
        return None, "bad_q_len"
    if len(a) < 160 or len(a) > 2600:
        return None, "bad_a_len"
    if cjk_ratio(q) < 0.25 or cjk_ratio(a) < 0.20:
        return None, "low_cjk"
    if LEAK_Q_RE.search(q) or LEAK_A_RE.search(a):
        return None, "leakage"
    if a.count("$$") % 2 != 0:
        return None, "unbalanced_latex"
    return {"question": q, "answer": a, "topic": topic}, "ok"


def build_port_type_guard_samples():
    """针对 SFT v4 在 bench-v0-028 的轻微回归（误改 <typesDimensionless>），从非 Bench 的自有示例中构造少量最小改动修复样本。"""
    src_roots = [
        Path("/home/ai4e-hermes/esml-repos/esml-language/examples"),
        Path("/home/ai4e-hermes/esml-engine-user3/examples"),
    ]
    v0 = Path("/home/ai4e-hermes/ai4ellm/eval/esml-bench-v0")
    v1 = Path("/home/ai4e-hermes/ai4ellm/eval/esml-bench-v1")
    engine = Path("/home/ai4e-hermes/ai4ellm/tools/esml-rust/esml")
    if not engine.exists():
        return []

    def norm_sha(t):
        return hashlib.sha256(re.sub(r"\s+", "", t).encode()).hexdigest()

    bad = set()
    for p in (v0 / "hidden" / "reference").glob("*.esml"):
        bad.add(norm_sha(p.read_text(encoding="utf-8")))
    for p in (v0 / "tasks").glob("*.json"):
        bad.add(norm_sha(json.loads(p.read_text(encoding="utf-8"))["broken_model"]))
    for p in (v1 / "tasks").glob("*.json"):
        t = json.loads(p.read_text(encoding="utf-8"))
        bad.add(t.get("source_sha256") or norm_sha(t["broken_model"]))

    import subprocess, tempfile
    sys_esml = ("你是能源系统建模与仿真助手，熟悉 ESML/MDHX。只使用真实存在的 ESML 语法和命令；"
                "回答必须给出可验证的检查/求解步骤，不要编造 API。")
    out = []
    seen = set()
    for root in src_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.esml")):
            try:
                if p.stat().st_size > 3800:
                    continue
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            sh = norm_sha(text)
            if sh in bad or sh in seen or "<typesDimensionless" not in text:
                continue
            seen.add(sh)
            m = re.search(r'(<port\b[^>]*\btype=")([^"]+)(")', text)
            if not m:
                continue
            orig_ptype = m.group(2)
            broken = text[:m.start(2)] + orig_ptype + "_undef" + text[m.end(2):]
            with tempfile.NamedTemporaryFile("w", suffix=".esml", delete=False) as tf:
                tf.write(text)
                tp = tf.name
            rc_ok = subprocess.run([str(engine), "check", tp], capture_output=True).returncode
            os.unlink(tp)
            if rc_ok != 0:
                continue
            prompt = (
                "下面这个 ESML 模型 `esml check` 失败。请定位错误并修复，保持其余合法声明（如 `<typesDimensionless>` 等）原样不变，"
                "只输出一个完整的 ```esml 代码块。\n\n```esml\n" + broken + "\n```"
            )
            out.append({
                "messages": [
                    {"role": "system", "content": sys_esml},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "```esml\n" + text + "\n```"},
                ],
                "meta": {
                    "id": f"v5-portguard-{sh[:10]}",
                    "source": "port-type-guard",
                    "source_file": str(p),
                    "model_sha256": sh,
                },
            })
            if len(out) >= 24:
                return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/ai4e-hermes/ai4ellm/data/sft-v5-20261121")
    ap.add_argument("--target", type=int, default=5000, help="目标新增知识型 SFT 样本数")
    ap.add_argument("--ports", default="18121,18122,18123", help="本地 vLLM 端口列表")
    ap.add_argument("--workers", type=int, default=84)
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--api-key", default="not-needed")
    ap.add_argument("--seed", type=int, default=20261121)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "knowledge-raw.jsonl"

    done_cids = set()
    kept_rows = []
    if raw_path.exists():
        with raw_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done_cids.add(r["meta"]["cid"])
                    kept_rows.append(r)
                except Exception:
                    continue
    print(json.dumps({"resumed_knowledge": len(kept_rows), "done_cids": len(done_cids)}), flush=True)

    ports = [int(x.strip()) for x in args.ports.split(",") if x.strip()]
    candidates = sample_candidates(args.target, seed=args.seed)
    todo = [c for c in candidates if c["cid"] not in done_cids]
    print(json.dumps({"candidates": len(candidates), "todo": len(todo), "ports": ports}), flush=True)

    lock = threading.Lock()
    stats = Counter()
    stop_flag = False
    t0 = time.perf_counter()

    raw_f = raw_path.open("a", encoding="utf-8")

    def worker(idx_cand):
        nonlocal stop_flag
        idx, cand = idx_cand
        with lock:
            if len(kept_rows) >= args.target:
                stop_flag = True
                return
        if stop_flag:
            return
        port = ports[idx % len(ports)]
        hint = ""
        if cand["source_group"] == "esml_books":
            hint = "（侧重能源系统机理建模、守恒律与本构方程抽象、端口网络或 ESML 建模方法）"
        elif cand["source_group"] == "zh_struct":
            hint = "（侧重核心公式物理意义、推导关系、量纲单位与工程计算条件）"
        elif cand["source_group"] == "en_books":
            hint = "（将英文教材中的经典理论、公式或工程设计准则提炼为严谨的中文专业问答）"
        else:
            hint = "（侧重设备工作原理、关键运行/设计参数取值依据、工艺对比或故障机理）"

        u_prompt = (
            f"任务类型提示{hint}：\n"
            f"所属书目/章节线索（仅供你理解领域，绝不可在问题或答案中提及书名页码）：{cand['book_id']} {cand['section']}\n\n"
            f"参考教材片段：\n{cand['text']}\n\n"
            "请生成 1 条高质量、完全自包含的中文专业技术问答 JSON："
        )
        try:
            resp = call_vllm(port, args.api_key, args.model, u_prompt)
            parsed, reason = parse_and_validate(resp)
        except Exception as e:
            with lock:
                stats[f"err:{type(e).__name__}"] += 1
            return

        with lock:
            stats[reason] += 1
            if not parsed or len(kept_rows) >= args.target:
                return
            sys_p = SYS_PROMPTS[int(hashlib.md5(cand["cid"].encode()).hexdigest()[:4], 16) % len(SYS_PROMPTS)]
            rec = {
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": parsed["question"]},
                    {"role": "assistant", "content": parsed["answer"]},
                ],
                "meta": {
                    "cid": cand["cid"],
                    "source": "knowledge-sft-20261121",
                    "source_group": cand["source_group"],
                    "book_id": cand["book_id"],
                    "topic": parsed["topic"],
                },
            }
            kept_rows.append(rec)
            raw_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            raw_f.flush()
            n_now = len(kept_rows)
            if n_now % 100 == 0 or n_now == 10:
                el = time.perf_counter() - t0
                print(json.dumps({
                    "kept": n_now,
                    "target": args.target,
                    "elapsed_s": round(el, 1),
                    "rate_per_s": round(n_now / max(1e-6, el), 2),
                    "stats": dict(stats),
                }, ensure_ascii=False), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(worker, enumerate(todo)))
    raw_f.close()

    # 去重（按问题规范化哈希）并按 book_id 切分 train / val
    seen_q = set()
    kn_train, kn_val = [], []
    by_group = Counter()
    for r in kept_rows:
        q_norm = re.sub(r"\s+", "", r["messages"][1]["content"].lower())
        qh = hashlib.blake2b(q_norm.encode(), digest_size=8).hexdigest()
        if qh in seen_q:
            continue
        seen_q.add(qh)
        bid = r["meta"].get("book_id") or ""
        bh = int(hashlib.md5(bid.encode()).hexdigest()[:8], 16)
        by_group[r["meta"].get("source_group", "unknown")] += 1
        if bh % 20 == 0:  # 5% 按书留出做知识型 val
            kn_val.append(r)
        else:
            kn_train.append(r)

    # 读取 SFT v4 全量可执行轨迹 + port-type 保护样本
    v4_train_path = Path("/home/ai4e-hermes/ai4ellm/data/sft-v4-20261114/train-all.jsonl")
    v4_val_path = Path("/home/ai4e-hermes/ai4ellm/data/sft-v4-20261114/val-all.jsonl")
    v4_train = [json.loads(l) for l in v4_train_path.open(encoding="utf-8")] if v4_train_path.exists() else []
    v4_val = [json.loads(l) for l in v4_val_path.open(encoding="utf-8")] if v4_val_path.exists() else []
    port_guards = build_port_type_guard_samples()

    rng = random.Random(args.seed)
    all_train = kn_train + v4_train + port_guards
    rng.shuffle(all_train)
    all_val = kn_val + v4_val

    for name, rows in (
        ("knowledge-train.jsonl", kn_train),
        ("knowledge-val.jsonl", kn_val),
        ("train.jsonl", all_train),
        ("val.jsonl", all_val),
    ):
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "knowledge_train": len(kn_train),
        "knowledge_val": len(kn_val),
        "knowledge_by_group": dict(by_group),
        "esml_v4_train": len(v4_train),
        "esml_v4_val": len(v4_val),
        "port_guard_train": len(port_guards),
        "combined_train": len(all_train),
        "combined_val": len(all_val),
        "gen_stats": dict(stats),
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
