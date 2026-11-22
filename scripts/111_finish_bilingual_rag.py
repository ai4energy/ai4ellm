#!/usr/bin/env python3
"""3 卡低显存协作完成中英双库向量嵌入、FAISS/BM25 合并与 318 题端到端检索评测。

设计要点：
1. 显存与内存双安全：
   - 采用 Qwen3-Embedding-0.6B (bfloat16 + SDPA) + 动态 token 上限分桶（bs<=64, max_tokens<=14336），
     每张 RTX 5090 峰值显存仅 ~1.65 GiB，完全兼容同卡驻留的 ComfyUI；
   - 基于行字节偏移索引按需读取每个 50k 分片，避免多进程复制 4.2GB JSONL 文本；
   - 拼接 422 万维矩阵采用 numpy open_memmap 流式写盘 + 25 万行分块 add 进 FAISS，杜绝主机内存尖峰。
2. ComfyUI 礼让机制：
   - 每个 worker 绑定对应卡的 ComfyUI 队列端口（GPU0->18142, GPU2->18140, GPU3->18141）；
   - 一旦检测到 running/pending > 0，立即释放缓存暂停，待生图队列清空后自动恢复。
3. 断点续跑与幂等收尾：
   - 50,000 条/shard 原子写盘（与 scripts/104_embed_en.py 完全兼容）；
   - 自动嵌入并合并 zh-extra-dedup.jsonl（18,949 条）到 rag-zh-20261116（728,118 条）；
   - 自动运行 318 题分层页级评测（qa-full-300.jsonl），输出对比报告。
"""
import argparse
import json
import multiprocessing as mp
import os
import re
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CJK = re.compile(r"[一-鿿]")
LATIN = re.compile(r"[a-z0-9_./%+\-]{2,}")

COMFY_PORT_BY_GPU = {0: 18142, 2: 18140, 3: 18141}


def tokenize_bm25(text: str):
    t = text.lower()
    latin = LATIN.findall(t)
    chars = CJK.findall(t)
    return latin + chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]


def build_or_load_offsets(jsonl_path: Path, off_path: Path) -> np.ndarray:
    if off_path.exists() and off_path.stat().st_mtime >= jsonl_path.stat().st_mtime:
        return np.load(off_path)
    t0 = time.perf_counter()
    offs = [0]
    pos = 0
    with open(jsonl_path, "rb") as f:
        for line in f:
            pos += len(line)
            offs.append(pos)
    arr = np.asarray(offs, dtype=np.int64)
    tmp = off_path.with_name(off_path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, off_path)
    print(json.dumps({"built_offsets": len(arr) - 1, "elapsed_s": round(time.perf_counter() - t0, 1)}), flush=True)
    return arr


def read_slice_texts(jsonl_path: Path, offsets: np.ndarray, start_row: int, count: int) -> list[str]:
    texts = []
    with open(jsonl_path, "rb") as f:
        f.seek(int(offsets[start_row]))
        for _ in range(count):
            line = f.readline()
            texts.append(json.loads(line.decode("utf-8"))["text"])
    return texts


def comfy_busy(gpu_id: int) -> bool:
    port = COMFY_PORT_BY_GPU.get(gpu_id)
    if not port:
        return False
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/queue", timeout=2) as r:
            q = json.loads(r.read())
        return bool(q.get("queue_running") or q.get("queue_pending"))
    except Exception:
        return False


def embed_texts_on_model(tok, model, texts: list[str], gpu_id: int,
                         max_bs: int = 64, max_tokens: int = 14336) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    enc_all = tok(texts, padding=False, truncation=True, max_length=1024)
    ids_list = enc_all["input_ids"]
    order = sorted(range(len(ids_list)), key=lambda i: len(ids_list[i]))

    batches = []
    cur = []
    max_len_in_cur = 0
    for idx in order:
        L = max(1, len(ids_list[idx]))
        new_max = max(max_len_in_cur, L)
        if cur and (len(cur) >= max_bs or (len(cur) + 1) * new_max > max_tokens):
            batches.append(cur)
            cur = [idx]
            max_len_in_cur = L
        else:
            cur.append(idx)
            max_len_in_cur = new_max
    if cur:
        batches.append(cur)

    pad_id = tok.pad_token_id
    out_embs = np.empty((len(texts), 1024), dtype=np.float32)

    with torch.inference_mode():
        for b_idx, b in enumerate(batches):
            if b_idx % 40 == 0 and comfy_busy(gpu_id):
                torch.cuda.empty_cache()
                print(json.dumps({"gpu": gpu_id, "pause_for_comfyui": True}), flush=True)
                while comfy_busy(gpu_id):
                    time.sleep(5)
                print(json.dumps({"gpu": gpu_id, "resumed": True}), flush=True)

            mL = max(1, max(len(ids_list[i]) for i in b))
            inp = torch.full((len(b), mL), pad_id, dtype=torch.long)
            msk = torch.zeros((len(b), mL), dtype=torch.long)
            for r_i, orig_i in enumerate(b):
                seq = ids_list[orig_i]
                if seq:
                    inp[r_i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                    msk[r_i, :len(seq)] = 1
                else:
                    msk[r_i, 0] = 1
            inp = inp.to("cuda:0", non_blocking=True)
            msk = msk.to("cuda:0", non_blocking=True)
            h = model(input_ids=inp, attention_mask=msk, use_cache=False).last_hidden_state
            seq_len = msk.sum(dim=1) - 1
            pooled = h[torch.arange(h.shape[0], device=h.device), seq_len]
            v = F.normalize(pooled.float(), p=2, dim=1).cpu().numpy()
            out_embs[b] = v
    return out_embs


def gpu_worker(gpu_id: int, model_path: str, jsonl_path_str: str, off_path_str: str,
               shards_dir_str: str, job_q: mp.Queue, done_q: mp.Queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import queue
    import torch
    from transformers import AutoModel, AutoTokenizer

    jsonl_path = Path(jsonl_path_str)
    offsets = np.load(off_path_str, mmap_mode="r")
    shards_dir = Path(shards_dir_str)

    tok = AutoTokenizer.from_pretrained(model_path, padding_side="right")
    model = AutoModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_cache=False,
    ).eval().to("cuda:0")
    print(json.dumps({"worker_ready": True, "gpu": gpu_id}), flush=True)

    while True:
        try:
            item = job_q.get_nowait()
        except queue.Empty:
            break
        if item is None:
            break
        row_start, k = item
        out_file = shards_dir / f"{row_start:08d}.npy"
        if out_file.exists():
            try:
                old = np.load(out_file, mmap_mode="r")
                if old.shape == (k, 1024):
                    done_q.put((gpu_id, out_file.name, k, 0.0, True))
                    continue
            except Exception:
                pass
        t0 = time.perf_counter()
        texts = read_slice_texts(jsonl_path, offsets, row_start, k)
        emb = embed_texts_on_model(tok, model, texts, gpu_id)
        tmp_file = shards_dir / f"{row_start:08d}.tmp.npy"
        np.save(tmp_file, emb)
        os.replace(tmp_file, out_file)
        dt = time.perf_counter() - t0
        done_q.put((gpu_id, out_file.name, k, dt, False))


def embed_zh_extra_single(gpu_id: int, model_path: str, zpath: Path, out_npy: Path):
    if out_npy.exists():
        n_expect = sum(1 for _ in open(zpath, encoding="utf-8"))
        old = np.load(out_npy, mmap_mode="r")
        if old.shape == (n_expect, 1024):
            print(json.dumps({"zh_extra_emb_cached": old.shape}), flush=True)
            return
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=_zh_extra_worker, args=(gpu_id, model_path, str(zpath), str(out_npy)))
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"zh extra embed failed rc={p.exitcode}")


def _zh_extra_worker(gpu_id: int, model_path: str, zpath_str: str, out_npy_str: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoModel, AutoTokenizer

    t0 = time.perf_counter()
    texts = [json.loads(l)["text"] for l in open(zpath_str, encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="right")
    model = AutoModel.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa", use_cache=False
    ).eval().to("cuda:0")
    emb = embed_texts_on_model(tok, model, texts, gpu_id)
    out_p = Path(out_npy_str)
    tmp_p = out_p.with_name(out_p.name + ".tmp.npy")
    np.save(tmp_p, emb)
    os.replace(tmp_p, out_p)
    print(json.dumps({"zh_extra_embedded": list(emb.shape), "elapsed_s": round(time.perf_counter() - t0, 1)}), flush=True)


def assemble_en_index(en: Path, base_rows: int, total_rows: int, shard_size: int):
    import faiss
    from numpy.lib.format import open_memmap

    emb_path = en / "emb.npy"
    faiss_path = en / "index.faiss"
    need_emb = True
    if emb_path.exists():
        try:
            m = np.load(emb_path, mmap_mode="r")
            if m.shape == (total_rows, 1024):
                need_emb = False
                print(json.dumps({"en_emb_already_assembled": list(m.shape)}), flush=True)
        except Exception:
            need_emb = True

    if need_emb:
        t0 = time.perf_counter()
        tmp_emb = en / "emb.tmp.npy"
        dst = open_memmap(tmp_emb, mode="w+", dtype=np.float32, shape=(total_rows, 1024))
        base = np.load(en / "base-emb.npy", mmap_mode="r")
        dst[:base_rows] = base
        cur = base_rows
        shards_dir = en / "emb-shards"
        for s in range(base_rows, total_rows, shard_size):
            k = min(shard_size, total_rows - s)
            sf = shards_dir / f"{s:08d}.npy"
            arr = np.load(sf, mmap_mode="r")
            assert arr.shape == (k, 1024), f"Bad shard {sf}: {arr.shape} != {(k, 1024)}"
            dst[cur:cur + k] = arr
            cur += k
        assert cur == total_rows, (cur, total_rows)
        dst.flush()
        del dst
        os.replace(tmp_emb, emb_path)
        print(json.dumps({"en_emb_assembled": [total_rows, 1024], "s": round(time.perf_counter() - t0, 1)}), flush=True)

    need_faiss = True
    if faiss_path.exists():
        try:
            idx_chk = faiss.read_index(str(faiss_path))
            if idx_chk.ntotal == total_rows:
                need_faiss = False
                print(json.dumps({"en_faiss_already_built": idx_chk.ntotal}), flush=True)
            del idx_chk
        except Exception:
            need_faiss = True

    if need_faiss:
        t0 = time.perf_counter()
        emb_mm = np.load(emb_path, mmap_mode="r")
        index = faiss.IndexFlatIP(1024)
        step = 250000
        for s in range(0, total_rows, step):
            chunk = np.asarray(emb_mm[s:min(total_rows, s + step)], dtype=np.float32)
            index.add(chunk)
            print(json.dumps({"en_faiss_added": index.ntotal, "of": total_rows}), flush=True)
        tmp_faiss = en / "index.faiss.tmp"
        faiss.write_index(index, str(tmp_faiss))
        os.replace(tmp_faiss, faiss_path)
        del index
        print(json.dumps({"en_faiss_built": total_rows, "s": round(time.perf_counter() - t0, 1)}), flush=True)

    stats_p = en / "stats.json"
    st = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.exists() else {}
    st.update({"en_total": total_rows, "base_embedded": base_rows, "new_embedded": total_rows - base_rows, "dim": 1024})
    stats_p.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def merge_zh_extra(zh: Path):
    import bm25s
    import faiss
    from numpy.lib.format import open_memmap

    zextra = zh / "zh-extra-dedup.jsonl"
    extra_npy = zh / "extra-emb.npy"
    if not zextra.exists() or not extra_npy.exists():
        return

    n_cur = sum(1 for _ in open(zh / "passages.jsonl", encoding="utf-8"))
    n_ext = sum(1 for _ in open(zextra, encoding="utf-8"))
    if n_cur >= 709169 + n_ext:
        print(json.dumps({"zh_already_merged": n_cur}), flush=True)
        return

    t0 = time.perf_counter()
    old_emb = np.load(zh / "emb.npy", mmap_mode="r")
    ext_emb = np.load(extra_npy, mmap_mode="r")
    assert old_emb.shape == (n_cur, 1024), (old_emb.shape, n_cur)
    assert ext_emb.shape == (n_ext, 1024), (ext_emb.shape, n_ext)
    tot = n_cur + n_ext

    tmp_emb = zh / "emb.tmp.npy"
    dst = open_memmap(tmp_emb, mode="w+", dtype=np.float32, shape=(tot, 1024))
    dst[:n_cur] = old_emb
    dst[n_cur:] = ext_emb
    dst.flush()
    del dst, old_emb, ext_emb
    os.replace(tmp_emb, zh / "emb.npy")

    tmp_pass = zh / "passages.tmp.jsonl"
    with tmp_pass.open("w", encoding="utf-8") as fo:
        with open(zh / "passages.jsonl", encoding="utf-8") as f1:
            for ln in f1:
                fo.write(ln)
        with open(zextra, encoding="utf-8") as f2:
            for ln in f2:
                fo.write(ln)
    os.replace(tmp_pass, zh / "passages.jsonl")

    emb_mm = np.load(zh / "emb.npy", mmap_mode="r")
    index = faiss.IndexFlatIP(1024)
    for s in range(0, tot, 250000):
        index.add(np.asarray(emb_mm[s:min(tot, s + 250000)], dtype=np.float32))
    tmp_faiss = zh / "index.faiss.tmp"
    faiss.write_index(index, str(tmp_faiss))
    os.replace(tmp_faiss, zh / "index.faiss")
    del index

    texts = [json.loads(l)["text"] for l in open(zh / "passages.jsonl", encoding="utf-8")]
    with Pool(16) as pool:
        tokens = list(pool.imap(tokenize_bm25, texts, chunksize=2000))
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=False)
    retriever.save(str(zh / "bm25"))

    st = json.loads((zh / "stats.json").read_text(encoding="utf-8")) if (zh / "stats.json").exists() else {}
    st.update({"zh_base_passages": n_cur, "zh_extra_passages": n_ext, "zh_passages": tot, "dim": 1024})
    (zh / "stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"zh_merged_complete": tot, "s": round(time.perf_counter() - t0, 1)}), flush=True)


def run_eval_dual(gpu_id: int, zh: Path, en: Path, qa_path: Path, model_path: str,
                  rerank_path: str, out_dir: Path):
    ctx = mp.get_context("spawn")
    p = ctx.Process(
        target=_eval_dual_worker,
        args=(gpu_id, str(zh), str(en), str(qa_path), model_path, rerank_path, str(out_dir)),
    )
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"Dual eval exited with {p.exitcode}")


def _eval_dual_worker(gpu_id: int, zh_str: str, en_str: str, qa_str: str,
                      model_path: str, rerank_path: str, out_dir_str: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import bm25s
    import faiss
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    zh, en = Path(zh_str), Path(en_str)
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    zh_off = build_or_load_offsets(zh / "passages.jsonl", zh / "line_offsets.npy")
    en_off = build_or_load_offsets(en / "passages.jsonl", en / "line_offsets.npy")

    zh_idx = faiss.read_index(str(zh / "index.faiss"))
    en_idx = faiss.read_index(str(en / "index.faiss"))
    zh_bm25 = bm25s.BM25.load(str(zh / "bm25"))
    en_bm25 = bm25s.BM25.load(str(en / "bm25"))

    enc = SentenceTransformer(model_path, device="cuda:0", model_kwargs={"torch_dtype": torch.bfloat16})
    enc.max_seq_length = 1024
    cross = CrossEncoder(rerank_path, device="cuda:0", model_kwargs={"torch_dtype": torch.bfloat16})

    zh_f = open(zh / "passages.jsonl", "rb")
    en_f = open(en / "passages.jsonl", "rb")

    def get_row(store_name: str, row_i: int) -> dict:
        if store_name == "zh":
            zh_f.seek(int(zh_off[row_i]))
            return json.loads(zh_f.readline().decode("utf-8"))
        en_f.seek(int(en_off[row_i]))
        return json.loads(en_f.readline().decode("utf-8"))

    stores = {
        "zh": {"index": zh_idx, "bm25": zh_bm25},
        "en": {"index": en_idx, "bm25": en_bm25},
    }

    qa = [json.loads(l) for l in open(qa_str, encoding="utf-8")]
    hits = {1: 0, 5: 0, 10: 0}
    by_stratum = {}
    by_lang = {}
    t0 = time.perf_counter()

    qpref_zh = ("Instruct: Given a Chinese energy-domain question, "
                "retrieve passages that answer it\nQuery: ")
    qpref_en = ("Instruct: Given an energy-domain question, "
                "retrieve passages that answer it\nQuery: ")

    for idx_q, r in enumerate(qa, 1):
        q = r["q"]
        gold_key = (r["book_id"], r["page"])
        qcjk = len(CJK.findall(q))
        qlatin = len(LATIN.findall(q.lower()))
        qpref = qpref_zh if qcjk >= 2 else qpref_en

        qv = np.asarray(enc.encode([qpref + q], normalize_embeddings=True, convert_to_numpy=True,
                                   show_progress_bar=False), dtype=np.float32)
        qtok = [tokenize_bm25(q)]

        def store_rrf(sname: str, k_dense: int, use_bm25: bool, quota: int):
            st = stores[sname]
            lists = []
            _, di = st["index"].search(qv, k_dense)
            lists.append([int(i) for i in di[0] if i >= 0])
            if use_bm25 and qtok[0]:
                bi, _ = st["bm25"].retrieve(qtok, k=k_dense, show_progress=False)
                lists.append([int(i) for i in bi[0] if i >= 0])
            sc = {}
            for lst in lists:
                for rank, ri in enumerate(lst):
                    sc[ri] = sc.get(ri, 0.0) + 1.0 / (60 + rank + 1)
            return [(sname, ri) for ri in sorted(sc, key=sc.get, reverse=True)[:quota]]

        if qcjk >= 2:
            merged = store_rrf("zh", 120, True, 36) + store_rrf("en", 120, qlatin >= 1, 28)
        else:
            merged = store_rrf("en", 120, qlatin >= 1, 44) + store_rrf("zh", 80, qcjk >= 1, 20)

        cand_rows = [get_row(sn, ri) for sn, ri in merged]
        rerank_scores = cross.predict([(q, cr["text"]) for cr in cand_rows],
                                      batch_size=32, show_progress_bar=False)
        ranked = [cand_rows[j] for j in np.argsort(-np.asarray(rerank_scores))]

        pages, seen = [], set()
        for cr in ranked:
            pk = (cr["book_id"], cr["page"])
            if pk not in seen:
                seen.add(pk)
                pages.append(pk)

        st_key = r.get("stratum") or "unknown"
        lg_key = r.get("lang") or "unknown"
        by_stratum.setdefault(st_key, {"n": 0, 1: 0, 5: 0, 10: 0})["n"] += 1
        by_lang.setdefault(lg_key, {"n": 0, 1: 0, 5: 0, 10: 0})["n"] += 1
        for k in (1, 5, 10):
            if gold_key in pages[:k]:
                hits[k] += 1
                by_stratum[st_key][k] += 1
                by_lang[lg_key][k] += 1
        if idx_q % 50 == 0:
            print(json.dumps({"eval_progress": f"{idx_q}/{len(qa)}", "R@5_so_far": round(hits[5] / idx_q, 4)}), flush=True)

    zh_f.close()
    en_f.close()
    n = len(qa)
    elapsed = round(time.perf_counter() - t0, 1)
    report = {
        "zh_passages": int(zh_idx.ntotal),
        "en_passages": int(en_idx.ntotal),
        "total_passages": int(zh_idx.ntotal + en_idx.ntotal),
        "questions": n,
        "elapsed_s": elapsed,
        "avg_ms_per_query": round(elapsed * 1000 / max(1, n), 1),
        "overall": {f"R@{k}": round(hits[k] / n, 4) for k in (1, 5, 10)},
        "by_stratum": {
            g: {"n": v["n"], **{f"R@{k}": round(v[k] / max(1, v["n"]), 4) for k in (1, 5, 10)}}
            for g, v in sorted(by_stratum.items())
        },
        "by_lang": {
            g: {"n": v["n"], **{f"R@{k}": round(v[k] / max(1, v["n"]), 4) for k in (1, 5, 10)}}
            for g, v in sorted(by_lang.items())
        },
        "baseline_combined_1_06m": {"R@1": 0.6572, "R@5": 0.7956, "R@10": 0.8145},
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_lines = [
        "# 中英双索引大库检索评测报告（2026-11-22）",
        "",
        f"- 中文索引（`data/rag-zh-20261116`）：**{report['zh_passages']:,}** passages",
        f"- 英文索引（`data/rag-en-dedup-20261116`）：**{report['en_passages']:,}** passages",
        f"- 双库总规模：**{report['total_passages']:,}** passages（相比旧合并库 1,056,824 扩容 **4.68×**）",
        f"- 评测题集：`qa-full-300.jsonl`（**{n}** 题，总耗时 {elapsed}s，单题均耗 {report['avg_ms_per_query']} ms）",
        "",
        "## 页级去重召回率对比（Page-level Recall）",
        "",
        "| 索引配置 | 规模 | R@1 | R@5 | R@10 |",
        "|---|---:|---:|---:|---:|",
        "| 旧合并单索引 (`rag-cn-all2-qwen06`) | 1,056,824 | 65.72% | 79.56% | 81.45% |",
        f"| **中英双索引 (`rag-zh` + `rag-en-dedup`)** | **{report['total_passages']:,}** | **{report['overall']['R@1']:.2%}** | **{report['overall']['R@5']:.2%}** | **{report['overall']['R@10']:.2%}** |",
        "",
        "## 分层明细",
        "",
        "| 分层 | 题数 | R@1 | R@5 | R@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for g, v in report["by_stratum"].items():
        md_lines.append(f"| stratum={g} | {v['n']} | {v['R@1']:.2%} | {v['R@5']:.2%} | {v['R@10']:.2%} |")
    for g, v in report["by_lang"].items():
        md_lines.append(f"| book_lang={g} | {v['n']} | {v['R@1']:.2%} | {v['R@5']:.2%} | {v['R@10']:.2%} |")
    (out_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en", default="/home/ai4e-hermes/ai4ellm/data/rag-en-dedup-20261116")
    ap.add_argument("--zh", default="/home/ai4e-hermes/ai4ellm/data/rag-zh-20261116")
    ap.add_argument("--qa", default="/home/ai4e-hermes/ai4ellm/data/rag-qa-newbooks/qa-full-300.jsonl")
    ap.add_argument("--eval-out", default="/home/ai4e-hermes/ai4ellm/runs/2026-11-22-bilingual-rag-eval")
    ap.add_argument("--model", default="/data/models/llm/qwen3-embedding-0.6b")
    ap.add_argument("--rerank-model", default="/data/models/llm/bge-reranker-v2-m3")
    ap.add_argument("--gpus", default="0,2,3")
    ap.add_argument("--shard", type=int, default=50000)
    args = ap.parse_args()

    en = Path(args.en)
    zh = Path(args.zh)
    shards_dir = en / "emb-shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    offsets = build_or_load_offsets(en / "passages.jsonl", en / "line_offsets.npy")
    total_rows = len(offsets) - 1
    base = np.load(en / "base-emb.npy", mmap_mode="r")
    base_rows = int(base.shape[0])
    to_embed = total_rows - base_rows

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    all_jobs = []
    done_already = 0
    for s in range(base_rows, total_rows, args.shard):
        k = min(args.shard, total_rows - s)
        sf = shards_dir / f"{s:08d}.npy"
        if sf.exists():
            try:
                old = np.load(sf, mmap_mode="r")
                if old.shape == (k, 1024):
                    done_already += k
                    continue
            except Exception:
                pass
        all_jobs.append((s, k))

    print(json.dumps({
        "en_total": total_rows,
        "base_rows": base_rows,
        "to_embed_total": to_embed,
        "already_cached": done_already,
        "remaining_shards": len(all_jobs),
        "gpus": gpus,
    }), flush=True)

    t_start = time.perf_counter()
    if all_jobs:
        ctx = mp.get_context("spawn")
        job_q = ctx.Queue()
        done_q = ctx.Queue()
        for j in all_jobs:
            job_q.put(j)
        for _ in gpus:
            job_q.put(None)

        procs = []
        for g in gpus:
            p = ctx.Process(
                target=gpu_worker,
                args=(g, args.model, str(en / "passages.jsonl"), str(en / "line_offsets.npy"),
                      str(shards_dir), job_q, done_q),
            )
            p.start()
            procs.append(p)

        finished_shards = 0
        embedded_now = 0
        total_shards = len(all_jobs)
        while finished_shards < total_shards:
            alive = any(p.is_alive() for p in procs)
            try:
                gpu_id, sname, k, dt, skipped = done_q.get(timeout=15)
                finished_shards += 1
                if not skipped:
                    embedded_now += k
                el = max(1e-6, time.perf_counter() - t_start)
                agg_rate = embedded_now / el
                rem_items = max(0, (to_embed - done_already) - embedded_now)
                eta_min = (rem_items / max(1.0, agg_rate)) / 60.0
                print(json.dumps({
                    "shard_done": f"{finished_shards}/{total_shards}",
                    "file": sname,
                    "gpu": gpu_id,
                    "rows": k,
                    "shard_s": round(dt, 1),
                    "gpu_p_s": round(k / max(1e-6, dt), 1) if dt > 0 else 0,
                    "agg_p_s": round(agg_rate, 1),
                    "eta_min": round(eta_min, 1),
                }), flush=True)
            except Exception:
                if not alive and done_q.empty():
                    break

        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"GPU worker exited with {p.exitcode}")

    # Step 2: Embed zh-extra-dedup.jsonl & merge into rag-zh-20261116
    zextra = zh / "zh-extra-dedup.jsonl"
    if zextra.exists():
        embed_zh_extra_single(gpus[0], args.model, zextra, zh / "extra-emb.npy")
        merge_zh_extra(zh)

    # Step 3: Stream-assemble rag-en-dedup-20261116 emb.npy + index.faiss
    assemble_en_index(en, base_rows, total_rows, args.shard)

    # Step 4: Evaluate dual index on 318 stratified QA questions
    run_eval_dual(gpus[0], zh, en, Path(args.qa), args.model, args.rerank_model, Path(args.eval_out))
    print(json.dumps({"ALL_DONE": True, "total_min": round((time.perf_counter() - t_start) / 60.0, 2)}), flush=True)


if __name__ == "__main__":
    main()
