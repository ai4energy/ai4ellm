#!/usr/bin/env python3
"""流式合并 v7 LoRA r=64 (qwen38-v7-soup-r64 / qwen38-v7-hybridsoup22-r64) 至 Qwen3.8-27B-bf16，
并同步生成与官方 Qwen3.8-27B-AWQ-INT4 100% 同构的 compressed-tensors group_size=32 W4A16 INT4 权重。

显存保护与断点续跑：
- 主权重全程驻留 CPU，仅按 chunk_rows=1024 将单块切片送入 GPU 3 搜索 MSE 最优量化参数（峰值 PyTorch 显存 < 0.35 GiB，总显存 <= 1.0 GiB，远低于 2.5 GiB 上限）；
- 若外部共享进程瞬时占满 GPU 3 触发 OOM，单切片无缝回退 CPU 计算而不中断；
- 支持 `--resume` 校验复用已完成分片并精确统计全量 399 层量化 MSE / RMSE / SQNR。
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from compressed_tensors.compressors.pack_quantized import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationConfig
from compressed_tensors.quantization.lifecycle.forward import dequantize, quantize
from compressed_tensors.quantization.utils import calculate_qparams


@torch.no_grad()
def _quantize_chunk_on_device(
    wc_src: torch.Tensor,
    qargs: QuantizationArgs,
    grid_steps: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    wc = wc_src.to(device=dev, dtype=torch.float32).contiguous()
    Mc, K = wc.shape
    gs = qargs.group_size
    G = K // gs
    sq_w = float((wc * wc).sum().item())

    wg = wc.view(Mc, G, gs)
    w_min0 = wg.amin(dim=-1)
    w_max0 = wg.amax(dim=-1)

    best_err = torch.full((Mc, G), float("inf"), dtype=torch.float32, device=dev)
    best_scale = None
    best_zp = None

    for i in range(grid_steps + 1):
        p = 0.80 + 0.20 * (i / grid_steps)
        s, zp = calculate_qparams(w_min0 * p, w_max0 * p, qargs)
        s_bf16 = s.to(torch.bfloat16)
        wq = quantize(wc, s_bf16, zp, qargs, dtype=torch.int8)
        wdq = dequantize(wq, s_bf16, zp, qargs, dtype=torch.float32)
        err = ((wdq - wc).view(Mc, G, gs) ** 2).mean(dim=-1)
        mask = err < best_err
        best_err = torch.where(mask, err, best_err)
        if best_scale is None:
            best_scale = s_bf16
            best_zp = zp
        else:
            best_scale = torch.where(mask, s_bf16, best_scale)
            best_zp = torch.where(mask, zp, best_zp)
        del wq, wdq, err, mask, s, zp, s_bf16

    sq_err = float(best_err.sum().item()) * float(gs)
    s_cpu = best_scale.cpu()
    zp_cpu = best_zp.cpu()
    del wc, wg, w_min0, w_max0, best_err, best_scale, best_zp
    return s_cpu, zp_cpu, sq_err, sq_w


@torch.no_grad()
def mse_group32_qparams_chunked(
    w_cpu_fp32: torch.Tensor,
    qargs: QuantizationArgs,
    device: torch.device,
    grid_steps: int = 16,
    chunk_rows: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """主张量驻留 CPU，按 chunk_rows 送入 GPU 搜索每个 group (size=32) 的 MSE 最优 (scale, zero_point)。"""
    M, _ = w_cpu_fp32.shape
    out_scales = []
    out_zps = []
    total_sq_err = 0.0
    total_sq_w = 0.0

    for r0 in range(0, M, chunk_rows):
        r1 = min(M, r0 + chunk_rows)
        wc_slice = w_cpu_fp32[r0:r1]
        try:
            s_c, zp_c, sq_e, sq_w = _quantize_chunk_on_device(wc_slice, qargs, grid_steps, device)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            s_c, zp_c, sq_e, sq_w = _quantize_chunk_on_device(wc_slice, qargs, grid_steps, torch.device("cpu"))
        out_scales.append(s_c)
        out_zps.append(zp_c)
        total_sq_err += sq_e
        total_sq_w += sq_w

    full_scale = torch.cat(out_scales, dim=0) if len(out_scales) > 1 else out_scales[0]
    full_zp = torch.cat(out_zps, dim=0) if len(out_zps) > 1 else out_zps[0]
    del out_scales, out_zps
    return full_scale, full_zp, total_sq_err, total_sq_w


@torch.no_grad()
def merge_lora_chunked(
    t_cpu_bf16: torch.Tensor,
    A_cpu: torch.Tensor,
    B_cpu: torch.Tensor,
    lora_scale: float,
    device: torch.device,
    chunk_rows: int = 2048,
) -> torch.Tensor:
    """按行分块在 GPU（OOM 时回退 CPU）上执行 fp32 W + alpha/r * B @ A，返回 CPU fp32 张量。"""
    M, K = t_cpu_bf16.shape
    out_fp32 = torch.empty((M, K), dtype=torch.float32, device="cpu")
    try:
        A_d = A_cpu.to(device=device, dtype=torch.float32)
        for r0 in range(0, M, chunk_rows):
            r1 = min(M, r0 + chunk_rows)
            wc = t_cpu_bf16[r0:r1].to(device=device, dtype=torch.float32)
            Bc = B_cpu[r0:r1].to(device=device, dtype=torch.float32)
            wc.addmm_(Bc, A_d, alpha=lora_scale)
            out_fp32[r0:r1].copy_(wc.cpu())
            del wc, Bc
        del A_d
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        out_fp32.copy_(t_cpu_bf16.to(torch.float32))
        out_fp32.addmm_(B_cpu.to(torch.float32), A_cpu.to(torch.float32), alpha=lora_scale)
    return out_fp32


def ensure_group_readable(path: Path):
    """确保目录 0775、文件 0664（g+rX）。"""
    if path.is_dir():
        os.chmod(path, 0o775)
        for root, dirs, files in os.walk(path):
            for d in dirs:
                os.chmod(Path(root) / d, 0o775)
            for fn in files:
                os.chmod(Path(root) / fn, 0o664)
    elif path.is_file():
        os.chmod(path, 0o664)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bf16", default="/data/models/llm/Qwen3.8-27B-bf16")
    ap.add_argument("--ref-awq", default="/data/models/llm/Qwen3.8-27B-AWQ-INT4")
    ap.add_argument("--lora", default="/data/models/llm/qwen38-v7-soup-r64")
    ap.add_argument("--out-bf16", default="/data/models/llm/Qwen3.8-27B-v7-merged-bf16")
    ap.add_argument("--out-awq", default="/data/models/llm/Qwen3.8-27B-v7-AWQ-INT4")
    ap.add_argument("--grid-steps", type=int, default=16)
    ap.add_argument("--chunk-rows", type=int, default=1024)
    ap.add_argument("--resume", action="store_true",
                    help="复用并精确核验已完成分片，仅续跑缺失分片")
    ap.add_argument("--from-merged", action="store_true",
                    help="直接从已合并完成的 --out-bf16 读取并仅输出 --out-awq")
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA device required (run with CUDA_VISIBLE_DEVICES=3)"
    device = torch.device("cuda:0")
    total_vram_bytes = torch.cuda.get_device_properties(device).total_memory
    max_cap_bytes = int(2.2 * (1024 ** 3))
    if total_vram_bytes > max_cap_bytes:
        torch.cuda.set_per_process_memory_fraction(min(0.95, max_cap_bytes / total_vram_bytes), device=device)

    base_dir = Path(args.out_bf16 if args.from_merged else args.base_bf16)
    ref_awq_dir = Path(args.ref_awq)
    lora_dir = Path(args.lora).resolve()
    out_bf16 = Path(args.out_bf16)
    out_awq = Path(args.out_awq)

    out_bf16.mkdir(parents=True, exist_ok=True)
    if out_awq.exists() and not args.resume:
        for old_f in out_awq.glob("*.safetensors"):
            old_f.unlink(missing_ok=True)
    out_awq.mkdir(parents=True, exist_ok=True)

    lora_map = {}
    lora_scale = 1.0
    lora_sd = {}
    if not args.from_merged:
        lcfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
        lora_scale = float(lcfg["lora_alpha"]) / float(lcfg["r"])
        lora_sd = load_file(str(lora_dir / "adapter_model.safetensors"), device="cpu")
        for k in lora_sd:
            if ".lora_A." in k:
                bk = k.replace(".lora_A.", ".lora_B.")
                core = k.split(".lora_A.")[0]
                if core.startswith("base_model.model.model.language_model."):
                    target_w = "model.language_model." + core[len("base_model.model.model.language_model."):] + ".weight"
                elif core.startswith("base_model.model.model."):
                    target_w = "model.language_model." + core[len("base_model.model.model."):] + ".weight"
                elif core.startswith("base_model.model."):
                    target_w = core[len("base_model.model."):] + ".weight"
                else:
                    target_w = core + ".weight"
                lora_map[target_w] = (k, bk)

    ref_cfg = json.loads((ref_awq_dir / "config.json").read_text(encoding="utf-8"))
    ref_idx = json.loads((ref_awq_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    quant_modules = {k[:-len(".weight_packed")] for k in ref_idx if k.endswith(".weight_packed")}
    qcfg = QuantizationConfig.model_validate(ref_cfg["quantization_config"])
    scheme = qcfg.config_groups["group_0"]
    qargs = scheme.weights

    print(json.dumps({
        "resume": args.resume,
        "from_merged": args.from_merged,
        "lora_resolved": str(lora_dir),
        "lora_pairs": len(lora_map),
        "lora_scale": lora_scale,
        "ref_quant_modules": len(quant_modules),
        "group_size": qargs.group_size,
        "num_bits": qargs.num_bits,
    }), flush=True)

    if not args.from_merged:
        for fp in base_dir.iterdir():
            if fp.is_file() and not fp.name.endswith(".safetensors") and fp.name != "model.safetensors.index.json":
                shutil.copy2(fp, out_bf16 / fp.name)
    for fp in ref_awq_dir.iterdir():
        if fp.is_file() and not fp.name.endswith(".safetensors") and fp.name != "model.safetensors.index.json":
            shutil.copy2(fp, out_awq / fp.name)

    bf16_idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = sorted(set(bf16_idx["weight_map"].values()))

    merged_count = 0
    quant_count = 0
    awq_weight_map = {}
    awq_total_bytes = 0
    bf16_total_bytes = 0

    global_sq_err = 0.0
    global_sq_w = 0.0
    global_quant_elems = 0
    layer_mses = []

    for s_i, shard_name in enumerate(shards, 1):
        ts = time.perf_counter()
        bf16_shard_path = out_bf16 / shard_name
        awq_shard_path = out_awq / shard_name

        # Resume path: verify existing shard & compute exact MSE from saved bf16 + awq tensors
        if args.resume and bf16_shard_path.exists() and awq_shard_path.exists():
            expected_base_keys = [k for k, sh in bf16_idx["weight_map"].items() if sh == shard_name]
            with safe_open(str(bf16_shard_path), framework="pt", device="cpu") as fb, \
                 safe_open(str(awq_shard_path), framework="pt", device="cpu") as fa:
                fb_keys = set(fb.keys())
                fa_keys = set(fa.keys())
                if fb_keys == set(expected_base_keys):
                    for k in expected_base_keys:
                        tb = fb.get_tensor(k)
                        bf16_total_bytes += tb.numel() * tb.element_size()
                        if not args.from_merged and k in lora_map:
                            merged_count += 1
                        mod_prefix = k[:-len(".weight")] if k.endswith(".weight") else None
                        if mod_prefix and mod_prefix in quant_modules:
                            sub_dict = {}
                            for sub_s in ("weight_packed", "weight_scale", "weight_zero_point", "weight_shape"):
                                fk = f"{mod_prefix}.{sub_s}"
                                assert fk in fa_keys, f"Missing {fk} in {awq_shard_path}"
                                tv = fa.get_tensor(fk)
                                sub_dict[sub_s] = tv
                                awq_weight_map[fk] = shard_name
                                awq_total_bytes += tv.numel() * tv.element_size()
                            w_decomp = PackedQuantizationCompressor.decompress(sub_dict, scheme)["weight"].to(torch.float32)
                            w_ref = tb.to(torch.float32)
                            sq_w = float((w_ref * w_ref).sum().item())
                            diff = w_decomp - w_ref
                            sq_err = float((diff * diff).sum().item())
                            n_el = w_ref.numel()
                            global_sq_err += sq_err
                            global_sq_w += sq_w
                            global_quant_elems += n_el
                            layer_mses.append(sq_err / max(1, n_el))
                            quant_count += 1
                            del w_decomp, w_ref, diff, sub_dict
                        else:
                            assert k in fa_keys, f"Missing {k} in {awq_shard_path}"
                            tv = fa.get_tensor(k)
                            awq_weight_map[k] = shard_name
                            awq_total_bytes += tv.numel() * tv.element_size()
                    print(json.dumps({
                        "shard": f"{s_i}/{len(shards)}",
                        "resumed_verified": True,
                        "merged_so_far": merged_count,
                        "quantized_so_far": quant_count,
                        "shard_s": round(time.perf_counter() - ts, 1),
                    }), flush=True)
                    continue

        bf16_tensors = {}
        awq_tensors = {}

        with safe_open(str(base_dir / shard_name), framework="pt", device="cpu") as f:
            for k in f.keys():
                t_cpu = f.get_tensor(k)
                if not args.from_merged and k in lora_map:
                    ak, bk = lora_map[k]
                    w_fp32_cpu = merge_lora_chunked(
                        t_cpu, lora_sd[ak], lora_sd[bk], lora_scale, device, chunk_rows=2048
                    )
                    merged_count += 1
                    w_bf16_cpu = w_fp32_cpu.to(torch.bfloat16)
                else:
                    w_fp32_cpu = None
                    w_bf16_cpu = t_cpu

                if not args.from_merged:
                    bf16_tensors[k] = w_bf16_cpu
                    bf16_total_bytes += w_bf16_cpu.numel() * w_bf16_cpu.element_size()

                mod_prefix = k[:-len(".weight")] if k.endswith(".weight") else None
                if mod_prefix and mod_prefix in quant_modules:
                    if w_fp32_cpu is None:
                        w_fp32_cpu = w_bf16_cpu.to(torch.float32)
                    b_scale, b_zp, sq_err, sq_w = mse_group32_qparams_chunked(
                        w_fp32_cpu, qargs, device=device, grid_steps=args.grid_steps, chunk_rows=args.chunk_rows
                    )
                    n_el = w_fp32_cpu.numel()
                    global_sq_err += sq_err
                    global_sq_w += sq_w
                    global_quant_elems += n_el
                    layer_mses.append(sq_err / max(1, n_el))
                    del w_fp32_cpu
                    w_fp32_cpu = None

                    comp = PackedQuantizationCompressor.compress(
                        {
                            "weight": w_bf16_cpu,
                            "weight_scale": b_scale,
                            "weight_zero_point": b_zp,
                        },
                        scheme,
                    )
                    for sub_k, sub_v in comp.items():
                        full_k = f"{mod_prefix}.{sub_k}"
                        t_save = sub_v.cpu().contiguous()
                        awq_tensors[full_k] = t_save
                        awq_weight_map[full_k] = shard_name
                        awq_total_bytes += t_save.numel() * t_save.element_size()
                    del comp, b_scale, b_zp
                    quant_count += 1
                else:
                    if w_fp32_cpu is not None:
                        del w_fp32_cpu
                        w_fp32_cpu = None
                    t_save = w_bf16_cpu.contiguous()
                    awq_tensors[k] = t_save
                    awq_weight_map[k] = shard_name
                    awq_total_bytes += t_save.numel() * t_save.element_size()

        torch.cuda.empty_cache()

        if not args.from_merged:
            save_file(bf16_tensors, str(bf16_shard_path))
        save_file(awq_tensors, str(awq_shard_path))
        del bf16_tensors, awq_tensors

        alloc_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        resv_gib = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        print(json.dumps({
            "shard": f"{s_i}/{len(shards)}",
            "merged_so_far": merged_count,
            "quantized_so_far": quant_count,
            "max_alloc_gib": round(alloc_gib, 3),
            "max_reserved_gib": round(resv_gib, 3),
            "shard_s": round(time.perf_counter() - ts, 1),
        }), flush=True)

    if not args.from_merged:
        shutil.copy2(base_dir / "model.safetensors.index.json", out_bf16 / "model.safetensors.index.json")
        assert merged_count == len(lora_map), f"Merged {merged_count} != expected LoRA pairs {len(lora_map)}!"

    (out_awq / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": awq_total_bytes}, "weight_map": awq_weight_map}, indent=2),
        encoding="utf-8",
    )

    assert quant_count == len(quant_modules), f"Quantized {quant_count} != expected {len(quant_modules)}!"
    assert set(awq_weight_map.keys()) == set(ref_idx.keys()), (
        f"Key set mismatch! diff={set(awq_weight_map.keys()) ^ set(ref_idx.keys())}"
    )

    ensure_group_readable(out_bf16)
    ensure_group_readable(out_awq)

    layer_mses_sorted = sorted(layer_mses)
    global_mse = global_sq_err / max(1, global_quant_elems)
    global_rmse = global_mse ** 0.5
    rel_frob_err = (global_sq_err / max(1e-30, global_sq_w)) ** 0.5
    median_mse = layer_mses_sorted[len(layer_mses_sorted) // 2] if layer_mses_sorted else 0.0
    p95_mse = layer_mses_sorted[int(0.95 * (len(layer_mses_sorted) - 1))] if layer_mses_sorted else 0.0
    max_mse = layer_mses_sorted[-1] if layer_mses_sorted else 0.0
    snr_db = -10.0 * (torch.tensor(global_sq_err / max(1e-30, global_sq_w)).log10().item())

    stats = {
        "done": True,
        "lora_source": str(lora_dir),
        "merged_lora_layers": merged_count,
        "quantized_linear_layers": quant_count,
        "exact_key_set_match": True,
        "bf16_size_bytes": bf16_total_bytes,
        "bf16_size_gb": round(bf16_total_bytes / 1e9, 3),
        "awq_size_bytes": awq_total_bytes,
        "awq_size_gb": round(awq_total_bytes / 1e9, 3),
        "quant_mse_stats": {
            "total_quantized_params": global_quant_elems,
            "global_mse": global_mse,
            "global_rmse": global_rmse,
            "relative_frobenius_error": rel_frob_err,
            "sqnr_db": round(snr_db, 2),
            "layer_mse_min": layer_mses_sorted[0] if layer_mses_sorted else 0.0,
            "layer_mse_median": median_mse,
            "layer_mse_p95": p95_mse,
            "layer_mse_max": max_mse,
        },
        "peak_vram_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
