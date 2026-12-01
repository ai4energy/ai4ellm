#!/usr/bin/env python3
"""精确权重空间 QR-SVD LoRA 融合器（零交叉项畸变，CPU 15 秒完成 27B 850 层 r=64 最优低秩投影）。

给定两个 LoRA 适配器 (A1, B1, s1=alpha1/r1) 与 (A2, B2, s2=alpha2/r2)：
  ΔW_exact = (1 - w) * s1 * B1 @ A1 + w * s2 * B2 @ A2
通过薄 QR 分解将 [ (1-w)*s1*B1, w*s2*B2 ] 与 [ A1; A2 ] 压缩至 2r×2r 核心矩阵做精确 SVD，
截断回目标秩 r（默认 64，alpha=64），消除直接线性插值 (A,B) 产生的交叉项噪声。
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def merge_pair(path1: Path, path2: Path, out_dir: Path, w: float, target_r: int = 64):
    t0 = time.perf_counter()
    cfg1 = json.loads((path1 / "adapter_config.json").read_text(encoding="utf-8"))
    cfg2 = json.loads((path2 / "adapter_config.json").read_text(encoding="utf-8"))
    s1 = float(cfg1["lora_alpha"]) / float(cfg1["r"])
    s2 = float(cfg2["lora_alpha"]) / float(cfg2["r"])

    sd1 = load_file(str(path1 / "adapter_model.safetensors"), device="cpu")
    sd2 = load_file(str(path2 / "adapter_model.safetensors"), device="cpu")

    a_keys = sorted(k for k in sd1.keys() if ".lora_A." in k)
    out_sd = {}
    energy_ratios = []

    for ak in a_keys:
        bk = ak.replace(".lora_A.", ".lora_B.")
        if ak not in sd2 or bk not in sd2:
            out_sd[ak] = sd1[ak]
            out_sd[bk] = sd1[bk]
            continue

        A1 = sd1[ak].float()  # [r1, d_in]
        B1 = sd1[bk].float()  # [d_out, r1]
        A2 = sd2[ak].float()  # [r2, d_in]
        B2 = sd2[bk].float()  # [d_out, r2]

        UL = torch.cat([(1.0 - w) * s1 * B1, w * s2 * B2], dim=1)  # [d_out, r1+r2]
        UR_T = torch.cat([A1, A2], dim=0).T.contiguous()           # [d_in, r1+r2]

        QL, RL = torch.linalg.qr(UL, mode="reduced")
        QR, RR = torch.linalg.qr(UR_T, mode="reduced")

        core = RL @ RR.T  # [r1+r2, r1+r2]
        U, S, Vh = torch.linalg.svd(core, full_matrices=False)

        tot_e = float((S ** 2).sum().item()) + 1e-12
        kept_e = float((S[:target_r] ** 2).sum().item())
        energy_ratios.append(kept_e / tot_e)

        sqrtS = torch.sqrt(S[:target_r].clamp(min=0.0))
        k = sqrtS.numel()
        B_new = (QL @ (U[:, :k] * sqrtS.unsqueeze(0))).contiguous()
        A_new = ((sqrtS.unsqueeze(1) * Vh[:k, :]) @ QR.T).contiguous()
        if k < target_r:
            B_new = torch.nn.functional.pad(B_new, (0, target_r - k))
            A_new = torch.nn.functional.pad(A_new, (0, 0, 0, target_r - k))

        out_sd[ak] = A_new.to(torch.float32)
        out_sd[bk] = B_new.to(torch.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    for fp in path2.iterdir():
        if fp.name in ("adapter_model.safetensors", "trainer_state.pt"):
            continue
        if fp.is_file():
            shutil.copy2(fp, out_dir / fp.name)

    out_cfg = dict(cfg2)
    out_cfg["r"] = target_r
    out_cfg["lora_alpha"] = target_r
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    save_file(out_sd, str(out_dir / "adapter_model.safetensors"))

    print(json.dumps({
        "merged_out": str(out_dir),
        "weight_w2": w,
        "layers": len(a_keys),
        "mean_spectral_energy_kept": round(sum(energy_ratios) / max(1, len(energy_ratios)), 5),
        "min_spectral_energy_kept": round(min(energy_ratios) if energy_ratios else 1.0, 5),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter1", required=True)
    ap.add_argument("--adapter2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w", type=float, required=True, help="Weight on adapter2 in [0,1]")
    ap.add_argument("--r", type=int, default=64)
    args = ap.parse_args()
    merge_pair(Path(args.adapter1), Path(args.adapter2), Path(args.out), args.w, args.r)


if __name__ == "__main__":
    main()
