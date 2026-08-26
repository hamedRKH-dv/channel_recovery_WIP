"""Smoke test for inference_qc package (no beamforming)."""

from __future__ import annotations

import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))

import numpy as np
import torch

from infer_iq import predict_densify_ri6, predict_recovery_ri6
from models import is_kit_checkpoint, list_models, load_checkpoint
from sampling import binary_mask, keep_indices, task_kind


def main() -> None:
    densify = list_models("densify")
    recovery = list_models("recovery")
    print("densify models:", densify)
    print("recovery models:", recovery)
    assert "branched_96" in recovery, "branched_96 checkpoint missing"
    assert "v17a" in densify, "v17a checkpoint missing"

    for name in (
        "branched_96",
        "wcbadl_rx64_best", "wcbadl_rx64_residual", "wcbadl_rx64_cascade",
        "wcbadl_rx96a_newfreeze_env", "wcbadl_rx96a_best_beam_ft",
        "wcbadl_rx96a_3ch_distill_haar3", "rx96a_3ch_branched",
        "v17a", "wcbadl_rx128_256_prodenv", "wcbadl_rx128_256_distill",
        "wcbadl_rx128_256_distill_w24",
    ):
        assert name in densify + recovery, f"{name} checkpoint missing"
        assert is_kit_checkpoint(PKG / "checkpoints" / name), f"{name} not a kit checkpoint"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in sorted(densify + recovery):
        model, cfg = load_checkpoint(PKG / "checkpoints" / name, device)
        tid = cfg["task_id"]
        keep = binary_mask(tid)
        print(f"{name}: task={tid} kind={task_kind(tid)} mask_sum={keep.sum()}")
        x = torch.randn(1, 6, int(keep.size), 64, device=device)
        k = torch.from_numpy(keep).unsqueeze(0).to(device)
        y = model(x, keep_mask=k)
        assert y.shape == x.shape, f"{name} output shape mismatch"
        # dc_mode=replace: measured channels must come back bit-exact, or the QC
        # comparison is scoring the network on data it was handed.
        kept = torch.from_numpy(keep).to(device).bool()
        assert torch.equal(y[:, :, kept], x[:, :, kept]), f"{name} altered measured channels"
        ri = x[0].cpu().numpy()
        if task_kind(tid) == "recovery":
            pred = predict_recovery_ri6(model, ri, keep, device)
            assert pred.shape == ri.shape, name
            assert np.allclose(pred[:, keep.astype(bool)], ri[:, keep.astype(bool)], atol=1e-5), name
        else:
            idx = keep_indices(tid)
            packed = ri[:, idx, :]
            pred = predict_densify_ri6(model, packed, keep, idx, device)
            assert pred.shape == ri.shape, name
            assert np.allclose(pred[:, keep.astype(bool)], packed, atol=1e-5), name
        model.to("cpu")
    print("OK smoke test passed")


if __name__ == "__main__":
    main()
