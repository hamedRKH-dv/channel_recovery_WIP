"""
Regression tests for chanrec. Runs under pytest, or standalone:

    python tests/test_chanrec.py

Every assertion here corresponds to a bug that was actually found and fixed while validating
the design, so a failure is a real regression rather than a style preference.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from chanrec import (ArrayGeometry, ChannelPixelShuffle1D, ChannelRecoveryLoss, Config,
                     DifferentiableDASBeamformer, HardwareConstrainedMaskLayer, LossConfig,
                     MaskConfig, NetConfig, PlaneWaveScattererSimulator,
                     ReceiverChannelRecoveryNet, channel_coherence, channel_correlation,
                     envelope, evaluate,
                     export_hardware_layout, fixed_mask, linear_interp_fill,
                     nearest_neighbor_fill, log_envelope,
                     mask_report, masked_nmse, phase_rmse, rf_to_iq, rotate_iq,
                     rotation_planes, spatial_bandwidth_report, ssim)
from chanrec.beamformer import BeamformerConfig
from chanrec.metrics import lesion_gcnr, point_target_fwhm
from chanrec.signal import fold_angles

GEOM = ArrayGeometry(num_time_samples=128)
SIM = PlaneWaveScattererSimulator(GEOM)
BF = DifferentiableDASBeamformer(GEOM, BeamformerConfig(num_depths=64))


# ------------------------------------------------------------------ analytic signal

def test_hilbert_preserves_real_part():
    t = torch.arange(256, dtype=torch.float32) / 40e6
    rf = torch.cos(2 * math.pi * 5e6 * t).view(1, 1, 256, 1).expand(1, 1, 256, 4).contiguous()
    iq = rf_to_iq(rf)
    assert torch.allclose(iq[:, 0], rf[:, 0], atol=1e-5)
    env = envelope(iq)[0, 40:200]
    assert float(env.std() / env.mean()) < 0.02, "envelope of a pure tone must be flat"


# ------------------------------------------------------------------ mask constraints

def test_mask_respects_per_group_budget():
    for mode, active in [("block", 96), ("afe", 96), ("global", 96), ("block", 64)]:
        cfg = MaskConfig(mode=mode, active_channels=active)
        layer = HardwareConstrainedMaskLayer(cfg)
        sparse, mask = layer(torch.randn(2, 2, 32, 128))
        assert int(mask.sum()) == active
        per_group = mask.view(-1, cfg.group_size).sum(-1)
        assert bool((per_group == cfg.active_per_group).all())
        assert float(sparse[..., mask.view(-1) == 0].abs().max()) == 0.0


def test_block_mode_bounds_gap_and_balances_afe():
    cfg = MaskConfig(mode="block", active_channels=96)
    rep = mask_report(HardwareConstrainedMaskLayer(cfg).hard_mask(), cfg)
    assert rep["longest_off_run"] <= 2
    assert len(set(rep["per_afe_group"])) == 1, "AFE load must be balanced"


def test_pinned_channels_are_honoured():
    cfg = MaskConfig(always_on=(64, 65), always_off=(0,))
    m = HardwareConstrainedMaskLayer(cfg).hard_mask().view(-1)
    assert m[64] == 1 and m[65] == 1 and m[0] == 0


def test_invalid_mask_configs_are_rejected():
    for bad in [MaskConfig(active_channels=97),                 # not divisible by groups
                MaskConfig(always_on=(0,), always_off=(0,)),    # contradictory
                MaskConfig(mode="nonsense")]:
        try:
            bad.validate()
        except (ValueError, KeyError):
            continue
        raise AssertionError(f"expected {bad} to be rejected")


# ------------------------------------------------------------------ STE gradients

def test_ste_scores_disabled_channels():
    layer = HardwareConstrainedMaskLayer(MaskConfig())
    gt = torch.randn(2, 2, 64, 128)
    sparse, msk = layer(gt)
    # The loss must compare against the unmasked target. ||sparse||^2 alone has gradient
    # 2*m*gt^2, identically 0 on the disabled channels, so the layout would only ever get
    # feedback about channels it already acquires.
    F.mse_loss(sparse, gt).backward()
    g = layer.mask_weights.grad.view(-1)
    off = msk.view(-1) == 0
    assert float(g[off].abs().min()) > 0
    assert float(g[~off].abs().max()) == 0.0


def test_grad_normalisation_removes_batch_time_scaling():
    gt = torch.randn(2, 2, 64, 128)
    grads = []
    for normalize in (True, False):
        layer = HardwareConstrainedMaskLayer(MaskConfig(normalize_grad=normalize))
        s, _ = layer(gt)
        F.mse_loss(s, gt).backward()
        grads.append(float(layer.mask_weights.grad.abs().mean()))
    assert grads[1] / grads[0] > 100, "un-normalised gradient should scale with B*2*T"


def test_layout_gradient_is_dense_end_to_end():
    model = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=12))
    gt = torch.randn(2, 2, 128, 128)
    pred, _, _ = model(gt)
    F.mse_loss(pred, gt).backward()
    g = model.mask_layer.mask_weights.grad.view(-1)
    assert int((g != 0).sum()) == 128


# ------------------------------------------------------------------ pixel shuffle / model

def test_channel_pixel_shuffle_interleaving():
    r, c, w = 4, 2, 32
    x = torch.arange(c * r * w, dtype=torch.float32).view(1, c * r, 1, w)
    y = ChannelPixelShuffle1D(r)(x)
    ref = torch.stack([x[0, ci * r + j, 0] for ci in range(c) for j in range(r)])
    ref = ref.view(c, r, w).permute(0, 2, 1).reshape(c, w * r)
    assert torch.equal(y[0, :, 0], ref)
    assert tuple(ChannelPixelShuffle1D(4)(torch.randn(1, 8, 16, 32)).shape) == (1, 2, 16, 128)


def test_encoder_tracks_align_with_shuffle_blocks():
    probe = torch.nn.Sequential(
        torch.nn.Conv2d(1, 1, (3, 4), stride=(1, 2), padding=(1, 1), bias=False),
        torch.nn.Conv2d(1, 1, (3, 4), stride=(1, 2), padding=(1, 1), bias=False),
    )
    for p in probe.parameters():
        torch.nn.init.constant_(p, 1.0)
    imp = torch.zeros(1, 1, 1, 128, requires_grad=True)
    track = 7
    probe(imp)[0, 0, 0, track].backward()
    centre = float(torch.nonzero(imp.grad[0, 0, 0]).flatten().float().mean())
    assert abs(centre - (4 * track + 1.5)) < 0.01


def test_data_consistency_preserves_measured_channels():
    model = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=12))
    gt = torch.randn(2, 2, 128, 128)
    pred, mask, _ = model(gt)
    assert tuple(pred.shape) == (2, 2, 128, 128)
    keep = mask.view(-1) > 0
    assert torch.equal(pred[..., keep], gt[..., keep])
    assert float(pred[..., ~keep].abs().max()) > 0


def test_literal_blueprint_variant_runs():
    model = ReceiverChannelRecoveryNet(MaskConfig(),
                                       NetConfig(width=12, direct_shuffle_output=True))
    assert tuple(model(torch.randn(2, 2, 128, 128))[0].shape) == (2, 2, 128, 128)


# ------------------------------------------------------------------ beamformer

def test_beamformer_shapes_and_gradient():
    frame = SIM.batch(1, num_speckle=40).requires_grad_(True)
    beam = BF(frame)
    assert tuple(beam.shape) == (1, 2, 64, 128)
    log_envelope(beam).mean().backward()
    assert frame.grad is not None and float(frame.grad.abs().sum()) > 0


def test_point_target_focuses():
    frame = SIM.batch(1, num_speckle=40)
    img = log_envelope(BF(frame), 50.0)[0]
    assert float(img.max()) > float(img.mean()) + 0.3


def test_lateral_fwhm_near_diffraction_limit():
    z = float(GEOM.max_depth) * 0.5
    single = SIM._accumulate(torch.tensor([0.0]), torch.tensor([z]), torch.tensor([1.0]))
    point = torch.stack([single.real, single.imag], dim=0).unsqueeze(0)
    fwhm = point_target_fwhm(BF(point), BF, z)
    limit = GEOM.wavelength * BF.f_number
    assert math.isfinite(fwhm) and fwhm < 3 * limit


# ------------------------------------------------------------------ losses and metrics

def test_losses_are_finite_and_zero_at_optimum():
    model = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=12))
    crit = ChannelRecoveryLoss(LossConfig(), BF)
    gt = SIM.batch(2, num_speckle=60)
    pred, mask, _ = model(gt)
    _, terms = crit(pred, gt, mask)
    assert all(math.isfinite(v) for v in terms.values())
    perfect, _ = crit(gt, gt, mask)
    assert float(perfect) < 1e-6


def test_gradients_stay_finite_over_several_steps():
    """The SLSC floor used to sit outside the sqrt, giving NaN gradients within a few steps."""
    model = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=12))
    crit = ChannelRecoveryLoss(LossConfig(), BF)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gt = SIM.batch(2, num_speckle=60)
    first = None
    for _ in range(8):
        pred, mask, _ = model(gt)
        loss, _ = crit(pred, gt, mask)
        first = float(loss) if first is None else first
        opt.zero_grad(set_to_none=True)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters()
                   if p.grad is not None)
        opt.step()
    assert float(loss) < first


def test_ssim_and_correlation_bounds():
    gt = SIM.batch(2, num_speckle=60)
    mask = fixed_mask(MaskConfig(), "uniform")
    assert abs(float(ssim(gt[:, :1, :64], gt[:, :1, :64])) - 1.0) < 1e-4
    # A [1,N] weight summed against a [B,N] numerator used to inflate this past 1.
    for b in (1, 2):
        assert float(channel_correlation(gt[:b], gt[:b], mask)) <= 1.0 + 1e-5
    assert abs(float(channel_correlation(gt, gt, mask)) - 1.0) < 1e-4


def test_phase_metric_flags_dead_predictions():
    """Zero-filling scores 0.0 rad because angle(0*conj(z)) is 0; valid_frac must expose it."""
    gt = SIM.batch(1, num_speckle=60)
    mask = fixed_mask(MaskConfig(), "uniform")
    sparse = gt * mask.view(1, 1, 1, -1)
    _, valid = phase_rmse(sparse, gt, mask)
    assert float(valid) < 0.05


def test_gcnr_separates_lesion_from_speckle():
    lz, lr = float(GEOM.max_depth) * 0.45, 4e-3
    frame = SIM.batch(1, num_speckle=900, bright_targets=False, lesion=(0.0, lz, lr))
    img = log_envelope(BF(frame))[0]
    assert lesion_gcnr(img, BF.x_axis, BF.z_axis, (0.0, lz, lr)) > 0.3


def test_evaluate_returns_finite_metrics():
    model = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=12))
    gt = SIM.batch(2, num_speckle=60)
    pred, mask, _ = model(gt)
    m = evaluate(pred, gt, mask, BF)
    assert all(math.isfinite(v) for v in m.values())


# ------------------------------------------------------------------ feasibility & baselines

def test_feasibility_gate_discriminates():
    cfg96 = MaskConfig(active_channels=96)
    good = ArrayGeometry(num_time_samples=256, f0=1.5e6)
    bad = ArrayGeometry(num_time_samples=256, f0=2.5e6)
    r_good = spatial_bandwidth_report(PlaneWaveScattererSimulator(good).batch(2,
                                      num_speckle=300), good, cfg96, verbose=False)
    r_bad = spatial_bandwidth_report(PlaneWaveScattererSimulator(bad).batch(2,
                                     num_speckle=300), bad, cfg96, verbose=False)
    assert r_good["feasible"] and not r_bad["feasible"]
    assert r_bad["occupancy"] > r_good["occupancy"]


def test_linear_interp_beats_zero_fill_when_well_sampled():
    gt = SIM.batch(2, num_speckle=300)
    mask = fixed_mask(MaskConfig(), "uniform")
    sparse = gt * mask.view(1, 1, 1, -1)
    w = 1 - mask.view(1, 1, 1, -1)
    interp = linear_interp_fill(sparse, mask)
    nn = nearest_neighbor_fill(sparse, mask)
    assert torch.allclose(interp[..., mask.view(-1) > 0], gt[..., mask.view(-1) > 0],
                          atol=1e-6)
    assert torch.allclose(nn[..., mask.view(-1) > 0], gt[..., mask.view(-1) > 0], atol=1e-6)
    zero_nmse = float(masked_nmse(sparse, gt, w))
    assert float(masked_nmse(interp, gt, w)) < zero_nmse
    assert float(masked_nmse(nn, gt, w)) < zero_nmse


def test_nearest_neighbor_is_honest_on_real_freeze():
    """On Immersion UT, lininterp is often worse than zero; NN must still be a valid fill."""
    root = Path(__file__).resolve().parent.parent / "data" / "deep-interpolation" / "v0.1"
    if not (root / "processed" / "base_128").is_dir():
        print("  [SKIP] test_nearest_neighbor_is_honest_on_real_freeze (freeze not on disk)")
        return
    from chanrec.deep_interp import (DeepInterpDataset, keep_idx_for_task,
                                     mask_from_keep_idx)

    ds = DeepInterpDataset(root, split="val", sources=("lab", "run"), max_frames=8, seed=0)
    gt = torch.stack([ds[i]["iq"] for i in range(min(8, len(ds)))])
    mask = mask_from_keep_idx(keep_idx_for_task("rx96a_to_128"))
    sparse = gt * mask.view(1, 1, 1, -1)
    w = 1.0 - mask.view(1, 1, 1, -1)
    zero = float(masked_nmse(sparse, gt, w))
    lin = float(masked_nmse(linear_interp_fill(sparse, mask), gt, w))
    nn = float(masked_nmse(nearest_neighbor_fill(sparse, mask), gt, w))
    assert abs(zero - 1.0) < 1e-5
    assert math.isfinite(nn)
    assert lin >= 1.0 - 1e-3, "expected lininterp NMSE_missing >= ~1 on this freeze"


def test_zero_fill_scores_exactly_one():
    gt = SIM.batch(1, num_speckle=100)
    mask = fixed_mask(MaskConfig(), "uniform")
    sparse = gt * mask.view(1, 1, 1, -1)
    w = 1 - mask.view(1, 1, 1, -1)
    assert abs(float(masked_nmse(sparse, gt, w)) - 1.0) < 1e-5


# ------------------------------------------------------------------ config

def test_config_roundtrip_and_overrides(tmp_path=None):
    root = Path(__file__).resolve().parent.parent
    cfg = Config.load(root / "configs" / "synthetic" / "ch96.yaml")
    cfg.validate()
    assert cfg.mask.active_channels == 96
    assert cfg.geometry.f0 == 1.5e6            # from the experiment file
    assert cfg.beamformer.f_number == 1.5      # inherited via _base_

    cfg2 = cfg.apply_overrides(["optim.max_steps=7", "net.dilations=[1,2]",
                                "runtime.compile=true", "mask.always_on=[64]"])
    assert cfg2.optim.max_steps == 7
    assert tuple(cfg2.net.dilations) == (1, 2)
    assert cfg2.runtime.compile is True
    assert tuple(cfg2.mask.always_on) == (64,)
    assert cfg.optim.max_steps != 7, "apply_overrides must not mutate the original"

    for bad in ["nonsense.key=1", "optim.not_a_key=1", "missing_equals"]:
        try:
            cfg.apply_overrides([bad])
        except (KeyError, ValueError):
            continue
        raise AssertionError(f"expected {bad!r} to be rejected")


def test_config_rejects_mismatched_channel_counts():
    cfg = Config()
    cfg.mask.total_channels = 64
    try:
        cfg.validate()
    except ValueError:
        return
    raise AssertionError("mask/geometry channel mismatch must be rejected")


def test_checkpoint_roundtrip_across_freeze_state():
    """`frozen_mask` is empty until pinned and [1,N] after, which used to break loading."""
    src = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=12))
    src.mask_layer.freeze()
    dst = ReceiverChannelRecoveryNet(MaskConfig(), NetConfig(width=12))
    dst.load_state_dict(src.state_dict())
    assert dst.mask_layer.is_frozen
    assert torch.equal(dst.mask_layer.frozen_mask, src.mask_layer.frozen_mask)

    gt = torch.randn(1, 2, 128, 128)
    src.eval(), dst.eval()
    with torch.no_grad():
        assert torch.allclose(src(gt)[0], dst(gt)[0], atol=1e-6)

    # ... and the unfrozen direction, which shrinks the buffer back to empty.
    src.mask_layer.unfreeze()
    dst.load_state_dict(src.state_dict())
    assert not dst.mask_layer.is_frozen


def test_init_from_does_not_clobber_task_mask():
    """96→64 body transfer must keep the destination's 64-channel pin.

    frozen_mask / mask_weights are [1,128] on both tasks, so a shape-only --init-from
    used to overwrite the 64 layout with the 96 keep pattern. The from96 run's
    summary.json is 96/128 active because of that.
    """
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx
    from chanrec.engine import transfer_body_weights

    src = ReceiverChannelRecoveryNet(
        MaskConfig(total_channels=128, active_channels=96, trainable=False),
        NetConfig(width=8, arch="wcbadl"))
    dst = ReceiverChannelRecoveryNet(
        MaskConfig(total_channels=128, active_channels=64, trainable=False),
        NetConfig(width=8, arch="wcbadl"))
    src.mask_layer.freeze(mask_from_keep_idx(keep_idx_for_task("rx96a_to_128", 128), 128))
    dst.mask_layer.freeze(mask_from_keep_idx(keep_idx_for_task("rx64_to_128", 128), 128))
    before = dst.mask_layer.frozen_mask.clone()
    assert int(before.sum()) == 64
    assert int(src.mask_layer.frozen_mask.sum()) == 96

    skipped = transfer_body_weights(dst, src.state_dict())
    assert any(k.startswith("mask_layer.") for k in skipped)
    assert torch.equal(dst.mask_layer.frozen_mask, before)
    assert int(dst.mask_layer.hard_mask().sum()) == 64


def test_frozen_mask_pin_on_cuda_model():
    """Re-pin after .to(cuda) must not leave frozen_mask on CPU (train.py --init-from path)."""
    if not torch.cuda.is_available():
        return
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx
    from chanrec.engine import transfer_body_weights

    cpu_layout = mask_from_keep_idx(keep_idx_for_task("rx64_to_128", 128), 128)
    assert cpu_layout.device.type == "cpu"

    # Exact train.py order: pin on CPU, move, body-transfer, re-pin CPU keep_idx.
    dst = ReceiverChannelRecoveryNet(
        MaskConfig(total_channels=128, active_channels=64, trainable=False),
        NetConfig(width=8, arch="wcbadl", n_angles=1))
    dst.mask_layer.freeze(cpu_layout)
    dst.mask_layer.cfg.randomize = True
    dst = dst.cuda()
    assert dst.mask_layer.frozen_mask.device.type == "cuda"
    assert "frozen_mask" in dict(dst.mask_layer.named_buffers())

    src = ReceiverChannelRecoveryNet(
        MaskConfig(total_channels=128, active_channels=96, trainable=False),
        NetConfig(width=8, arch="wcbadl"))
    src.mask_layer.freeze(mask_from_keep_idx(keep_idx_for_task("rx96a_to_128", 128), 128))
    transfer_body_weights(dst, src.state_dict())
    dst.mask_layer.freeze(cpu_layout)  # second pin, same as --init-from re-pin
    assert dst.mask_layer.frozen_mask.device.type == "cuda"
    assert int(dst.mask_layer.frozen_mask.sum()) == 64

    x = torch.randn(2, 2, 8, 128, device="cuda")
    dst.train()
    pred, mask, sparse = dst(x)
    assert pred.device.type == "cuda" and mask.device.type == "cuda"
    dst.eval()
    pred, mask, sparse = dst(x)
    assert pred.device.type == "cuda" and mask.device.type == "cuda"
    assert int(mask.reshape(-1).sum()) == 64

    # 3-angle stack uses the same mask multiply.
    dst3 = ReceiverChannelRecoveryNet(
        MaskConfig(total_channels=128, active_channels=64, trainable=False),
        NetConfig(width=8, arch="wcbadl", n_angles=3)).cuda()
    dst3.mask_layer.freeze(cpu_layout)
    x6 = torch.randn(2, 6, 8, 128, device="cuda")
    pred, mask, _ = dst3(x6)
    assert pred.shape[1] == 6 and pred.device.type == "cuda"
    assert int(mask.reshape(-1).sum()) == 64


def test_mask_phase_is_derived_from_step_not_edge_triggered():
    """
    Resuming into the middle of the layout phase must unfreeze the mask. An edge trigger on
    `step == mask_warmup_steps` silently leaves it frozen for the rest of the run.
    """
    from chanrec.engine import Trainer

    root = Path(__file__).resolve().parent.parent
    cfg = Config.load(root / "configs" / "synthetic" / "debug.yaml").apply_overrides([
        "optim.max_steps=100", "optim.mask_warmup_steps=10", "optim.mask_freeze_frac=0.8",
        "runtime.out_dir=/tmp/_chanrec_test", "runtime.progress=false", "runtime.device=cpu",
        "loss.w_beam=0", "loss.w_coherence=0", "loss.w_kspace=0",
    ])
    cfg.validate()
    model = ReceiverChannelRecoveryNet(cfg.mask, cfg.net)
    frames = SIM.batch(2, num_speckle=20)

    def loader():
        while True:
            yield {"iq": frames}

    trainer = Trainer(cfg, model, ChannelRecoveryLoss(cfg.loss, None), loader(), [])
    try:
        assert trainer.core.mask_layer.is_frozen, "frozen during warmup"
        trainer.step = 40                      # as if resumed mid-layout-phase
        trainer.train_step()
        assert not trainer.core.mask_layer.is_frozen, "must unfreeze on resume"
        trainer.step = 95                      # past mask_freeze_frac * max_steps
        trainer.train_step()
        assert trainer.core.mask_layer.is_frozen, "must refreeze past the anneal point"
    finally:
        trainer.close()


def test_val_split_comes_from_the_training_source():
    """
    Validating real acquisitions against synthetic frames would report a number that says
    nothing about the data in hand, so each source must supply its own held-out split.
    """
    import tempfile

    from chanrec.data import DataConfig, RFFileDataset, build_dataloaders

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for i in range(6):
            torch.save(torch.randn(GEOM.num_time_samples, GEOM.num_channels),
                       d / f"frame{i:02d}.pt")
        cfg = DataConfig(source="rf_files", rf_glob=str(d / "*.pt"), num_val=2,
                         batch_size=1, num_workers=0, pin_memory=False)
        train_loader, val_loader = build_dataloaders(GEOM, cfg)
        assert isinstance(val_loader.dataset, RFFileDataset), "val must be real data"
        assert len(train_loader.dataset) == 4 and len(val_loader.dataset) == 2
        # Held out, not merely sampled differently.
        assert not (set(train_loader.dataset.files) & set(val_loader.dataset.files))
        batch = next(iter(val_loader))
        assert tuple(batch["iq"].shape) == (1, 2, GEOM.num_time_samples, GEOM.num_channels)

        cfg.num_val = 6                        # no training frames left
        try:
            build_dataloaders(GEOM, cfg)
        except ValueError:
            return
        raise AssertionError("an empty training split must be rejected")


def test_stale_beam_cache_is_reported():
    import io
    from contextlib import redirect_stdout

    from chanrec.data import FrameTensorDataset, check_beam_cache

    ds = FrameTensorDataset(torch.zeros(1, 2, 8, 8), torch.zeros(1, 4, 4),
                            torch.ones(1, 1, 1))
    ds.meta = {"beamformer": {**BeamformerConfig(num_depths=64).__dict__, "f_number": 9.9},
               "dynamic_range": 50.0}
    buf = io.StringIO()
    with redirect_stdout(buf):
        check_beam_cache(ds, BF, 50.0)
    assert "f_number" in buf.getvalue()

    ds.meta = {"beamformer": BeamformerConfig(num_depths=64).__dict__,
               "dynamic_range": 50.0}
    buf = io.StringIO()
    with redirect_stdout(buf):
        check_beam_cache(ds, BF, 50.0)
    assert buf.getvalue() == "", "a matching cache must not warn"


def test_deep_interp_remap_and_keep_patterns():
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx, remap_shard_path

    root = Path(__file__).resolve().parent.parent / "data" / "deep-interpolation" / "v0.1"
    if not (root / "processed" / "base_128").is_dir():
        print("  [SKIP] test_deep_interp_remap_and_keep_patterns (freeze not on disk)")
        return

    win = (r"D:\Training Data Generation\Deep Interpolation Based Channel Recovery"
           r"\data\processed\base_128\lab\zero_angle\09GWGMPKYM2_01-012-1991GRQH\ZeroAngle.zarr")
    local = remap_shard_path(win, root)
    assert local.exists()
    assert local.as_posix().endswith("ZeroAngle.zarr")

    k64 = keep_idx_for_task("rx64_to_128")
    k96a = keep_idx_for_task("rx96a_to_128")
    k96b = keep_idx_for_task("rx96b_to_128")
    assert k64.numel() == 64 and k96a.numel() == 96 and k96b.numel() == 96
    assert set(k96a.tolist()).isdisjoint({3, 7, 11})
    assert set(k96b.tolist()).isdisjoint({1, 5, 9})
    m = mask_from_keep_idx(k96a)
    assert int(m.sum()) == 96


def test_deep_interp_dataset_loads_iq():
    from chanrec.deep_interp import DeepInterpDataset

    root = Path(__file__).resolve().parent.parent / "data" / "deep-interpolation" / "v0.1"
    if not (root / "processed" / "base_128").is_dir():
        print("  [SKIP] test_deep_interp_dataset_loads_iq (freeze not on disk)")
        return

    ds = DeepInterpDataset(root, split="val", sources=("lab",), max_frames=4, seed=0)
    assert len(ds) >= 1
    item = ds[0]
    assert item["iq"].shape == (2, 204, 128)
    assert torch.isfinite(item["iq"]).all()
    # Peak-normalised: max envelope ≈ 1
    peak = torch.sqrt(item["iq"].pow(2).sum(0)).amax()
    assert abs(float(peak) - 1.0) < 1e-4


def test_deep_interp_config_chain_and_pin():
    root = Path(__file__).resolve().parent.parent
    cfg_path = root / "configs" / "deep_interp_rx96a.yaml"
    if not cfg_path.exists():
        return
    cfg = Config.load(cfg_path)
    cfg.validate()
    assert cfg.data.source == "deep_interp"
    assert cfg.geometry.num_time_samples == 204
    assert cfg.mask.active_channels == 96
    assert cfg.mask.trainable is False
    assert cfg.net.width == 48  # inherited via chained _base_

    learn = Config.load(root / "configs" / "deep_interp_learn96.yaml")
    learn.validate()
    assert learn.mask.trainable is True
    assert learn.data.mask_policy == "learn"
    assert learn.optim.mask_lr > 0


# ------------------------------------------------------------------ moveout alignment

def test_moveout_rotation_is_invertible_and_mask_safe():
    geom = ArrayGeometry(num_time_samples=64)
    cos, sin = rotation_planes(geom)
    x = SIM.batch(2, num_speckle=100)[:, :, :64]
    back = rotate_iq(rotate_iq(x, cos, sin), cos, sin, inverse=True)
    assert torch.allclose(back, x, atol=1e-5), "rotation must be exactly invertible"
    # Unit modulus: zeroed channels stay zero, so the mask survives the transform.
    mask = fixed_mask(MaskConfig(), "uniform")
    sparse = x * mask.view(1, 1, 1, -1)
    rotated = rotate_iq(sparse, cos, sin)
    assert float(rotated[..., mask.view(-1) == 0].abs().max()) == 0.0
    assert torch.allclose(envelope(rotated), envelope(sparse), atol=1e-5)


def test_alignment_coherence_gain_is_only_a_static_per_channel_phase():
    """
    E1's rationale was "alignment raises channel coherence". It does -- but decomposing the
    phase shows the gain is entirely the depth-INDEPENDENT |x| ramp, which is a fixed
    per-channel rotation the first conv layer can absorb, so it carries no new information.
    The depth-dependent curvature (the actual moveout compensation) does nothing at this
    geometry: aperture half-width 19.1 mm vs max depth 3.9 mm is far outside the regime.

    This is why align scored 0.247 against the control's 0.224. Do not re-justify a moveout
    variant on a coherence gain alone; this metric is not invariant to a static ramp.
    """
    root = Path(__file__).resolve().parent.parent / "data" / "deep-interpolation" / "v0.1"
    if not (root / "processed" / "base_128").is_dir():
        print("  [SKIP] test_alignment_coherence_gain_is_only_a_static_per_channel_phase")
        return
    from chanrec.deep_interp import DeepInterpDataset
    from chanrec.align import moveout_phase

    geom = ArrayGeometry(num_time_samples=204, f0=1.5e6)
    ds = DeepInterpDataset(root, split="val", sources=("lab", "run"), max_frames=8, seed=0)
    gt = torch.stack([ds[i]["iq"] for i in range(min(8, len(ds)))])

    def coh(phase: torch.Tensor) -> float:
        return channel_coherence(
            rotate_iq(gt, torch.cos(phase)[None, None], torch.sin(phase)[None, None]))

    phi = moveout_phase(geom)
    static = (2 * math.pi * geom.f0 / geom.c * geom.element_positions().abs()).expand_as(phi)
    curvature = phi - phi.mean(dim=0, keepdim=True)   # per-channel constants are absorbable

    raw = channel_coherence(gt)
    assert coh(phi) > raw * 1.1, "shipped transform should still raise coherence"
    assert coh(static) >= coh(phi) - 1e-3, \
        f"gain is not from moveout: static ramp {coh(static):.4f} vs full {coh(phi):.4f}"
    assert abs(coh(curvature) - raw) < 0.01, \
        f"curvature alone should be inert here, got {raw:.4f} -> {coh(curvature):.4f}"


def test_align_moveout_model_matches_control_on_measured_channels():
    geom = ArrayGeometry(num_time_samples=64)
    mcfg = MaskConfig(active_channels=96)
    net = ReceiverChannelRecoveryNet(mcfg, NetConfig(width=8, align_moveout=True), geom)
    gt = SIM.batch(1, num_speckle=100)[:, :, :64]
    pred, mask, sparse = net(gt)
    keep = mask.view(-1) > 0
    # dc_mode=replace still returns measured channels bit-exact through the transform.
    assert torch.allclose(pred[..., keep], gt[..., keep], atol=1e-6)
    assert float(pred[..., ~keep].abs().max()) > 0
    try:
        ReceiverChannelRecoveryNet(mcfg, NetConfig(align_moveout=True))
    except ValueError as exc:
        assert "geometry" in str(exc)
    else:
        raise AssertionError("align_moveout without geometry must raise")


# ------------------------------------------------------------------ random-mask training

def test_randomize_varies_train_layout_but_pins_eval():
    cfg = MaskConfig(active_channels=96, trainable=False, randomize=True)
    layer = HardwareConstrainedMaskLayer(cfg)
    pinned = fixed_mask(cfg, "uniform")
    layer.freeze(pinned)
    x = torch.randn(1, 2, 16, 128)

    layer.train()
    seen = {tuple(layer(x)[1].view(-1).tolist()) for _ in range(8)}
    assert len(seen) > 1, "randomize must draw a new layout per training forward"
    for m in seen:
        t = torch.tensor(m)
        assert int(t.sum()) == cfg.active_channels
        assert bool((t.view(-1, cfg.group_size).sum(-1) == cfg.active_per_group).all()), \
            "random training layouts must stay AFE-legal"

    # `last_mask` must follow the applied layout, or the churn metric reports 0 while the
    # layout changes every step.
    assert not torch.equal(layer.last_mask.view(-1), pinned.view(-1))

    layer.eval()
    for _ in range(3):
        assert torch.equal(layer(x)[1].view(-1), pinned.view(-1)), \
            "eval must score the layout that ships"
    assert torch.equal(layer.last_mask.view(-1), pinned.view(-1))


def test_random_and_align_configs_load():
    root = Path(__file__).resolve().parent.parent / "configs"
    for name, policy, align in [("deep_interp_rx96a_randmask.yaml", "random", False),
                                ("deep_interp_rx96a_align.yaml", "fixed", True),
                                ("deep_interp_rx96a_align_randmask.yaml", "random", True)]:
        path = root / name
        if not path.exists():
            continue
        cfg = Config.load(path)
        cfg.validate()
        assert cfg.data.mask_policy == policy, name
        assert cfg.net.align_moveout is align, name
        assert cfg.data.task, f"{name}: eval layout must be defined"


def test_haar_dwt_iwt_roundtrip():
    from chanrec.wcbadl import haar_dwt2d, haar_iwt2d
    x = torch.randn(2, 3, 204, 128)
    y = haar_dwt2d(x)
    assert y.shape == (2, 12, 102, 64)
    back = haar_iwt2d(y, x.shape[-2:])
    assert torch.allclose(back, x, atol=1e-5)


def test_wcbadl_preserves_measured_and_config_loads():
    from chanrec.wcbadl import WCBADLBody
    geom = ArrayGeometry(num_time_samples=64)
    mcfg = MaskConfig(active_channels=96)
    net = ReceiverChannelRecoveryNet(mcfg, NetConfig(width=16, arch="wcbadl"), geom)
    gt = SIM.batch(1, num_speckle=80)[:, :, :64]
    pred, mask, _ = net(gt)
    keep = mask.view(-1) > 0
    assert torch.allclose(pred[..., keep], gt[..., keep], atol=1e-6)
    assert pred.shape == gt.shape
    assert float(pred[..., ~keep].abs().max()) > 0
    # body alone maps 3 -> 2
    assert WCBADLBody(3, 16)(torch.randn(1, 3, 64, 128)).shape == (1, 2, 64, 128)
    # 3-level on the real freeze size (T=204 is odd after 2 pads); 2-level names still match.
    deep = WCBADLBody(7, 16, out_ch=6, levels=3)
    assert deep(torch.randn(1, 7, 204, 128)).shape == (1, 6, 204, 128)
    shallow = WCBADLBody(7, 16, out_ch=6, levels=2)
    shared = [k for k in shallow.state_dict() if k in deep.state_dict()
              and shallow.state_dict()[k].shape == deep.state_dict()[k].shape]
    assert "enc0.body.0.weight" in shared and "bot.body.0.weight" not in shared
    cfg = Config.load(Path(__file__).resolve().parent.parent /
                      "configs" / "deep_interp_rx96a_randmask_wcbadl.yaml")
    cfg.validate()
    assert cfg.net.arch == "wcbadl" and cfg.data.mask_policy == "random"


def test_nafnet_and_branched_preserve_measured_and_odd_sizes():
    geom = ArrayGeometry(num_time_samples=64)
    mcfg = MaskConfig(active_channels=96)
    gt = SIM.batch(1, num_speckle=80)[:, :, :64]
    for arch in ("nafnet", "branched"):
        net = ReceiverChannelRecoveryNet(mcfg, NetConfig(width=16, arch=arch), geom)
        pred, mask, _ = net(gt)
        keep = mask.view(-1) > 0
        assert torch.allclose(pred[..., keep], gt[..., keep], atol=1e-6), arch
        assert pred.shape == gt.shape, arch
        assert float(pred[..., ~keep].abs().max()) > 0, arch
    # T=204 freeze geometry, 3-angle fuse.
    net3 = ReceiverChannelRecoveryNet(
        MaskConfig(total_channels=128, active_channels=96),
        NetConfig(width=8, arch="branched", n_angles=3))
    x = torch.randn(1, 6, 204, 128)
    y, m, _ = net3(x)
    assert y.shape == x.shape
    keep = m.view(-1) > 0
    assert torch.allclose(y[..., keep], x[..., keep], atol=1e-6)


def test_diffusion_sample_preserves_measured_and_shape():
    from chanrec.diffusion import (NoiseSchedule, build_diffusion_model, diffusion_loss,
                                   masked_sample, q_sample)

    mcfg = MaskConfig(active_channels=96)
    model = build_diffusion_model(mcfg, width=8)
    schedule = NoiseSchedule(32)
    x0 = SIM.batch(1, num_speckle=60)[:, :, :64]
    # Pad/crop time to 64 was already done; mask pin
    mask = fixed_mask(mcfg, "uniform")
    model.mask_layer.freeze(mask)
    sparse = x0 * mask.view(1, 1, 1, -1)
    loss = diffusion_loss(model, x0, mask, schedule, loss_on_missing=True)
    assert torch.isfinite(loss) and float(loss) > 0
    # q_sample round shape
    t = torch.zeros(1, dtype=torch.long)
    xt, eps = q_sample(x0, t, schedule)
    assert xt.shape == x0.shape and eps.shape == x0.shape
    pred = masked_sample(model, sparse, mask, schedule, steps=4)
    assert pred.shape == x0.shape
    keep = mask.view(-1) > 0
    assert torch.allclose(pred[..., keep], x0[..., keep], atol=1e-5), \
        "RePaint clamp must return measured channels bit-exact at t=0"


def test_new_experiment_configs_load():
    root = Path(__file__).resolve().parent.parent / "configs"
    for name, checks in [
        ("deep_interp_learn96_long.yaml", lambda c: c.optim.max_steps == 60000
         and c.data.mask_policy == "learn"),
        ("deep_interp_rx96a_fp32.yaml", lambda c: c.runtime.precision == "fp32"),
        ("deep_interp_rx96a_diffusion.yaml", lambda c: c.diffusion.sample_steps == 50
         and c.diffusion.timesteps == 1000),
        ("deep_interp_rx96a_diffusion_debug.yaml", lambda c: c.diffusion.timesteps == 64
         and c.optim.max_steps == 20),
        ("synthetic/ch96.yaml", lambda c: c.mask.active_channels == 96),
        ("deep_interp_rx96a.yaml", lambda c: abs(c.geometry.f0 - 4.0e6) < 1.0
         and abs(c.geometry.c - 1480.0) < 1e-6),
        ("deep_interp_rx64.yaml", lambda c: abs(c.geometry.f0 - 4.0e6) < 1.0
         and abs(c.geometry.c - 1480.0) < 1e-6
         and c.mask.active_channels == 64),
        ("deep_interp_rx128_256.yaml", lambda c: c.geometry.num_channels == 256
         and c.data.task == "rx128_to_256"
         and c.data.mask_policy == "hide_evens"
         and c.loss.w_hidden == 1.0
         and c.optim.max_steps == 60000
         and abs(c.geometry.pitch - 1.5e-4) < 1e-9),
        ("deep_interp_rx128_256_dtw.yaml", lambda c: c.loss.w_dtw == 0.25
         and c.loss.w_hidden == 1.0),
        ("deep_interp_rx128_256_cycle.yaml", lambda c: c.loss.w_cycle == 0.25
         and c.loss.w_dtw == 0.0),
        ("deep_interp_rx128_256_d3pp1.yaml", lambda c: c.loss.w_cycle == 0.25
         and c.loss.w_ei == 1.0 and c.net.prod_init is True
         and c.loss.w_hidden == 0.0 and c.data.mask_policy == "fixed"),
        ("deep_interp_rx64_randmask.yaml", lambda c: c.data.mask_policy == "random"
         and c.mask.active_channels == 64
         and c.optim.max_steps == 30000),
        ("deep_interp_rx64_randmask_wcbadl.yaml", lambda c: c.net.arch == "wcbadl"
         and c.mask.active_channels == 64
         and c.data.mask_policy == "random"),
        ("deep_interp_rx64_randmask_wcbadl_from96.yaml", lambda c: c.net.arch == "wcbadl"
         and abs(c.optim.net_lr - 1.0e-4) < 1e-12
         and c.runtime.out_dir.endswith("rx64_randmask_wcbadl_from96")),
        # Production-envelope weak supervision. The odd slots are anchored on prod's
        # ENVELOPE only; phase stays with cycle/EI because prod's phase is below chance.
        ("deep_interp_rx128_256_3ch_prodenv.yaml", lambda c: c.loss.w_prod_env == 1.0
         and c.loss.prod_tau == 0.0 and c.loss.prod_decay_steps == 0
         and c.loss.w_cycle == 0.25 and c.loss.w_ei == 0.5
         and c.loss.w_hidden == 1.0 and c.loss.w_phase == 0.0
         and c.runtime.best_metric == "cycle" and c.net.n_angles == 3),
        ("deep_interp_rx128_256_3ch_prodenv_hinge.yaml", lambda c: c.loss.prod_tau == 0.05
         and c.loss.w_prod_env == 1.0 and c.loss.prod_decay_steps == 0),
        ("deep_interp_rx128_256_3ch_prodenv_decay.yaml",
         lambda c: c.loss.prod_decay_steps == 15000 and c.loss.prod_tau == 0.0),
        ("deep_interp_rx128_256_3ch_prodenv_all.yaml", lambda c: c.net.prod_init is True
         and c.loss.prod_tau == 0.05 and c.loss.w_phase == 0.25
         and c.loss.w_cycle == 0.25 and c.loss.w_ei == 0.5
         # gt's odd slots are zeros on the 256 grid, so every term that reads the full
         # aperture must stay off or it trains against a corrupted target.
         and c.loss.w_beam == 0.0 and c.loss.w_coherence == 0.0
         and c.loss.w_kspace == 0.0 and c.loss.w_iq == 0.0),
        ("deep_interp_rx64_3ch_wcbadl_from96_phase.yaml", lambda c: c.loss.w_phase == 0.5
         and c.optim.max_steps == 30000 and c.net.n_angles == 3),
        # The A2 config is E4p's control: adding w_phase to it would destroy the comparison.
        ("deep_interp_rx64_3ch_wcbadl_from96.yaml", lambda c: c.loss.w_phase == 0.0
         and c.net.n_angles == 3 and c.optim.max_steps == 30000),
        ("deep_interp_rx96a_best.yaml", lambda c: c.net.arch == "wcbadl"
         and c.net.n_angles == 1 and c.mask.active_channels == 96
         and c.data.mask_policy == "random" and c.loss.w_phase == 0.0
         and c.runtime.out_dir.endswith("rx96a_best")),
        ("deep_interp_rx64_best.yaml", lambda c: c.net.arch == "wcbadl"
         and c.net.n_angles == 1 and c.mask.active_channels == 64
         and c.data.task == "rx64_to_128" and c.data.mask_policy == "random"
         and c.loss.w_phase == 0.0 and abs(c.optim.net_lr - 1.0e-4) < 1e-12
         and c.runtime.out_dir.endswith("rx64_best")),
        # Freeze-then-joint in one run: the unfreeze must land inside the schedule, and the
        # finals must not be double-counted (iq_missing already covers them).
        ("deep_interp_rx64_cascade96.yaml", lambda c: c.loss.w_cascade == 0.0
         and c.loss.cascade_unfreeze_step == 18000
         and c.optim.max_steps == 50000 and c.optim.warmup_steps == 1000
         and c.data.mask_policy == "fixed" and c.data.task == "rx64_to_128"
         and c.mask.active_channels == 64 and c.net.arch == "wcbadl"),
        ("deep_interp_rx64_best_phase.yaml", lambda c: c.loss.w_phase == 0.5
         and c.mask.active_channels == 64 and c.net.n_angles == 1),
        ("deep_interp_rx64_best_residual.yaml", lambda c: c.net.prod_init is True
         and c.mask.active_channels == 64 and c.net.arch == "wcbadl"
         and c.loss.w_prod_env == 0.0
         and c.runtime.out_dir.endswith("rx64_best_residual")),
        ("deep_interp_rx96a_best_beam.yaml", lambda c: c.loss.w_beam == 1.0
         and c.net.arch == "wcbadl" and c.net.n_angles == 1
         and abs(c.optim.net_lr - 1.0e-4) < 1e-12
         and c.optim.max_steps == 20000),
        ("deep_interp_rx96a_nafnet.yaml", lambda c: c.net.arch == "nafnet"
         and c.optim.max_steps == 20000 and c.net.n_angles == 1
         and abs(c.optim.net_lr - 1.0e-4) < 1e-12
         and c.data.source == "deep_interp" and c.loss.w_beam == 0.25),
        ("deep_interp_rx96a_branched.yaml", lambda c: c.net.arch == "branched"
         and c.net.n_angles == 1 and abs(c.optim.net_lr - 1.0e-4) < 1e-12),
        ("deep_interp_rx96a_3ch_branched.yaml", lambda c: c.net.arch == "branched"
         and c.net.n_angles == 3 and c.data.source == "deep_interp_3ch"
         and c.data.task == "rx96a_to_128" and c.optim.accum_steps == 4),
        # w_teacher_iq must stay 0 on the recovery tasks: it would pull phase toward the
        # teacher, which is the weaker of the two phases, and confound the envelope result.
        ("deep_interp_rx96a_3ch_wcbadl_distill.yaml", lambda c: c.net.arch == "wcbadl"
         and c.net.n_angles == 3 and c.loss.w_env == 0.5
         and c.loss.w_teacher_env == 0.25 and c.loss.w_teacher_iq == 0.0
         and c.loss.w_iq == 1.0
         and c.loss.teacher_ckpt.endswith("branched_96")),
        # The unbiased control for the distill runs: envelope vs GT, no teacher.
        ("deep_interp_rx96a_3ch_wcbadl_env.yaml", lambda c: c.loss.w_env == 0.5
         and c.loss.teacher_ckpt == "" and c.net.n_angles == 3
         and c.loss.w_iq == 1.0),
        ("deep_interp_rx64_3ch_wcbadl_distill.yaml", lambda c: c.net.arch == "wcbadl"
         and c.net.n_angles == 3 and c.mask.active_channels == 64
         and c.loss.w_env == 0.5 and c.loss.w_teacher_env == 0.25
         and c.loss.w_teacher_iq == 0.0
         and c.loss.teacher_ckpt.endswith("branched_64")),
        ("deep_interp_rx128_256_3ch_wcbadl_distill.yaml", lambda c:
         c.data.task == "rx128_to_256" and c.net.n_angles == 3
         and c.loss.teacher_ckpt.endswith("v17a")
         and c.loss.w_teacher_env == 0.5 and c.loss.w_teacher_iq == 0.0
         and c.loss.w_prod_env == 0.0 and c.loss.w_hidden == 1.0
         and c.loss.w_env == 0.0 and c.loss.w_iq == 0.0),
        ("deep_interp_rx96a_3ch_wcbadl_distill_full.yaml", lambda c:
         c.net.n_angles == 3 and c.loss.w_teacher_env == 0.5
         and c.loss.w_teacher_iq == 0.5 and c.loss.w_iq == 1.0
         and c.loss.teacher_ckpt.endswith("branched_96")
         and c.loss.w_teacher_env + c.loss.w_teacher_iq <= c.loss.w_iq * c.loss.missing_weight),
        ("deep_interp_rx64_3ch_wcbadl_distill_full.yaml", lambda c:
         c.mask.active_channels == 64 and c.net.n_angles == 3
         and c.loss.w_teacher_env == 0.5 and c.loss.w_teacher_iq == 0.5
         and c.loss.w_iq == 1.0
         and c.loss.teacher_ckpt.endswith("branched_64")
         and c.loss.w_teacher_env + c.loss.w_teacher_iq <= c.loss.w_iq * c.loss.missing_weight),
        ("deep_interp_rx128_256_3ch_wcbadl_distill_full.yaml", lambda c:
         c.data.task == "rx128_to_256" and c.loss.w_prod_env == 0.0
         and c.loss.w_teacher_env == 0.5 and c.loss.w_teacher_iq == 0.5
         and c.loss.w_iq == 0.0 and c.loss.w_hidden == 1.0
         and c.loss.teacher_ckpt.endswith("v17a")),
        ("deep_interp_rx96a_3ch_distill_haar3.yaml", lambda c:
         c.net.wavelet_levels == 3 and c.net.n_angles == 3
         and c.loss.w_teacher_env == 0.5 and c.loss.w_teacher_iq == 0.5
         and c.runtime.best_metric == "iq_missing"
         and c.runtime.out_dir.endswith("distill_haar3")),
        ("deep_interp_rx128_256_3ch_wcbadl_distill_w24.yaml", lambda c:
         c.data.task == "rx128_to_256" and c.net.arch == "wcbadl"
         and c.net.width == 24 and c.net.n_angles == 3
         and c.loss.w_teacher_env == 0.5 and c.loss.w_teacher_iq == 0.0
         and c.loss.teacher_ckpt.endswith("v17a") and c.loss.w_prod_env == 0.0
         and c.optim.max_steps == 20000
         and c.runtime.out_dir.endswith("distill_w24")),
    ]:
        path = root / name
        assert path.exists(), name
        cfg = Config.load(path)
        cfg.validate()
        assert checks(cfg), name


def test_phase_align_loss_is_blind_to_amplitude_and_sees_phase():
    """The term exists to catch what an envelope/L2 term cannot: right amplitude, wrong phase."""
    from chanrec.losses import phase_align_loss

    torch.manual_seed(0)
    t = torch.randn(2, 2, 16, 8)
    # Pure positive rescaling is a phase-preserving change -> no penalty.
    assert float(phase_align_loss(t * 7.0, t)) < 1e-4
    assert float(phase_align_loss(t * 0.01, t)) < 1e-4

    z = torch.complex(t[:, 0], t[:, 1])
    for radians, expect in ((math.pi / 2, 1.0), (math.pi, 2.0), (math.pi / 3, 0.5)):
        r = z * torch.exp(torch.tensor(1j * radians))
        rot = torch.stack([r.real, r.imag], dim=1)
        assert abs(float(phase_align_loss(rot, t)) - expect) < 1e-3, radians

    # Uniform random phase scores ~1.0, the same as a 90-degree rotation: chance.
    g = torch.Generator().manual_seed(1)
    phi = torch.rand(2, 16, 8, generator=g) * 2 * math.pi
    env = z.abs()
    rand = torch.stack([env * phi.cos(), env * phi.sin()], dim=1)
    assert abs(float(phase_align_loss(rand, t)) - 1.0) < 0.2


def test_phase_align_loss_ignores_zero_target_and_folds_angles():
    """On the 256 grid gt's odd slots are literal zeros; weighting by the TARGET envelope must
    make them contribute nothing, so the term self-scopes to channels that have labels."""
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx, scatter_to_even_grid
    from chanrec.losses import phase_align_loss

    torch.manual_seed(0)
    gt = scatter_to_even_grid(torch.randn(1, 2, 16, 128), 256)
    even = mask_from_keep_idx(keep_idx_for_task("rx128_to_256", 256), 256).reshape(-1)

    pred = gt.clone()
    base = float(phase_align_loss(pred, gt, (1.0 - even).view(1, 1, -1)))
    # Garbage in every odd slot must not move the loss: those targets are zero.
    pred[..., 1::2] = torch.randn_like(pred[..., 1::2]) * 100.0
    assert abs(float(phase_align_loss(pred, gt, (1.0 - even).view(1, 1, -1))) - base) < 1e-5
    assert math.isfinite(base)

    # 3-angle stacks must be folded, not silently scored on the zero-angle alone.
    six = torch.randn(1, 6, 16, 32)
    folded = phase_align_loss(fold_angles(six * 3.0), fold_angles(six))
    assert float(folded) < 1e-4


def test_prod_env_term_is_envelope_only_and_scoped_to_odds():
    """The test that would have caught the superseded complex-L2 design: this term must be
    invariant to the odd slots' phase and sensitive only to their magnitude."""
    from chanrec.beamformer import DifferentiableDASBeamformer
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx, scatter_to_even_grid
    from chanrec.engine import Trainer
    from chanrec.losses import ChannelRecoveryLoss

    cfg = Config.load(Path(__file__).resolve().parent.parent / "configs"
                      / "deep_interp_rx128_256_3ch_prodenv.yaml")
    mask_cfg = MaskConfig(total_channels=256, active_channels=128, trainable=False, hide_k=32)
    net = ReceiverChannelRecoveryNet(mask_cfg, NetConfig(width=8))
    even = mask_from_keep_idx(keep_idx_for_task("rx128_to_256", 256), 256)
    net.mask_layer.freeze(even)

    # Helpers only, so no loaders or optimiser are needed. Trainer.core falls through to
    # self.model when there is no torch.compile wrapper, so assigning model is enough.
    t = Trainer.__new__(Trainer)
    t.cfg, t.step, t.model = cfg, 0, net
    t.criterion = ChannelRecoveryLoss(
        cfg.loss, DifferentiableDASBeamformer(cfg.geometry, cfg.beamformer))

    torch.manual_seed(0)
    gt = scatter_to_even_grid(torch.randn(1, 2, 16, 128), 256)
    applied = even.reshape(-1).clone()
    applied[2] = 0.0                                       # one hidden even
    pred = t._prod_teacher(gt, applied).clone()
    assert float(t._prod_env_term(pred, gt, applied)) < 1e-6

    # Rotating the odd slots' phase leaves the envelope untouched -> no change. This is the
    # assertion the superseded complex-L2 design would have failed.
    z = torch.complex(pred[:, 0], pred[:, 1])
    z[..., 1::2] = z[..., 1::2] * torch.exp(torch.tensor(1.1j))
    rotated = torch.stack([z.real, z.imag], dim=1)
    assert float(t._prod_env_term(rotated, gt, applied)) < 1e-6

    # Scaling them does change it -- it is a magnitude anchor.
    scaled = pred.clone()
    scaled[..., 1::2] = scaled[..., 1::2] * 3.0
    assert float(t._prod_env_term(scaled, gt, applied)) > 0.5

    # Scope is 1 - frozen_mask: perturbing the HIDDEN EVEN must not register, because
    # w_hidden owns that channel with real GT and prod scores 0.894 there.
    poked = pred.clone()
    poked[..., 2] += 25.0
    assert float(t._prod_env_term(poked, gt, applied)) < 1e-6

    # The teacher must not leak the hidden even it is supposed to be blind to.
    assert not torch.allclose(t._prod_teacher(gt, applied)[..., 2], gt[..., 2])

    # Hinge subtracts tau and floors at zero.
    raw = float(t._prod_env_term(scaled, gt, applied))
    cfg.loss.prod_tau = raw / 2.0
    assert abs(float(t._prod_env_term(scaled, gt, applied)) - raw / 2.0) < 1e-5
    cfg.loss.prod_tau = raw * 2.0
    assert float(t._prod_env_term(scaled, gt, applied)) == 0.0

    # Decay retires the weight linearly and stays at zero past the horizon.
    cfg.loss.prod_tau = 0.0
    cfg.loss.prod_decay_steps = 100
    assert abs(t._prod_env_weight() - 1.0) < 1e-9
    t.step = 50
    assert abs(t._prod_env_weight() - 0.5) < 1e-9
    for t.step in (100, 500):
        assert t._prod_env_weight() == 0.0

    # Diagnostics must be finite and must report near-zero phase agreement when the
    # prediction's odd phase is unrelated to the teacher's.
    diag = t._prod_diagnostics(rotated, gt, applied)
    assert set(diag) == {"cos_odds_vs_prod", "phase_rmse_odds_vs_prod_rad",
                         "phase_valid_frac_odds", "coherence_net"}
    assert all(math.isfinite(v) for v in diag.values())


def test_layout_export_is_readable():
    cfg = MaskConfig(active_channels=96)
    text = export_hardware_layout(HardwareConstrainedMaskLayer(cfg).hard_mask(), cfg)
    assert "AFE0" in text and "AFE3" in text and "enable = [" in text


def test_channel_panel_renders_and_zeros_dropped_rx():
    """Val W&B channel panel: geometry-free |IQ|, dropped channels are dark in 'sparse'."""
    from chanrec.viz import _iq_mag_nt, render_channel_panel

    gt = torch.randn(1, 2, 32, 16)
    mask = torch.ones(1, 16)
    mask[0, 1::2] = 0.0
    pred = gt.clone()
    img = render_channel_panel(gt, pred, mask)
    assert img.mode == "RGB" and img.size[0] > img.size[1]

    sparse = gt * mask.view(1, 1, 1, -1)
    mag = _iq_mag_nt(sparse, 0)          # (N, T)
    assert float(mag[1::2].max()) < 1e-5
    assert float(mag[0::2].max()) > 0.0


def test_wandb_merges_channel_and_bmode_at_same_step():
    """Same-step wandb.log used to drop val/channel when bmode/scalars followed."""
    import tempfile

    from PIL import Image

    from chanrec.utils import RunLogger

    class _FakeWandb:
        def __init__(self):
            self.calls = []

        def Image(self, x):
            return ("img", x)

        def log(self, payload, step=None):
            self.calls.append((step, set(payload)))

        def finish(self):
            pass

    with tempfile.TemporaryDirectory() as tmp:
        logger = RunLogger(tmp)
        wb = _FakeWandb()
        logger.wandb = wb
        panel = Image.new("RGB", (8, 8), color=(10, 20, 30))
        logger.log_image(1000, "val/channel_panel", panel)
        logger.log_image(1000, "val/bmode_triptych", panel)
        logger.log(1000, "val", {"nmse_hidden_evens": 0.25})
        assert len(wb.calls) == 1
        step, keys = wb.calls[0]
        assert step == 1000
        assert "val/channel_panel" in keys
        assert "val/bmode_triptych" in keys
        assert "val/nmse_hidden_evens" in keys
        logger.close()


def test_wandb_skipped_without_api_key():
    """No key → do not call wandb.init (it prompts, then dies if ~/.netrc is a dir)."""
    import tempfile

    import wandb

    from chanrec.utils import RunLogger

    called = []
    real_init, real_login = wandb.init, wandb.login
    old = os.environ.pop("WANDB_API_KEY", None)
    wandb.init = lambda **k: called.append(k)
    wandb.login = lambda **k: False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            logger = RunLogger(tmp, wandb_cfg={"project": "chanrec"})
            assert logger.wandb is None
            assert called == []
            logger.close()
    finally:
        wandb.init, wandb.login = real_init, real_login
        if old is None:
            os.environ.pop("WANDB_API_KEY", None)
        else:
            os.environ["WANDB_API_KEY"] = old


def test_wandb_init_error_falls_back_to_csv():
    import tempfile

    import wandb

    from chanrec.utils import RunLogger

    def boom(**_k):
        raise RuntimeError("Unable to read ~/.netrc: Is a directory")

    real_init = wandb.init
    old = os.environ.get("WANDB_API_KEY")
    os.environ["WANDB_API_KEY"] = "dummy"
    wandb.init = boom
    try:
        with tempfile.TemporaryDirectory() as tmp:
            logger = RunLogger(tmp, wandb_cfg={"project": "chanrec"})
            assert logger.wandb is None
            logger.close()
    finally:
        wandb.init = real_init
        if old is None:
            os.environ.pop("WANDB_API_KEY", None)
        else:
            os.environ["WANDB_API_KEY"] = old


def test_scatter_even_and_rx128_to_256_keep():
    from chanrec.deep_interp import keep_idx_for_task, scatter_to_even_grid

    x = torch.arange(128, dtype=torch.float32).view(1, 1, 128).expand(2, 8, 128).clone()
    y = scatter_to_even_grid(x, 256)
    assert y.shape == (2, 8, 256)
    assert torch.equal(y[..., ::2], x)
    assert float(y[..., 1::2].abs().max()) == 0.0
    k = keep_idx_for_task("rx128_to_256", 256)
    assert k.numel() == 128 and int(k[0]) == 0 and int(k[-1]) == 254


def test_hide_evens_dc_and_hidden_loss():
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx, scatter_to_even_grid
    from chanrec.losses import ChannelRecoveryLoss, LossConfig

    layout = mask_from_keep_idx(keep_idx_for_task("rx128_to_256", 256), 256)
    cfg = MaskConfig(total_channels=256, active_channels=128, trainable=False, hide_k=32)
    layer = HardwareConstrainedMaskLayer(cfg)
    layer.freeze(layout)
    layer.eval()
    packed = torch.randn(2, 2, 16, 128)
    iq = scatter_to_even_grid(packed, 256)
    sparse, mask = layer(iq)
    hidden = layer.last_hidden
    assert int(hidden.sum()) == 32
    vis = mask.view(1, 1, 1, 256)
    assert torch.allclose(sparse * vis, iq * vis)
    assert torch.allclose(sparse * hidden.view(1, 1, 1, 256), torch.zeros_like(sparse))
    # Hidden slots were measured evens.
    assert float((layout * hidden).sum()) == 32.0

    pred = iq.clone()
    pred = pred + hidden.view(1, 1, 1, 256) * 0.5
    crit = ChannelRecoveryLoss(LossConfig(
        w_iq=0, w_beam=0, w_coherence=0, w_kspace=0,
        missing_weight=0, measured_weight=0, w_hidden=1.0, w_dtw=0.25))
    loss, terms = crit(pred, iq, mask, hidden_mask=hidden, use_beam=False)
    assert torch.isfinite(loss)
    assert terms["nmse_hidden_evens"] > 0
    assert terms["dtw"] >= 0


def test_densify_net_dc_on_visible_evens():
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx, scatter_to_even_grid

    mask_cfg = MaskConfig(total_channels=256, active_channels=128, trainable=False, hide_k=0)
    net = ReceiverChannelRecoveryNet(mask_cfg, NetConfig(width=8))
    layout = mask_from_keep_idx(keep_idx_for_task("rx128_to_256", 256), 256)
    net.mask_layer.freeze(layout)
    net.eval()
    gt = scatter_to_even_grid(torch.randn(1, 2, 32, 128), 256)
    pred, _, _ = net(gt)
    even = layout.view(1, 1, 1, -1)
    assert torch.allclose(pred * even, gt * even, atol=1e-5)


def test_d3pp1_prod_init_gate_and_odd_shift_ei():
    """prod_init fills odds on even-keep masks, leaves cycle (odd-keep) intact;
    T₁ of a densify pred puts invented odds onto even measurement slots."""
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx, scatter_to_even_grid
    from chanrec.model import fill_prod_odds

    even = mask_from_keep_idx(keep_idx_for_task("rx128_to_256", 256), 256)
    odd = 1.0 - even
    packed = torch.randn(1, 2, 16, 128)
    sparse = scatter_to_even_grid(packed, 256)
    filled = fill_prod_odds(sparse)
    assert torch.allclose(filled[..., 0::2], sparse[..., 0::2])
    assert torch.allclose(filled[..., 1], 0.5 * (sparse[..., 0] + sparse[..., 2]))

    net = ReceiverChannelRecoveryNet(
        MaskConfig(total_channels=256, active_channels=128, trainable=False, hide_k=0),
        NetConfig(width=8, prod_init=True))
    net.mask_layer.freeze(even)
    net.eval()
    with torch.no_grad():
        out = net.reconstruct(sparse, even)
    # Zero-init head → reconstruct is exactly the prod seed on odd holes.
    assert torch.allclose(out[..., 0::2], sparse[..., 0::2], atol=1e-5)
    assert torch.allclose(out[..., 1::2], filled[..., 1::2], atol=1e-4)

    odds_only = filled * odd.view(1, 1, 1, -1)
    with torch.no_grad():
        cyc = net.reconstruct(odds_only, odd)
    assert torch.allclose(cyc[..., 1::2], odds_only[..., 1::2], atol=1e-5), (
        "prod_init must not overwrite cycle inputs (odds are the measurements there)")

    shifted = torch.nn.functional.pad(out[..., 1:], (0, 1, 0, 0), mode="replicate")
    assert torch.equal(shifted[..., 0], out[..., 1])
    assert torch.equal(shifted[..., 2], out[..., 3])
    # Even-subsample of T₁ x̂ is the invented odds — the EI second-pass measurements.
    assert torch.allclose(shifted[..., 0::2], out[..., 1::2])
    # Linear fill is not a fixed point of odd-shift EI (shift-2 would have been).
    with torch.no_grad():
        pred2 = net.reconstruct(shifted * even.view(1, 1, 1, -1), even)
    assert not torch.allclose(pred2[..., 1:-1], shifted[..., 1:-1], atol=1e-3)


def test_prod_init_wcbadl_random_64_starts_at_fill():
    """W-CBADL last conv is body.head; random 64 is not even/odd — both must work."""
    from chanrec.baselines import linear_interp_fill

    mask = torch.zeros(128)
    mask[:64] = 1.0   # 32 even + 32 odd; not the densify even-keep pattern
    net = ReceiverChannelRecoveryNet(
        MaskConfig(total_channels=128, active_channels=64, trainable=False, hide_k=0),
        NetConfig(width=8, arch="wcbadl", prod_init=True))
    net.eval()
    sparse = torch.randn(1, 2, 16, 128) * mask.view(1, 1, 1, -1)
    filled = linear_interp_fill(sparse, mask)
    with torch.no_grad():
        out = net.reconstruct(sparse, mask)
    assert torch.allclose(out * mask.view(1, 1, 1, -1), sparse, atol=1e-5)
    holes = (1.0 - mask).view(1, 1, 1, -1)
    assert torch.allclose(out * holes, filled * holes, atol=1e-4)


def test_prod_densify_element_ids_interpolates_excluded_channels():
    """A reduced keep set must interpolate the dropped evens, not copy them.

    Scoring prod on the SSDU proxy is only meaningful if the hidden channels
    are absent from its input; the default keep set leaks them.
    """
    from chanrec.prod_densify import prod_linear_densify_256

    torch.manual_seed(0)
    iq = torch.randn(1, 2, 32, 256)
    iq[..., 1::2] = 0.0                                # measured evens only
    visible = list(range(0, 256, 2))
    hidden = visible[::4]                              # drop every 4th even
    kept = [c for c in visible if c not in hidden]

    full = prod_linear_densify_256(iq, element_ids=visible)
    reduced = prod_linear_densify_256(iq, element_ids=kept)

    # Both reproduce the channels they were given.
    assert torch.allclose(full[..., visible], iq[..., visible], atol=1e-4)
    assert torch.allclose(reduced[..., kept], iq[..., kept], atol=1e-4)
    # The reduced fit must *not* reproduce the withheld channels.
    err = (reduced[..., hidden] - iq[..., hidden]).abs().max()
    assert err > 1e-3, f"hidden channels leaked into prod input (max err {err})"


def test_prod_fill_128_preserves_measured_and_interpolates_missing():
    """prod_fill_128 must copy measured channels exactly and fill gaps.

    With zero TX delays prod_fill_128 reduces to complex spatial lerp.
    Smoke-tests: measured channels are pass-through; missing channels differ
    from zero (they were filled) and are plausible interpolants.
    """
    from chanrec.prod_densify import prod_fill_128

    torch.manual_seed(42)
    n_ch, n_t = 128, 64
    iq_full = torch.randn(2, 2, n_t, n_ch)  # 2 frames

    # rx64_to_128: keep every other channel
    keep_idx = list(range(0, n_ch, 2))
    mask = torch.zeros(1, n_ch)
    mask[0, keep_idx] = 1.0
    sparse = iq_full * mask.view(1, 1, 1, -1)

    filled = prod_fill_128(sparse, mask)
    assert filled.shape == (2, 2, n_t, n_ch), f"wrong shape {filled.shape}"

    # Measured channels must be passed through exactly.
    assert torch.allclose(filled[..., keep_idx], sparse[..., keep_idx], atol=1e-5), \
        "measured channels were altered"

    # Missing channels must be non-zero (actually filled).
    missing_idx = [i for i in range(n_ch) if i not in keep_idx]
    assert filled[..., missing_idx].abs().max() > 0.01, "missing channels not filled"

    # Filled values should be bounded by their two immediate measured neighbours
    # (pure spatial lerp with w in [0,1]).
    for ch in missing_idx[:4]:  # spot-check first few
        lo, hi = ch - 1, ch + 1
        if lo in keep_idx and hi in keep_idx:
            v_lo = filled[..., lo]
            v_hi = filled[..., hi]
            v_ch = filled[..., ch]
            mn = torch.min(v_lo, v_hi) - 1e-4
            mx = torch.max(v_lo, v_hi) + 1e-4
            assert (v_ch >= mn).all() and (v_ch <= mx).all(), \
                f"channel {ch} interpolant out of bounds of neighbours"


def test_prod_fill_128_zero_delays_matches_linear_interp():
    """With zero TX delays prod_fill_128 == linear_interp_fill (algebraically identical).

    This pins the mathematical equivalence so any future divergence is caught.
    """
    from chanrec.baselines import linear_interp_fill
    from chanrec.prod_densify import prod_fill_128

    torch.manual_seed(7)
    n_ch, n_t = 128, 32
    iq_full = torch.randn(1, 2, n_t, n_ch)

    keep_idx = list(range(0, n_ch, 2))          # rx64_to_128
    mask = torch.zeros(1, n_ch)
    mask[0, keep_idx] = 1.0
    sparse = iq_full * mask.view(1, 1, 1, -1)

    prod = prod_fill_128(sparse, mask, dt_us=0.25, tx_delays_us=None)
    lerp = linear_interp_fill(sparse, mask)

    assert torch.allclose(prod, lerp, atol=1e-4), \
        f"prod_fill_128 and linear_interp_fill diverged (max diff {(prod - lerp).abs().max():.2e})"


def test_prod_fill_angles_keeps_six_channel_stack():
    """evaluate.py 3-angle path must not drop Neg/Pos when scoring prod_interp."""
    from chanrec.baselines import _prod_fill_angles

    torch.manual_seed(7)
    mask = torch.zeros(1, 128)
    mask[0, ::2] = 1.0
    gt = torch.randn(1, 6, 16, 128)
    sparse = gt * mask.view(1, 1, 1, -1)
    filled = _prod_fill_angles(sparse, mask)
    assert filled.shape == sparse.shape
    keep = mask.view(-1) > 0
    assert torch.allclose(filled[..., keep], sparse[..., keep], atol=1e-5)


# ------------------------------------------------------------------ multi-angle fusion

def test_fold_angles_keeps_iq_pairs_together():
    """The [B,2A,T,N] -> [B*A,2,T,N] fold must not mix one angle's I with another's Q."""
    from chanrec.signal import fold_angles

    a0, a1, a2 = (torch.randn(2, 2, 8, 16) for _ in range(3))
    folded = fold_angles(torch.cat([a0, a1, a2], dim=1))
    assert folded.shape == (6, 2, 8, 16)
    for row, angle in enumerate((a0, a1, a2)):
        assert torch.equal(folded[row], angle[0])
        assert torch.equal(folded[row + 3], angle[1])
    # Two-channel input is untouched.
    assert torch.equal(fold_angles(a0), a0)


def test_evaluate_scores_every_angle():
    """iq_to_complex reads channels 0-1 only, so an unfolded 6-channel tensor would score
    the first angle and silently ignore the other two."""
    gt = torch.randn(2, 6, 8, 16)
    mask = torch.zeros(1, 16)
    mask[0, ::2] = 1.0
    for corrupt in (slice(0, 2), slice(2, 4), slice(4, 6)):
        bad = gt.clone()
        bad[:, corrupt] = 0.0
        nmse = evaluate(bad, gt, mask)["rf_nmse_missing"]
        assert nmse > 0.1, f"corrupting channels {corrupt} left rf_nmse_missing at {nmse}"
    assert evaluate(gt, gt, mask)["rf_nmse_missing"] < 1e-6


def test_multi_angle_net_shapes_and_data_consistency():
    for arch in ("dilated", "wcbadl", "nafnet", "branched"):
        net = ReceiverChannelRecoveryNet(
            MaskConfig(total_channels=32, active_channels=24, mode="block"),
            NetConfig(width=8, arch=arch, n_angles=3, dc_mode="replace"))
        gt = torch.randn(2, 6, 16, 32)
        pred, mask, sparse = net(gt)
        assert pred.shape == gt.shape, f"{arch}: {pred.shape} != {gt.shape}"
        keep = mask.view(-1) > 0.5
        # dc_mode=replace must copy measured channels through for *all three* angles.
        assert torch.allclose(pred[..., keep], gt[..., keep], atol=1e-5), arch


def test_multi_angle_loss_runs_and_backprops():
    net = ReceiverChannelRecoveryNet(
        MaskConfig(total_channels=32, active_channels=24, mode="block"),
        NetConfig(width=8, arch="wcbadl", n_angles=3))
    gt = torch.randn(2, 6, 16, 32)
    pred, mask, _ = net(gt)
    cfg = LossConfig(w_iq=1.0, w_beam=0.0, w_coherence=0.5, w_kspace=0.25)
    loss, terms = ChannelRecoveryLoss(cfg)(pred, gt, mask)
    loss.backward()
    assert math.isfinite(float(loss)) and float(loss) > 0
    assert {"iq_missing", "coherence", "kspace"} <= set(terms)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_single_angle_config_is_unchanged_by_multi_angle_support():
    """n_angles=1 must reproduce the original 2-channel contract exactly."""
    for arch in ("dilated", "wcbadl", "nafnet", "branched"):
        net = ReceiverChannelRecoveryNet(
            MaskConfig(total_channels=32, active_channels=24, mode="block"),
            NetConfig(width=8, arch=arch))
        pred, _, _ = net(torch.randn(2, 2, 16, 32))
        assert pred.shape == (2, 2, 16, 32), arch


def test_multi_angle_body_transfers_from_single_angle_checkpoint():
    """--init-from shape-matching must carry the wcbadl body across the n_angles change;
    only enc0's first conv and the head may differ."""
    mask_cfg = MaskConfig(total_channels=32, active_channels=24, mode="block")
    src = ReceiverChannelRecoveryNet(mask_cfg, NetConfig(width=8, arch="wcbadl"))
    dst = ReceiverChannelRecoveryNet(mask_cfg, NetConfig(width=8, arch="wcbadl", n_angles=3))
    own, inc = dst.state_dict(), src.state_dict()
    skipped = sorted(k for k, v in inc.items()
                     if k not in own or own[k].shape != v.shape)
    assert skipped == ["body.enc0.body.0.weight", "body.enc0.skip.weight",
                       "body.head.bias", "body.head.weight"], skipped
    matched = {k: v for k, v in inc.items() if k in own and own[k].shape == v.shape}
    transferred = sum(v.numel() for v in matched.values())
    assert transferred / sum(v.numel() for v in own.values()) > 0.95


def test_cascade_config_guards():
    """A random 64 layout can include n%4==3, which is stage 2's hole -- then the graph is not
    a 64→96. An unfreeze past max_steps silently means "never", which is a typo, not a plan."""
    root = Path(__file__).resolve().parent.parent / "configs"

    def _raises(mutate, needle):
        cfg = Config.load(root / "deep_interp_rx64_cascade96.yaml")
        mutate(cfg)
        try:
            cfg.validate()
        except ValueError as exc:
            assert needle in str(exc), (needle, str(exc))
        else:
            raise AssertionError(f"expected ValueError containing {needle!r}")

    def _set_policy(c):
        c.data.mask_policy = "random"

    def _late_unfreeze(c):
        c.loss.cascade_unfreeze_step = c.optim.max_steps

    def _orphan_knob(c):
        c.loss.cascade_ckpt = ""

    _raises(_set_policy, "mask_policy=fixed")
    _raises(_late_unfreeze, "cascade_unfreeze_step")
    _raises(_orphan_knob, "need loss.cascade_ckpt")


def test_cascade_stage2_lr_is_zero_until_unfreeze_then_ramps():
    """The whole point of the schedule: no stage-2 step before the unfreeze, and no full-LR
    step immediately after it."""
    from chanrec.engine import build_scheduler

    cfg = Config.load(Path(__file__).resolve().parent.parent / "configs"
                      / "deep_interp_rx64_cascade96.yaml")
    cfg.validate()
    k, warm = cfg.loss.cascade_unfreeze_step, cfg.optim.warmup_steps
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([
        {"params": [p], "lr": cfg.optim.net_lr, "name": "net"},
        {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 0.0, "name": "mask"},
        {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": cfg.optim.net_lr,
         "name": "stage2"},
    ])
    sched = build_scheduler(opt, cfg)
    seen = {}
    for step in range(k + warm + 2):
        seen[step] = opt.param_groups[2]["lr"]
        sched.step()

    peak = opt.param_groups[2]["initial_lr"]
    assert seen[0] == 0.0 and seen[k - 1] == 0.0            # frozen phase: never steps
    assert 0.0 < seen[k] < seen[k + warm]                   # re-ramps, does not jump in
    assert seen[k] < 0.01 * peak                            # first joint step is tiny
    assert seen[k + warm] > 0.5 * peak                      # ramp completed
    assert seen[k + warm] < peak                            # still under the cosine envelope
    assert seen[k + warm // 2] < seen[k + warm]             # monotone through the ramp


def test_cascade_compose_is_64_to_96_then_96_to_128():
    """Compose passes the 64 measured and the 32 mids through untouched and invents only the
    32 finals; gradient reaches the mids but never the finals. Stage 2 trains only after the
    unfreeze step."""
    import tempfile

    from chanrec.data import DataConfig
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx
    from chanrec.engine import Trainer

    grid, geom = 32, ArrayGeometry(num_channels=32, num_time_samples=16)
    s2cfg = Config(geometry=geom,
                   mask=MaskConfig(total_channels=grid, active_channels=24, mode="block"),
                   net=NetConfig(width=8, arch="wcbadl"),
                   data=DataConfig(task="rx96a_to_128"))
    stage2 = ReceiverChannelRecoveryNet(s2cfg.mask, s2cfg.net)

    def _trainer(path, unfreeze):
        cfg = Config(geometry=geom,
                     mask=MaskConfig(total_channels=grid, active_channels=16, mode="block"),
                     net=NetConfig(width=8, arch="wcbadl"),
                     data=DataConfig(task="rx64_to_128", mask_policy="fixed"),
                     loss=LossConfig(cascade_ckpt=str(path), cascade_unfreeze_step=unfreeze))
        t = Trainer.__new__(Trainer)
        t.cfg, t.device, t.step = cfg, torch.device("cpu"), 0
        t.stage2, t.stage2_mask = t._build_stage2()
        t.stage2_params = [p for n, p in t.stage2.named_parameters()
                           if not n.startswith("mask_layer.")]
        return t

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "stage2.pt"
        torch.save({"model": stage2.state_dict(), "config": s2cfg.to_dict()}, path)
        t = _trainer(path, unfreeze=100)

        assert int(t.stage2_mask.sum()) == 24
        assert not any(p.requires_grad for p in t.stage2.parameters())

        m64 = mask_from_keep_idx(keep_idx_for_task("rx64_to_128", grid), grid)
        keep64 = m64.reshape(-1) > 0.5
        keep96 = t.stage2_mask.reshape(-1) > 0.5
        assert bool((keep64 <= keep96).all())

        torch.manual_seed(0)
        gt = torch.randn(1, 2, 16, grid)
        pred = torch.randn(1, 2, 16, grid, requires_grad=True)
        out = t._cascade_compose(pred)
        assert out.shape == gt.shape
        mid = keep96 & ~keep64
        assert torch.allclose(out[..., keep64], pred[..., keep64], atol=1e-5)
        assert torch.allclose(out[..., mid], pred[..., mid], atol=1e-5)
        assert not torch.allclose(out[..., ~keep96], pred[..., ~keep96])

        # iq_missing must be the exact energy blend of the two diagnostics, or the split lies.
        cas, mid_t = t._cascade_terms(out, gt, m64)
        holes = (1.0 - m64).view(1, 1, 1, -1)
        e_mid = float((gt.pow(2) * mid.view(1, 1, 1, -1)).sum())
        e_fin = float((gt.pow(2) * (~keep96).view(1, 1, 1, -1)).sum())
        blend = (float(mid_t) * e_mid + float(cas) * e_fin) / (e_mid + e_fin)
        assert abs(blend - float(masked_nmse(out, gt, holes))) < 1e-5

        cas.backward()
        g = pred.grad.abs().sum(dim=(0, 1, 2))
        assert bool((g[keep96] > 0).all())
        assert float(g[~keep96].max()) == 0.0
        assert all(p.grad is None for p in t.stage2_params)

        # The unfreeze is derived from the step, so resuming into the joint phase works.
        t.step = 100
        t._sync_stage2_grads()
        assert all(p.requires_grad for p in t.stage2_params)
        pred_b = torch.randn(1, 2, 16, grid, requires_grad=True)
        t._cascade_terms(t._cascade_compose(pred_b), gt, m64)[0].backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in t.stage2_params)

        # unfreeze=0 means frozen on purpose: no optimiser group, no flip, ever.
        t0 = _trainer(path, unfreeze=0)
        t0.step = 10_000
        t0._sync_stage2_grads()
        assert not any(p.requires_grad for p in t0.stage2_params)

        t0.cfg.loss.cascade_ckpt = ""
        assert t0._build_stage2() == (None, None)

        # evaluate.py binds reconstruct; it must match the train-time compose.
        from chanrec.engine import bind_cascade
        net = ReceiverChannelRecoveryNet(
            MaskConfig(total_channels=grid, active_channels=16, mode="block"),
            NetConfig(width=8, arch="wcbadl"))
        inner = net.reconstruct
        bind_cascade(net, t.stage2, t.stage2_mask)
        sparse = gt * m64.view(1, 1, 1, -1)
        assert torch.allclose(net.reconstruct(sparse, m64),
                              t._cascade_compose(inner(sparse, m64)), atol=1e-5)
        from chanrec.baselines import compare_baselines
        rows = compare_baselines(net, gt)
        assert "learned_mask" in rows and "uniform_mask" not in rows


def test_init_from_resets_ema_to_loaded_weights():
    """Trainer() snapshots EMA from random init; --init-from used to leave that noise in
    the shadow (0.999^500 ≈ 0.61 still there at first val)."""
    import tempfile

    from chanrec.engine import Trainer
    from chanrec.utils import ModelEMA

    mask_cfg = MaskConfig(total_channels=32, active_channels=16, mode="block")
    src = ReceiverChannelRecoveryNet(mask_cfg, NetConfig(width=8, arch="wcbadl"))
    dst = ReceiverChannelRecoveryNet(mask_cfg, NetConfig(width=8, arch="wcbadl"))
    with torch.no_grad():
        for p in src.parameters():
            p.fill_(0.42)
            break
    t = Trainer.__new__(Trainer)
    t.cfg = Config()
    t.device = torch.device("cpu")
    t.model = dst
    t.ema = ModelEMA(dst, 0.999)
    t.stage2 = t.stage2_ema = None
    key = next(k for k in t.ema.shadow if not k.startswith("mask_layer."))
    assert not torch.allclose(t.ema.shadow[key], src.state_dict()[key].float())
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "src.pt"
        torch.save({"model": src.state_dict()}, path)
        t.load_checkpoint(path, weights_only_model=True)
    assert torch.allclose(t.ema.shadow[key], src.state_dict()[key].float())


def test_cascade_real_ckpt_compose_if_present():
    """One forward on the shipped newfreeze weights: measured 64 and mids survive compose."""
    from chanrec.deep_interp import keep_idx_for_task, mask_from_keep_idx
    from chanrec.engine import Trainer
    from chanrec.model import build_model

    root = Path(__file__).resolve().parent.parent
    cfg = Config.load(root / "configs" / "deep_interp_rx64_cascade96.yaml")
    cfg.validate()
    if not Path(cfg.loss.cascade_ckpt).is_file():
        return
    cfg.runtime.device = "cpu"
    model = build_model(cfg.mask, cfg.net, cfg.geometry)
    keep = keep_idx_for_task(cfg.data.task, cfg.mask.total_channels)
    model.mask_layer.cfg.trainable = False
    model.mask_layer.freeze(mask_from_keep_idx(keep, cfg.mask.total_channels))
    t = Trainer.__new__(Trainer)
    t.cfg, t.device, t.step = cfg, torch.device("cpu"), 0
    t.stage2, t.stage2_mask = t._build_stage2()
    assert not any(p.requires_grad for p in t.stage2.parameters())

    torch.manual_seed(0)
    gt = torch.randn(1, 2, cfg.geometry.num_time_samples, cfg.mask.total_channels)
    pred, mask, _ = model(gt)
    out = t._cascade_compose(pred)
    m64 = mask.reshape(-1) > 0.5
    m96 = t.stage2_mask.reshape(-1) > 0.5
    assert int(m64.sum()) == 64 and int(m96.sum()) == 96
    assert bool((m64 <= m96).all())
    assert torch.allclose(out[..., m64], gt[..., m64], atol=1e-4)
    assert torch.allclose(out[..., m96 & ~m64], pred[..., m96 & ~m64], atol=1e-4)


def test_cascade_frozen_weights_do_not_move_then_resume_unfreezes():
    """The schedule is a lie if Adam updates stage 2 while requires_grad is False, or if
    resume into the joint phase leaves it frozen."""
    import tempfile

    from chanrec.data import DataConfig
    from chanrec.engine import Trainer, build_optimizer, build_scheduler

    grid, geom = 32, ArrayGeometry(num_channels=32, num_time_samples=16)
    s2cfg = Config(geometry=geom,
                   mask=MaskConfig(total_channels=grid, active_channels=24, mode="block"),
                   net=NetConfig(width=8, arch="wcbadl"),
                   data=DataConfig(task="rx96a_to_128"))
    stage2 = ReceiverChannelRecoveryNet(s2cfg.mask, s2cfg.net)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "stage2.pt"
        torch.save({"model": stage2.state_dict(), "config": s2cfg.to_dict()}, path)
        cfg = Config(geometry=geom,
                     mask=MaskConfig(total_channels=grid, active_channels=16, mode="block"),
                     net=NetConfig(width=8, arch="wcbadl"),
                     data=DataConfig(task="rx64_to_128", mask_policy="fixed"),
                     loss=LossConfig(cascade_ckpt=str(path), cascade_unfreeze_step=2))
        t = Trainer.__new__(Trainer)
        t.cfg, t.device, t.step = cfg, torch.device("cpu"), 0
        t.stage2, t.stage2_mask = t._build_stage2()
        t.stage2_params = [p for n, p in t.stage2.named_parameters()
                           if not n.startswith("mask_layer.")]
        snap = [p.detach().clone() for p in t.stage2_params]
        t._sync_stage2_grads()
        opt = build_optimizer(ReceiverChannelRecoveryNet(
            cfg.mask, cfg.net), cfg, extra_params=t.stage2_params)
        # Frozen step: backward through compose, then Adam. Stage 2 must not move.
        gt = torch.randn(1, 2, 16, grid)
        pred = torch.randn(1, 2, 16, grid, requires_grad=True)
        t._cascade_terms(t._cascade_compose(pred), gt,
                         torch.ones(1, grid))[0].backward()
        opt.step()
        assert all(torch.equal(p, s) for p, s in zip(t.stage2_params, snap))

        t.step = 2
        t._sync_stage2_grads()
        assert all(p.requires_grad for p in t.stage2_params)
        opt.zero_grad()
        pred2 = torch.randn(1, 2, 16, grid, requires_grad=True)
        t._cascade_terms(t._cascade_compose(pred2), gt,
                         torch.ones(1, grid))[0].backward()
        opt.step()
        assert any(not torch.equal(p, s) for p, s in zip(t.stage2_params, snap))


# ------------------------------------------------------------------ standalone runner

def _main() -> int:
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:                       # noqa: BLE001
            failed.append((name, exc))
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    torch.manual_seed(0)
    sys.exit(_main())
