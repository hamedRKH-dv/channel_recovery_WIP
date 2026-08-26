"""
Tests for knowledge-distillation teacher wrapper.  Runs under pytest or standalone:

    python tests/test_distill.py

Design: use a tiny randomly-initialized BranchedMultiAngleUNet (base_channels=4,
no disk I/O) so the suite is fast and dependency-free.  The real-checkpoint test
is skipped unless the 100 MB file is present.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from chanrec.distill import BranchedTeacher
from chanrec.losses import LossConfig, masked_nmse
from chanrec.signal import envelope, fold_angles

# Small geometry so tests finish in < 1 s on CPU.
B, T, N = 2, 32, 128

BRANCHED_96_DIR = Path(__file__).resolve().parent.parent / "inference_qc/checkpoints/branched_96"
V17A_DIR = Path(__file__).resolve().parent.parent / "inference_qc/checkpoints/v17a"


def _tiny_branched() -> nn.Module:
    """Minimal BranchedMultiAngleUNet — same code path as the real checkpoint."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from inference_qc.models import BranchedMultiAngleUNet
    return BranchedMultiAngleUNet(in_channels=6, out_channels=6, base_channels=4,
                                  identity_lock=True)


def _rx96a_mask() -> torch.Tensor:
    """96 of 128 channels measured (even slots at stride 4: n%4 in {0,1,2})."""
    m = torch.zeros(N)
    m[torch.arange(N) % 4 != 3] = 1.0
    return m


# ------------------------------------------------------------------ BranchedTeacher

def test_teacher_output_shape():
    model = _tiny_branched()
    teacher = BranchedTeacher(model)
    sparse = torch.randn(B, 6, T, N)
    mask = _rx96a_mask()
    out = teacher(sparse, mask)
    assert out.shape == (B, 6, T, N), f"expected {(B, 6, T, N)}, got {out.shape}"


def test_teacher_output_detached():
    model = _tiny_branched()
    teacher = BranchedTeacher(model)
    sparse = torch.randn(B, 6, T, N, requires_grad=False)
    out = teacher(sparse, _rx96a_mask())
    assert not out.requires_grad, "teacher output must be detached (no grad)"


def test_teacher_measured_channels_passthrough():
    """identity_lock=True: measured slots in output must equal the full GT."""
    model = _tiny_branched()
    teacher = BranchedTeacher(model)
    mask = _rx96a_mask()
    gt = torch.randn(B, 6, T, N)

    out = teacher(gt, mask)

    m = mask.view(1, 1, 1, N)
    mse = ((out - gt) * m).pow(2).mean()
    assert float(mse) < 1e-6, f"identity_lock failed: mse={float(mse):.2e}"


def test_teacher_rms_matches_qc():
    """QC: scale = rms(full), input = full * keep / scale. Not rms(already-masked)."""
    model = _tiny_branched()
    # spy: capture the tensor the QC model actually sees
    seen = {}
    orig = model.forward

    def _spy(x, keep_mask=None, **kw):
        seen["x"] = x.detach().clone()
        return orig(x, keep_mask=keep_mask, **kw)

    model.forward = _spy
    teacher = BranchedTeacher(model)
    mask = _rx96a_mask()
    gt = torch.randn(B, 6, T, N)
    teacher(gt, mask)

    # QC layout is [B,6,N,T]; rebuild expected unit-RMS masked input
    scales = gt.reshape(B, -1).pow(2).mean(1).sqrt()
    expected = (gt / scales.view(B, 1, 1, 1) * mask.view(1, 1, 1, N)).permute(0, 1, 3, 2)
    assert torch.allclose(seen["x"], expected, atol=1e-6)

    # Wrong path (RMS after zeroing) must NOT match — this is the bug this test guards.
    sparse = gt * mask.view(1, 1, 1, N)
    wrong_s = sparse.reshape(B, -1).pow(2).mean(1).sqrt()
    wrong = (sparse / wrong_s.view(B, 1, 1, 1)).permute(0, 1, 3, 2)
    assert not torch.allclose(seen["x"], wrong, atol=1e-4)


def test_densify_rms_is_kept_only():
    """QC densify: scale = rms(packed 128), not rms(256 with zero odds)."""
    from inference_qc.models import PerAngleUNet
    model = PerAngleUNet(base_channels=4, identity_lock=True, use_mask_channel=True)
    seen = {}
    orig = model.forward

    def _spy(x, keep_mask=None, **kw):
        seen["x"] = x.detach().clone()
        return orig(x, keep_mask=keep_mask, **kw)

    model.forward = _spy
    teacher = BranchedTeacher(model)
    n256 = 32
    keep = torch.zeros(n256)
    keep[0::2] = 1.0
    evens = torch.randn(B, 6, T, n256 // 2)
    gt = torch.zeros(B, 6, T, n256)
    gt[..., 0::2] = evens

    teacher(gt, keep)

    scale = evens.reshape(B, -1).pow(2).mean(1).sqrt()
    expected = (gt / scale.view(B, 1, 1, 1) * keep.view(1, 1, 1, n256)).permute(0, 1, 3, 2)
    assert torch.allclose(seen["x"], expected, atol=1e-6)

    wrong = gt.reshape(B, -1).pow(2).mean(1).sqrt()
    assert not torch.allclose(scale, wrong, atol=1e-4)


def test_densify_rms_survives_hidden_evens():
    """SSDU hides 32 measured evens. The scale must stay rms(packed), not drop by sqrt(2).

    Keying the scale off the live keep mask fails here: the hidden evens still carry GT, so
    the frame does not look 'already zeroed' and the scale falls back to the zero-padded rms.
    """
    from chanrec.distill import _data_rms

    n256 = 32
    evens = torch.randn(B, 6, T, n256 // 2)
    gt = torch.zeros(B, 6, T, n256)
    gt[..., 0::2] = evens
    packed = evens.reshape(B, -1).pow(2).mean(1).sqrt()

    # hide_k equivalent: 4 of the measured evens dropped from the applied mask
    keep = torch.zeros(n256)
    keep[0::2] = 1.0
    keep[[0, 2, 4, 6]] = 0.0

    assert torch.allclose(_data_rms(gt), packed, atol=1e-6)
    # and the wrong answer really is off by sqrt(2)
    padded = gt.reshape(B, -1).pow(2).mean(1).sqrt()
    assert torch.allclose(packed / padded, torch.full((B,), 2.0).sqrt(), atol=1e-3)


def test_teacher_no_nan():
    model = _tiny_branched()
    teacher = BranchedTeacher(model)
    # All-zero sparse (worst case for RMS clamp)
    sparse = torch.zeros(B, 6, T, N)
    out = teacher(sparse, _rx96a_mask())
    assert torch.isfinite(out).all(), "teacher output must be finite even for all-zero input"


# ------------------------------------------------------------------ distillation loss terms

def test_env_distill_term_shape():
    """Envelope NMSE vs a detached teacher prediction is a scalar."""
    student_pred = torch.randn(B, 6, T, N, requires_grad=True)
    teacher_pred = torch.randn(B, 6, T, N).detach()
    mask = _rx96a_mask()
    missing = (1.0 - mask.view(1, 1, 1, N))

    e_p = envelope(fold_angles(student_pred), dim=1).unsqueeze(1)
    e_t = envelope(fold_angles(teacher_pred), dim=1).unsqueeze(1)
    loss = masked_nmse(e_p, e_t, missing)

    assert loss.shape == torch.Size([]), f"expected scalar, got {loss.shape}"
    loss.backward()
    assert student_pred.grad is not None


def test_iq_distill_term_backprop():
    """IQ NMSE vs teacher output differentiates through the student output."""
    pred = torch.randn(B, 6, T, N, requires_grad=True)
    t_pred = torch.randn(B, 6, T, N).detach()
    mask = _rx96a_mask()
    missing = (1.0 - mask.view(1, 1, 1, N))

    loss = masked_nmse(pred, t_pred, missing)
    loss.backward()
    # gradient flows only through missing channels
    g = pred.grad
    assert g is not None
    measured = mask.bool()
    assert g[..., measured].abs().max() < 1e-9, "grad must be 0 on measured channels"
    assert g[..., ~measured].abs().max() > 0, "grad must be nonzero on missing channels"


# ------------------------------------------------------------------ LossConfig fields

def test_loss_config_defaults():
    cfg = LossConfig()
    assert cfg.teacher_ckpt == ""
    assert cfg.w_teacher_env == 0.0
    assert cfg.w_teacher_iq == 0.0
    assert cfg.teacher_decay_steps == 0


def test_loss_config_round_trip():
    """Fields survive dataclasses.asdict → Config.from_dict."""
    from chanrec.config import Config

    cfg = Config()
    cfg.loss.teacher_ckpt = "some/path"
    cfg.loss.w_teacher_env = 0.5
    cfg.loss.w_teacher_iq = 0.1
    cfg.loss.teacher_decay_steps = 30000
    d = cfg.to_dict()
    cfg2 = Config.from_dict(d)
    assert cfg2.loss.teacher_ckpt == "some/path"
    assert cfg2.loss.w_teacher_env == 0.5
    assert cfg2.loss.w_teacher_iq == 0.1
    assert cfg2.loss.teacher_decay_steps == 30000


def test_student_plus_teacher_loss_backprops():
    """W-CBADL 3-angle student + teacher wrapper: env/iq terms finite, grad on missing only."""
    from chanrec.mask import MaskConfig
    from chanrec.model import NetConfig, ReceiverChannelRecoveryNet

    student = ReceiverChannelRecoveryNet(
        MaskConfig(active_channels=96, trainable=False),
        NetConfig(arch="wcbadl", n_angles=3, width=8),
    )
    teacher = BranchedTeacher(_tiny_branched())
    gt = torch.randn(B, 6, T, N)
    pred, mask, _ = student(gt)
    t_pred = teacher(gt, mask)
    missing = 1.0 - mask.detach().view(1, 1, 1, N)
    e_p = envelope(fold_angles(pred), dim=1).unsqueeze(1)
    e_t = envelope(fold_angles(t_pred), dim=1).unsqueeze(1)
    loss = masked_nmse(e_p, e_t, missing) + 0.1 * masked_nmse(pred, t_pred, missing)
    assert torch.isfinite(loss)
    loss.backward()
    g = next(p for p in student.parameters() if p.grad is not None)
    assert torch.isfinite(g.grad).all()


def test_w_env_is_amplitude_only_and_scoped_to_missing():
    """w_env must ignore phase (that is w_phase's job) and ignore measured channels."""
    from chanrec.losses import ChannelRecoveryLoss, LossConfig

    cfg = LossConfig(w_iq=0.0, w_env=1.0, w_beam=0.0, w_coherence=0.0, w_kspace=0.0,
                     missing_weight=0.0, measured_weight=0.0)
    crit = ChannelRecoveryLoss(cfg, None)
    mask = _rx96a_mask()
    gt = torch.randn(B, 6, T, N)

    # identical envelope, phase rotated by 90 deg -> w_env must read ~0
    rot = torch.stack([-gt[:, 1::2], gt[:, 0::2]], dim=2).reshape(B, 6, T, N)
    _, terms = crit(rot, gt, mask, use_beam=False)
    assert terms["env"] < 1e-6, f"w_env saw phase: env={terms['env']:.3e}"

    # wrong amplitude on missing channels only -> w_env must fire
    bad = gt.clone()
    bad[..., ~mask.bool()] *= 3.0
    _, terms = crit(bad, gt, mask, use_beam=False)
    assert terms["env"] > 0.1, f"w_env blind to amplitude: env={terms['env']:.3e}"

    # wrong amplitude on measured channels only -> w_env must ignore it
    bad_m = gt.clone()
    bad_m[..., mask.bool()] *= 3.0
    _, terms = crit(bad_m, gt, mask, use_beam=False)
    assert terms["env"] < 1e-6, f"w_env leaked onto measured: env={terms['env']:.3e}"


def test_distill_cannot_outweigh_labels():
    """On recovery every distilled slot has GT, so KD must not exceed the label weight."""
    from chanrec.config import Config

    cfg = Config()
    cfg.net.n_angles = 3
    cfg.loss.teacher_ckpt = "x"
    cfg.loss.w_iq = 1.0
    cfg.loss.missing_weight = 1.0
    cfg.loss.w_teacher_env = 0.5
    cfg.validate()                      # 0.5 < 1.0, fine

    cfg.loss.w_teacher_env = 1.5        # teacher would override the labels
    try:
        cfg.validate()
    except ValueError as e:
        assert "exceeds the GT weight" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_densify_full_teacher_ok_without_prod():
    from chanrec.config import Config

    cfg = Config()
    cfg.net.n_angles = 3
    cfg.data.task = "rx128_to_256"
    cfg.loss.w_iq = 0.0
    cfg.loss.w_prod_env = 0.0
    cfg.loss.teacher_ckpt = "inference_qc/checkpoints/v17a"
    cfg.loss.w_teacher_env = 0.5
    cfg.loss.w_teacher_iq = 0.5
    cfg.validate()


def test_densify_rejects_prod_plus_teacher():
    from chanrec.config import Config

    cfg = Config()
    cfg.net.n_angles = 3
    cfg.data.task = "rx128_to_256"
    cfg.loss.w_iq = 0.0
    cfg.loss.teacher_ckpt = "inference_qc/checkpoints/v17a"
    cfg.loss.w_teacher_env = 0.5
    cfg.loss.w_prod_env = 1.0
    try:
        cfg.validate()
    except ValueError as e:
        assert "do not stack w_prod_env" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_teacher_without_n_angles_3_rejected():
    from chanrec.config import Config
    cfg = Config()
    cfg.loss.teacher_ckpt = "x"
    cfg.loss.w_teacher_env = 0.5
    cfg.net.n_angles = 1
    try:
        cfg.validate()
    except ValueError as e:
        assert "n_angles=3" in str(e)
    else:
        raise AssertionError("expected ValueError")


# ------------------------------------------------------------------ optional: real checkpoint

import pytest

@pytest.mark.skipif(
    not (BRANCHED_96_DIR / "best.pt").is_file(),
    reason="branched_96 checkpoint not present"
)
def test_real_teacher_load_and_forward():
    """Load the real 100 MB teacher and run a single forward pass."""
    from chanrec.distill import load_teacher
    teacher = load_teacher(BRANCHED_96_DIR, torch.device("cpu"))
    sparse = torch.randn(1, 6, 204, 128)
    mask = _rx96a_mask()
    out = teacher(sparse, mask)
    assert out.shape == (1, 6, 204, 128)
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not (V17A_DIR / "best.pt").is_file(), reason="v17a checkpoint not present")
def test_real_v17a_densify_forward():
    from chanrec.distill import load_teacher
    teacher = load_teacher(V17A_DIR, torch.device("cpu"))
    keep = torch.zeros(256)
    keep[0::2] = 1.0
    gt = torch.zeros(1, 6, 204, 256)
    gt[..., 0::2] = torch.randn(1, 6, 204, 128)
    out = teacher(gt, keep)
    assert out.shape == (1, 6, 204, 256)
    assert torch.isfinite(out).all()
    mse = ((out - gt) * keep.view(1, 1, 1, 256)).pow(2).mean()
    assert float(mse) < 1e-6, f"v17a identity_lock mse={float(mse):.2e}"


if __name__ == "__main__":
    test_teacher_output_shape()
    test_teacher_output_detached()
    test_teacher_measured_channels_passthrough()
    test_teacher_rms_matches_qc()
    test_densify_rms_is_kept_only()
    test_densify_rms_survives_hidden_evens()
    test_teacher_no_nan()
    test_env_distill_term_shape()
    test_iq_distill_term_backprop()
    test_loss_config_defaults()
    test_loss_config_round_trip()
    test_student_plus_teacher_loss_backprops()
    test_w_env_is_amplitude_only_and_scoped_to_missing()
    test_distill_cannot_outweigh_labels()
    test_densify_full_teacher_ok_without_prod()
    test_densify_rejects_prod_plus_teacher()
    test_teacher_without_n_angles_3_rejected()
    print("all tests passed")
