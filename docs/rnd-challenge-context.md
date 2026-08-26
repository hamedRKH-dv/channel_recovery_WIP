# Channel recovery — R&D context for later AI sessions

This is a **problem / constraint / idea** brief, not a model leaderboard.
Attach it when starting a new session. Prefer this file over re-deriving
the science from configs.

Companion presentation (open beside chat):
`~/.cursor/projects/home-hamedr-Darkvision-channel-recovery-WIP/canvases/rnd-challenge-context.canvas.tsx`

File-level map of the two codebases: `docs/ml-engineer-guide.md`.
Densify measurements and kill rules: `docs/NEXT.md`.

---

## 1. The problem

Immersion UT records a complex analytic IQ time series on each receiver
element: \(I(t)+iQ(t)\). The array has a hardware keep-mask. Live elements
are **measured**. The rest are **holes**. A downstream DAS beamformer needs
a dense aperture. The network invents the missing channels.

**Product constraint:** measured channels pass through unchanged
(identity lock / `dc_mode=replace`). The net owns only the holes.

Production fill is linear interpolation in channel index (plus TX-delay
compensation when steered). That is the classical baseline, not the
scientific ceiling.

---

## 2. Two tasks, not two products

| Task | Grid | Live | Holes | Labels on holes? |
|---|---|---|---|---|
| `rx64_to_128` | 128 | evens | odds | **Yes** |
| `rx96a_to_128` | 128 | `n % 4 != 3` | every 4th | **Yes** |
| `rx128_to_256` | 256 | evens (original 128) | virtual odds | **No** — freeze stores zeros |

Keep rules: `inference_qc/sampling.py`, `chanrec/deep_interp.py`
(`keep_idx_for_task`).

- **Recovery** (64/96→128): supervised. Complex IQ, envelope, beam,
  coherence, k-space vs GT are valid.
- **Densify** (128→256): no labels on the deliverable slots.
  `iq_missing` vs stored zeros is not a score (“not zero” ≠ “wrong”).

Three steering looks exist for the same shot: Zero, Neg, Pos. A 3-angle
net sees all three (`[B,6,T,N]`). A 1-angle net is run three times.
**Comparing a 3-angle pooled metric to a 1-angle Zero metric compares
inputs, not methods.**

---

## 3. Physics that constrain every idea

### Envelope ⊥ phase

Analytic amplitude and phase carry independent information
(Oppenheim & Lim 1981). `envelope()` is \(\sqrt{I^2+Q^2}\).

A complex L2 (`w_iq`) can sit at “good phase, mediocre magnitude”.
That is why `w_env` exists on recovery, and why distillation copies
**envelope only**.

### The 128 grid is already aliased

At 4 MHz and 0.3 mm effective pitch, `pitch/λ ≈ 0.81` (threshold 0.5).
Line-1 numbers are relative to an aliased target. The 256 grid at
0.15 mm is the first non-aliased geometry (`pitch/λ ≈ 0.405`).

Filling 256 odds requires **super-Nyquist** spatial content. Linear
interpolation is the minimum-norm zero-out-of-band solution, so it is
the attractor of GT-free objectives. Measurement-splitting (SSDU)
never asks for that band.

### Production fill is a split teacher

`scripts/probe_phase_predictability.py`, 64 labelled val frames, 2× holes:

| fill | complex NMSE | envelope NMSE | amp-weighted cos(Δφ) |
|---|---|---|---|
| zero | 1.00 | 1.00 | — |
| linear / prod | **1.78** | **0.27** | **−0.04** (chance) |

Take magnitude. Refuse phase. A complex L2 to prod teaches a
deterministic wrong phasor, which is worse than zero-fill.

### Geometry still assumed

`pitch`, `fs`, `tx_angle` are assumed (0.3/0.15 mm, 40 MHz, 0°), not
in the freeze. Confirm before quoting DAS SSIM as a product claim.
Steered prod baselines need exported TX delays (`CAPTURE_REQUEST.md`).

---

## 4. Ideas that still hold

| Idea | Why it exists | Valid on |
|---|---|---|
| Haar DWT/IWT downsample | Lossless; two levels only (`T=204`); phase not killed by max-pool | Student body (`chanrec/wcbadl.py`) |
| Deep BN U-Net + 3-look fuse | Four scales; shared encoder across looks; envelope | Frozen friend teachers only |
| Energy-normalised NMSE | 1.0 = zero-fill; weights mean what they say | Every `chanrec` loss |
| `w_env` vs GT | Breaks the complex-L2 stationary point | Recovery only |
| Envelope-only KD | Heterogeneous bodies → output-level only (no FitNets) | 3-angle student; `w_teacher_iq=0` |
| Beam / coherence / k-space | Score what DAS sees | Recovery vs GT |
| `w_hidden` (SSDU) | Only labelled densify channels | Densify **anchor**, not select metric |
| Cycle + EI | Phase via the measurement operator | Densify phase; not alone |
| `w_prod_env` | First odd-slot amplitude term that does not teach prod phase | Densify; do not stack with a second envelope teacher |
| Random AFE-legal masks | Many legal layouts; ship one pin | Recovery; not cascade |
| `--init-from` warm-start | Body transfer; fresh opt/EMA | New recipe from an old body. 64 from 96 3ch is the lever. |

Open justified bets:

1. **Odd-element capture** — if 256 odds are muxed off, not missing,
   a static even/odd pair gives supervised 256 GT. Self-sup cannot
   invent super-Nyquist content (`docs/CAPTURE_REQUEST.md`).
2. **Residual on prod after an envelope pin** (`prod_init`). Starts
   at prod parity. d3pp1 tried the architecture with no data term and
   diverged.

---

## 5. Closed paths — do not retry without a new measurement

| Path | Failure |
|---|---|
| Moveout / NoGL align | Coherence gain was a static per-channel ramp. Locked by test. |
| Complex L2 to prod | Phase worse than random; complex NMSE 1.78. |
| Neighbor DTW as the odd loss | Envelope-only → chance phase, worst densify coherence. |
| SSDU / `nmse_hidden_evens` as headline | Proxy anti-correlates with image (ρ ≈ −0.8). On labelled 2× closed ~12% of the supervised gap then reversed. Phase ≈ random. |
| Cycle+EI, no data term (d3pp1) | Magnitude runaway (`iq_missing` ~ 1e17). |
| Fade `w_prod_env` with nothing behind it | Same explosion class. |
| FitNets feature matching | Haar space ≠ BN-pool space. |
| Residual-on-prod then drop `prod_init` | Holes become the delta. `--resume` cannot change a forward flag. |
| Band-limit / anti-grating prior | Prod already has zero super-Nyquist energy; prior cannot beat it. |
| Rank 3-angle vs 1-angle on one pooled number | Steered looks are harder; compares inputs. |

---

## 6. Loss vocabulary (when a weight may be non-zero)

All terms O(1) via `masked_nmse` unless noted. Defined in
`chanrec/losses.py`.

| Term | Scores | Recovery | Densify |
|---|---|---|---|
| `w_iq` | Complex IQ vs GT | Main label | **Off** (odds are zeros) |
| `w_env` | Envelope vs GT, holes | Amplitude, no phase | **Off** (trains silence) |
| `w_phase` | 1 − amp-weighted cos(Δφ) | Optional | Self-restricts to labelled evens |
| `w_beam` / `w_coherence` / `w_kspace` | DAS / CF-SLSC / spectrum vs GT | Yes | Off unless full aperture is real |
| `w_teacher_env` | Envelope vs frozen friend | Soft; `< w_env` and `< w_iq` | Soft odd envelope if not using prod |
| `w_teacher_iq` | Complex IQ vs teacher | **0** | **0** |
| `w_prod_env` | Envelope vs prod, never-measured slots | Off | Yes; exclusive with teacher env |
| `w_hidden` | NMSE on hidden evens | Off | Anchor, not `best_metric` |
| `w_cycle` | Invent odds, recover evens | Usually off | Phase oracle |
| `w_ei` | Odd aperture shift equivariance | Usually off | With cycle |
| `w_dtw` | Soft-lag envelope vs neighbours | Off | Closed |

Load-bearing rules:

- Recovery: `w_teacher_env + w_teacher_iq ≤ w_iq * missing_weight`
  (`Config.validate()`). Soft teacher must not outweigh labels.
- Densify: one envelope teacher on odds (prod **or** kit teacher).
- `prod_env ≈ 0.01` means the net already matched prod envelope,
  not that the weight is unused.
- `cos_odds_vs_prod → 1` means the envelope term leaked into
  teaching prod’s phase. Near 0 is intended.

---

## 7. Two stacks — do not mix the train loops

```
friend (DI / SageMaker)          this repo
training.src.*                   chanrec/
Huber on RMS-scaled IQ           composite NMSE + physics
[B, 6, N, T], RMS then zero      [B, 2A, T, N], no RMS
identity_lock                    dc_mode=replace
```

`inference_qc/` is a zip-and-run QC kit. It vendors friend architectures
and ships `best.pt`. Train here with `.venv`. Load friend weights only
through `chanrec/distill.py` (`load_teacher` / `KitTeacher`).

`KitTeacher` must: RMS over channels that carry energy (recovery = all
128; densify = packed evens on a 256 grid, **including hide_evens
holes that still have energy**), zero keep-mask holes, permute to QC
layout, frozen **fp32** (BN under autocast is invalid), permute and
unscale. Skip any of that and the soft label is garbage.

Teachers in the kit: `branched_96`, `branched_64` (recovery), `v17a`
(densify, envelope-first). Do not retrain them here. The 1-angle
`chanrec` run `deep_interp_rx96a_branched` is **not** their recipe and
is not a teacher.

---

## 8. Train-loop contracts

- **`--init-from`**: body only, step 0, fresh opt / cosine / EMA.
  Correct way to start a new recipe.
- **`--resume`**: full blob including step. Finished run + same
  `max_steps` = immediate exit.
- Select recovery on `iq_missing`. Select densify on an operator
  metric (`cycle`), **never** `nmse_hidden_evens`.
- `mask_policy=random` trains many legal layouts; val stays on the
  pinned task. Cascade **must** be `fixed`.
- Warm-start 64 from a **3-angle 96** body. There is no 3-angle 64
  student to init from.
- Student AMP may be bf16. Teacher is forced fp32.
- Python for train: `.venv` (3.12). Notebooks / ili: `ilipython` (3.11).

---

## 9. What a later session should do

1. Read this file, then the specific YAML / loss you are changing.
2. Name the task (recovery vs densify) before adding a term.
3. If the idea is in §5, stop and ask for a new measurement.
4. If adding a teacher term, keep `w_teacher_iq=0` unless there is
   an explicit ablation request.
5. If changing densify, do not rank by `iq_missing` or hidden-even NMSE.
6. QC after a student moves: `inference_qc` notebooks, ilipython kernel.

Commands already written into the distill / env YAMLs. Do not invent
a new `--init-from` without checking architecture (`n_angles`, `arch`).
