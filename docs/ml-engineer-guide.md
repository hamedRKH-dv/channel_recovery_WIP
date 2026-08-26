# Channel recovery: architectures, two training stacks, and what to do next

A working document for the person training `chanrec` (this repo) and consuming
the friend’s frozen teachers in `inference_qc/`. It is meant to be read once
end-to-end, then used as a map: every claim points at a file.

---

## 0. The physical problem in one page

Immersion UT records a **complex analytic IQ** time series on each receiver
element: \(I(t) + iQ(t)\). The array has a hardware keep-mask. Some elements
are live; the rest are **holes**. The network’s job is to invent the missing
channels so a downstream DAS beamformer sees a dense aperture.

Two **tasks**, not two products:

| Task id | Grid | Live | Holes | Ground truth on holes? |
|---|---|---|---|---|
| `rx64_to_128` | 128 | even indices (`n % 2 == 0`) | odds | **Yes** (those 64 were recorded) |
| `rx96a_to_128` | 128 | `n % 4 != 3` (96 live) | every 4th | **Yes** |
| `rx128_to_256` | 256 | evens (the original 128) | odds (virtual) | **No** — freeze stores zeros there |

Rules live in `inference_qc/sampling.py` and `chanrec/deep_interp.py`
(`keep_idx_for_task`).

**Recovery** (64/96→128) is supervised on the holes. **Densify** (128→256) is
not: the odd slots have no label. That is why recovery can use IQ NMSE vs GT
and densify cannot, and why densify grew `w_prod_env` / cycle / EI.

Three **steering profiles** exist for the same physical shot: ZeroAngle,
NegAngle, PosAngle. A **3-angle** net sees all three in one forward (`6`
real planes = I/Q × 3). A **1-angle** net is run three times. Fair compare
on FF (zero look). LL/TT flatter the fused net — it can borrow across looks.
See `inference_qc/README.md`.

---

## 1. Two codebases (do not mix the train loops)

```
friend  DI / SageMaker          you  this repo
─────────────────────          ─────────────────────────
training.src.*                 chanrec/
train_loop.py, epochs          scripts/train.py, steps
Huber on RMS-scaled IQ         composite NMSE + physics terms
config.json in the zip         YAML + --set
inference_qc/models.py         chanrec/model.py + wcbadl.py
  (vendored copy of friend)
```

`inference_qc/` is a **zip-and-run QC kit**. It is not where you train.
It vendors the friend’s architectures and ships their `best.pt`. Your trainer
loads those weights only through `chanrec/distill.py` (`load_teacher`).

Python for training here: `.venv` (CPython 3.12, torch 2.13+cu130).

```bash
source .venv/bin/activate
```

Notebooks / ili beamform: a separate 3.11 ili env (this repo's `ilipython`
symlink, if present). Not the training `.venv`.

---

## 2. Tensor contracts (the #1 footgun)

Friend / QC kit:

```
x: [B, 6, C, T]     C = spatial channels, T = time
keep_mask: [C]      1 = measured
RMS-normalise the *full* frame, then zero holes
```

You / `chanrec`:

```
iq: [B, 2A, T, N]   A=1 → [B,2,T,N]; A=3 → [B,6,T,N]
                    order [I0,Q0,I1,Q1,I2,Q2]
mask: [N]
no RMS in the student forward
```

`KitTeacher` (`chanrec/distill.py`) is the adapter:

1. Per-frame RMS over channels that actually carry energy
   (`_data_rms`: recovery = all 128; densify = the 128 evens on a 256 grid).
2. Zero holes, permute `[B,6,T,N] → [B,6,N,T]`.
3. Frozen teacher in **fp32** (BatchNorm stats are invalid under autocast).
4. Permute back, multiply the scale back on.

If you skip RMS, the teacher’s BN sees the wrong amplitude and the “soft
label” is garbage. If you RMS after zeroing holes, you under-scale by about
\(\sqrt{\text{keep_frac}}\).

`inference_qc/models.py` `WCBADLAdapter` does the inverse for QC notebooks:
chanrec weights, QC layout.

---

## 3. Architecture: friend’s teacher

**Class:** `BranchedMultiAngleUNet` in `inference_qc/models.py`.
TUFFC 2024-style shared-encoder branched CNN. Checkpoint folders:

- `inference_qc/checkpoints/branched_96` — `task_id: rx96a_to_128`
- `inference_qc/checkpoints/branched_64` — `task_id: rx64_to_128`

**Block:** `Conv → BN → ReLU` twice (`ConvBlock`). Dropout 0.15. Width 48 →
96 → 192 → 384. **Three max-pools** (four spatial scales). That depth is why
the teacher wins **envelope** (low-frequency magnitude structure).

**Branching (this is the “branched” part):**

```
Zero I/Q ── enc ──┐
Neg  I/Q ── enc ──┼── concat pooled ── fuse ── bottleneck
Pos  I/Q ── enc ──┘         │
                            ├── decode₀ + skip₀ → 2 ch
                            ├── decode₁ + skip₁ → 2 ch
                            └── decode₂ + skip₂ → 2 ch
```

Encoder **weights are shared** across angles; fusion is at the coarsest map
plus a `fuse_to_e3` projection concatenated into each decoder. Gaps in one
look can use the other two. That is information a 1-angle net never sees.

**Identity lock** (`identity_lock: true` in their `config.json`):

```
y = y * (1 - keep) + x * keep
```

Measured channels are bit-exact copies of the input. Same contract as your
`dc_mode: replace` (`chanrec/model.py`):

```
return sparse_iq + (1 - m) * out
```

The net only owns the holes. Do not disable this to “let it refine measured
channels” — that is a different product and breaks the hardware story.

**Shipped train recipe** (`branched_96/config.json`):

| Knob | Value | Why it matters to you |
|---|---|---|
| loss | Huber, δ=0.5 | Robust IQ; **no** beam/coh/k-space |
| drop / kept | 1.0 / 0.05 | Almost all gradient on holes |
| normalize | `rms` | BN teacher; your wrapper must match |
| batch / lr | 4 / 3e-4 | Epoch loop, 40 epochs, patience 8 |
| wd | 5e-4 | Heavier than your AdamW default |
| data | lab+run 3ch manifests | Always 3-angle triples |
| in_channels | 6 | **Cannot** consume a 1-angle `[B,2,…]` |

There is also `PerAngleUNet` in the same file (three independent U-Nets, no
fuse). The shipped teachers are **branched**, not per-angle.

**Do not retrain this in `chanrec`.** You already have `best.pt`. Your
1-angle run `deep_interp_rx96a_branched` used `net.arch=branched` **inside
chanrec** (your losses, 1 look, 20k steps). That is not their recipe. It
lost to `rx96a_best_beam` on `iq_missing` (0.308 vs 0.250). Ignore it as a
teacher.

---

## 4. Architecture: your student (W-CBADL)

**Class:** `WCBADLBody` in `chanrec/wcbadl.py`. Wang et al., AI Geosciences
2022 idea: Haar wavelet U-Net + CBAM. ~1.8 M params on the 3-angle densify
run (log line `parameters: 1.81 M`).

**Why Haar, not max-pool:** DWT/IWT are **fixed linear** (not learned).
Two levels only — `T=204`, `N=128` cannot survive four pools without
starving time. Lifting is lossless: high-frequency phase detail is not
thrown away by a 2×2 max. That is the claimed reason the student wins
**phase / coherence** while the deeper BN U-Net wins **envelope**.

```
x [B, in_ch, T, N]
  enc0  (conv+CBAM, width 48)
  Haar DWT → enc1
  Haar DWT → bottleneck
  IWT + skip → dec1
  IWT + skip → dec0
  head → [B, 2A, T, N]
```

`in_ch` is `2A` or `2A+1` if `feed_mask=true` (you do). Only `enc0` and
`head` change when you go 1-angle → 3-angle. **`--init-from` transfers the
whole body**; mismatched first/last convs are skipped
(`transfer_body_weights` in `chanrec/engine.py`). That is why every serious
run warm-starts.

**CBAM:** channel attention then spatial attention after each residual
block. Cheap, no extra deps.

**Not interchangeable with NAFNet / dilated.** Those are other `net.arch`
values. You cannot `--init-from` W-CBADL into them.

---

## 5. Your training loop (what “a run” actually is)

`scripts/train.py` → `Trainer.fit` (`chanrec/engine.py`).

- **Steps, not epochs.** Typical 20k–60k. `val_every` 500.
- **AMP bf16** on the student. Teacher forced fp32.
- **Cosine LR** after `warmup_steps` (500) down to `min_lr_frac=0.02`.
- **EMA** (`ema_decay=0.999`). Val uses EMA. `--init-from` **rebuilds** EMA
  from the loaded weights (old bug: EMA was snapshotted from random init).
- **`--resume path`:** full blob — weights, opt, sched, scaler, **step**,
  EMA. Continues the same run. If `step >= max_steps`, the loop exits
  immediately.
- **`--init-from path`:** body transfer only. Step = 0, fresh opt / cosine /
  EMA. **This is the correct way to start a new recipe from an old body.**

Select metric: `runtime.best_metric`. Default is `rf_nmse_missing`, but
**validate() logs `iq_missing`**, so several runs never wrote `best.pt`
(`rx96a_best_beam` is one). When you launch a new run, set
`runtime.best_metric=iq_missing` (recovery) or `cycle` (densify E1).

**Mask policy**

| Policy | Train | Val / ship |
|---|---|---|
| `fixed` | pinned task layout | same |
| `random` | new AFE-legal 96 (or 64) every step | pinned `rx96a` / `rx64` |
| `hide_evens` | densify: drop `hide_k` live evens (SSDU) | pinned hide set |

`random` is why 96 generalises to the shipped `n % 4 != 3` mask. Cascade
**must** be `fixed`: a random 64 can include `n % 4 == 3`, which is stage 2’s
hole.

---

## 6. Losses — recovery vs densify vs distill

Every term is **energy-normalised NMSE** (`masked_nmse` in
`chanrec/losses.py`). 1.0 = what zero-filling scores. Weights are therefore
meaningful (a raw B-mode MSE would be ~1e-2 and `w_beam=1` would do nothing).

### Recovery (64/96→128) — you

Holes have GT.

| Term | Typical | What it scores |
|---|---|---|
| `w_iq` | 1.0 | Complex IQ NMSE; missing vs measured split |
| `w_env` | 0 or 0.5 | Envelope vs **GT** (amplitude only) |
| `w_beam` | 0.25 or 1.0 (`best_beam`) | Differentiable DAS image |
| `w_coherence` | 0.5 | Channel coherence |
| `w_kspace` | 0.25 | Spatial spectrum |
| `w_teacher_env` | 0.25 on distill | Envelope vs **frozen friend**, holes only |
| `w_teacher_iq` | **0** on distill | Do not copy teacher phase |

`best_beam` is the same 96 W-CBADL body with `w_beam=1.0`. Best val
`iq_missing` **0.250 at step 6k**, still 0.251 at 20k. Plateaued. Prod
interp on the same task is **1.68** — prod is not dominating 96.

### Friend recovery — them

Huber on RMS IQ, drop/kept 1.0/0.05. No image term. That is a different
optimum: smoother envelopes, weaker phase. Distill is how you steal only
the envelope.

### Densify (128→256) — you, E1 / E3

Odds have **no GT**. `w_iq` on odds vs the stored zeros is meaningless
(`iq_missing` ~2.5 is “not zero”, not “wrong”).

| Term | E1 `prodenv` | Role |
|---|---|---|
| `w_prod_env` | 1.0, **no decay** | Envelope vs production linear fill, **odds only**. Phase of prod is below chance (cos ≈ −0.04). Take mag, refuse phase. |
| `w_cycle` | 0.25 | Invent odds, recover evens from odds. Phase via the measurement operator. |
| `w_ei` | 0.5 | Equivariant imaging, odd aperture shift. |
| `w_hidden` | 1.0 | NMSE on SSDU-hidden **evens** (the only labelled channels). |

`prod_env ≈ 0.01` means you already **match** prod’s envelope, not that the
weight is off. E1 keeps `prod_decay_steps: 0` on purpose. Pulling the pin
with no other data term is **d3pp1**: `iq_missing` 1.6e17.

E3 (`prodenv_decay`, and your live
`runs/deep_interp_rx128_256_3ch_prodenv_decay_from_e1`) fades
`w_prod_env → 0` over `prod_decay_steps` (you set **2000**), then cycle+EI
must hold the odds. Kill if `iq_missing` > ~1e3 after the cut, or
`nmse_hidden_evens` is exactly 0.

`cos_odds_vs_prod` near 0 is **intended**. Toward 1 = the envelope term
leaked into teaching prod’s bad phase.

---

## 7. Why distill (and why not on 1-angle)

Claim in `configs/deep_interp_rx96a_3ch_wcbadl_distill.yaml`, grounded in
Oppenheim & Lim 1981 (analytic amplitude and phase carry independent
information):

- Teacher: deeper, fused, envelope-strong, phase-weak.
- Student: Haar, phase-strong, envelope-weaker on holes.
- Distill **envelope only** (`w_teacher_env`). Leave `w_teacher_iq=0`.
- Hard GT stays on (`w_iq=1`, `w_env=0.5`). Teacher is a **soft prior**,
  not a replacement label. The minimiser of
  \(\|env(x)-env(GT)\|^2 + w\|env(x)-env(teacher)\|^2\) is **not** GT;
  `w` is kept smaller than `w_env` so labels win.

**FitNets (feature matching) is not used.** Intermediate maps are
Haar-space vs BN-pool-space. Output-level KD only (`chanrec/distill.py`).

The teacher is **3-angle**. `KitTeacher.forward` expects `[B,6,T,N]`.
`rx96a_best_beam` is 1-angle. You cannot plug that student into the distill
YAML without changing the data source to `deep_interp_3ch`.

On 1-angle, your `best_beam` already **beats** your 1-angle branched on
envelope. There is no 1-angle friend teacher in the kit that wins that
comparison. Distill is a **3-angle** move.

Control **before** distill (holes have GT — cheaper than KD):

`configs/deep_interp_rx96a_3ch_wcbadl_env.yaml` — `w_env=0.5` vs GT, no
teacher. If that closes the envelope gap, skip KD.

---

## 8. Checkpoint map (what is whose)

### Friend, in `inference_qc/checkpoints/`

| Folder | What | Use as |
|---|---|---|
| `branched_96` / `branched_64` | SageMaker branched teachers | **Frozen teacher only** |
| `v13` / `v17a` | Friend densify (3ch) | QC baseline, not your train loop |
| `wcbadl_rx96a_3ch` | **Your** 3ch student, copied out | Distill `--init-from` |
| `wcbadl_rx96a` | Your `newfreeze` 1-angle | 1-angle body |
| `wcbadl_rx64` | Your 64-from-96 | 64 body |
| `wcbadl_rx128_256_prodenv` | Your E1 densify export | QC |

Friend also ran SageMaker W-CBADL `random_k` (notebook table: val
`drop_nrmse` 0.62 / 0.69). That is an **old student**. Yours replaced it.

### Your `runs/` that matter

| Run | Status (21 Aug) | Verdict |
|---|---|---|
| `rx96a_best_beam` | done 20k, no `best.pt` | Best 1-angle. Plateau. Optional half-LR ft. |
| `rx96a_nafnet` | done | Lost, wrong arch. Dead. |
| `rx96a_branched` | stopped ~18.5k | 1-angle chanrec branched. Lost. Not the teacher. |
| `rx64_best` | done 30k, `iq_missing` 0.557 | Best 64 family. |
| `rx64_best_residual(+_scratch)` | done | `prod_init` residual. **Lost** (0.63 / 0.66). Do not continue. |
| `rx64_cascade96` | dead ~2.5k / 50k | Compose 64→96→128. Not distill. |
| `rx128_256_3ch_prodenv` | died ~45k / 60k | E1 permanent pin. `best.pt` is the scaffold. |
| `rx128_256_3ch_prodenv_decay_from_e1` | launched 21 Aug | E3 from E1 body, 2k fade. Watch the cut. |

Residual → non-residual by `--resume`: **wrong**. `prod_init` is a forward
flag. The head learned `out ≈ GT − prod`. Drop the flag and holes become
the delta. `rx64_best` already is the non-residual and won.

---

## 9. What you should do (ordered)

GPU: one 3090. Do not stack trains.

1. **Let E3 densify finish or die cleanly.**
   Screen `chanrec_prodenv_decay`.
   `runs/deep_interp_rx128_256_3ch_prodenv_decay_from_e1`.
   After step 2000, `prod_env_w` must be 0. Kill if odds explode.
   This does **not** produce labelled-true 256 envelope; it produces
   operator-consistent odds.

2. **Do not retrain `branched_*`.** Point distill at the folders that
   already exist.

3. **3-angle recovery — next train after GPU is free.**

   Optional control:

   ```bash
   python scripts/train.py \
     --config configs/deep_interp_rx96a_3ch_wcbadl_env.yaml \
     --init-from inference_qc/checkpoints/wcbadl_rx96a_3ch/best.pt
   ```

   Distill (the written path):

   ```bash
   python scripts/train.py \
     --config configs/deep_interp_rx96a_3ch_wcbadl_distill.yaml \
     --init-from inference_qc/checkpoints/wcbadl_rx96a_3ch/best.pt
   ```

   Then 64, from the 96-distill body (64 is harder; transfer is the lever):

   ```bash
   python scripts/train.py \
     --config configs/deep_interp_rx64_3ch_wcbadl_distill.yaml \
     --init-from runs/deep_interp_rx96a_3ch_wcbadl_distill/best.pt
   ```

   Teacher paths are already in those YAMLs:
   `inference_qc/checkpoints/branched_96` and `branched_64`.

4. **1-angle `best_beam` — only if you still care about one-look capture.**
   New dir, **not** `--resume` into the finished 20k run:

   ```bash
   python scripts/train.py \
     --config configs/deep_interp_rx96a_best_beam.yaml \
     --init-from runs/deep_interp_rx96a_best_beam/last.pt \
     --set optim.net_lr=5.0e-5 optim.max_steps=15000 \
           runtime.out_dir=runs/deep_interp_rx96a_best_beam_ft \
           runtime.wandb_run=rx96a_best_beam_ft \
           runtime.best_metric=iq_missing
   ```

   Kill if val `iq_missing` is not `< 0.248` by ~5k. Then ship `last.pt`
   and stop.

5. **QC** after a student moves: `inference_qc` notebooks, kernel
   **ilipython**, `InferenceQC` / ham path. Not the DI `_find_di_root`
   cell.

---

## 10. Concepts worth actually learning (with this repo as the lab)

Read these in order. Each is a real lever in the code, not vocabulary.

1. **Analytic signal / envelope vs phase** — `envelope()` in
   `chanrec/signal.py`. Why a complex L2 can sit at “good phase, mediocre
   mag” (stationary for `w_iq`). Why `w_env` exists. Oppenheim & Lim 1981
   is the one-liner justification for envelope-only KD.

2. **Energy-normalised NMSE** — `masked_nmse`. Why 1.0 = zero-fill. Why
   prod’s **complex** NMSE on odds can be *worse* than zero (1.78) while
   its **envelope** NMSE is 0.27.

3. **Data consistency / identity lock** — `dc_mode=replace` vs
   `residual` vs `none`. `prod_init` seeds holes with linear fill *before*
   the net; that changes what the head must output.

4. **Haar DWT as a lossless downsample** vs max-pool. Why two levels, why
   phase survives.

5. **Response-based KD vs FitNets.** Heterogeneous teachers → output only.
   RMS + layout wrapper is part of the method, not plumbing.

6. **SSDU / hide_evens** — the only labelled densify term (`w_hidden`).
   Why `best_metric` must not be `nmse_hidden_evens` (`NEXT.md` §8).

7. **Cycle and EI as phase oracles when there is no odd GT.** Also why
   they are not enough alone (d3pp1). Equivariant Splitting
   (arXiv 2510.00929) is the paper the E-arm comments cite.

8. **`--init-from` vs `--resume` vs cosine floor.** Finished run +
   `--resume` + same `max_steps` = no-op. Finished run + `--init-from` +
   same LR = wash. Half LR, new `out_dir`.

9. **AFE-legal masks and the shipped layout.** Train `random`, eval
   pinned. Never score a randmask-trained 64 cascade on a uniform 64.

10. **Single- vs three-angle fairness** at BF time (README). If you
    compare `best_beam` to `branched_96` on TT, you are not comparing
    models — you are comparing *inputs*.

---

## 11. File index

| Path | Open when |
|---|---|
| `inference_qc/README.md` | QC, model list, 1ch vs 3ch compare |
| `inference_qc/models.py` | Friend nets + QC↔chanrec adapter |
| `inference_qc/sampling.py` | Keep-mask rules |
| `inference_qc/checkpoints/branched_96/config.json` | Exact friend recipe |
| `chanrec/wcbadl.py` | Your body |
| `chanrec/model.py` | Mask, `prod_init`, `dc_mode`, reconstruct |
| `chanrec/distill.py` | Teacher wrapper |
| `chanrec/losses.py` | Every weight |
| `chanrec/engine.py` | Train loop, prod decay, teacher terms |
| `chanrec/deep_interp.py` | Zarr rows, task keep_idx |
| `configs/deep_interp_rx96a_3ch_wcbadl.yaml` | 3ch student |
| `configs/deep_interp_rx96a_3ch_wcbadl_env.yaml` | Envelope-vs-GT control |
| `configs/deep_interp_rx96a_3ch_wcbadl_distill.yaml` | KD 96 |
| `configs/deep_interp_rx64_3ch_wcbadl_distill.yaml` | KD 64 |
| `configs/deep_interp_rx128_256_3ch_prodenv.yaml` | E1 densify |
| `configs/deep_interp_rx128_256_3ch_prodenv_decay.yaml` | E3 densify |
| `docs/NEXT.md` | Densify history and kill rules |
| `scripts/viz_channels.py` | Channel-domain panels |
| `scripts/train.py` | CLI: `--config`, `--set`, `--init-from`, `--resume` |

---

## 12. Glossary

| Term | Meaning here |
|---|---|
| Hole / missing | Channel the hardware did not record (or virtual odd on 256) |
| Keep / measured | Live element |
| Prod / prod_interp / prod_densify | Classical linear (+ TX-delay on 256) fill |
| Envelope | \(\sqrt{I^2+Q^2}\) |
| Identity lock / DC replace | Copy measured channels through unchanged |
| `iq_missing` | Complex NMSE on holes (recovery: vs GT; densify: vs zeros — do not treat as a score) |
| `rf_nmse_missing` | Same idea in `evaluate.py` / baselines table |
| E1 / E3 | Permanent prod-env pin / fade-then-operators |
| d3pp1 | Cycle+EI, no data term; magnitude runaway |
| Kit | `inference_qc` zip |
| Teacher | Frozen friend branched (or kit per-angle), never trained here |
| Student | Your W-CBADL in `chanrec` |
