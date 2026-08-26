# Next steps — methods, architectures, losses

Ordered for an ML engineer taking ownership. Do the measurement work before inventing new
networks. Every idea below should be judged on **`rf_nmse_missing` + phase vs
`prod_interp`** (production `kernel_interpolate` baseline), preferably on `--split test`.

---

## Current state (Aug 17 2026) — all numbers from actual runs

### Line 1: supervised 96/64 → 128

Full baseline table, `--split test --frames 64` (64 held-out frames, ZeroAngle + steered):

#### rx96a (96/128, fixed layout, `runs/deep_interp_rx96a/best.pt`)

| method | `rf_nmse_missing` ↓ | `chan_corr_missing` ↑ | `phase_rmse_missing_rad` ↓ | `bmode_ssim` ↑ |
|---|---|---|---|---|
| no_recovery | 1.000 | 0.000 | — | 0.758 |
| nearest_neighbor | 2.049 | 0.453 | 1.659 | 0.757 |
| linear_interp | 1.559 | 0.385 | 1.672 | 0.790 |
| **prod_interp** | **1.559** | **0.385** | **1.672** | **0.790** |
| **learned_mask** | **0.219** | **0.898** | **0.955** | **0.871** |

**Network vs production: 7.1× better NMSE, 0.72 rad less phase error.**

#### rx64 randmask (64/128, random-layout training, `runs/deep_interp_rx64_randmask/best.pt`)

| method | `rf_nmse_missing` ↓ | `chan_corr_missing` ↑ | `phase_rmse_missing_rad` ↓ | `bmode_ssim` ↑ |
|---|---|---|---|---|
| no_recovery | 1.000 | 0.000 | — | 0.603 |
| nearest_neighbor | 2.049 | 0.452 | 1.660 | 0.626 |
| linear_interp | 1.550 | 0.383 | 1.670 | 0.656 |
| **prod_interp** | **1.550** | **0.383** | **1.670** | **0.656** |
| **learned_mask** | **0.312** | **0.843** | **1.175** | **0.723** |

**Network vs production: 5.0× better NMSE, 0.50 rad less phase error.**

Note: `prod_interp` and `linear_interp` are **numerically identical** here because both
evaluation splits include steered frames where we apply zero TX delays (an approximation).
On ZeroAngle frames zero delays are exact; on steered frames production would differ
once Session-exported delay arrays are loaded. The `prod_fill_128` function accepts
`tx_delays_us` for that upgrade path.

P0 randmask beats fixed on random-layout robustness at eval time (0.312 vs ~1.07 on an
unseen layout), but its headline NMSE is higher than fixed. At 64/128 the problem is
sufficiently ill-posed that training diversity hurts single-layout accuracy. **Geometry
root cause:** both 64 and 96 on the 0.3 mm grid have `pitch/λ = 0.81` at 4 MHz — the
full 128-element reference is itself spatially aliased. Line-1 numbers are relative to
a broken ground truth.

### Line 2: unsupervised 128 → 256 (SSDU, no odd-slot labels) — CLOSED, Aug 17 2026

All three runs trained to 60k. The deliverable eval (`eval_densify256.py`, 32 ZeroAngle
val frames) is **in**, and it reverses the ranking the training proxy gave.

| Model | `nmse_hidden_evens` ↓ | grating ↓ | coherence ↑ | SSIM vs DAS128 ↑ | SSIM vs prod |
|---|---|---|---|---|---|
| zero-fill sparse | — | 0.500 | 0.000 | — | — |
| **prod linear densify** | **0.894** | **0.038** | **0.804** | **0.892** | — |
| D1 SSDU (`w_hidden=1`) | 0.101 | 0.516 | 0.051 | 0.611 | 0.621 |
| D2 +DTW (`w_dtw=0.25`) | 0.100 | 0.494 | 0.013 | 0.275 | 0.260 |
| D3 +cycle (`w_cycle=0.25`) | 0.096 | 0.038 | 0.773 | 0.858 | 0.955 |
| d0 (rx64 transfer, §0b) | 0.242 | 0.101 | 0.685 | 0.868 | 0.923 |

**1. The SSDU proxy is anti-correlated with the deliverable (Spearman ρ ≈ −0.8).**
Prod produces the best image and scores *worst* on the proxy by 9×. d0 — a checkpoint
never trained on this task at all — has the worst proxy score of any network and the
best network image. Ranking by proxy is close to ranking by image quality reversed.
`nmse_hidden_evens_prod` is computed by refilling prod from the visible evens only
(`prod_linear_densify_256(..., element_ids=...)`); scoring prod on the default keep set
leaks the hidden channels and trivially returns ~0.

**2. No SSDU variant beats prod.** D3 has *converged to reproducing* prod
(`ssim_net_vs_prod = 0.955`) and is slightly worse against the true DAS-128 reference
(0.858 vs 0.892) and on coherence (0.773 vs 0.804). The grating win (0.0377 vs 0.0382)
is a 1.3% wash.

**3. Only the cycle loss does real work.** With `dc_mode=replace` the measured evens are
copied through, so the network owns *only* the odd slots — and D1's `w_hidden` term has
zero gradient there ([`losses.py`](../chanrec/losses.py) `iq_hidden` masks to hidden
evens). D1 therefore fills odds with garbage (grating 0.516 ≈ zero-fill 0.500). D2's DTW
reaches the odds but matches *envelopes only*, giving right amplitude with wrong phase —
worse than nothing for a coherent beamformer (coherence 0.013, lowest of all). D3's cycle
term is the only one constraining odd-slot phase, because recovering the evens from odds
alone requires the odds to carry the correct complex field.

**Why prod is the fixed point, not a coincidence.** The 128 measured channels sit on a
0.3 mm effective grid (`pitch/λ = 0.81` — already aliased). Filling odd slots requires
spatial frequencies *above* that grid's Nyquist. SSDU splits measurements *within* the
measured band, so the proxy task never requires super-Nyquist extrapolation and the
training signal contains nothing about it. Linear interpolation is the minimum-norm
solution with zero energy above Nyquist, so it is the natural attractor of any GT-free
objective on this operator. Confirmed independently in the SSL literature: measurement
splitting cannot recover out-of-band content ([SSIBench, 18 methods](https://arxiv.org/html/2502.14009v5);
[scale-equivariant imaging](https://doi.org/10.48550/arxiv.2312.11232)).

Geometry note: line 2 is the *first* geometry in this project where the 256-element
reference is not spatially aliased (`pitch/λ = 0.405` vs 0.5 threshold). Line-1 numbers
were relative to an aliased target; line-2 DAS images are physically meaningful.

---

## 0. Gating measurements — 0a/0b DONE (Aug 17 2026)

### 0a. eval_densify256 on D1/D2/D3 — DONE
Results in the table above; artifacts in `runs/densify256_eval/{d1,d2,d3}/metrics.json`.
Verdict: **nothing beats prod.** D3 reproduces it (`ssim_net_vs_prod = 0.955`).

### 0b. Proxy calibration — DONE, proxy FAILED
Two independent calibrations, both no-training:

1. **prod on the proxy** (`nmse_hidden_evens_prod = 0.894`) — the best image scores 9×
   worse than D1, the worst image.
2. **d0 transfer** (`runs/densify256_eval/d0/`) — the `rx64_randmask` checkpoint, never
   trained on this task, scores worst on the proxy (0.242) and produces the best network
   image (SSIM 0.868).

Per the §8 stop rule, this **closes the SSDU line**. Reproduce with:

```bash
python scripts/eval_densify256.py --checkpoint runs/deep_interp_rx128_256/best.pt
python scripts/eval_densify256.py --checkpoint runs/deep_interp_rx64_randmask/best.pt \
  --config configs/deep_interp_rx128_256.yaml --save-images runs/densify256_eval/d0
```

Locked in by `test_prod_densify_element_ids_interpolates_excluded_channels`
([`tests/test_chanrec.py`](../tests/test_chanrec.py)): scoring prod on the proxy is only
valid when the hidden channels are absent from its input.

### 0d. SSDU-blind calibration on labelled data — DONE, decisive
`configs/deep_interp_rx64_ssdu.yaml` trains 64→128 with **only** the SSDU proxy
(`w_hidden=1`, every other term 0). `rx64` decimates to exactly the even channels, so it
is the same 2× interleaved operator as line 2 — but the odd channels have real labels,
which are withheld from the loss and used purely as a readout. Stopped at 12.5k steps
(from 30k) because the trend was monotonic and unambiguous over 8.5k steps.

| step | proxy `nmse_hidden_evens` ↓ | **real `rf_nmse_missing`** ↓ |
|---|---|---|
| 500 | 1.008 | 1.021 |
| 2000 | 0.761 | 0.970 |
| 3500 | 0.501 | **0.945** ← best real |
| 5000 | **0.448** ← best proxy | 0.964 |
| 8000 | 0.477 | 0.999 |
| 12500 | 0.488 | 1.014 |

**The two metrics move in opposite directions after step ~3500.** The proxy improves by
56% (1.008 → 0.448); the real error bottoms out at 0.945 and then *degrades past
zero-fill* (1.000). Reference points on this exact task: supervised fixed 0.497,
supervised randmask (P0) **0.559**, nearest-neighbour 2.23, zero-fill 1.000.

So the SSDU objective closes **(1.000 − 0.945) / (1.000 − 0.559) ≈ 12%** of the gap that
supervision reaches on the identical operator — and then reverses. Two consequences:

1. **Optimising the proxy does not optimise the deliverable**, on labelled data, on this
   operator, with everything else held fixed. This is the §0b result confirmed causally
   rather than by correlation across checkpoints.
2. **Proxy-based model selection is itself harmful.** `best.pt` is chosen by
   `nmse_hidden_evens` and lands on step 5000 (real 0.964), not step 3500 (real 0.945).

Mechanism: hiding measured evens only ever asks the network to interpolate *within* the
sampled band. Nothing in that gradient refers to the odd channels, whose content is the
super-Nyquist part. The network is free to trade odd-slot fidelity for hidden-even
accuracy, and it does.

**Held-out test split** (`scripts/evaluate.py --split test --frames 64`, same operator,
same freeze, same architecture — only the supervision differs):

| method | `rf_nmse_missing` ↓ | `chan_corr_missing` ↑ | `phase_rmse_missing_rad` ↓ | `bmode_ssim` ↑ |
|---|---|---|---|---|
| **supervised (randmask)** | **0.3119** | **0.8430** | **1.1747** | **0.7233** |
| SSDU-blind (this run) | 1.1253 | 0.3768 | 1.8008 | 0.3862 |
| zero-fill | 1.000 | 0.0 | — | — |
| linear_interp | 1.5503 | 0.3826 | 1.6703 | 0.6559 |
| nearest_neighbor | 2.0487 | 0.4516 | 1.6604 | 0.6259 |

Supervision is **3.6× better** on the headline metric, and the SSDU-blind model is *worse
than filling the missing channels with zeros*. The cleanest single number is the phase:
**1.8008 rad against a uniform-random-phase expectation of π/√3 = 1.8138 rad.** The
SSDU-blind model's missing-channel phase is statistically indistinguishable from random,
which is the whole story — a coherent beamformer needs exactly that phase, and the
self-supervised objective carries no information about it.

(The 0.559 figure quoted elsewhere in this doc is the val-split randmask number; 0.3119 is
the same checkpoint on test at 64 frames. Compare like with like.)

### 0c. Widen the prod baseline — PARTLY DONE (test split; steered still blocked)
Re-ran the head-to-head on the **test** split at 64 frames (2× the val frame count, a
different inspection). Same verdict, more evidence:

| metric | prod | D3 net | winner |
|---|---|---|---|
| `nmse_hidden_evens` (proxy) ↓ | 0.5996 | **0.1232** | net, by 4.9× |
| `grating_net` ↓ | 0.02224 | **0.02206** | wash (0.8%) |
| `coherence` ↑ | **0.8458** | 0.8269 | prod |
| `ssim_vs_das128` ↑ | **0.9309** | 0.8900 | prod |
| `ssim_net_vs_prod` | — | 0.9550 | net still reproduces prod |

The proxy prefers the net by 4.9×; both independent image metrics prefer prod. The
anti-correlation of §0b is not a val-split artifact.

Steered angles remain blocked: they need `--save-tx-delays` at capture time, so this is
folded into [`CAPTURE_REQUEST.md`](CAPTURE_REQUEST.md) (requirement 4) rather than tracked
separately.

---

## 1. Confirm the numbers you already have (line 1)

1. Run D1/D2/D3 evals (§0a above) before interpreting hidden-even NMSE.
2. Re-score the best feedforward checkpoint on the held-out test split:
   `python scripts/evaluate.py --checkpoint runs/<best>/best.pt --split test --frames 64`
3. Run `deep_interp_rx96a_fp32.yaml` and compare to the bf16 control — if they match
   within noise, keep bf16.
4. **Lock the probe geometry.** `pitch`, `fs`, `tx_angle` are assumed (0.3/0.15 mm,
   40 MHz, 0°). The `pitch/λ = 0.405` result and every DAS image depend on these values.
   Confirm with the hardware team before quoting any SSIM headline as final.

---

## 2. Line 2 next experiments

### A. hide_k sweep — CANCELLED (Aug 17 2026)
It sweeps a hyperparameter of a proxy now measured to be anti-correlated with the
deliverable (§0b). No value of `hide_k` changes that, and better proxy scores would if
anything predict *worse* images. Saved ~3 GPU-hours.

### B. Band-limit (anti-grating) prior, D6 — held (first-wave cancelled Aug 17 2026)
The loss penalises alias-band k-space energy on the predicted 256 aperture — spatial
frequencies between the 128-channel Nyquist and the 256-channel Nyquist. This is not
`kspace_loss` (L1 vs a target spectrum); it is a GT-free energy prior. A 2026 SPIE
paper on beamforming-loss-guided sparse RF interpolation
(https://doi.org/10.1117/12.3085841) independently validates physics-domain losses for
exactly this problem; D6 is the channel-domain dual of `w_beam`.

First-wave cancellation still holds: prod linear densify is *already* the minimum-norm
solution with zero super-Nyquist energy, so a suppression prior pushes toward prod and
cannot pass it. D3 already converged there without it (`ssim_net_vs_prod = 0.955`).
Filling odd slots means *adding* correct out-of-band content, not suppressing it.

If it is ever run (after an envelope-anchored residual, see the 2026-08-19 spec):
**do not score it on `grating_frac`.** That metric *is* the training objective.
Guard circularity with hidden-even NMSE and SSIM-vs-DAS128; kill if grating falls
while both independents are flat or worse.

### C. Residual-on-prod, D5 (highest ceiling)
Prod linear densify starts at SSIM 0.892 (locked 32-frame val table). Learning a correction on top is a much
easier problem than synthesising the field from zeros — D5 starts at parity with prod
by construction (`prod_init`: fill odds, last conv zero, `dc_mode=replace`).
Literature framing: model-based / unrolled reconstruction (MoDL, ISTA-Net) — treat
prod as the physics forward model and learn the residual. The self-supervised variant
is DURED-Net (Huang et al., TMI 2024, https://doi.org/10.1109/tmi.2023.3332614), which
trains the denoiser jointly with the unrolled iterations rather than plugging a frozen
Noise2Noise prior into RED.

d3pp1 already shipped this architecture and diverged (`iq_missing ~ 1e17`) because it
had no data term on the odds. The 2026-08-19 envelope spec supplies that term; D5 is
then E2 + `prod_init`, not a from-scratch unroll. Catch that remains: the fill must
come from currently visible channels or it leaks hidden evens. `linear_interp_fill` /
`fill_prod_odds` already do this in-graph; the attic CPU toolkit does not need to
enter the training loop. W-CBADL caveat: `_zero_output_head` today no-ops on
`arch=wcbadl` (`self.head is None`; last conv is `body.head`), so parity-by-construction
is false on the 3ch base until that is fixed.

### D. Production-envelope weak supervision — IMPLEMENTED Aug 19 2026, queued
Spec: `docs/superpowers/specs/2026-08-19-prod-envelope-weak-supervision-design.md`.
Supplies the missing odd-slot data term without inheriting prod's phase, on the strength of
one measurement (`scripts/probe_phase_predictability.py`, 64 labelled val frames, odd
channels of the stored 128 hidden and refilled):

| fill | nmse_complex | nmse_envelope | cos(dphi) vs truth |
|---|---|---|---|
| zero | 1.0000 | 1.0000 | — |
| linear (= prod) | 1.7787 | **0.2691** | **−0.0404** |
| prod env + random phase | 1.5410 | 0.2691 | −0.0004 |
| nearest | 2.2592 | 0.2216 | −0.0407 |

Prod's envelope is a 3.7x-informative teacher; its phase is at chance (`phase_rmse` 1.8171
rad vs the uniform 1.8138), and its complex fill is worse than zero-filling *and* worse than
its own envelope with the phase discarded. So `w_prod_env` anchors the **envelope only** on
the never-measured slots and phase is left to `w_cycle`/`w_ei`. This is the untried cell:
D1 had nothing on the odds, D2 had envelope without phase (coherence 0.013), D3 had phase
without an anchor (converged to prod), d3pp1 had surrogates with no data term (1e17).

Arms: `deep_interp_rx128_256_3ch_prodenv{,_hinge,_decay,_all}.yaml`, all warm-started from
`runs/deep_interp_rx96a_3ch_wcbadl/best.pt`, selecting on `cycle` (never
`nmse_hidden_evens`, per §8). `_all` is the combined arm and adds `prod_init` plus a labelled
phase term, so it is not evidence for any single mechanism — read it against `prodenv`.

Two reading traps, both confirmed on smoke runs. `cos_odds_vs_prod` is a **leak detector**:
at chance (−0.003) is the intended state for the three clean arms, but `_all` starts at 0.764
by construction because `prod_init` starts it AS prod, and there the number must fall.
`coherence_net` is lag-1 correlation of the output alone, so smoothness inflates it — prod
reads 0.804 against 0.2314 for the physical array, so rising toward 0.8 is over-smoothing
toward the minimum-norm solution, **not** fidelity. Same caution applies to the `coherence`
column of the §52 table: prod's 0.804 there is not a target to chase.

Line 1 gets `w_phase` (amplitude-weighted 1−cos, blind to amplitude by construction) as a
controlled pair, since rx64→128 is the same 2x interleaved operator *with* labels and is the
only place a phase term can actually be validated: `deep_interp_rx64_3ch_wcbadl_from96.yaml`
unmodified is the control, `..._from96_phase.yaml` the treatment.

Note when reading val logs: `total` there is the criterion's total only, so the engine-side
`cycle`/`ei`/`prod_env` terms appear as separate columns and are excluded from it (unchanged
pre-existing behaviour; train-side `total` does include them).

---

## 3. Line 2 PRIMARY PATH: supervised via even/odd capture

Promoted from fallback to primary on Aug 17 2026 — §0b closed the GT-free route, and this
is what the entire published literature on this problem does. See
[`CAPTURE_REQUEST.md`](CAPTURE_REQUEST.md) for the ask (odd elements physically exist on
the probe; this is a readout/MUX config change, not new hardware).

Every SoTA result on sparse-array channel recovery is supervised on full-array data
captured then decimated in software — no exceptions found:

| Work | Setup | Result |
|---|---|---|
| [Xiao et al. TUFFC 2022](https://doi.org/10.1109/tuffc.2022.3192854) | 62,799 frames, full 128-ch GT | grating −10 dB, contrast within 3 dB, 4 ms |
| [Xiao et al. TUFFC 2024](https://doi.org/10.1109/tuffc.2024.3383660) | 59,864 acquisitions, branched CNN, 2/3/4× | aliasing suppressed at all ratios |
| [Gap-filling, Ultrasonics 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7328874/) | periodic even-element sparse array — **our exact operator** | +15.25 dB CNR |
| [EPFL inpainting, TCI 2025](https://doi.org/10.1109/tci.2025.3648531) | model-based loss (signal + image domain) | best detail; generalises across probes |
| [PMC10615290](https://pmc.ncbi.nlm.nih.gov/articles/PMC10615290/) | 64- and 16-of-128 | SSIM 0.6 → 0.73 |

When GT arrives (`configs/deep_interp_rx128_256_sup.yaml` is staged and ready):
1. Train supervised odd-slot loss on the D3 architecture.
2. Compare supervised vs SSDU D3 to quantify the proxy gap directly.
3. Adopt the EPFL model-based loss (RF + beamformed image) — the one published ablation
   showing image-domain terms beat RF-only.

### 3b. If capture is refused: equivariant imaging, not SSDU
The only GT-free class that provably recovers out-of-band content. Standard
roto-translation equivariance is useless here (whole-element shifts commute with even-slot
sampling). The exploitable symmetry is **sub-element scan motion**: if consecutive frames
view the scene at non-integer fractions of the element pitch, that is genuine
super-Nyquist information (aperture synthesis). Cheap gating test before any training:
estimate frame-to-frame lateral shift within a clip and confirm it is not an integer
multiple of pitch. Note the freeze applies within-clip dedup, so frames may be too
decorrelated — check first.

---

## 4. Line 1: remaining methods (lower priority until line 2 evals are in)

| Idea | Why | How |
|---|---|---|
| Keep **random masks** as default | Only meaningful geometric augmentation | Already in `data.mask_policy=random` |
| **Curriculum sparsity** 96→80→64 | Train easy, harden; test at shipping budget | Override `mask.active_channels` on a schedule via `--set` |
| **STE long** → freeze layout | Layout search needs more steps than inpainting | `deep_interp_learn96_long.yaml`, then pin `layout.txt` |
| Multi-inspection **val** | Current val is 1 inspection — fragile for early stopping | Extend freeze manifests / stratified subsample |

## 5. Architectures

| Idea | Status | Note |
|---|---|---|
| Dilated (default) | Shipped | Strong baseline; keep as control |
| Moveout-aligned dilated | Shipped, **negative** (E1) | Inert at this geometry — see EXPERIMENTS.md |
| W-CBADL | Shipped (E3) | Worth it if it beats dilated *under randmask* |
| Diffusion prior | Shipped (E4) | Use when regression blurs modes; slow at eval |
| Complex-valued / magnitude-phase heads | Not started | Only if phase RMSE plateaus while NMSE is fine |
| Deeper / wider dilated | One-line `--set net.width=64` | Try before a new family |

## 6. Losses (line 1 context)

Current mix ([`chanrec/losses.py`](../chanrec/losses.py)): I/Q NMSE (missing-heavy) +
weak beamformed + coherence + k-space, all O(1).

| Change | When |
|---|---|
| Raise `loss.w_beam` | Only after probe `fs/f0` confirmed (axial gate today is assumed ~3.9 mm) |
| Phase-aware term (cosine / circular) | If NMSE falls but `phase_rmse_missing_rad` does not |
| Drop `w_kspace` / `w_coherence` ablation | If they fight the I/Q term — one-factor ablations |
| Perceptual / adversarial on B-mode | Last resort; easy to fool with wrong geometry |
| Diffusion ε-loss on missing only | Already default (`diffusion.loss_on_missing=true`) |

---

## 7. Not doing, and why

- **Deep Image Prior / implicit neural reps:** minutes per frame — eval cost is prohibitive.
- **Diffusion on line 2:** negative on line 1, slow at eval; revisit only if feedforward
  metrics plateau and residuals look like blurred speckle.
- **STE layout search on 256 grid:** no win over a pinned layout in five runs on 128.
- **Raising `w_beam`:** geometry unconfirmed (`pitch/λ`, `tx_angle` assumed).
- **fp16 on densify:** not the bottleneck.
- **W-CBADL on densify:** only tied on line 1; low priority until D1–D5 results are in.

## 8. Stop / pivot rules

- ~~**Stop tuning SSDU** if proxy calibration (§0b) shows `nmse_hidden_evens` and
  `rf_nmse_missing` don't correlate.~~ **TRIPPED Aug 17 2026**, three ways: anti-correlated
  across checkpoints (§0b, ρ ≈ −0.8), prod scores 9× worse on the proxy than the worst
  image (§0b), and on labelled data the two metrics move in opposite directions within a
  single run (§0d). SSDU line closed; §2A/§2B cancelled; capture is the path (§3).
- **Never select a densify checkpoint on `nmse_hidden_evens`** (§0d: it picks a strictly
  worse model than an earlier step). Use `rf_nmse_missing` where labels exist, and
  grating + SSIM-vs-DAS128 otherwise.
- **Stop inventing architectures** if D3 (or D5) beats prod on SSIM + grating and
  the residual images look like sensor noise.
- **Report D3 as prod-parity**, not as a win. `ssim_net_vs_prod = 0.955` means it
  reproduces the classical interpolator; it does not beat it on any independent metric.
- **Never score prod on the SSDU proxy with the default keep set** — the hidden channels
  are inputs and it trivially returns ~0. Pass `element_ids` (visible evens only).
- **Do not** quote synthetic `configs/synthetic/ch*` tables as Immersion UT results.

## 9. Line 1 framing correction (Aug 17 2026)

The note that line-1 numbers are "relative to a broken ground truth" (`pitch/λ = 0.81`)
is physically true but the wrong conclusion. Line 1's goal is **AFE cost reduction to
match the existing 128-channel product**, so the aliased 128-channel reference *is* the
spec, not a bug. The 96 numbers (0.219–0.225 vs NN 2.23, a 10× win) are legitimate as
stated and the W-CBADL/randmask recipe is shippable.

The 64 line (0.497 fixed / 0.559 randmask) is genuinely weak and is **not** a product
path. Its remaining value is as a calibration probe: `rx64` decimates to exactly the odd
channels of the 128 grid — the same 2× interleaved operator as line 2 — but *with* real
odd-slot GT. See `configs/deep_interp_rx64_ssdu.yaml`.
