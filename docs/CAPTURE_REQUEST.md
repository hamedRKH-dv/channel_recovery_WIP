# Capture request — odd-element readout for 128 → 256 densify

**Ask:** one static-scene acquisition pair that records the **odd** elements of the
256-element Immersion UT array, so the 128 → 256 densify problem has ground truth.

**Why now:** the GT-free route is closed. See [`NEXT.md`](NEXT.md) §0b — three
independent measurements show the self-supervised proxy is anti-correlated with image
quality (Spearman ρ ≈ −0.8), and the best self-supervised model has merely converged to
reproducing the existing production linear interpolator (SSIM 0.955 to prod). No amount of
loss engineering fixes this: filling odd slots requires spatial content above the measured
grid's Nyquist limit, and measurement-splitting methods cannot recover it. Capture is the
fix, and it is what every published result on this problem does.

---

## 1. What we believe is already true (please confirm or correct)

| Assumption | Source | Confirm? |
|---|---|---|
| The probe has **256 physical elements** at 0.15 mm pitch | `configs/deep_interp_rx96a.yaml:12` — freeze tensors are "128-ch (1-out-of-2 of 256 physical)" | [ ] |
| Current acquisition reads out **every other element** (the evens), giving 128 channels at 0.3 mm effective pitch | same | [ ] |
| The odd elements are physically present and wired; they are simply not selected in this readout mode | inferred | [ ] |
| Element selection is a MUX/readout configuration, changeable in firmware or acquisition config | inferred | [ ] |
| `f0 = 4 MHz`, `c ≈ 1480 m/s` (immersion water) | v0.1 release PDF | [ ] |
| `fs = 40 MHz`, `tx_angle = 0` | **assumed, not in the freeze** | [ ] |

**If rows 3 and 4 are correct this is a software change, not a hardware build**, and the
lead time is days rather than a quarter. That is the single most important thing to
confirm. If they are wrong, tell us early — it changes the whole project plan.

## 2. The capture

Static scene, two sequential acquisitions, nothing moving between them:

1. **Acquisition A** — evens (elements 0, 2, 4, … 254). This is the current production mode.
2. **Acquisition B** — odds (elements 1, 3, 5, … 255). Same scene, same TX, same gains.

Interleaving A and B offline yields a true 256-element frame at 0.15 mm pitch. That is the
supervised target we need. Even a **small** set is transformative — the literature trains on
~60k frames, but a few hundred well-controlled frames is enough to *validate* whether the
learned fill beats prod, which is the decision we are blocked on.

### Requirements, in priority order

| # | Requirement | Why it matters |
|---|---|---|
| 1 | Scene **must not move** between A and B | Any motion breaks the interleave; the pair stops being one coherent aperture |
| 2 | Identical TX waveform, TX delays, gain/TGC, and PRF for A and B | A gain difference appears as a per-element step the network would learn to fake |
| 3 | Record the **element index → channel index** map for both | Without it we cannot interleave correctly, and an off-by-one silently inverts the problem |
| 4 | Export TX delays (`--save-tx-delays`) | Needed for anything other than ZeroAngle; also unblocks widening the prod baseline (§0c) |
| 5 | Confirm `fs` and `tx_angle` | Currently assumed; every DAS image and the `pitch/λ = 0.405` result depends on them |

### Nice to have, not blocking

- A **point/wire target** in water, plus a tissue-mimicking or steel-notch phantom. Point
  targets make grating lobes directly measurable in dB, which is how the literature reports
  this (`−10 dB` in Xiao 2022, `+15.25 dB` CNR in the gap-filling study).
- A few **steered angles** as well as ZeroAngle.
- A second scene/material so we can check generalisation rather than memorisation.

## 3. What we do the moment it lands

`configs/deep_interp_rx128_256_sup.yaml` is already staged. One command starts the
supervised run, and the comparison against both prod and the self-supervised D3 baseline
is already scripted (`scripts/eval_densify256.py`).

## 4. If the answer is no

Tell us that too, promptly — it is a legitimate answer and we have a documented fallback
(§3b in [`NEXT.md`](NEXT.md): exploiting sub-element scan motion). But that fallback is
speculative and strictly worse than real labels, so we would rather know than guess.

---

**Contact / owner:** channel_recovery R&D
**Blocking:** yes — this gates the entire 128 → 256 line
