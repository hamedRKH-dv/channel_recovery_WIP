"""Python port of the production beamformer channel-interpolation pre-process.

Mirrors the CUDA path used when ``PreProcessParams::m_enableInterpolation`` is
true (``preProcessChannelData()`` -> ``kernel_interpolate`` /
``cudaInterpolateChannelData`` in CudaPreProcess.cuh):

1. **Channel mapping** (``getInterpolationChannelMapping()``): for each probe
   element, the raw-channel index that recorded it, or ``-1`` if that element
   had no receiver and must be interpolated.

2. **Kernel logic** (``kernel_interpolate``), per output sample
   ``(sample x, element y)``:

   * ``channelMapping[y] != -1`` -> copy that raw channel (no interpolation).
   * else find the nearest elements above/below with real data (``top`` /
     ``bot``), time-shift each neighbor by its transmit-delay difference
     before mixing::

         offset    = (neighbor.txDelay - this.txDelay) * sampleFreq
         fracIndex = x + offset * (+1 or -1)   # sign from
                                               # reverseInterpolationDirection

     lerp along time on the top and bottom channels (fractional sample), then
     lerp along channel between those two results — i.e. *linear interpolation
     with shift*.

   ``reverseInterpolationDirection`` flips the delay-shift sign:
   ``False`` -> +1 (fetch at ``x + offset``), ``True`` -> -1, matching the
   CUDA source. Which physical event family each sign aligns depends on the
   TX-delay array orientation — verify on data rather than trusting the
   flag name.

3. When interpolation is off the raw data is copied through unchanged
   (``copyAsync``) — no fill to the full element count.

Works on real RF and complex IQ alike (time sampler acts on the complex
samples). Optional upgrades over the production linear lerp:

* ``fcarrier_mhz`` / ``carrier_sign`` — TX-delay carrier phase rotation
  after the fractional delay (IQ only). Re-centres the lateral passband
  onto the assumed dip; wrong at large steering (see ``phase_mode``).
* ``phase_mode="measured"`` — derive the inter-channel phase from the
  recorded neighbours' cross-product instead of the TX delays. Falls
  back to a plain average where coherence is low, so broadside walls
  cannot look worse than production.
* ``time_interp="sinc"|"cubic"`` — better fractional-delay kernels than
  linear (polyphase windowed-sinc or Catmull-Rom), still at the original
  sample rate.

Shapes follow the rest of this repo: ``(..., nchannels, nt)``.

Typical use
-----------
    from utils_channel_interp import (
        get_interpolation_channel_mapping, interpolate_channel_data,
    )

    mapping = get_interpolation_channel_mapping(n_elements=256,
                                                element_ids=element_ids)
    full = interpolate_channel_data(
        raw, mapping, tx_delays_us, sample_freq_mhz,
        reverse_interpolation_direction=False,
        fcarrier_mhz=4.0, carrier_sign=-1.0, time_interp="sinc",
    )
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*args, **kwargs):
        def wrap(f):
            return f

        if len(args) == 1 and callable(args[0]):
            return args[0]
        return wrap

    prange = range

# ---------------------------------------------------------------------------
# Channel mapping (getInterpolationChannelMapping)
# ---------------------------------------------------------------------------


def get_interpolation_channel_mapping(
    n_elements: int, element_ids: np.ndarray
) -> np.ndarray:
    """Per-element raw-channel index, or -1 where interpolation is needed.

    Parameters
    ----------
    n_elements : full probe element count (e.g. 256).
    element_ids : (nch_raw,) element index of each recorded raw channel
        (e.g. ``[0, 2, 4, ...]`` for every-other-element capture).

    Returns
    -------
    (n_elements,) int64: ``mapping[element] = raw channel`` or ``-1``.
    """
    element_ids = np.asarray(element_ids, dtype=np.int64)
    if element_ids.ndim != 1:
        raise ValueError("element_ids must be 1-D.")
    if element_ids.size and (element_ids.min() < 0 or element_ids.max() >= n_elements):
        raise ValueError(
            f"element_ids out of range [0, {n_elements}): "
            f"[{element_ids.min()}, {element_ids.max()}]"
        )
    mapping = np.full(n_elements, -1, dtype=np.int64)
    mapping[element_ids] = np.arange(element_ids.size, dtype=np.int64)
    return mapping


def mapping_from_mask(mask: np.ndarray) -> np.ndarray:
    """Channel mapping from a boolean recorded-element mask (convenience)."""
    mask = np.asarray(mask, dtype=bool)
    return get_interpolation_channel_mapping(mask.size, np.flatnonzero(mask))


# ---------------------------------------------------------------------------
# Fractional delay (time sampler)
# ---------------------------------------------------------------------------
# time_interp modes used by the kernels / public API:
#   0 = linear (production lerp) — default
#   1 = windowed-sinc via a polyphase coefficient table
#   2 = Catmull-Rom cubic (4-tap)

_TIME_INTERP_LINEAR = 0
_TIME_INTERP_SINC = 1
_TIME_INTERP_CUBIC = 2
_TIME_INTERP_NAMES = {
    "linear": _TIME_INTERP_LINEAR,
    "sinc": _TIME_INTERP_SINC,
    "cubic": _TIME_INTERP_CUBIC,
}


def build_sinc_polyphase(
    n_taps: int = 8,
    n_phases: int = 32,
    window: str = "hann",
) -> np.ndarray:
    """Host-side polyphase table for windowed-sinc fractional delay.

    Returns
    -------
    ``(n_phases, n_taps)`` float64. Row ``p`` holds FIR coeffs for fractional
    delay ``p / n_phases`` samples. Taps are centered: for integer base index
    ``i0`` and fractional part ``f``, the support is
    ``i0 - half ... i0 - half + n_taps - 1`` with ``half = n_taps // 2 - 1``.
    """
    if n_taps < 4 or n_taps % 2 != 0:
        raise ValueError("n_taps must be an even integer >= 4.")
    if n_phases < 2:
        raise ValueError("n_phases must be >= 2.")
    half = n_taps // 2 - 1
    # tap offsets relative to i0: ..., -1, 0, 1, 2, ... for n_taps=4 -> -1,0,1,2
    offsets = np.arange(n_taps, dtype=np.float64) - half
    table = np.empty((n_phases, n_taps), dtype=np.float64)
    for p in range(n_phases):
        f = p / float(n_phases)
        # delay relative to i0: want value at i0 + f
        # sinc argument: offsets - f
        x = offsets - f
        taps = np.sinc(x)  # np.sinc is sin(pi x)/(pi x)
        if window == "hann":
            # Hann over the tap support, centered on the fractional delay.
            w = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(n_taps) + 0.5) / n_taps)
            taps = taps * w
        elif window != "none":
            raise ValueError(f"Unknown window {window!r}; use 'hann' or 'none'.")
        s = taps.sum()
        if s != 0.0:
            taps /= s
        table[p] = taps
    return table


@njit(cache=True)
def _lerp_time(trace, frac_index):
    """Linear interp of one trace at a fractional sample index.

    Out-of-range reads clamp to the edge samples (CUDA texture-style clamp).
    """
    nt = trace.shape[0]
    if frac_index <= 0.0:
        return trace[0]
    if frac_index >= nt - 1:
        return trace[nt - 1]
    i0 = int(frac_index)
    w = frac_index - i0
    return (1.0 - w) * trace[i0] + w * trace[i0 + 1]


@njit(cache=True)
def _cubic_time(trace, frac_index):
    """Catmull-Rom cubic (4-tap) fractional delay with edge clamp."""
    nt = trace.shape[0]
    if frac_index <= 0.0:
        return trace[0]
    if frac_index >= nt - 1:
        return trace[nt - 1]
    i1 = int(frac_index)
    f = frac_index - i1
    i0 = i1 - 1 if i1 > 0 else 0
    i2 = i1 + 1 if i1 + 1 < nt else nt - 1
    i3 = i1 + 2 if i1 + 2 < nt else nt - 1
    p0 = trace[i0]
    p1 = trace[i1]
    p2 = trace[i2]
    p3 = trace[i3]
    # Catmull-Rom
    a0 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3
    a1 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
    a2 = -0.5 * p0 + 0.5 * p2
    a3 = p1
    return ((a0 * f + a1) * f + a2) * f + a3


@njit(cache=True)
def _sinc_time(trace, frac_index, tap_table):
    """Polyphase windowed-sinc fractional delay with edge clamp.

    ``tap_table`` is ``(n_phases, n_taps)``. Adjacent phases are linearly
    blended for the fractional part between phase bins.
    """
    nt = trace.shape[0]
    n_phases = tap_table.shape[0]
    n_taps = tap_table.shape[1]
    half = n_taps // 2 - 1

    if frac_index <= 0.0:
        return trace[0]
    if frac_index >= nt - 1:
        return trace[nt - 1]

    i0 = int(frac_index)
    f = frac_index - i0
    # phase in [0, n_phases)
    pf = f * n_phases
    p0 = int(pf)
    if p0 >= n_phases:
        p0 = n_phases - 1
        wf = 1.0
    else:
        wf = pf - p0
    p1 = p0 + 1
    if p1 >= n_phases:
        # wrap: phase n_phases == delay 1.0 -> advance i0
        # handle by using phase 0 on i0+1; approximate with last phase only
        p1 = p0
        wf = 0.0

    acc = trace[0] * 0.0  # zero of correct dtype (real or complex)
    for k in range(n_taps):
        idx = i0 - half + k
        if idx < 0:
            idx = 0
        elif idx >= nt:
            idx = nt - 1
        coeff = (1.0 - wf) * tap_table[p0, k] + wf * tap_table[p1, k]
        acc = acc + coeff * trace[idx]
    return acc


@njit(cache=True)
def _sample_time(trace, frac_index, mode, tap_table):
    """Dispatch fractional-delay sampler used by the interpolate kernels."""
    if mode == 1:
        return _sinc_time(trace, frac_index, tap_table)
    if mode == 2:
        return _cubic_time(trace, frac_index)
    return _lerp_time(trace, frac_index)


# ---------------------------------------------------------------------------
# Kernel (kernel_interpolate)
# ---------------------------------------------------------------------------


@njit(cache=True, parallel=True)
def _kernel_interpolate(
    raw,  # (n_slabs, nch_raw, nt)
    out,  # (n_slabs, n_elements, nt)
    channel_mapping,  # (n_elements,) raw index or -1
    top_elem,  # (n_elements,) nearest recorded element below index y (or -1)
    bot_elem,  # (n_elements,) nearest recorded element above index y (or -1)
    tx_delays,  # (n_elements,) transmit delay per element
    sample_freq,  # samples per unit of tx_delays
    direction,  # +1.0 or -1.0 (reverseInterpolationDirection)
    time_mode,  # 0=linear, 1=sinc, 2=cubic
    tap_table,  # (n_phases, n_taps) used when time_mode==1; dummy otherwise
):
    n_slabs, n_elements, nt = out.shape
    total = n_slabs * n_elements
    for f in prange(total):
        islab = f // n_elements
        y = f - islab * n_elements

        ch = channel_mapping[y]
        if ch >= 0:
            # element was recorded -> straight copy
            for x in range(nt):
                out[islab, y, x] = raw[islab, ch, x]
            continue

        te = top_elem[y]
        be = bot_elem[y]

        if te < 0 and be < 0:
            for x in range(nt):
                out[islab, y, x] = 0
            continue

        if te >= 0 and be >= 0:
            alpha = (y - te) / float(be - te)  # 0 at top, 1 at bot
        elif te >= 0:
            alpha = 0.0
            be = te
        else:
            alpha = 1.0
            te = be

        ct = channel_mapping[te]
        cb = channel_mapping[be]

        # offset = (neighbor.txDelay - this.txDelay) * sampleFreq
        off_t = (tx_delays[te] - tx_delays[y]) * sample_freq * direction
        off_b = (tx_delays[be] - tx_delays[y]) * sample_freq * direction

        for x in range(nt):
            vt = _sample_time(raw[islab, ct], x + off_t, time_mode, tap_table)
            vb = _sample_time(raw[islab, cb], x + off_b, time_mode, tap_table)
            out[islab, y, x] = (1.0 - alpha) * vt + alpha * vb


@njit(cache=True, parallel=True)
def _kernel_interpolate_phase(
    raw,  # (n_slabs, nch_raw, nt) complex IQ
    out,  # (n_slabs, n_elements, nt)
    channel_mapping,
    top_elem,
    bot_elem,
    tx_delays,
    sample_freq,
    direction,
    fcps,  # carrier frequency in cycles per sample
    carrier_sign,
    time_mode,
    tap_table,
):
    """Complex-IQ variant of ``_kernel_interpolate`` with carrier rotation.

    A fractional time shift of baseband IQ needs the matching carrier phase
    ``exp(j*sign*2*pi*fc*tau)`` on top of the envelope delay. The shift per
    neighbor is constant over time, so it is one phase factor per channel.
    """
    n_slabs, n_elements, nt = out.shape
    total = n_slabs * n_elements
    for f in prange(total):
        islab = f // n_elements
        y = f - islab * n_elements

        ch = channel_mapping[y]
        if ch >= 0:
            for x in range(nt):
                out[islab, y, x] = raw[islab, ch, x]
            continue

        te = top_elem[y]
        be = bot_elem[y]

        if te < 0 and be < 0:
            for x in range(nt):
                out[islab, y, x] = 0
            continue

        if te >= 0 and be >= 0:
            alpha = (y - te) / float(be - te)
        elif te >= 0:
            alpha = 0.0
            be = te
        else:
            alpha = 1.0
            te = be

        ct = channel_mapping[te]
        cb = channel_mapping[be]

        off_t = (tx_delays[te] - tx_delays[y]) * sample_freq * direction
        off_b = (tx_delays[be] - tx_delays[y]) * sample_freq * direction
        ph_t = np.exp(1j * carrier_sign * 2.0 * np.pi * fcps * off_t)
        ph_b = np.exp(1j * carrier_sign * 2.0 * np.pi * fcps * off_b)

        for x in range(nt):
            vt = _sample_time(raw[islab, ct], x + off_t, time_mode, tap_table) * ph_t
            vb = _sample_time(raw[islab, cb], x + off_b, time_mode, tap_table) * ph_b
            out[islab, y, x] = (1.0 - alpha) * vt + alpha * vb


@njit(cache=True)
def _boxcar_smooth_cplx(src, dst, half):
    """Symmetric boxcar on a 1-D complex trace (``dst`` preallocated)."""
    nt = src.shape[0]
    for x in range(nt):
        lo = x - half
        if lo < 0:
            lo = 0
        hi = x + half + 1
        if hi > nt:
            hi = nt
        s = 0.0 + 0.0j
        for k in range(lo, hi):
            s += src[k]
        dst[x] = s / float(hi - lo)


@njit(cache=True)
def _boxcar_smooth_real(src, dst, half):
    """Symmetric boxcar on a 1-D real trace (``dst`` preallocated)."""
    nt = src.shape[0]
    for x in range(nt):
        lo = x - half
        if lo < 0:
            lo = 0
        hi = x + half + 1
        if hi > nt:
            hi = nt
        s = 0.0
        for k in range(lo, hi):
            s += src[k]
        dst[x] = s / float(hi - lo)


@njit(cache=True, parallel=True)
def _kernel_interpolate_measured(
    raw,  # (n_slabs, nch_raw, nt) complex IQ
    out,  # (n_slabs, n_elements, nt)
    channel_mapping,
    top_elem,
    bot_elem,
    smooth_half,  # boxcar half-width (samples)
    coh_floor,  # coherence below this -> pure production average
    measured_blend,  # cap on how far toward the aligned estimate to go
):
    """Fill missing channels from measured inter-channel phase.

    For neighbours ``te``/``be`` of missing element ``y`` with
    ``a = (y-te)/(be-te)``::

        C     = <z_be * conj(z_te)>                     # smoothed
        coh   = |C| / sqrt(<|z_te|^2> * <|z_be|^2>)     # 0..1, normalised
        phi   = arg(C)                                  # te -> be phase
        algn  = (1-a)*z_te*exp(j*a*phi) + a*z_be*exp(j*(a-1)*phi)
        plain = (1-a)*z_te + a*z_be                     # production limit
        out   = w*algn + (1-w)*plain,  w = blend*ramp(coh)

    ``plain`` carries a ``cos(phi/2)`` shrinkage that suppresses whatever is
    not smoothly varying across the aperture; ``algn`` removes that
    shrinkage. Gating the blend on a properly normalised coherence keeps the
    unshrunk estimate for real events and falls back to production exactly
    where the two neighbours do not agree.
    """
    n_slabs, n_elements, nt = out.shape
    for islab in prange(n_slabs):
        C = np.empty(nt, dtype=np.complex128)
        Cs = np.empty(nt, dtype=np.complex128)
        Pt = np.empty(nt, dtype=np.float64)
        Pb = np.empty(nt, dtype=np.float64)
        Pts = np.empty(nt, dtype=np.float64)
        Pbs = np.empty(nt, dtype=np.float64)
        for y in range(n_elements):
            ch = channel_mapping[y]
            if ch >= 0:
                for x in range(nt):
                    out[islab, y, x] = raw[islab, ch, x]
                continue

            te = top_elem[y]
            be = bot_elem[y]
            if te < 0 and be < 0:
                for x in range(nt):
                    out[islab, y, x] = 0
                continue
            if te < 0 or be < 0:
                src = te if te >= 0 else be
                csrc = channel_mapping[src]
                for x in range(nt):
                    out[islab, y, x] = raw[islab, csrc, x]
                continue

            alpha = (y - te) / float(be - te)
            ct = channel_mapping[te]
            cb = channel_mapping[be]

            for x in range(nt):
                zt = raw[islab, ct, x]
                zb = raw[islab, cb, x]
                C[x] = zb * np.conj(zt)
                Pt[x] = zt.real * zt.real + zt.imag * zt.imag
                Pb[x] = zb.real * zb.real + zb.imag * zb.imag
            _boxcar_smooth_cplx(C, Cs, smooth_half)
            _boxcar_smooth_real(Pt, Pts, smooth_half)
            _boxcar_smooth_real(Pb, Pbs, smooth_half)

            for x in range(nt):
                zt = raw[islab, ct, x]
                zb = raw[islab, cb, x]
                plain = (1.0 - alpha) * zt + alpha * zb

                den = np.sqrt(Pts[x] * Pbs[x])
                if den < 1e-30:
                    out[islab, y, x] = plain
                    continue
                coh = np.abs(Cs[x]) / den
                if coh > 1.0:
                    coh = 1.0
                if coh <= coh_floor:
                    out[islab, y, x] = plain
                    continue
                w = (coh - coh_floor) / (1.0 - coh_floor) if coh_floor < 1.0 else 1.0
                if w > 1.0:
                    w = 1.0
                w = w * measured_blend

                phi = np.angle(Cs[x])
                vt = zt * np.exp(1j * alpha * phi)
                vb = zb * np.exp(1j * (alpha - 1.0) * phi)
                algn = (1.0 - alpha) * vt + alpha * vb
                out[islab, y, x] = w * algn + (1.0 - w) * plain


def _kernel_interpolate_measured_numpy(
    raw,
    out,
    channel_mapping,
    top_elem,
    bot_elem,
    smooth_half,
    coh_floor,
    measured_blend,
):
    """NumPy twin of ``_kernel_interpolate_measured``."""

    def _box(a, half):
        n = a.shape[0]
        c = np.cumsum(np.concatenate(([a.dtype.type(0)], a)))
        lo = np.maximum(np.arange(n) - half, 0)
        hi = np.minimum(np.arange(n) + half + 1, n)
        return (c[hi] - c[lo]) / (hi - lo)

    n_slabs, n_elements, _nt = out.shape
    half = int(smooth_half)
    for islab in range(n_slabs):
        for y in range(n_elements):
            ch = int(channel_mapping[y])
            if ch >= 0:
                out[islab, y] = raw[islab, ch]
                continue
            te = int(top_elem[y])
            be = int(bot_elem[y])
            if te < 0 and be < 0:
                out[islab, y] = 0
                continue
            if te < 0 or be < 0:
                src = te if te >= 0 else be
                out[islab, y] = raw[islab, int(channel_mapping[src])]
                continue
            alpha = (y - te) / float(be - te)
            zt = raw[islab, int(channel_mapping[te])]
            zb = raw[islab, int(channel_mapping[be])]
            plain = (1.0 - alpha) * zt + alpha * zb

            Cs = _box(zb * np.conj(zt), half)
            Pts = _box(np.abs(zt) ** 2, half)
            Pbs = _box(np.abs(zb) ** 2, half)
            den = np.sqrt(Pts * Pbs)
            coh = np.where(den < 1e-30, 0.0, np.abs(Cs) / np.maximum(den, 1e-30))
            coh = np.minimum(coh, 1.0)
            if coh_floor < 1.0:
                w = np.clip((coh - coh_floor) / (1.0 - coh_floor), 0.0, 1.0)
            else:
                w = (coh > coh_floor).astype(np.float64)
            w = w * measured_blend

            phi = np.angle(Cs)
            vt = zt * np.exp(1j * alpha * phi)
            vb = zb * np.exp(1j * (alpha - 1.0) * phi)
            algn = (1.0 - alpha) * vt + alpha * vb
            out[islab, y] = w * algn + (1.0 - w) * plain


def _sample_time_numpy(trace, frac_index, mode, tap_table):
    """NumPy twin of ``_sample_time`` (scalar sample)."""
    nt = trace.shape[0]
    if frac_index <= 0.0:
        return trace[0]
    if frac_index >= nt - 1:
        return trace[nt - 1]
    if mode == _TIME_INTERP_SINC:
        n_phases, n_taps = tap_table.shape
        half = n_taps // 2 - 1
        i0 = int(frac_index)
        f = frac_index - i0
        pf = f * n_phases
        p0 = min(int(pf), n_phases - 1)
        wf = pf - p0 if p0 < n_phases - 1 or int(pf) < n_phases else 0.0
        p1 = p0 if p0 >= n_phases - 1 else p0 + 1
        if p1 == p0:
            wf = 0.0
        acc = trace.dtype.type(0)
        for k in range(n_taps):
            idx = min(max(i0 - half + k, 0), nt - 1)
            coeff = (1.0 - wf) * tap_table[p0, k] + wf * tap_table[p1, k]
            acc = acc + coeff * trace[idx]
        return acc
    if mode == _TIME_INTERP_CUBIC:
        i1 = int(frac_index)
        f = frac_index - i1
        i0 = max(i1 - 1, 0)
        i2 = min(i1 + 1, nt - 1)
        i3 = min(i1 + 2, nt - 1)
        p0, p1, p2, p3 = trace[i0], trace[i1], trace[i2], trace[i3]
        a0 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3
        a1 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
        a2 = -0.5 * p0 + 0.5 * p2
        a3 = p1
        return ((a0 * f + a1) * f + a2) * f + a3
    i0 = int(frac_index)
    w = frac_index - i0
    return (1.0 - w) * trace[i0] + w * trace[i0 + 1]


def _kernel_interpolate_numpy(
    raw,
    out,
    channel_mapping,
    top_elem,
    bot_elem,
    tx_delays,
    sample_freq,
    direction,
    fcps=None,
    carrier_sign=-1.0,
    time_mode=_TIME_INTERP_LINEAR,
    tap_table=None,
):
    """NumPy fallback with identical semantics to the Numba kernels."""
    if tap_table is None:
        tap_table = np.zeros((1, 1), dtype=np.float64)
    n_slabs, n_elements, nt = out.shape
    x = np.arange(nt, dtype=np.float64)
    for y in range(n_elements):
        ch = channel_mapping[y]
        if ch >= 0:
            out[:, y, :] = raw[:, ch, :]
            continue
        te, be = int(top_elem[y]), int(bot_elem[y])
        if te < 0 and be < 0:
            out[:, y, :] = 0
            continue
        if te >= 0 and be >= 0:
            alpha = (y - te) / float(be - te)
        elif te >= 0:
            alpha, be = 0.0, te
        else:
            alpha, te = 1.0, be
        ct, cb = int(channel_mapping[te]), int(channel_mapping[be])
        off_t = float(tx_delays[te] - tx_delays[y]) * sample_freq * direction
        off_b = float(tx_delays[be] - tx_delays[y]) * sample_freq * direction
        ph_t = ph_b = 1.0
        if fcps is not None:
            ph_t = np.exp(1j * carrier_sign * 2.0 * np.pi * fcps * off_t)
            ph_b = np.exp(1j * carrier_sign * 2.0 * np.pi * fcps * off_b)
        for islab in range(n_slabs):
            if time_mode == _TIME_INTERP_LINEAR:
                idx_t = np.clip(x + off_t, 0.0, nt - 1.0)
                idx_b = np.clip(x + off_b, 0.0, nt - 1.0)
                i0t = idx_t.astype(np.int64)
                i0b = idx_b.astype(np.int64)
                i1t = np.minimum(i0t + 1, nt - 1)
                i1b = np.minimum(i0b + 1, nt - 1)
                wt = idx_t - i0t
                wb = idx_b - i0b
                vt = (1.0 - wt) * raw[islab, ct, i0t] + wt * raw[islab, ct, i1t]
                vb = (1.0 - wb) * raw[islab, cb, i0b] + wb * raw[islab, cb, i1b]
            else:
                vt = np.empty(nt, dtype=raw.dtype)
                vb = np.empty(nt, dtype=raw.dtype)
                for xi in range(nt):
                    vt[xi] = _sample_time_numpy(
                        raw[islab, ct], x[xi] + off_t, time_mode, tap_table
                    )
                    vb[xi] = _sample_time_numpy(
                        raw[islab, cb], x[xi] + off_b, time_mode, tap_table
                    )
            out[islab, y, :] = (1.0 - alpha) * vt * ph_t + alpha * vb * ph_b


def _nearest_recorded(channel_mapping: np.ndarray):
    """Nearest recorded element at-or-below / at-or-above each element."""
    n = channel_mapping.size
    top = np.full(n, -1, dtype=np.int64)
    bot = np.full(n, -1, dtype=np.int64)
    last = -1
    for y in range(n):
        if channel_mapping[y] >= 0:
            last = y
        top[y] = last
    nxt = -1
    for y in range(n - 1, -1, -1):
        if channel_mapping[y] >= 0:
            nxt = y
        bot[y] = nxt
    return top, bot


def interpolate_channel_data(
    data: np.ndarray,
    channel_mapping: np.ndarray,
    tx_delays: np.ndarray,
    sample_freq: float,
    reverse_interpolation_direction: bool = False,
    enable_interpolation: bool = True,
    fcarrier_mhz: float | None = None,
    carrier_sign: float = -1.0,
    time_interp: str = "linear",
    n_taps: int = 8,
    n_phases: int = 32,
    phase_mode: str = "tx",
    phase_smooth_samples: int = 15,
    coherence_floor: float = 0.6,
    measured_blend: float = 1.0,
) -> np.ndarray:
    """Fill missing receive elements — production ``kernel_interpolate`` port.

    Parameters
    ----------
    data : ``(..., nch_raw, nt)`` recorded (sparse) channel data, real RF or
        complex IQ. ``nch_raw`` must equal the number of recorded elements in
        ``channel_mapping`` (a full-grid input with ``n_elements`` channels is
        also accepted; recorded rows are pulled out via the mapping).
    channel_mapping : ``(n_elements,)`` from
        :func:`get_interpolation_channel_mapping` (raw index or -1).
    tx_delays : ``(n_elements,)`` per-element transmit delays. Units must be
        the reciprocal of ``sample_freq`` (e.g. µs with MHz, or s with Hz).
        Unused when ``phase_mode="measured"`` (kept for call-site stability).
    sample_freq : sampling frequency; ``delay * sample_freq`` = samples.
    reverse_interpolation_direction : selects the delay-shift sign;
        ``False`` (production default) -> +1 (fetch at ``x + offset``),
        ``True`` -> -1. Ignored when ``phase_mode="measured"``.
    enable_interpolation : if False, mirrors the production gate and returns
        the input unchanged (``copyAsync`` — no fill).
    fcarrier_mhz : if given and ``data`` is complex IQ and ``phase_mode="tx"``,
        apply the carrier phase rotation matching each neighbor's fractional
        time shift (``exp(j*sign*2*pi*fc*tau)``). The production kernel omits
        this — it lerps the IQ samples directly. Ignored for real RF and for
        ``phase_mode="measured"``. Units must pair with ``sample_freq``.
    carrier_sign : sign convention of the IQ demodulation (+1 or -1).
        Ignored when ``phase_mode="measured"``.
    time_interp : fractional-delay kernel along time —
        ``"linear"`` (production default), ``"sinc"`` (windowed-sinc
        polyphase), or ``"cubic"`` (Catmull-Rom). Carrier rotation, if
        enabled, is applied after the delay. Ignored for measured mode
        (no time shift).
    n_taps : number of sinc taps (even, >= 4). Ignored unless
        ``time_interp="sinc"``.
    n_phases : polyphase table resolution for sinc. Ignored unless
        ``time_interp="sinc"``.
    phase_mode : ``"tx"`` (default) — production shift (+ optional TX-delay
        carrier rotation); ``"measured"`` — derive inter-channel phase from
        ``z_be * conj(z_te)`` and fall back to a plain average where
        coherence is low. Measured mode requires complex IQ.
    phase_smooth_samples : odd boxcar width for smoothing the cross-product
        and the two powers before forming coherence (measured mode only).
        Wider = steadier phase, less able to follow fast dip changes.
    coherence_floor : normalised coherence
        ``|<z_be conj(z_te)>| / sqrt(<|z_te|^2><|z_be|^2>)`` below which the
        fill is exactly the production average (measured mode only).
    measured_blend : cap in ``[0, 1]`` on how far toward the phase-aligned
        estimate the blend may go; 0 reproduces production exactly.

    Returns
    -------
    ``(..., n_elements, nt)`` full-aperture data. Recorded elements are exact
    copies of their raw channels.
    """
    data = np.asarray(data)
    channel_mapping = np.asarray(channel_mapping, dtype=np.int64)
    tx_delays = np.asarray(tx_delays, dtype=np.float64)
    n_elements = channel_mapping.size
    if tx_delays.size != n_elements:
        raise ValueError(
            f"tx_delays has {tx_delays.size} entries; expected {n_elements}."
        )

    mode = str(phase_mode).lower()
    if mode not in ("tx", "measured"):
        raise ValueError(f"phase_mode must be 'tx' or 'measured'; got {phase_mode!r}")

    key = str(time_interp).lower()
    if key not in _TIME_INTERP_NAMES:
        raise ValueError(
            f"time_interp must be one of {sorted(_TIME_INTERP_NAMES)}; got {time_interp!r}."
        )
    time_mode = _TIME_INTERP_NAMES[key]

    if not enable_interpolation:
        return data.copy()

    recorded = channel_mapping >= 0
    nch_raw = int(recorded.sum())
    nt = data.shape[-1]

    lead = data.shape[:-2]
    flat = data.reshape((-1,) + data.shape[-2:])
    if flat.shape[1] == nch_raw:
        raw = flat
    elif flat.shape[1] == n_elements:
        # Full-grid input: pull traces at *element* indices that were recorded.
        # (Using channel_mapping[recorded] would index with raw slot ids 0..K-1,
        # which is wrong when recorded elements are not the first K channels.)
        raw = flat[:, np.flatnonzero(recorded), :]
    else:
        raise ValueError(
            f"data has {flat.shape[1]} channels; expected {nch_raw} (raw) or "
            f"{n_elements} (full)."
        )

    top_elem, bot_elem = _nearest_recorded(channel_mapping)
    is_cplx = np.iscomplexobj(data)

    if mode == "measured":
        if not is_cplx:
            raise ValueError("phase_mode='measured' requires complex IQ data")
        smooth = int(phase_smooth_samples)
        if smooth < 1:
            raise ValueError("phase_smooth_samples must be >= 1")
        if smooth % 2 == 0:
            smooth += 1
        smooth_half = smooth // 2
        raw_w = np.ascontiguousarray(raw.astype(np.complex128))
        out = np.empty((flat.shape[0], n_elements, nt), dtype=np.complex128)
        if not 0.0 <= measured_blend <= 1.0:
            raise ValueError("measured_blend must be in [0, 1]")
        if _HAS_NUMBA:
            _kernel_interpolate_measured(
                raw_w,
                out,
                channel_mapping,
                top_elem,
                bot_elem,
                int(smooth_half),
                float(coherence_floor),
                float(measured_blend),
            )
        else:  # pragma: no cover
            _kernel_interpolate_measured_numpy(
                raw_w,
                out,
                channel_mapping,
                top_elem,
                bot_elem,
                int(smooth_half),
                float(coherence_floor),
                float(measured_blend),
            )
        return out.astype(data.dtype, copy=False).reshape(lead + (n_elements, nt))

    # ---- phase_mode == "tx" (production path) ----
    direction = -1.0 if reverse_interpolation_direction else 1.0

    work_dtype = np.complex128 if is_cplx else np.float64
    raw_w = np.ascontiguousarray(raw.astype(work_dtype))
    out = np.empty((flat.shape[0], n_elements, nt), dtype=work_dtype)

    fcps = None
    if is_cplx and fcarrier_mhz is not None:
        fcps = float(fcarrier_mhz) / float(sample_freq)  # cycles per sample

    if time_mode == _TIME_INTERP_SINC:
        tap_table = np.ascontiguousarray(
            build_sinc_polyphase(n_taps=n_taps, n_phases=n_phases)
        )
    else:
        # Dummy table so Numba always receives a typed 2-D float64 array.
        tap_table = np.zeros((1, 1), dtype=np.float64)

    if _HAS_NUMBA:
        if fcps is not None:
            _kernel_interpolate_phase(
                raw_w,
                out,
                channel_mapping,
                top_elem,
                bot_elem,
                tx_delays,
                float(sample_freq),
                direction,
                fcps,
                float(carrier_sign),
                time_mode,
                tap_table,
            )
        else:
            _kernel_interpolate(
                raw_w,
                out,
                channel_mapping,
                top_elem,
                bot_elem,
                tx_delays,
                float(sample_freq),
                direction,
                time_mode,
                tap_table,
            )
    else:  # pragma: no cover
        _kernel_interpolate_numpy(
            raw_w,
            out,
            channel_mapping,
            top_elem,
            bot_elem,
            tx_delays,
            float(sample_freq),
            direction,
            fcps=fcps,
            carrier_sign=float(carrier_sign),
            time_mode=time_mode,
            tap_table=tap_table,
        )

    return out.astype(data.dtype, copy=False).reshape(lead + (n_elements, nt))


# ---------------------------------------------------------------------------
# Leave-one-out scoring (direction / carrier_sign calibration)
# ---------------------------------------------------------------------------


def leave_one_out_score(
    data: np.ndarray,
    channel_mapping: np.ndarray,
    tx_delays: np.ndarray,
    sample_freq: float,
    *,
    reverse_interpolation_direction: bool = False,
    fcarrier_mhz: float | None = None,
    carrier_sign: float = -1.0,
    time_interp: str = "linear",
    phase_mode: str = "tx",
    phase_smooth_samples: int = 15,
    coherence_floor: float = 0.6,
    measured_blend: float = 1.0,
    holdout_stride: int = 2,
    amp_percentile: float = 50.0,
    n_taps: int = 8,
    n_phases: int = 32,
) -> dict:
    """Score one ``(direction, carrier_sign[, rotation])`` setting by LOO fill.

    For each interior recorded element (every ``holdout_stride``-th), hide it,
    rebuild the channel mapping from the remaining receivers, interpolate, and
    compare the filled complex trace against the held-out truth.

    Primary metric is complex relative RMSE (phase-sensitive). Envelope RMSE
    and mean absolute phase error are reported as diagnostics. Quiet samples
    below the ``amp_percentile`` of ``|truth|`` are gated out so noise floors
    do not dominate.

    Parameters
    ----------
    data : ``(nch_raw, nt)`` complex IQ for one frame (sparse recorded order).
    channel_mapping, tx_delays, sample_freq : as in :func:`interpolate_channel_data`.
    holdout_stride : hold out every N-th interior recorded element (1 = all).
    amp_percentile : amplitude gate on the held-out truth (0–100).

    Returns
    -------
    dict with ``n_holdouts``, ``rel_rmse_complex``, ``rel_rmse_env``,
    ``mean_abs_phase_deg``, ``coherence``.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"data must be (nch_raw, nt); got shape {data.shape}")
    if not np.iscomplexobj(data):
        raise ValueError("leave-one-out scoring requires complex IQ data")

    channel_mapping = np.asarray(channel_mapping, dtype=np.int64)
    tx_delays = np.asarray(tx_delays, dtype=np.float64)
    n_elements = channel_mapping.size
    recorded_elems = np.flatnonzero(channel_mapping >= 0)
    if recorded_elems.size < 3:
        raise ValueError("need at least 3 recorded channels for leave-one-out")

    # Interior recorded elements only (must have a recorded neighbor on each
    # side after the holdout).
    candidates = recorded_elems[1:-1]
    if holdout_stride < 1:
        raise ValueError("holdout_stride must be >= 1")
    holdouts = candidates[::holdout_stride]
    if holdouts.size == 0:
        raise ValueError("no holdout candidates after applying holdout_stride")

    err2 = 0.0
    truth2 = 0.0
    env_err2 = 0.0
    env_truth2 = 0.0
    phase_abs_sum = 0.0
    phase_n = 0
    coher_num = 0.0 + 0.0j
    coher_den_p = 0.0
    coher_den_t = 0.0

    for e in holdouts:
        keep = recorded_elems[recorded_elems != e]
        mapping_loo = get_interpolation_channel_mapping(n_elements, keep)
        # Sparse rows in the same order mapping_loo assigns (0..len(keep)-1).
        sparse_loo = data[channel_mapping[keep]]
        filled = interpolate_channel_data(
            sparse_loo[None],
            mapping_loo,
            tx_delays,
            sample_freq,
            reverse_interpolation_direction=reverse_interpolation_direction,
            fcarrier_mhz=fcarrier_mhz,
            carrier_sign=carrier_sign,
            time_interp=time_interp,
            phase_mode=phase_mode,
            phase_smooth_samples=phase_smooth_samples,
            coherence_floor=coherence_floor,
            measured_blend=measured_blend,
            n_taps=n_taps,
            n_phases=n_phases,
        )[0]
        pred = filled[int(e)]
        truth = data[int(channel_mapping[e])]

        amp = np.abs(truth)
        thr = float(np.percentile(amp, amp_percentile))
        gate = amp >= thr
        if not np.any(gate):
            continue

        d = pred[gate] - truth[gate]
        err2 += float(np.vdot(d, d).real)
        truth2 += float(np.vdot(truth[gate], truth[gate]).real)

        pe = np.abs(pred[gate])
        te = amp[gate]
        env_err2 += float(np.sum((pe - te) ** 2))
        env_truth2 += float(np.sum(te**2))

        # Phase of pred*conj(truth); skip near-zero predictions.
        both = (pe > 1e-12) & (te > 1e-12)
        if np.any(both):
            ph = np.angle(pred[gate][both] * np.conj(truth[gate][both]))
            phase_abs_sum += float(np.sum(np.abs(ph)))
            phase_n += int(both.sum())

        coher_num += np.vdot(truth[gate], pred[gate])
        coher_den_p += float(np.vdot(pred[gate], pred[gate]).real)
        coher_den_t += float(np.vdot(truth[gate], truth[gate]).real)

    if truth2 <= 0.0:
        raise RuntimeError("leave-one-out accumulated no gated samples")

    coher = 0.0
    if coher_den_p > 0.0 and coher_den_t > 0.0:
        coher = float(np.abs(coher_num) / np.sqrt(coher_den_p * coher_den_t))

    return {
        "n_holdouts": int(holdouts.size),
        "rel_rmse_complex": float(np.sqrt(err2 / truth2)),
        "rel_rmse_env": float(np.sqrt(env_err2 / env_truth2)) if env_truth2 > 0 else float("nan"),
        "mean_abs_phase_deg": (
            float(np.degrees(phase_abs_sum / phase_n)) if phase_n else float("nan")
        ),
        "coherence": coher,
        "reverse": bool(reverse_interpolation_direction),
        "carrier_sign": (
            None
            if phase_mode == "measured" or fcarrier_mhz is None
            else float(carrier_sign)
        ),
        "rotation": phase_mode == "measured" or fcarrier_mhz is not None,
        "phase_mode": str(phase_mode),
        "time_interp": str(time_interp),
        "smooth": int(phase_smooth_samples) if phase_mode == "measured" else None,
        "coh_floor": float(coherence_floor) if phase_mode == "measured" else None,
        "blend": float(measured_blend) if phase_mode == "measured" else None,
    }


def sweep_leave_one_out(
    data: np.ndarray,
    channel_mapping: np.ndarray,
    tx_delays: np.ndarray,
    sample_freq: float,
    fcarrier_mhz: float,
    *,
    time_interp: str = "linear",
    holdout_stride: int = 2,
    amp_percentile: float = 50.0,
    n_taps: int = 8,
    n_phases: int = 32,
    include_measured: bool = True,
    phase_smooth_samples: int = 15,
    coherence_floor: float = 0.6,
    measured_blend: float = 1.0,
) -> list[dict]:
    """Sweep reverse × carrier_sign (with/without rotation) via leave-one-out.

    Returns a list of score dicts sorted by ``rel_rmse_complex`` ascending.
    The no-rotation rows appear once per reverse setting (carrier_sign N/A).
    When ``include_measured`` is True, a ``phase_mode="measured"`` row is
    appended (independent of reverse / carrier_sign).
    """
    rows: list[dict] = []
    for reverse in (False, True):
        rows.append(
            leave_one_out_score(
                data,
                channel_mapping,
                tx_delays,
                sample_freq,
                reverse_interpolation_direction=reverse,
                fcarrier_mhz=None,
                time_interp=time_interp,
                holdout_stride=holdout_stride,
                amp_percentile=amp_percentile,
                n_taps=n_taps,
                n_phases=n_phases,
            )
        )
        for cs in (-1.0, 1.0):
            rows.append(
                leave_one_out_score(
                    data,
                    channel_mapping,
                    tx_delays,
                    sample_freq,
                    reverse_interpolation_direction=reverse,
                    fcarrier_mhz=float(fcarrier_mhz),
                    carrier_sign=cs,
                    time_interp=time_interp,
                    holdout_stride=holdout_stride,
                    amp_percentile=amp_percentile,
                    n_taps=n_taps,
                    n_phases=n_phases,
                )
            )
    if include_measured:
        rows.append(
            leave_one_out_score(
                data,
                channel_mapping,
                tx_delays,
                sample_freq,
                phase_mode="measured",
                phase_smooth_samples=phase_smooth_samples,
                coherence_floor=coherence_floor,
                measured_blend=measured_blend,
                holdout_stride=holdout_stride,
                amp_percentile=amp_percentile,
            )
        )
    rows.sort(key=lambda r: r["rel_rmse_complex"])
    return rows


def sweep_measured_params(
    data: np.ndarray,
    channel_mapping: np.ndarray,
    tx_delays: np.ndarray,
    sample_freq: float,
    *,
    smooth_values=(7, 15, 31, 63),
    floor_values=(0.0, 0.4, 0.6, 0.8, 0.9),
    blend_values=(0.5, 1.0),
    holdout_stride: int = 2,
    amp_percentile: float = 50.0,
    include_production: bool = True,
) -> list[dict]:
    """Grid-search measured-mode parameters by leave-one-out.

    ``measured_blend=0`` reproduces production exactly, so the production
    baseline is appended for reference. Sorted by ``rel_rmse_complex``.
    """
    rows: list[dict] = []
    if include_production:
        rows.append(
            leave_one_out_score(
                data,
                channel_mapping,
                tx_delays,
                sample_freq,
                phase_mode="measured",
                measured_blend=0.0,
                holdout_stride=holdout_stride,
                amp_percentile=amp_percentile,
            )
        )
    for smooth in smooth_values:
        for floor in floor_values:
            for blend in blend_values:
                rows.append(
                    leave_one_out_score(
                        data,
                        channel_mapping,
                        tx_delays,
                        sample_freq,
                        phase_mode="measured",
                        phase_smooth_samples=int(smooth),
                        coherence_floor=float(floor),
                        measured_blend=float(blend),
                        holdout_stride=holdout_stride,
                        amp_percentile=amp_percentile,
                    )
                )
    rows.sort(key=lambda r: r["rel_rmse_complex"])
    return rows


def format_measured_sweep(rows: list[dict], title: str = "", top: int = 12) -> str:
    """Pretty-print a :func:`sweep_measured_params` result."""
    lines = []
    if title:
        lines.append(title)
    hdr = (
        f"{'rank':>4}  {'smooth':>6}  {'floor':>5}  {'blend':>5}  "
        f"{'relRMSE_c':>9}  {'coher':>6}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for i, r in enumerate(rows[:top], 1):
        tag = "prod" if r["blend"] == 0.0 else f"{r['smooth']:6d}"
        smooth = f"{tag:>6}" if r["blend"] == 0.0 else f"{r['smooth']:6d}"
        lines.append(
            f"{i:4d}  {smooth}  {r['coh_floor']:5.2f}  {r['blend']:5.2f}  "
            f"{r['rel_rmse_complex']:9.4f}  {r['coherence']:6.3f}"
        )
    best = rows[0]
    lines.append(
        f"best: smooth={best['smooth']}, coherence_floor={best['coh_floor']}, "
        f"measured_blend={best['blend']}, relRMSE_c={best['rel_rmse_complex']:.4f}"
    )
    return "\n".join(lines)


def format_leave_one_out_table(rows: list[dict], title: str = "") -> str:
    """Pretty-print a :func:`sweep_leave_one_out` result as a fixed-width table."""
    lines = []
    if title:
        lines.append(title)
    hdr = (
        f"{'rank':>4}  {'mode':>8}  {'rev':>5}  {'rot':>3}  {'csign':>5}  "
        f"{'relRMSE_c':>9}  {'relRMSE_e':>9}  {'|ph|_deg':>8}  {'coher':>6}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for i, r in enumerate(rows, 1):
        cs = "  n/a" if r["carrier_sign"] is None else f"{r['carrier_sign']:+5.1f}"
        mode = r.get("phase_mode", "tx")
        lines.append(
            f"{i:4d}  {mode:>8}  {r['reverse']!s:>5}  "
            f"{'yes' if r['rotation'] else ' no':>3}  {cs}  "
            f"{r['rel_rmse_complex']:9.4f}  {r['rel_rmse_env']:9.4f}  "
            f"{r['mean_abs_phase_deg']:8.1f}  {r['coherence']:6.3f}"
        )
    best = rows[0]
    lines.append(
        f"best: mode={best.get('phase_mode', 'tx')}, reverse={best['reverse']}, "
        f"rotation={'on' if best['rotation'] else 'off'}, "
        f"carrier_sign={best['carrier_sign']}"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _selftest(verbose: bool = True) -> float:
    """Dipping event whose slope matches the default alignment direction.

    The production algorithm aligns neighbors by the TX delays before the
    blend, so an event whose moveout matches the applied shift must be
    recovered almost perfectly; a slope-mismatched event shows the limit.
    Also checks that sinc fractional delay beats linear on a high-frequency
    baseband IQ tone leave-one-out shift.
    """
    rng = np.random.default_rng(0)
    n_elements, nt = 64, 512
    fs_mhz = 20.0
    dt_us = 1.0 / fs_mhz
    t = np.arange(nt) * dt_us

    # TX delay ramp (steering): 0.05 us per element
    tx_delays_us = 0.05 * np.arange(n_elements)

    # Event aligned with the default direction (reverse=False -> +1 shift):
    # its moveout follows the TX ramp, so the default settings must recover it
    tau = 8.0 + tx_delays_us
    env = np.exp(-0.5 * ((t[None, :] - tau[:, None]) / 0.3) ** 2)
    rf = env * np.cos(2 * np.pi * 4.0 * (t[None, :] - tau[:, None]))
    rf += 0.005 * rng.standard_normal(rf.shape)

    element_ids = np.arange(0, n_elements, 2)
    mapping = get_interpolation_channel_mapping(n_elements, element_ids)
    raw = rf[element_ids]

    full = interpolate_channel_data(raw[None], mapping, tx_delays_us, fs_mhz)[0]

    missing = mapping < 0
    scale = np.sqrt(np.mean(rf[missing] ** 2))
    err = np.sqrt(np.mean((full[missing] - rf[missing]) ** 2)) / scale
    exact = np.max(np.abs(full[~missing] - rf[~missing]))
    if verbose:
        print(f"backend: {'numba' if _HAS_NUMBA else 'numpy'}")
        print(f"recorded channels max |diff| (must be 0): {exact:.3g}")
        print(f"missing channels rel RMS error (ramp-aligned event): {err:.4f}")
    assert exact == 0.0

    # Fractional-delay unit check: high-frequency complex tone, known lag.
    # Carrier rotation off — isolate the time sampler.
    nt_tone = 1024
    fs = 20.0
    f0 = 7.0  # near Nyquist/2..Nyquist: linear is weak, sinc should win
    delay = 0.37  # samples
    n = np.arange(nt_tone, dtype=np.float64)
    tone = np.exp(1j * 2.0 * np.pi * f0 / fs * n)
    # true shifted reference (analytic)
    tone_shift = np.exp(1j * 2.0 * np.pi * f0 / fs * (n - delay))
    # Build a 2-element aperture so interpolate path exercises _sample_time:
    # element 0 recorded, element 1 missing with tx delay = delay/fs.
    mapping2 = get_interpolation_channel_mapping(2, np.array([0], dtype=np.int64))
    tx2 = np.array([0.0, delay / fs], dtype=np.float64)
    raw2 = tone[None, None, :]  # (1, 1, nt)
    for mode in ("linear", "sinc", "cubic"):
        filled = interpolate_channel_data(
            raw2,
            mapping2,
            tx2,
            fs,
            reverse_interpolation_direction=False,
            time_interp=mode,
            n_taps=8,
            n_phases=64,
        )[0, 1]
        # Compare interior (avoid edge clamp)
        sl = slice(16, -16)
        rmse = float(np.sqrt(np.mean(np.abs(filled[sl] - tone_shift[sl]) ** 2)))
        if verbose:
            print(f"tone frac-delay RMSE [{mode}]: {rmse:.5f}")
        if mode == "linear":
            rmse_lin = rmse
        elif mode == "sinc":
            rmse_sinc = rmse
    assert rmse_sinc < rmse_lin, (
        f"sinc RMSE {rmse_sinc:.5f} should beat linear {rmse_lin:.5f}"
    )

    # Leave-one-out: mixer-demodulated IQ. Envelope delayed by tau; after
    # mixing at fc the residual is a per-channel constant phase
    # exp(-j*2*pi*fc*tau). Time-shifting alone aligns the envelope but leaves
    # the neighbor's phase; carrier rotation must supply the rest. With this
    # construction carrier_sign=+1 matches the kernel's phase formula when
    # reverse=False (direction=+1, moveout = +txDelay).
    fc_mhz = 4.0
    carrier_sign_true = 1.0
    iq = env * np.exp(-1j * 2.0 * np.pi * fc_mhz * tau[:, None])
    raw_iq = iq[element_ids]
    rows = sweep_leave_one_out(
        raw_iq,
        mapping,
        tx_delays_us,
        fs_mhz,
        fcarrier_mhz=fc_mhz,
        time_interp="linear",
        holdout_stride=1,
        amp_percentile=40.0,
        include_measured=False,
    )
    best = rows[0]
    if verbose:
        print(format_leave_one_out_table(rows, title="LOO sweep (synthetic IQ, tx modes)"))
    assert best["rotation"] is True, f"expected rotation on; got {best}"
    assert best["reverse"] is False, f"expected reverse=False; got {best}"
    assert best["carrier_sign"] == carrier_sign_true, f"expected csign=+1; got {best}"
    wrong_cs = next(
        r
        for r in rows
        if r["rotation"]
        and (not r["reverse"])
        and r["carrier_sign"] == -carrier_sign_true
        and r.get("phase_mode", "tx") == "tx"
    )
    assert best["rel_rmse_complex"] < wrong_cs["rel_rmse_complex"]

    # ---- measured phase mode ----
    # Flat wall (aligned envelopes, constant phase): measured == production
    # plain average, and must beat a badly mismatched TX-delay rotation.
    tau_flat = np.full(n_elements, 8.0)
    env_flat = np.exp(-0.5 * ((t[None, :] - tau_flat[:, None]) / 0.3) ** 2)
    iq_flat = env_flat * np.exp(-1j * 2.0 * np.pi * fc_mhz * tau_flat[:, None])
    raw_flat = iq_flat[element_ids]
    # Steered TX delays that would put ~109°-class phase on the fill if used
    tx_steered = 0.3 * np.arange(n_elements, dtype=np.float64)
    prod_flat = interpolate_channel_data(
        raw_flat[None], mapping, tx_steered, fs_mhz
    )[0]
    meas_flat = interpolate_channel_data(
        raw_flat[None],
        mapping,
        tx_steered,
        fs_mhz,
        phase_mode="measured",
    )[0]
    # measured_blend=0 must reproduce production bit-for-bit
    blend0 = interpolate_channel_data(
        raw_flat[None],
        mapping,
        tx_steered,
        fs_mhz,
        phase_mode="measured",
        measured_blend=0.0,
    )[0]
    prod_plain = interpolate_channel_data(
        raw_flat[None], mapping, np.zeros_like(tx_steered), fs_mhz
    )[0]
    assert np.max(np.abs(blend0 - prod_plain)) < 1e-9, (
        "measured_blend=0 must equal the production average"
    )
    txrot_flat = interpolate_channel_data(
        raw_flat[None],
        mapping,
        tx_steered,
        fs_mhz,
        fcarrier_mhz=fc_mhz,
        carrier_sign=1.0,
    )[0]
    e_prod = float(np.sqrt(np.mean(np.abs(prod_flat[missing] - iq_flat[missing]) ** 2)))
    e_meas = float(np.sqrt(np.mean(np.abs(meas_flat[missing] - iq_flat[missing]) ** 2)))
    e_txrot = float(np.sqrt(np.mean(np.abs(txrot_flat[missing] - iq_flat[missing]) ** 2)))
    if verbose:
        print(
            f"flat wall RMSE  prod={e_prod:.4f}  measured={e_meas:.4f}  "
            f"tx-rot(steered)={e_txrot:.4f}"
        )
    assert e_meas <= e_prod * 1.05 + 1e-9, (
        f"measured ({e_meas}) should match prod ({e_prod}) on a flat wall"
    )
    assert e_meas < e_txrot, (
        f"measured ({e_meas}) must beat mismatched tx-rot ({e_txrot}) on a flat wall"
    )

    # Phase-only dip (envelopes aligned, phase ramps across aperture).
    # 25°/element -> 50° across a 2-element gap, inside the unaliased cone.
    theta = np.deg2rad(25.0)
    phase = np.exp(-1j * theta * np.arange(n_elements)[:, None])
    iq_dip = env_flat * phase
    raw_dip = iq_dip[element_ids]
    meas_dip = interpolate_channel_data(
        raw_dip[None],
        mapping,
        tx_steered,
        fs_mhz,
        phase_mode="measured",
    )[0]
    prod_dip = interpolate_channel_data(
        raw_dip[None], mapping, tx_steered, fs_mhz
    )[0]
    # Gate on envelope peak so quiet samples don't dominate
    peak = slice(int(6.0 / dt_us), int(10.0 / dt_us))
    scale_dip = float(np.sqrt(np.mean(np.abs(iq_dip[missing][:, peak]) ** 2)))
    e_meas_dip = float(
        np.sqrt(np.mean(np.abs(meas_dip[missing][:, peak] - iq_dip[missing][:, peak]) ** 2))
    ) / scale_dip
    e_prod_dip = float(
        np.sqrt(np.mean(np.abs(prod_dip[missing][:, peak] - iq_dip[missing][:, peak]) ** 2))
    ) / scale_dip
    if verbose:
        print(
            f"phase-dip relRMSE  measured={e_meas_dip:.4f}  prod={e_prod_dip:.4f}"
        )
    assert e_meas_dip < 0.15, f"measured dip relRMSE too high: {e_meas_dip}"
    assert e_meas_dip < e_prod_dip, (
        f"measured ({e_meas_dip}) should beat prod ({e_prod_dip}) on a phase dip"
    )

    return err


if __name__ == "__main__":
    _selftest()
