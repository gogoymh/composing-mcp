"""100% vectorized NumPy/SciPy DSP effects chain, safety guards, and master true-peak limiter."""

from __future__ import annotations

from typing import Any
import numpy as np
from scipy import signal

from .models import EffectConfig, MasterBusConfig


def sanitize_audio(audio: np.ndarray, hard_clamp: float = 10.0) -> np.ndarray:
    """Replace NaN/Inf with 0.0 and clamp runaway values."""
    if not np.all(np.isfinite(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(audio, -hard_clamp, hard_clamp)


def dc_block(audio: np.ndarray, sr: int, cutoff_hz: float = 20.0) -> np.ndarray:
    """Remove DC offset using a gentle 1st-order highpass filter."""
    if audio.shape[0] < 4:
        return audio
    r = float(np.clip(1.0 - (2.0 * np.pi * cutoff_hz / sr), 0.90, 0.9995))
    b = np.array([1.0, -1.0], dtype=np.float64)
    a = np.array([1.0, -r], dtype=np.float64)
    return sanitize_audio(signal.lfilter(b, a, audio, axis=0))


def declick_ramps(audio: np.ndarray, sr: int, fade_ms: float = 3.0) -> np.ndarray:
    """Apply short cosine fade-in and fade-out ramps to prevent start/end clicks."""
    n = audio.shape[0]
    fade_len = min(int(fade_ms * 0.001 * sr), n // 2)
    if fade_len <= 1:
        return audio
    out = audio.copy()
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_len)))
    out[:fade_len] *= ramp[:, None]
    out[-fade_len:] *= ramp[::-1, None]
    return out


def _design_eq_sos(band: dict[str, Any], sr: int) -> np.ndarray | None:
    """Design a single RBJ biquad EQ section."""
    btype = str(band.get("type", "peaking")).lower()
    nyq = 0.5 * sr
    freq = float(np.clip(band.get("freq", 1000.0), 20.0, nyq * 0.92))
    q = float(np.clip(band.get("q", 0.707), 0.2, 12.0))
    gain_db = float(np.clip(band.get("gain_db", 0.0), -18.0, 18.0))

    w0 = 2.0 * np.pi * freq / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    A = 10.0 ** (gain_db / 40.0)

    if btype == "highpass":
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif btype == "lowpass":
        b0 = (1.0 - cos_w0) * 0.5
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif btype == "peaking":
        if abs(gain_db) < 1e-3:
            return None
        b0 = 1.0 + alpha * A
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / A
    elif btype == "lowshelf":
        if abs(gain_db) < 1e-3:
            return None
        sq = 2.0 * np.sqrt(A) * alpha
        b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + sq)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - sq)
        a0 = (A + 1.0) + (A - 1.0) * cos_w0 + sq
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0)
        a2 = (A + 1.0) + (A - 1.0) * cos_w0 - sq
    elif btype == "highshelf":
        if abs(gain_db) < 1e-3:
            return None
        sq = 2.0 * np.sqrt(A) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + sq)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
        b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - sq)
        a0 = (A + 1.0) - (A - 1.0) * cos_w0 + sq
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
        a2 = (A + 1.0) - (A - 1.0) * cos_w0 - sq
    else:
        return None

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def parametric_eq(audio: np.ndarray, sr: int, bands: list[dict[str, Any]]) -> np.ndarray:
    """Apply multi-band parametric EQ via cascaded biquad sosfilt."""
    if not bands or audio.shape[0] < 4:
        return audio
    sos_list = []
    for band in bands:
        s = _design_eq_sos(band, sr)
        if s is not None:
            sos_list.append(s)
    if not sos_list:
        return audio
    sos = np.vstack(sos_list)
    return sanitize_audio(signal.sosfilt(sos, audio, axis=0))


def _envelope_follower(mono_abs: np.ndarray, sr: int, attack_ms: float, release_ms: float) -> np.ndarray:
    """Fast vectorized RMS/peak envelope follower using cascaded one-pole smoothing."""
    # Fast attack smoothing followed by release smoothing via scipy.signal.lfilter
    tau_a = max(attack_ms * 0.001, 0.001)
    tau_r = max(release_ms * 0.001, 0.01)
    alpha_a = float(np.exp(-1.0 / (tau_a * sr)))
    alpha_r = float(np.exp(-1.0 / (tau_r * sr)))
    env_fast = signal.lfilter([1.0 - alpha_a], [1.0, -alpha_a], mono_abs)
    env_slow = signal.lfilter([1.0 - alpha_r], [1.0, -alpha_r], np.maximum(mono_abs, env_fast))
    return np.maximum(env_fast, env_slow)


def compressor(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -14.0,
    ratio: float = 3.0,
    attack_ms: float = 10.0,
    release_ms: float = 90.0,
    makeup_db: float = 0.0,
    sidechain_signal: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized feed-forward compressor & sidechain compressor."""
    if audio.shape[0] < 4:
        return audio
    ratio = float(np.clip(ratio, 1.0, 20.0))
    threshold_db = float(np.clip(threshold_db, -60.0, 0.0))

    detector_src = sidechain_signal if sidechain_signal is not None else audio
    # Align length if sidechain differs slightly
    if detector_src.shape[0] != audio.shape[0]:
        n = audio.shape[0]
        aligned = np.zeros((n, detector_src.shape[1]), dtype=np.float64)
        m = min(n, detector_src.shape[0])
        aligned[:m] = detector_src[:m]
        detector_src = aligned

    mono_peak = np.max(np.abs(detector_src), axis=1)
    env = _envelope_follower(mono_peak, sr, attack_ms, release_ms)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-7))

    over_db = np.maximum(env_db - threshold_db, 0.0)
    gain_reduction_db = over_db * (1.0 - 1.0 / ratio)
    gain_lin = 10.0 ** ((makeup_db - gain_reduction_db) / 20.0)
    return sanitize_audio(audio * gain_lin[:, None])


def saturation(
    audio: np.ndarray,
    drive: float = 1.5,
    mix: float = 0.3,
    warmth: float = 0.25,
    mode: str = "tape",
) -> np.ndarray:
    """Warm analog-style saturation / warm drive (tape, tube, or soft) with level matching."""
    drive = float(np.clip(drive, 1.0, 12.0))
    mix = float(np.clip(mix, 0.0, 1.0))
    warmth = float(np.clip(warmth, 0.0, 1.0))
    if mix <= 1e-4 or drive <= 1.001:
        return audio
    m = mode.strip().lower()
    if m == "tube":
        # Asymmetric tube bias introduces warm even harmonics
        bias = 0.14 * warmth
        wet = np.tanh((audio + bias) * drive) - np.tanh(bias * drive)
        wet /= max(float(np.tanh(drive)), 1e-6)
    elif m == "tape":
        # Gentle tape hysteresis-like odd+even warmth
        x = audio * drive
        even = 0.10 * warmth * (x * x) / (1.0 + np.abs(x))
        wet = (np.tanh(x + even) - np.tanh(0.0)) / max(float(np.tanh(drive)), 1e-6)
        wet -= np.mean(wet, axis=0, keepdims=True)
    else:
        wet = np.tanh(audio * drive) / np.tanh(drive)
    return sanitize_audio(audio * (1.0 - mix) + wet * mix)


def stereo_chorus(
    audio: np.ndarray,
    sr: int,
    rate_hz: float = 0.6,
    depth_ms: float = 3.0,
    mix: float = 0.25,
    feedback: float = 0.0,
) -> np.ndarray:
    """Vectorized dual-tap stereo chorus with quadrature L/R LFO modulation."""
    n = audio.shape[0]
    mix = float(np.clip(mix, 0.0, 0.85))
    if mix <= 1e-4 or n < 16:
        return audio
    rate_hz = float(np.clip(rate_hz, 0.05, 8.0))
    depth_ms = float(np.clip(depth_ms, 0.2, 12.0))
    feedback = float(np.clip(feedback, 0.0, 0.45))
    base_delay_samp = 0.012 * sr
    depth_samp = depth_ms * 0.001 * sr

    idx = np.arange(n, dtype=np.float64)
    t = idx / sr
    # Dual-voice quadrature modulation for lush stereo width
    mod_l1 = base_delay_samp + depth_samp * np.sin(2.0 * np.pi * rate_hz * t)
    mod_r1 = base_delay_samp + depth_samp * np.cos(2.0 * np.pi * rate_hz * t)
    mod_l2 = base_delay_samp * 1.45 + depth_samp * 0.75 * np.sin(2.0 * np.pi * (rate_hz * 1.31) * t + 1.1)
    mod_r2 = base_delay_samp * 1.45 + depth_samp * 0.75 * np.cos(2.0 * np.pi * (rate_hz * 1.31) * t + 1.1)

    wet_l = 0.6 * np.interp(np.clip(idx - mod_l1, 0.0, n - 1.0), idx, audio[:, 0]) + 0.4 * np.interp(
        np.clip(idx - mod_l2, 0.0, n - 1.0), idx, audio[:, 0]
    )
    wet_r = 0.6 * np.interp(np.clip(idx - mod_r1, 0.0, n - 1.0), idx, audio[:, 1]) + 0.4 * np.interp(
        np.clip(idx - mod_r2, 0.0, n - 1.0), idx, audio[:, 1]
    )
    wet = np.column_stack([wet_l, wet_r])
    if feedback > 0.01:
        fb_shift = max(int(base_delay_samp), 1)
        if fb_shift < n:
            wet[fb_shift:] += feedback * wet[: n - fb_shift]
    return sanitize_audio(audio * (1.0 - mix) + wet * mix)


def glue_compressor(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -10.0,
    ratio: float = 2.0,
    attack_ms: float = 15.0,
    release_ms: float = 120.0,
    knee_db: float = 6.0,
    makeup_db: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Soft-knee stereo-linked master bus glue compressor. Returns (processed_audio, max_gr_db)."""
    if audio.shape[0] < 4 or ratio <= 1.001:
        return audio, 0.0
    ratio = float(np.clip(ratio, 1.0, 10.0))
    threshold_db = float(np.clip(threshold_db, -40.0, 0.0))
    knee_db = float(np.clip(knee_db, 0.0, 18.0))

    # Stereo-linked RMS-weighted peak detector for musical bus glue
    stereo_rms = np.sqrt(0.5 * (audio[:, 0] ** 2 + audio[:, 1] ** 2))
    stereo_peak = np.max(np.abs(audio), axis=1)
    detector = 0.65 * stereo_rms + 0.35 * stereo_peak
    env = _envelope_follower(detector, sr, attack_ms, release_ms)
    env_db = 20.0 * np.log10(np.maximum(env, 1e-7))

    slope = 1.0 - 1.0 / ratio
    if knee_db > 0.1:
        half_k = 0.5 * knee_db
        diff = env_db - threshold_db
        gr_db = np.where(
            diff <= -half_k,
            0.0,
            np.where(
                diff >= half_k,
                diff * slope,
                ((diff + half_k) ** 2) / (2.0 * knee_db) * slope,
            ),
        )
    else:
        gr_db = np.maximum(env_db - threshold_db, 0.0) * slope

    max_gr = float(np.max(gr_db)) if gr_db.size else 0.0
    gain_lin = 10.0 ** ((makeup_db - gr_db) / 20.0)
    return sanitize_audio(audio * gain_lin[:, None]), round(max_gr, 2)


def tempo_sync_delay(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    division: float = 0.5,
    feedback: float = 0.3,
    mix: float = 0.22,
    damping: float = 0.45,
) -> np.ndarray:
    """Vectorized tempo-synced ping-pong stereo delay with feedback damping."""
    n = audio.shape[0]
    mix = float(np.clip(mix, 0.0, 0.8))
    feedback = float(np.clip(feedback, 0.0, 0.82))
    if mix <= 1e-4 or n < 16:
        return audio

    division = float(np.clip(division, 0.125, 2.0))
    delay_sec = (60.0 / max(bpm, 30.0)) * division
    delay_samp = max(int(round(delay_sec * sr)), 64)
    if delay_samp >= n:
        return audio

    wet = np.zeros_like(audio, dtype=np.float64)
    tap = audio.copy()
    damp_fc = float(np.clip(12000.0 * (1.0 - 0.75 * np.clip(damping, 0.0, 1.0)), 900.0, 0.42 * sr))
    damp_sos = _design_eq_sos({"type": "lowpass", "freq": damp_fc, "q": 0.707}, sr)

    # Number of echoes needed until attenuation < -48dB or past end of buffer
    max_taps = min(14, int(np.ceil(n / delay_samp)))
    for k in range(1, max_taps + 1):
        shift = k * delay_samp
        if shift >= n:
            break
        gain_k = feedback ** k
        if gain_k < 0.004:
            break
        # Ping-pong channel swap on odd taps
        if k % 2 == 1:
            tap = tap[:, ::-1]
        if damp_sos is not None:
            tap = signal.sosfilt(damp_sos, tap, axis=0)
        wet[shift:] += tap[: n - shift] * gain_k

    return sanitize_audio(audio * (1.0 - mix * 0.35) + wet * mix)


def algorithmic_reverb(
    audio: np.ndarray,
    sr: int,
    decay: float = 2.0,
    damping: float = 0.5,
    mix: float = 0.25,
) -> np.ndarray:
    """Multi-path Schroeder/FDN algorithmic reverb with damping filters (100% vectorized via lfilter)."""
    n = audio.shape[0]
    mix = float(np.clip(mix, 0.0, 0.85))
    if mix <= 1e-4 or n < 64:
        return audio

    decay = float(np.clip(decay, 0.2, 6.0))
    damping = float(np.clip(damping, 0.0, 0.92))

    # Scale prime delay lengths from 44.1kHz reference
    scale = sr / 44100.0
    comb_delays_l = [max(int(round(d * scale)), 32) for d in (1557, 1617, 1491, 1422)]
    comb_delays_r = [max(int(round((d + 23) * scale)), 32) for d in (1557, 1617, 1491, 1422)]
    allpass_delays = [max(int(round(d * scale)), 16) for d in (556, 441)]

    def _damped_comb(x: np.ndarray, d: int, rt60: float, damp: float) -> np.ndarray:
        # g = 10^(-3 * d / (sr * rt60))
        g = float(np.clip(10.0 ** (-3.0 * d / (sr * rt60)), 0.1, 0.96))
        # Transfer function with 1-pole lowpass damping in feedback:
        # y[n] = x[n] + g * (1 - damp) * y[n - d] + damp * y[n - 1] - damp * x[n - 1] (approx Schroeder-Moorer)
        b = np.array([1.0, -damp], dtype=np.float64)
        a = np.zeros(d + 1, dtype=np.float64)
        a[0] = 1.0
        a[1] = -damp
        a[d] = -g * (1.0 - damp)
        return signal.lfilter(b, a, x)

    def _allpass(x: np.ndarray, d: int, g: float = 0.5) -> np.ndarray:
        b = np.zeros(d + 1, dtype=np.float64)
        a = np.zeros(d + 1, dtype=np.float64)
        b[0] = -g
        b[d] = 1.0
        a[0] = 1.0
        a[d] = -g
        return signal.lfilter(b, a, x)

    # Pre-delay (14ms) for vocal/lead clarity
    pre_samp = min(int(0.014 * sr), n - 1)
    mono_in = 0.5 * (audio[:, 0] + audio[:, 1])
    in_l = np.zeros(n, dtype=np.float64)
    in_r = np.zeros(n, dtype=np.float64)
    in_l[pre_samp:] = 0.7 * audio[: n - pre_samp, 0] + 0.3 * mono_in[: n - pre_samp]
    in_r[pre_samp:] = 0.7 * audio[: n - pre_samp, 1] + 0.3 * mono_in[: n - pre_samp]

    wet_l = np.zeros(n, dtype=np.float64)
    wet_r = np.zeros(n, dtype=np.float64)
    for dl, dr in zip(comb_delays_l, comb_delays_r):
        wet_l += _damped_comb(in_l, dl, decay, damping)
        wet_r += _damped_comb(in_r, dr, decay, damping)
    wet_l *= 0.25
    wet_r *= 0.25

    for ap_d in allpass_delays:
        wet_l = _allpass(wet_l, ap_d, 0.5)
        wet_r = _allpass(wet_r, ap_d + 11, 0.5)

    # Highpass reverb return at 120Hz to prevent muddy low-end buildup
    wet = np.column_stack([wet_l, wet_r])
    wet = parametric_eq(wet, sr, [{"type": "highpass", "freq": 120.0, "q": 0.707}])
    return sanitize_audio(audio * (1.0 - mix * 0.3) + wet * mix)


def apply_track_effects(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    effects: list[EffectConfig],
    track_audio_map: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Run all enabled insert effects on a track's stereo buffer."""
    out = sanitize_audio(audio)
    for fx in effects:
        if not fx.enabled:
            continue
        p = fx.params
        if fx.type == "eq":
            out = parametric_eq(out, sr, p.get("bands", []))
        elif fx.type == "compressor":
            out = compressor(
                out,
                sr,
                threshold_db=float(p.get("threshold_db", -14.0)),
                ratio=float(p.get("ratio", 3.0)),
                attack_ms=float(p.get("attack_ms", 10.0)),
                release_ms=float(p.get("release_ms", 90.0)),
                makeup_db=float(p.get("makeup_db", 0.0)),
            )
        elif fx.type == "sidechain":
            src_id = p.get("source_track_id")
            sc_sig = track_audio_map.get(src_id) if (track_audio_map and src_id) else None
            if sc_sig is not None:
                out = compressor(
                    out,
                    sr,
                    threshold_db=float(p.get("threshold_db", -24.0)),
                    ratio=float(p.get("ratio", 6.0)),
                    attack_ms=float(p.get("attack_ms", 4.0)),
                    release_ms=float(p.get("release_ms", 140.0)),
                    makeup_db=0.0,
                    sidechain_signal=sc_sig,
                )
        elif fx.type == "saturation":
            out = saturation(
                out,
                drive=float(p.get("drive", 1.5)),
                mix=float(p.get("mix", 0.3)),
                warmth=float(p.get("warmth", 0.25)),
                mode=str(p.get("mode", "tape")),
            )
        elif fx.type == "chorus":
            out = stereo_chorus(
                out,
                sr,
                rate_hz=float(p.get("rate_hz", 0.6)),
                depth_ms=float(p.get("depth_ms", 3.0)),
                mix=float(p.get("mix", 0.25)),
                feedback=float(p.get("feedback", 0.0)),
            )
        elif fx.type == "delay":
            out = tempo_sync_delay(
                out,
                sr,
                bpm=bpm,
                division=float(p.get("division", 0.5)),
                feedback=float(p.get("feedback", 0.3)),
                mix=float(p.get("mix", 0.22)),
                damping=float(p.get("damping", 0.45)),
            )
        elif fx.type == "reverb":
            out = algorithmic_reverb(
                out,
                sr,
                decay=float(p.get("decay", 2.0)),
                damping=float(p.get("damping", 0.5)),
                mix=float(p.get("mix", 0.25)),
            )
    out = dc_block(out, sr)
    return sanitize_audio(out)


def true_peak_limiter(
    audio: np.ndarray,
    sr: int,
    ceiling_dbtp: float = -1.0,
) -> tuple[np.ndarray, float]:
    """4x oversampled true-peak limiter. Returns (limited_audio, max_gain_reduction_db)."""
    if audio.shape[0] < 16:
        return audio, 0.0
    out = sanitize_audio(audio)
    ceiling_lin = 10.0 ** (float(np.clip(ceiling_dbtp, -6.0, -0.1)) / 20.0)

    # 4x oversample to detect inter-sample true peaks
    os_audio = signal.resample_poly(out, 4, 1, axis=0)
    os_peak = np.max(np.abs(os_audio), axis=1)
    # Downsample peak envelope by taking max per 4-sample group
    n = out.shape[0]
    padded_len = ((os_peak.shape[0] + 3) // 4) * 4
    if padded_len > os_peak.shape[0]:
        os_peak = np.pad(os_peak, (0, padded_len - os_peak.shape[0]))
    frame_peak = np.max(os_peak.reshape(-1, 4), axis=1)[:n]

    # Smooth peak envelope with fast lookahead-like release
    env = _envelope_follower(frame_peak, sr, attack_ms=0.5, release_ms=65.0)
    peak_for_gr = np.maximum(frame_peak, env)
    gain = np.where(peak_for_gr > ceiling_lin, ceiling_lin / np.maximum(peak_for_gr, 1e-9), 1.0)

    # Slight smoothing of gain curve with unity initial state (zi) to avoid startup dip
    alpha = float(np.exp(-1.0 / (0.002 * sr)))
    zi = np.array([alpha], dtype=np.float64)
    smoothed, _ = signal.lfilter([1.0 - alpha], [1.0, -alpha], gain, zi=zi)
    gain_smooth = np.minimum(gain, smoothed)
    max_gr_db = float(-20.0 * np.log10(max(float(np.min(gain_smooth)), 1e-6)))

    limited = out * gain_smooth[:, None]
    # Final hard safety clamp at ceiling_lin to guarantee strict ceiling compliance
    limited = np.clip(limited, -ceiling_lin, ceiling_lin)
    return sanitize_audio(limited), round(max_gr_db, 2)


def process_master_bus(
    audio: np.ndarray,
    sr: int,
    master: MasterBusConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply master EQ, soft-knee glue compressor, DC block, de-click, and true-peak limiter."""
    out = sanitize_audio(audio)
    if master.eq_bands:
        out = parametric_eq(out, sr, master.eq_bands)
    glue_max_gr_db = 0.0
    if master.glue_enabled:
        out, glue_max_gr_db = glue_compressor(
            out,
            sr,
            threshold_db=master.glue_threshold_db,
            ratio=master.glue_ratio,
            attack_ms=master.glue_attack_ms,
            release_ms=master.glue_release_ms,
            knee_db=master.glue_knee_db,
            makeup_db=master.glue_makeup_db,
        )
    out = dc_block(out, sr)
    pre_limiter_peak = float(np.max(np.abs(out))) if out.size else 0.0
    out, max_gr_db = true_peak_limiter(out, sr, ceiling_dbtp=master.limiter_ceiling_dbtp)
    out = declick_ramps(out, sr, fade_ms=4.0)
    return out, {
        "pre_limiter_peak_dbfs": round(20.0 * np.log10(max(pre_limiter_peak, 1e-9)), 2),
        "glue_max_gr_db": glue_max_gr_db,
        "limiter_max_gr_db": max_gr_db,
    }
