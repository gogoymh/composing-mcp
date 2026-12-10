"""100% vectorized NumPy/SciPy synthesizers: Subtractive (PolyBLEP), FM, Resonant Percussion, Pluck, Drums."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .models import EnvelopeConfig, Note, SynthPatch
from .theory import midi_to_hz


def _polyblep(t: np.ndarray, dt: np.ndarray | float) -> np.ndarray:
    """Vectorized PolyBLEP residual for anti-aliased sawtooth and pulse oscillators."""
    blep = np.zeros_like(t, dtype=np.float64)
    # Near start of period (0 <= t < dt)
    m1 = t < dt
    if np.any(m1):
        x = t[m1] / (dt[m1] if isinstance(dt, np.ndarray) else dt)
        blep[m1] = x + x - x * x - 1.0
    # Near end of period (1 - dt < t < 1)
    m2 = t > (1.0 - dt)
    if np.any(m2):
        x = (t[m2] - 1.0) / (dt[m2] if isinstance(dt, np.ndarray) else dt)
        blep[m2] = x * x + x + x + 1.0
    return blep


def _generate_adsr(
    env: EnvelopeConfig,
    note_dur_sec: float,
    total_samples: int,
    sr: int,
) -> np.ndarray:
    """Generate a smooth vectorized ADSR envelope array of length total_samples."""
    if total_samples <= 0:
        return np.zeros(0, dtype=np.float64)
    t = np.arange(total_samples, dtype=np.float64) / sr
    a = max(env.attack, 0.001)
    d = max(env.decay, 0.001)
    s = float(np.clip(env.sustain, 0.0, 1.0))
    r = max(env.release, 0.002)
    gate = max(note_dur_sec, 0.005)

    out = np.zeros(total_samples, dtype=np.float64)
    # Attack
    m_a = t < a
    out[m_a] = t[m_a] / a
    # Decay
    m_d = (t >= a) & (t < a + d)
    if np.any(m_d):
        frac = (t[m_d] - a) / d
        out[m_d] = 1.0 - (1.0 - s) * (1.0 - np.exp(-3.5 * frac)) / (1.0 - np.exp(-3.5))
    # Sustain
    m_s = (t >= a + d) & (t < gate)
    out[m_s] = s
    # Release
    m_r = t >= gate
    if np.any(m_r):
        # Level at gate release
        if gate < a:
            lvl_at_gate = gate / a
        elif gate < a + d:
            frac_g = (gate - a) / d
            lvl_at_gate = 1.0 - (1.0 - s) * (1.0 - np.exp(-3.5 * frac_g)) / (1.0 - np.exp(-3.5))
        else:
            lvl_at_gate = s
        rel_t = t[m_r] - gate
        out[m_r] = lvl_at_gate * np.exp(-5.0 * rel_t / r) * np.clip(1.0 - rel_t / (r * 1.4), 0.0, 1.0)

    # De-click micro fade at start and end
    fade_in = min(int(0.0015 * sr), total_samples)
    if fade_in > 1:
        out[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    fade_out = min(int(0.003 * sr), total_samples)
    if fade_out > 1:
        out[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
    return out


def _biquad_filter(
    x: np.ndarray,
    sr: int,
    filter_type: str,
    cutoff_hz: float,
    resonance: float = 0.707,
) -> np.ndarray:
    """Apply stable RBJ biquad filter (lowpass/highpass/bandpass) via sosfilt."""
    if filter_type == "none" or x.size == 0:
        return x
    nyq = 0.5 * sr
    fc = float(np.clip(cutoff_hz, 30.0, nyq * 0.92))
    q = float(np.clip(resonance, 0.2, 6.0))
    w0 = 2.0 * np.pi * fc / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    if filter_type == "lowpass":
        b0 = (1.0 - cos_w0) * 0.5
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) * 0.5
    elif filter_type == "highpass":
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
    elif filter_type == "bandpass":
        b0 = alpha
        b1 = 0.0
        b2 = -alpha
    else:
        return x

    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    sos = np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)
    return signal.sosfilt(sos, x, axis=0)


def _apply_modulated_filter(
    x: np.ndarray,
    sr: int,
    filter_type: str,
    base_cutoff: float,
    resonance: float,
    cutoff_curve: np.ndarray | None,
) -> np.ndarray:
    """Apply filter with optional time-varying cutoff via vectorized block crossfade."""
    if filter_type == "none" or x.size == 0:
        return x
    if cutoff_curve is None:
        return _biquad_filter(x, sr, filter_type, base_cutoff, resonance)

    # Evaluate at 2 representative cutoffs (peak and sustain) and crossfade smoothly if monotonic,
    # or process in 24ms blocks for general modulation — fast and click-free.
    n = x.shape[0]
    block = max(int(0.024 * sr), 256)
    if n <= block * 2:
        return _biquad_filter(x, sr, filter_type, float(np.mean(cutoff_curve)), resonance)

    # Filter with 4 cutoff levels spanning min..max and interpolate per-sample weights (100% vectorized!)
    c_min = float(np.clip(np.min(cutoff_curve), 40.0, 0.45 * sr))
    c_max = float(np.clip(np.max(cutoff_curve), 40.0, 0.45 * sr))
    if abs(c_max - c_min) < 25.0:
        return _biquad_filter(x, sr, filter_type, 0.5 * (c_min + c_max), resonance)

    levels = np.geomspace(c_min, c_max, 5)
    filtered = np.stack([_biquad_filter(x, sr, filter_type, float(fc), resonance) for fc in levels], axis=0)
    # Map cutoff_curve to continuous index in [0, 4] in log space
    log_pos = (np.log(np.clip(cutoff_curve, c_min, c_max)) - np.log(c_min)) / (np.log(c_max) - np.log(c_min)) * 4.0
    idx0 = np.clip(np.floor(log_pos).astype(np.int64), 0, 3)
    frac = (log_pos - idx0)[:, None] if x.ndim == 2 else (log_pos - idx0)
    ar = np.arange(n)
    out = filtered[idx0, ar] * (1.0 - frac) + filtered[idx0 + 1, ar] * frac
    return out


def apply_automated_filter(
    x: np.ndarray,
    sr: int,
    filter_type: str,
    base_cutoff: float,
    base_resonance: float,
    cutoff_curve: np.ndarray | None = None,
    resonance_curve: np.ndarray | None = None,
) -> np.ndarray:
    """Apply filter with time-varying cutoff and/or resonance via vectorized multi-grid interpolation."""
    if filter_type == "none" or x.size == 0:
        return x
    if cutoff_curve is None and resonance_curve is None:
        return _biquad_filter(x, sr, filter_type, base_cutoff, base_resonance)
    if resonance_curve is None:
        return _apply_modulated_filter(x, sr, filter_type, base_cutoff, base_resonance, cutoff_curve)

    n = x.shape[0]
    c_arr = cutoff_curve if cutoff_curve is not None else np.full(n, base_cutoff, dtype=np.float64)
    r_arr = np.clip(resonance_curve, 0.2, 6.0)
    c_min = float(np.clip(np.min(c_arr), 40.0, 0.45 * sr))
    c_max = float(np.clip(np.max(c_arr), 40.0, 0.45 * sr))
    r_min = float(np.min(r_arr))
    r_max = float(np.max(r_arr))

    if abs(r_max - r_min) < 0.05:
        return _apply_modulated_filter(x, sr, filter_type, base_cutoff, 0.5 * (r_min + r_max), cutoff_curve)

    # Interpolate along 3 resonance levels, each applying cutoff modulation
    r_levels = np.linspace(r_min, r_max, 3)
    filtered = np.stack(
        [
            _apply_modulated_filter(x, sr, filter_type, base_cutoff, float(q_lvl), cutoff_curve)
            for q_lvl in r_levels
        ],
        axis=0,
    )
    r_pos = (r_arr - r_min) / max(r_max - r_min, 1e-6) * 2.0
    idx0 = np.clip(np.floor(r_pos).astype(np.int64), 0, 1)
    frac = (r_pos - idx0)[:, None] if x.ndim == 2 else (r_pos - idx0)
    ar = np.arange(n)
    return filtered[idx0, ar] * (1.0 - frac) + filtered[idx0 + 1, ar] * frac


def _synth_subtractive_note(
    note: Note,
    patch: SynthPatch,
    note_dur_sec: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render a stereo subtractive synth note (shape: [samples, 2])."""
    tail_sec = min(patch.amp_env.release * 1.45, 4.0)
    total_samples = max(int((note_dur_sec + tail_sec) * sr), int(0.02 * sr))
    t = np.arange(total_samples, dtype=np.float64) / sr

    base_freq = float(midi_to_hz(note.pitch + note.pitch_bend))
    vel_norm = note.velocity / 127.0
    # Subtle analog drift
    drift = 1.0 + rng.uniform(-patch.analog_drift, patch.analog_drift)
    freq_vec = np.full(total_samples, base_freq * drift, dtype=np.float64)

    # Pitch LFO
    if patch.lfo_rate_hz > 0.0 and patch.lfo_depth > 0.0 and patch.lfo_target == "pitch":
        lfo = np.sin(2.0 * np.pi * patch.lfo_rate_hz * t)
        # Fade in vibrato gently over 0.15s
        vib_fade = np.clip(t / 0.15, 0.0, 1.0)
        freq_vec *= 2.0 ** ((lfo * vib_fade * patch.lfo_depth * 0.5) / 12.0)

    unison = max(1, patch.unison)
    if unison == 1:
        detune_offsets = [0.0]
        pan_positions = [0.0]
    else:
        detune_offsets = np.linspace(-patch.detune_cents, patch.detune_cents, unison).tolist()
        pan_positions = np.linspace(-0.65, 0.65, unison).tolist()

    stereo = np.zeros((total_samples, 2), dtype=np.float64)
    for det_cents, pan_pos in zip(detune_offsets, pan_positions):
        voice_freq = freq_vec * (2.0 ** (det_cents / 1200.0))
        dt = np.clip(voice_freq / sr, 1e-6, 0.49)
        init_phase = rng.uniform(0.0, 1.0) if unison > 1 else 0.0
        phase = (init_phase + np.cumsum(dt)) % 1.0

        if patch.waveform == "sine":
            osc = np.sin(2.0 * np.pi * phase)
        elif patch.waveform == "saw":
            osc = 2.0 * phase - 1.0 - _polyblep(phase, dt)
        elif patch.waveform == "square":
            pw = float(np.clip(patch.pulse_width, 0.05, 0.95))
            raw = np.where(phase < pw, 1.0, -1.0)
            osc = raw + _polyblep(phase, dt) - _polyblep((phase - pw) % 1.0, dt)
        elif patch.waveform == "triangle":
            # Integrate anti-aliased square or smooth analytical triangle
            osc = 2.0 * np.abs(2.0 * phase - 1.0) - 1.0
        else:
            osc = rng.standard_normal(total_samples)

        left_g = np.cos((pan_pos + 1.0) * np.pi * 0.25)
        right_g = np.sin((pan_pos + 1.0) * np.pi * 0.25)
        stereo[:, 0] += osc * left_g
        stereo[:, 1] += osc * right_g

    stereo /= np.sqrt(unison)

    # Sub oscillator (-1 octave sine)
    if patch.sub_osc_level > 0.0:
        sub_phase = np.cumsum(np.clip((freq_vec * 0.5) / sr, 1e-6, 0.49)) % 1.0
        sub = np.sin(2.0 * np.pi * sub_phase) * patch.sub_osc_level
        stereo[:, 0] += sub * 0.707
        stereo[:, 1] += sub * 0.707

    # Noise layer
    if patch.noise_level > 0.0:
        nz = rng.standard_normal((total_samples, 2)) * patch.noise_level * 0.35
        stereo += nz

    # Filter with velocity + envelope + LFO
    vel_cutoff_mult = 1.0 + patch.velocity_to_filter * (vel_norm - 0.5) * 1.4
    base_cut = float(np.clip(patch.filter_cutoff * vel_cutoff_mult, 40.0, 0.45 * sr))

    cutoff_curve: np.ndarray | None = None
    if abs(patch.filter_env_amount) > 1.0 or (patch.lfo_target == "filter" and patch.lfo_rate_hz > 0.0 and patch.lfo_depth > 0.0):
        cutoff_curve = np.full(total_samples, base_cut, dtype=np.float64)
        if abs(patch.filter_env_amount) > 1.0:
            f_env = _generate_adsr(patch.filter_env, note_dur_sec, total_samples, sr)
            cutoff_curve += f_env * patch.filter_env_amount * (0.4 + 0.6 * vel_norm)
        if patch.lfo_target == "filter" and patch.lfo_rate_hz > 0.0 and patch.lfo_depth > 0.0:
            lfo = np.sin(2.0 * np.pi * patch.lfo_rate_hz * t)
            cutoff_curve *= 1.0 + 0.5 * patch.lfo_depth * lfo
        cutoff_curve = np.clip(cutoff_curve, 40.0, 0.45 * sr)

    stereo = _apply_modulated_filter(stereo, sr, patch.filter_type, base_cut, patch.filter_resonance, cutoff_curve)

    # Amp envelope + optional tremolo
    amp_env = _generate_adsr(patch.amp_env, note_dur_sec, total_samples, sr)
    if patch.lfo_target == "amp" and patch.lfo_rate_hz > 0.0 and patch.lfo_depth > 0.0:
        trem = 1.0 - patch.lfo_depth * 0.5 * (1.0 - np.sin(2.0 * np.pi * patch.lfo_rate_hz * t))
        amp_env *= trem

    gain = (0.28 * (0.25 + 0.75 * (vel_norm ** 1.3))) * (10.0 ** (patch.gain_db / 20.0))
    stereo *= (amp_env * gain)[:, None]
    return stereo


def _synth_fm_note(
    note: Note,
    patch: SynthPatch,
    note_dur_sec: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render a stereo 2-modulator FM note (electric piano, bell, metallic, FM bass)."""
    tail_sec = min(patch.amp_env.release * 1.6, 4.0)
    total_samples = max(int((note_dur_sec + tail_sec) * sr), int(0.02 * sr))
    t = np.arange(total_samples, dtype=np.float64) / sr

    base_freq = float(midi_to_hz(note.pitch + note.pitch_bend))
    vel_norm = note.velocity / 127.0
    drift = 1.0 + rng.uniform(-patch.analog_drift, patch.analog_drift)
    fc = base_freq * drift

    # Modulator 1 (body warmth / harmonic richness)
    mod1_env = np.exp(-t / max(patch.fm_env_decay, 0.015))
    mod1_idx = patch.fm_index * (0.35 + 0.65 * vel_norm) * mod1_env
    mod1 = mod1_idx * np.sin(2.0 * np.pi * (fc * patch.fm_ratio) * t)

    # Modulator 2 (optional tine/bell attack shimmer)
    mod2 = np.zeros(total_samples, dtype=np.float64)
    if patch.fm_ratio2 > 0.0 and patch.fm_index2 > 0.0:
        mod2_env = np.exp(-t / max(patch.fm_env_decay * 0.22, 0.01))
        mod2 = (patch.fm_index2 * (0.25 + 0.75 * vel_norm) * mod2_env) * np.sin(
            2.0 * np.pi * (fc * patch.fm_ratio2) * t
        )

    # Subtle stereo width via tiny detune between L/R carriers
    phase_l = 2.0 * np.pi * fc * t + mod1 + mod2
    phase_r = 2.0 * np.pi * (fc * 1.0008) * t + mod1 * 0.98 + mod2
    stereo = np.column_stack([np.sin(phase_l), np.sin(phase_r)])

    # Warmth filter
    vel_cut = float(np.clip(patch.filter_cutoff * (0.65 + 0.7 * vel_norm), 120.0, 0.45 * sr))
    stereo = _biquad_filter(stereo, sr, patch.filter_type, vel_cut, patch.filter_resonance)

    amp_env = _generate_adsr(patch.amp_env, note_dur_sec, total_samples, sr)
    if patch.lfo_target == "amp" and patch.lfo_rate_hz > 0.0 and patch.lfo_depth > 0.0:
        # Auto-pan tremolo for Rhodes vibe
        lfo = np.sin(2.0 * np.pi * patch.lfo_rate_hz * t)
        stereo[:, 0] *= 1.0 + patch.lfo_depth * lfo
        stereo[:, 1] *= 1.0 - patch.lfo_depth * lfo

    gain = (0.32 * (0.22 + 0.78 * (vel_norm ** 1.35))) * (10.0 ** (patch.gain_db / 20.0))
    stereo *= (amp_env * gain)[:, None]
    return stereo


def _synth_resonant_note(
    note: Note,
    patch: SynthPatch,
    note_dur_sec: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Modal synthesis for resonant percussion: handpan, kalimba, tongue drum, mallet."""
    vel_norm = note.velocity / 127.0
    decay = max(patch.decay_time, 0.25)
    total_sec = max(note_dur_sec + decay * 0.85, decay * 1.15)
    total_sec = min(total_sec, 6.0)
    total_samples = max(int(total_sec * sr), int(0.05 * sr))
    t = np.arange(total_samples, dtype=np.float64) / sr

    f0 = float(midi_to_hz(note.pitch + note.pitch_bend))
    f0 *= 1.0 + rng.uniform(-patch.analog_drift, patch.analog_drift)
    bright = float(np.clip(patch.brightness * (0.55 + 0.65 * vel_norm), 0.1, 1.0))

    if patch.resonant_type == "handpan":
        # Handpan acoustic signature: fundamental (1.0), tuned octave (2.0), compound fifth (3.0),
        # subtle Helmholtz cavity resonance (0.5), and gentle metallic upper partials
        modes = [
            (0.50, 0.09, decay * 0.22),
            (1.00, 1.00, decay * 1.00),
            (2.00, 0.44 * bright, decay * 0.62),
            (3.00, 0.24 * bright, decay * 0.42),
            (4.02, 0.08 * bright, decay * 0.22),
            (5.40, 0.035 * bright, decay * 0.11),
        ]
        strike_freq = f0 * 3.8
        strike_tau = 0.008
    elif patch.resonant_type == "kalimba":
        # Metal tine overtones (non-harmonic high partials decay quickly)
        modes = [
            (1.00, 1.00, decay * 0.90),
            (2.00, 0.22 * bright, decay * 0.45),
            (6.27, 0.20 * bright, decay * 0.14),
            (11.8, 0.07 * bright, decay * 0.05),
        ]
        strike_freq = f0 * 5.0
        strike_tau = 0.004
    elif patch.resonant_type == "tongue_drum":
        modes = [
            (1.00, 1.00, decay * 1.05),
            (2.00, 0.28 * bright, decay * 0.55),
            (2.98, 0.14 * bright, decay * 0.35),
            (4.15, 0.04 * bright, decay * 0.15),
        ]
        strike_freq = f0 * 2.5
        strike_tau = 0.011
    else:
        # Mallet / marimba-like
        modes = [
            (1.00, 1.00, decay * 0.75),
            (3.98, 0.32 * bright, decay * 0.25),
            (9.20, 0.08 * bright, decay * 0.07),
        ]
        strike_freq = f0 * 4.0
        strike_tau = 0.005

    sig_l = np.zeros(total_samples, dtype=np.float64)
    sig_r = np.zeros(total_samples, dtype=np.float64)
    attack_sec = max(patch.amp_env.attack, 0.0025)
    attack_env = 1.0 - np.exp(-t / attack_sec)

    nyq = 0.46 * sr
    for ratio, amp, tau in modes:
        mf = f0 * ratio
        if mf >= nyq:
            continue
        env = attack_env * np.exp(-t / max(tau, 0.01))
        # Subtle acoustic shimmer / beating between L and R channels
        det_r = 1.0 + (0.0007 if ratio >= 2.0 else 0.00025)
        ph0 = rng.uniform(0.0, 0.15)
        sig_l += amp * env * np.sin(2.0 * np.pi * mf * t + ph0)
        sig_r += amp * env * np.sin(2.0 * np.pi * (mf * det_r) * t + ph0)

    # Soft hand/mallet strike transient
    hardness = float(np.clip(patch.mallet_hardness, 0.0, 1.0))
    if hardness > 0.01:
        strike_env = np.exp(-t / strike_tau) * (1.0 - np.exp(-t / 0.0008))
        raw_nz = rng.standard_normal(total_samples) * strike_env
        bp_strike = _biquad_filter(raw_nz, sr, "bandpass", float(np.clip(strike_freq, 200.0, nyq)), 1.4)
        strike_gain = hardness * 0.22 * (0.4 + 0.6 * vel_norm)
        sig_l += bp_strike * strike_gain
        sig_r += bp_strike * strike_gain

    stereo = np.column_stack([sig_l, sig_r])
    # Gentle lowpass warmth
    vel_cut = float(np.clip(patch.filter_cutoff * (0.65 + 0.6 * vel_norm), 400.0, nyq))
    stereo = _biquad_filter(stereo, sr, "lowpass", vel_cut, 0.707)

    # Smooth tail fade-out to avoid truncation click
    fade_out = min(int(0.015 * sr), total_samples)
    if fade_out > 1:
        stereo[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]

    gain = (0.34 * (0.20 + 0.80 * (vel_norm ** 1.35))) * (10.0 ** (patch.gain_db / 20.0))
    stereo *= gain
    return stereo


def _synth_pluck_note(
    note: Note,
    patch: SynthPatch,
    note_dur_sec: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized Karplus-Strong physical modeling for pluck, acoustic guitar, and concert harp."""
    vel_norm = note.velocity / 127.0
    ptype = patch.pluck_type

    if ptype == "harp":
        base_decay = max(patch.decay_time, 2.2)
    elif ptype == "guitar":
        base_decay = max(patch.decay_time, 1.5)
    else:
        base_decay = max(patch.decay_time, 0.6)

    total_sec = min(max(note_dur_sec + base_decay * 0.85, 0.65), 6.0)
    total_samples = max(int(total_sec * sr), int(0.05 * sr))

    f0 = float(midi_to_hz(note.pitch + note.pitch_bend))
    f0 *= 1.0 + rng.uniform(-patch.analog_drift, patch.analog_drift)
    exact_delay = sr / max(f0, 30.0)
    # Reserve 0.5 sample for the lowpass damping filter in the loop
    delay_n = max(int(np.floor(exact_delay - 0.5)), 4)
    frac_delay = float(np.clip(exact_delay - delay_n - 0.5, 0.01, 0.99))

    # Excitation burst: noise shaped by pluck position comb filter & brightness lowpass
    exc = np.zeros(total_samples, dtype=np.float64)
    burst = rng.standard_normal(delay_n)
    burst -= np.mean(burst)

    # Pick / finger position comb notch (simulates plucking at pluck_position along string)
    pick_pos = float(np.clip(patch.pluck_position, 0.05, 0.5))
    pick_shift = max(1, int(round(pick_pos * delay_n)))
    if pick_shift < delay_n:
        comb_depth = 0.72 if ptype == "guitar" else (0.55 if ptype == "harp" else 0.45)
        burst = burst - comb_depth * np.roll(burst, pick_shift)

    # Soft finger attack for harp/guitar vs snappier pick for pluck
    if ptype == "harp":
        lp_fc = float(np.clip(1800.0 + 5200.0 * patch.brightness * (0.45 + 0.55 * vel_norm), 500.0, 0.44 * sr))
        win = np.sin(np.pi * np.linspace(0.0, 1.0, delay_n)) ** 0.5
        burst *= win
    elif ptype == "guitar":
        lp_fc = float(np.clip(1400.0 + 4600.0 * patch.brightness * (0.4 + 0.6 * vel_norm), 450.0, 0.44 * sr))
    else:
        lp_fc = float(np.clip(1200.0 + 5500.0 * patch.brightness * (0.4 + 0.6 * vel_norm), 400.0, 0.45 * sr))

    burst = _biquad_filter(burst, sr, "lowpass", lp_fc, 0.707)
    exc[:delay_n] = burst

    # Frequency-dependent damping in Karplus-Strong feedback loop:
    # y[n] = x[n] + g * ((1 - d) * y[n - N] + d * y[n - N - 1])
    d = float(np.clip(patch.string_damping, 0.05, 0.92))
    if ptype == "harp":
        d = min(d, 0.35)
    cycles_in_decay = max(f0 * base_decay, 12.0)
    g = float(np.clip(0.001 ** (1.0 / cycles_in_decay), 0.91, 0.9992))

    a = np.zeros(delay_n + 2, dtype=np.float64)
    a[0] = 1.0
    a[delay_n] = -(1.0 - d) * g
    a[delay_n + 1] = -d * g
    b = np.array([1.0], dtype=np.float64)

    mono = signal.lfilter(b, a, exc)

    # 1st-order Thiran allpass for fractional delay pitch accuracy
    ap_c = (1.0 - frac_delay) / (1.0 + frac_delay)
    mono = signal.lfilter([ap_c, 1.0], [1.0, ap_c], mono)

    # Acoustic body resonance for guitar and harp
    body = float(np.clip(patch.body_resonance, 0.0, 1.0))
    if ptype == "guitar" and body > 0.01:
        # Helmholtz air cavity (~110Hz) + spruce top plate (~230Hz)
        air_mode = _biquad_filter(mono, sr, "bandpass", 112.0, 2.2)
        top_mode = _biquad_filter(mono, sr, "bandpass", 235.0, 1.8)
        mono = mono + body * (0.32 * air_mode + 0.24 * top_mode)
    elif ptype == "harp" and body > 0.01:
        # Soundboard warmth (~180Hz) + shimmering upper resonance (~1600Hz)
        warm_mode = _biquad_filter(mono, sr, "bandpass", 185.0, 1.4)
        shimmer_mode = _biquad_filter(mono, sr, "bandpass", 1650.0, 1.2)
        mono = mono + body * (0.22 * warm_mode + 0.14 * shimmer_mode)

    # Optional patch filter
    if patch.filter_type != "none":
        vel_cut = float(np.clip(patch.filter_cutoff * (0.7 + 0.55 * vel_norm), 250.0, 0.45 * sr))
        mono = _biquad_filter(mono, sr, patch.filter_type, vel_cut, patch.filter_resonance)

    # Stereo width: micro-delay + subtle body decorrelation
    spread_ms = 0.0009 if ptype == "harp" else (0.0006 if ptype == "guitar" else 0.0004)
    shift = min(max(int(spread_ms * sr), 1), total_samples - 1)
    right = np.roll(mono, shift)
    right[:shift] = 0.0
    if ptype == "harp":
        # Subtle pitch-dependent stereo placement across harp register
        pan_pos = float(np.clip((note.pitch - 60) / 36.0, -0.55, 0.55))
        lg = np.cos((pan_pos + 1.0) * np.pi * 0.25) * np.sqrt(2.0)
        rg = np.sin((pan_pos + 1.0) * np.pi * 0.25) * np.sqrt(2.0)
        stereo = np.column_stack([mono * lg, right * rg])
    else:
        stereo = np.column_stack([mono, right])

    # Gentle attack de-click & tail fade-out
    fade_in = min(int((0.004 if ptype == "harp" else 0.0015) * sr), total_samples)
    if fade_in > 1:
        stereo[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    fade_out = min(int(0.018 * sr), total_samples)
    if fade_out > 1:
        stereo[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]

    # Normalize against burst variance so loud/quiet notes behave consistently across pitches
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo / max(peak, 0.85)

    gain = (0.36 * (0.25 + 0.75 * (vel_norm ** 1.3))) * (10.0 ** (patch.gain_db / 20.0))
    return stereo * gain


def _synth_drum_note(
    note: Note,
    patch: SynthPatch,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize drums (kick, snare, hats, clap, rim, toms, crash, ride, shaker) fully vectorized."""
    p = note.pitch
    vel_norm = note.velocity / 127.0
    style = patch.drum_style
    gain = (0.55 * (0.25 + 0.75 * (vel_norm ** 1.25))) * (10.0 ** (patch.gain_db / 20.0))

    if p in (35, 36):  # Kick
        dur = 0.42 if style != "electronic" else 0.55
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        f_start = 155.0 if style == "lofi" else (175.0 if style == "pop" else 145.0)
        f_end = 48.0 if style == "lofi" else (52.0 if style == "pop" else 42.0)
        tau_pitch = 0.042 if style == "lofi" else 0.035
        freq = f_end + (f_start - f_end) * np.exp(-t / tau_pitch)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        body = np.sin(phase) * np.exp(-t / (0.14 if style != "electronic" else 0.22))
        click = rng.standard_normal(n) * np.exp(-t / 0.004)
        click = _biquad_filter(click, sr, "bandpass", 1800.0 if style == "lofi" else 2800.0, 1.0)
        mono = np.tanh((body * 1.15 + click * 0.22) * 1.2)
        fade = min(int(0.002 * sr), n)
        mono[:fade] *= np.linspace(0.0, 1.0, fade)
        mono[-int(0.01 * sr):] *= np.linspace(1.0, 0.0, int(0.01 * sr))
        return np.column_stack([mono, mono]) * gain * 0.95

    if p in (38, 40):  # Snare
        dur = 0.30
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        f_body = 185.0 + 70.0 * np.exp(-t / 0.018)
        body = np.sin(2.0 * np.pi * np.cumsum(f_body) / sr) * np.exp(-t / 0.065)
        nz = rng.standard_normal(n) * np.exp(-t / (0.105 if style == "lofi" else 0.13))
        nz_f = _biquad_filter(nz, sr, "bandpass", 2200.0 if style == "lofi" else 3400.0, 0.75)
        nz_hp = _biquad_filter(nz, sr, "highpass", 4500.0, 0.707) * (0.25 if style == "lofi" else 0.45)
        mono = body * 0.55 + nz_f * 0.75 + nz_hp
        mono = np.tanh(mono * 1.15)
        mono[-int(0.01 * sr):] *= np.linspace(1.0, 0.0, int(0.01 * sr))
        # Subtle stereo width on snare noise
        r = body * 0.55 + np.roll(nz_f, 3) * 0.75 + np.roll(nz_hp, 2)
        return np.column_stack([mono, np.tanh(r * 1.15)]) * gain * 0.75

    if p == 37:  # Rimshot / sidestick
        dur = 0.09
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        tone = (np.sin(2.0 * np.pi * 420.0 * t) + 0.6 * np.sin(2.0 * np.pi * 1180.0 * t)) * np.exp(-t / 0.014)
        click = _biquad_filter(rng.standard_normal(n) * np.exp(-t / 0.005), sr, "bandpass", 2600.0, 1.8)
        mono = tone * 0.65 + click * 0.45
        return np.column_stack([mono, mono]) * gain * 0.65

    if p == 39:  # Clap
        dur = 0.28
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        env = (
            np.exp(-np.maximum(t, 0.0) / 0.008)
            + np.where(t >= 0.010, np.exp(-np.maximum(t - 0.010, 0.0) / 0.008), 0.0)
            + np.where(t >= 0.022, np.exp(-np.maximum(t - 0.022, 0.0) / 0.095), 0.0)
        )
        nz_l = _biquad_filter(rng.standard_normal(n) * env, sr, "bandpass", 1450.0, 0.9)
        nz_r = _biquad_filter(rng.standard_normal(n) * env, sr, "bandpass", 1550.0, 0.9)
        return np.column_stack([nz_l, nz_r]) * gain * 0.7

    if p in (42, 44, 46):  # Closed / Pedal / Open Hi-Hat
        is_open = p == 46
        dur = 0.36 if is_open else 0.085
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        tau = 0.13 if is_open else 0.022
        env = np.exp(-t / tau)
        # 6 inharmonic metallic partials (classic 808-style cluster)
        metal = np.zeros(n, dtype=np.float64)
        for mf in (205.3, 304.4, 369.6, 522.7, 540.0, 800.0):
            metal += np.sign(np.sin(2.0 * np.pi * mf * t))
        metal = _biquad_filter(metal / 6.0, sr, "highpass", 6200.0 if style == "lofi" else 7400.0, 0.8)
        nz = _biquad_filter(rng.standard_normal(n), sr, "highpass", 6500.0 if style == "lofi" else 8000.0, 0.707)
        if style == "lofi":
            metal = _biquad_filter(metal, sr, "lowpass", 10500.0, 0.707)
            nz = _biquad_filter(nz, sr, "lowpass", 11000.0, 0.707)
        mono = (metal * 0.45 + nz * 0.55) * env
        mono[-min(int(0.006 * sr), n):] *= np.linspace(1.0, 0.0, min(int(0.006 * sr), n))
        # Slight pan right for realism
        return np.column_stack([mono * 0.85, mono * 1.0]) * gain * 0.48

    if p in (41, 43, 45, 47, 48, 50):  # Toms
        tom_freqs = {41: 85.0, 43: 95.0, 45: 115.0, 47: 135.0, 48: 155.0, 50: 180.0}
        f_base = tom_freqs.get(p, 120.0)
        dur = 0.34
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        freq = f_base + f_base * 0.65 * np.exp(-t / 0.04)
        body = np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * np.exp(-t / 0.11)
        stick = _biquad_filter(rng.standard_normal(n) * np.exp(-t / 0.005), sr, "bandpass", 1600.0, 1.2)
        mono = body * 0.85 + stick * 0.15
        return np.column_stack([mono, mono]) * gain * 0.75

    if p in (49, 51):  # Crash / Ride
        dur = 0.95 if p == 49 else 0.55
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        env = np.exp(-t / (0.34 if p == 49 else 0.18))
        nz_l = _biquad_filter(rng.standard_normal(n), sr, "highpass", 4800.0, 0.707) * env
        nz_r = _biquad_filter(rng.standard_normal(n), sr, "highpass", 5000.0, 0.707) * env
        return np.column_stack([nz_l, nz_r]) * gain * 0.4

    # Default percussion / shaker (e.g. 70)
    dur = 0.11
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.6
    nz = _biquad_filter(rng.standard_normal(n) * env, sr, "bandpass", 6500.0, 1.1)
    return np.column_stack([nz * 0.95, nz * 0.85]) * gain * 0.38


def synthesize_note(
    note: Note,
    patch: SynthPatch,
    note_dur_sec: float,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Dispatch note synthesis to the configured engine. Returns stereo float64 [samples, 2]."""
    if patch.engine == "subtractive":
        out = _synth_subtractive_note(note, patch, note_dur_sec, sr, rng)
    elif patch.engine == "fm":
        out = _synth_fm_note(note, patch, note_dur_sec, sr, rng)
    elif patch.engine == "resonant":
        out = _synth_resonant_note(note, patch, note_dur_sec, sr, rng)
    elif patch.engine == "pluck":
        out = _synth_pluck_note(note, patch, note_dur_sec, sr, rng)
    elif patch.engine == "drum":
        out = _synth_drum_note(note, patch, sr, rng)
    else:
        raise ValueError(f"Unknown synth engine: '{patch.engine}'")

    # Guard against NaN/Inf from any extreme parameter combination
    if not np.all(np.isfinite(out)):
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, -4.0, 4.0)
