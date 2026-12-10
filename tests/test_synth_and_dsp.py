"""Tests for vectorized synthesizers, DSP effects, NaN/Inf guards, and true-peak limiter."""

import numpy as np

from composing_mcp.dsp import (
    algorithmic_reverb,
    compressor,
    dc_block,
    declick_ramps,
    parametric_eq,
    sanitize_audio,
    saturation,
    stereo_chorus,
    tempo_sync_delay,
    true_peak_limiter,
)
from composing_mcp.models import Note, SynthPatch
from composing_mcp.presets import get_preset, list_presets
from composing_mcp.synth import synthesize_note


SR = 22050


def test_all_synth_engines_produce_finite_stereo():
    note = Note(id="t1", pitch=60, start_beat=0.0, duration_beats=0.5, velocity=100)
    for preset_id in ("electric_piano", "sub_bass", "synth_bass", "warm_pad", "mellow_lead", "pluck", "handpan", "kalimba", "tongue_drum"):
        patch = get_preset(preset_id)["patch"]
        out = synthesize_note(note, patch, 0.5, SR, np.random.default_rng(7))
        assert out.ndim == 2 and out.shape[1] == 2
        assert out.shape[0] > 100
        assert np.all(np.isfinite(out))
        assert np.max(np.abs(out)) > 1e-3, f"Preset {preset_id} produced silence"

    # Drum kit notes
    drum_patch = get_preset("lofi_drums")["patch"]
    for dp in (36, 37, 38, 39, 42, 46, 45, 49, 70):
        dn = Note(id=f"d_{dp}", pitch=dp, start_beat=0.0, duration_beats=0.25, velocity=100)
        out = synthesize_note(dn, drum_patch, 0.25, SR, np.random.default_rng(7))
        assert np.all(np.isfinite(out)) and np.max(np.abs(out)) > 1e-3


def test_presets_have_tags_and_ranges():
    presets = list_presets()
    assert len(presets) >= 10
    for p in presets:
        assert len(p["tags"]) >= 2
        assert len(p["recommended_range"]) == 2


def test_dsp_chain_and_sidechain():
    t = np.arange(SR, dtype=np.float64) / SR
    tone = np.column_stack([np.sin(2.0 * np.pi * 220.0 * t), np.sin(2.0 * np.pi * 220.0 * t)]) * 0.4

    eq_out = parametric_eq(tone, SR, [{"type": "highpass", "freq": 80.0}, {"type": "peaking", "freq": 220.0, "gain_db": -6.0, "q": 1.5}])
    assert np.sqrt(np.mean(eq_out ** 2)) < np.sqrt(np.mean(tone ** 2))

    # Sidechain ducking when trigger is loud
    trigger = np.zeros_like(tone)
    trigger[: SR // 4] = 0.9
    ducked = compressor(tone, SR, threshold_db=-24.0, ratio=8.0, attack_ms=2.0, release_ms=50.0, sidechain_signal=trigger)
    rms_ducked = np.sqrt(np.mean(ducked[SR // 16 : SR // 4] ** 2))
    rms_tail = np.sqrt(np.mean(ducked[SR // 2 :] ** 2))
    assert rms_ducked < rms_tail * 0.7

    for fx_out in (
        saturation(tone, drive=2.5, mix=0.5),
        stereo_chorus(tone, SR, rate_hz=0.7, depth_ms=3.0, mix=0.35),
        tempo_sync_delay(tone, SR, bpm=100.0, division=0.5, feedback=0.35, mix=0.3),
        algorithmic_reverb(tone, SR, decay=2.0, damping=0.5, mix=0.35),
        declick_ramps(tone, SR, fade_ms=5.0),
    ):
        assert fx_out.shape == tone.shape
        assert np.all(np.isfinite(fx_out))


def test_dc_blocker_nan_guard_and_true_peak_limiter():
    # DC offset removal
    dc_sig = np.ones((SR, 2), dtype=np.float64) * 0.5
    blocked = dc_block(dc_sig, SR)
    assert abs(float(np.mean(blocked[-SR // 4 :]))) < 0.02

    # NaN / Inf guard
    dirty = np.array([[np.nan, np.inf], [-np.inf, 100.0], [0.2, -0.2]], dtype=np.float64)
    clean = sanitize_audio(dirty, hard_clamp=4.0)
    assert np.all(np.isfinite(clean))
    assert np.max(np.abs(clean)) <= 4.0

    # True peak limiter enforces -1.0 dBTP ceiling
    t = np.arange(SR // 2, dtype=np.float64) / SR
    hot = np.column_stack([np.sin(2.0 * np.pi * 440.0 * t), np.sin(2.0 * np.pi * 440.0 * t)]) * 3.0
    limited, gr_db = true_peak_limiter(hot, SR, ceiling_dbtp=-1.0)
    ceiling_lin = 10.0 ** (-1.0 / 20.0)
    assert float(np.max(np.abs(limited))) <= ceiling_lin + 1e-6
    assert gr_db > 6.0
