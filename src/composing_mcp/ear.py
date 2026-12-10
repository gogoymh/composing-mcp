"""Hybrid 'Ear' acoustic & musicality analysis plus PNG visualization generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from .dsp import _design_eq_sos, sanitize_audio
from .models import Project
from .renderer import RenderResult
from .theory import get_scale_pitch_classes, midi_to_note_name, validate_track_constraints


FREQ_BANDS: list[tuple[str, float, float]] = [
    ("Sub", 20.0, 60.0),
    ("Bass", 60.0, 250.0),
    ("Low-Mid", 250.0, 500.0),
    ("Mid", 500.0, 2000.0),
    ("High-Mid", 2000.0, 4000.0),
    ("Presence", 4000.0, 8000.0),
    ("Air", 8000.0, 20000.0),
]

TRACK_COLORS = [
    "#58A6FF",
    "#F78166",
    "#3FB950",
    "#D2A8FF",
    "#FFA657",
    "#79C0FF",
    "#FF7B72",
    "#56D364",
]


def _k_weighting_filter(audio: np.ndarray, sr: int) -> np.ndarray:
    """Apply ITU-R BS.1770 K-weighting (high-shelf +4dB @ 1681Hz + highpass @ 38Hz)."""
    s1 = _design_eq_sos({"type": "highshelf", "freq": 1681.0, "gain_db": 4.0, "q": 0.707}, sr)
    s2 = _design_eq_sos({"type": "highpass", "freq": 38.0, "q": 0.5}, sr)
    sos = np.vstack([s for s in (s1, s2) if s is not None])
    return signal.sosfilt(sos, audio, axis=0)


def _compute_lufs_and_curve(
    audio: np.ndarray,
    sr: int,
    bpm: float,
    beats_per_bar: float,
    start_bar: int,
    end_bar: int,
) -> tuple[float, float, list[dict[str, Any]]]:
    """Compute integrated LUFS, LRA estimate, and per-bar short-term LUFS/RMS curve."""
    kw = _k_weighting_filter(audio, sr)
    # 400ms momentary blocks with 75% overlap for integrated gated loudness
    blk = max(int(0.4 * sr), 64)
    hop = max(blk // 4, 32)
    n = kw.shape[0]
    energies: list[float] = []
    for i in range(0, max(1, n - blk + 1), hop):
        seg = kw[i : i + blk]
        z = float(np.mean(seg[:, 0] ** 2) + np.mean(seg[:, 1] ** 2))
        energies.append(z)
    arr = np.array(energies, dtype=np.float64)
    lufs_blocks = -0.691 + 10.0 * np.log10(np.maximum(arr, 1e-12))
    # Absolute gate at -70 LUFS
    valid = arr[lufs_blocks > -70.0]
    if valid.size == 0:
        integrated_lufs = -70.0
        lra = 0.0
    else:
        rel_thresh = -0.691 + 10.0 * np.log10(float(np.mean(valid))) - 10.0
        gated = arr[lufs_blocks > max(-70.0, rel_thresh)]
        integrated_lufs = float(-0.691 + 10.0 * np.log10(max(float(np.mean(gated)) if gated.size else 1e-12, 1e-12)))
        gated_lufs = -0.691 + 10.0 * np.log10(np.maximum(gated, 1e-12)) if gated.size else np.array([-70.0])
        lra = float(np.percentile(gated_lufs, 95) - np.percentile(gated_lufs, 10)) if gated_lufs.size >= 4 else 0.0

    # Per-bar curve
    sec_per_bar = (60.0 / bpm) * beats_per_bar
    samp_per_bar = max(int(round(sec_per_bar * sr)), 1)
    bar_curve: list[dict[str, Any]] = []
    for idx, bar_num in enumerate(range(start_bar, end_bar + 1)):
        s0 = idx * samp_per_bar
        s1 = min((idx + 1) * samp_per_bar, n)
        if s0 >= n or s1 <= s0:
            break
        seg_raw = audio[s0:s1]
        seg_kw = kw[s0:s1]
        rms = float(np.sqrt(np.mean(seg_raw ** 2)))
        rms_db = float(20.0 * np.log10(max(rms, 1e-9)))
        z_bar = float(np.mean(seg_kw[:, 0] ** 2) + np.mean(seg_kw[:, 1] ** 2))
        bar_lufs = float(-0.691 + 10.0 * np.log10(max(z_bar, 1e-12)))
        bar_curve.append(
            {
                "bar": bar_num,
                "lufs": round(max(bar_lufs, -70.0), 2),
                "rms_db": round(max(rms_db, -90.0), 2),
            }
        )

    return round(integrated_lufs, 2), round(lra, 2), bar_curve


def _compute_7band_energy(audio: np.ndarray, sr: int) -> dict[str, dict[str, float]]:
    """Compute 7-band frequency energy distribution (ratio % and dB)."""
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    if mono.size < 64:
        return {name: {"ratio_pct": 0.0, "energy_db": -90.0} for name, _, _ in FREQ_BANDS}

    nperseg = min(4096, mono.size)
    freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg)
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0

    band_powers: dict[str, float] = {}
    total_power = 0.0
    for name, f_lo, f_hi in FREQ_BANDS:
        mask = (freqs >= f_lo) & (freqs < min(f_hi, sr * 0.5))
        pwr = float(np.sum(psd[mask]) * df) if np.any(mask) else 0.0
        band_powers[name] = pwr
        total_power += pwr

    result: dict[str, dict[str, float]] = {}
    denom = max(total_power, 1e-18)
    for name, _, _ in FREQ_BANDS:
        p = band_powers[name]
        ratio = 100.0 * p / denom
        db = 10.0 * np.log10(max(p, 1e-18))
        result[name] = {"ratio_pct": round(ratio, 2), "energy_db": round(db, 2)}
    return result


def _detect_masking(
    track_audios: dict[str, np.ndarray],
    sr: int,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    """Compute per-track 7-band energy (dB) and detect track-pair frequency masking warnings."""
    track_bands_db: dict[str, dict[str, float]] = {}
    track_bands_pct: dict[str, dict[str, float]] = {}
    track_rms_db: dict[str, float] = {}

    for tid, audio in track_audios.items():
        rms = float(np.sqrt(np.mean(audio ** 2)))
        track_rms_db[tid] = float(20.0 * np.log10(max(rms, 1e-9)))
        b = _compute_7band_energy(audio, sr)
        track_bands_db[tid] = {k: v["energy_db"] for k, v in b.items()}
        track_bands_pct[tid] = {k: v["ratio_pct"] for k, v in b.items()}

    warnings: list[dict[str, Any]] = []
    tids = list(track_audios.keys())
    for i in range(len(tids)):
        for j in range(i + 1, len(tids)):
            t1, t2 = tids[i], tids[j]
            if track_rms_db[t1] < -48.0 or track_rms_db[t2] < -48.0:
                continue
            for band_name, f_lo, f_hi in FREQ_BANDS:
                # Skip Air for masking warnings unless very loud
                if band_name == "Air":
                    continue
                db1 = track_bands_db[t1][band_name]
                db2 = track_bands_db[t2][band_name]
                pct1 = track_bands_pct[t1][band_name]
                pct2 = track_bands_pct[t2][band_name]
                # Both tracks have substantial share & absolute energy in this band
                if pct1 >= 18.0 and pct2 >= 18.0 and db1 > -38.0 and db2 > -38.0 and abs(db1 - db2) < 9.0:
                    center_hz = int(round(np.sqrt(f_lo * f_hi)))
                    severity = "high" if (pct1 >= 30.0 and pct2 >= 30.0 and abs(db1 - db2) < 5.0) else "medium"
                    if band_name in ("Sub", "Bass"):
                        suggestion = (
                            f"Apply highpass filter (~100Hz) on non-bass track or add sidechain compression "
                            f"between '{t1}' and '{t2}' around {center_hz}Hz."
                        )
                    else:
                        suggestion = (
                            f"Carve -2.5 to -4 dB peaking EQ around {center_hz}Hz on the supporting track "
                            f"or widen stereo panning between '{t1}' and '{t2}'."
                        )
                    warnings.append(
                        {
                            "track_a": t1,
                            "track_b": t2,
                            "band": band_name,
                            "center_hz": center_hz,
                            "severity": severity,
                            "track_a_pct": pct1,
                            "track_b_pct": pct2,
                            "suggestion": suggestion,
                        }
                    )
    return track_bands_db, warnings


def _analyze_musicality(project: Project, bar_curve: list[dict[str, Any]]) -> dict[str, Any]:
    """Analyze scale/constraint violations, repetition/monotony, melody contour, and section contrast."""
    bpb = project.time_signature.beats_per_bar
    scale_pcs = get_scale_pitch_classes(project.key, project.scale)

    scale_violations: list[dict[str, Any]] = []
    constraint_violations: dict[str, list[dict[str, Any]]] = {}
    repetition_warnings: list[dict[str, Any]] = []
    melody_contour: dict[str, Any] = {}
    pitch_ranges: dict[str, tuple[int, int]] = {}
    bar_density: dict[int, int] = {b: 0 for b in range(1, project.length_bars + 1)}

    for track in project.tracks:
        if track.mute:
            continue
        # Performance / allowed_notes constraints
        eff_constraints = track.constraints or project.project_constraints
        c_viols = validate_track_constraints(track.notes, eff_constraints)
        if c_viols:
            constraint_violations[track.id] = c_viols

        # Scale check (skip drums)
        if track.role != "drums" and track.notes:
            pitches = [n.pitch for n in track.notes]
            pitch_ranges[track.id] = (min(pitches), max(pitches))
            for n in track.notes:
                # If explicit allowed_notes exist, allowed_notes takes precedence over key/scale
                if eff_constraints and eff_constraints.allowed_notes is not None:
                    continue
                if (n.pitch % 12) not in scale_pcs:
                    scale_violations.append(
                        {
                            "track_id": track.id,
                            "note_id": n.id,
                            "pitch": n.pitch,
                            "note_name": midi_to_note_name(n.pitch),
                            "start_beat": n.start_beat,
                        }
                    )

        # Bar density & repetition fingerprint per track
        bar_notes: dict[int, list[tuple[int, float]]] = {}
        for n in track.notes:
            bar = int(n.start_beat // bpb) + 1
            if 1 <= bar <= project.length_bars:
                bar_density[bar] = bar_density.get(bar, 0) + 1
                rel_beat = round(n.start_beat - (bar - 1) * bpb, 2)
                bar_notes.setdefault(bar, []).append((n.pitch, rel_beat))

        # Check >= 4 identical consecutive non-empty bars
        streak = 1
        prev_fp: tuple | None = None
        streak_start = 1
        for b in range(1, project.length_bars + 1):
            fp = tuple(sorted(bar_notes.get(b, [])))
            if fp and fp == prev_fp:
                streak += 1
            else:
                if streak >= 4 and prev_fp:
                    repetition_warnings.append(
                        {
                            "track_id": track.id,
                            "start_bar": streak_start,
                            "end_bar": b - 1,
                            "identical_bars": streak,
                            "message": f"Track '{track.id}' repeats the exact same pattern for {streak} bars ({streak_start}-{b - 1}). Add rhythmic/melodic variation.",
                        }
                    )
                streak = 1
                streak_start = b
                prev_fp = fp
        if streak >= 4 and prev_fp:
            repetition_warnings.append(
                {
                    "track_id": track.id,
                    "start_bar": streak_start,
                    "end_bar": project.length_bars,
                    "identical_bars": streak,
                    "message": f"Track '{track.id}' repeats the exact same pattern for {streak} bars ({streak_start}-{project.length_bars}). Add rhythmic/melodic variation.",
                }
            )

        # Melody contour analysis on melody or solo tracks
        if track.role in ("melody", "solo") and len(track.notes) >= 4:
            ordered = sorted(track.notes, key=lambda x: (x.start_beat, x.pitch))
            p_arr = np.array([n.pitch for n in ordered], dtype=np.int64)
            diffs = np.abs(np.diff(p_arr))
            pitch_span = int(np.max(p_arr) - np.min(p_arr))
            flat_ratio = float(np.mean(diffs == 0))
            stepwise_ratio = float(np.mean((diffs >= 1) & (diffs <= 3)))
            leap_ratio = float(np.mean(diffs >= 7))
            notes_hint = "balanced contour"
            if pitch_span < 5:
                notes_hint = "narrow pitch range (<5 semitones); consider expanding melodic peak"
            elif flat_ratio > 0.55:
                notes_hint = "excessively horizontal/static melody; introduce more melodic movement"
            elif leap_ratio > 0.5:
                notes_hint = "very frequent large leaps; add stepwise transitions for singability"
            melody_contour[track.id] = {
                "note_count": len(ordered),
                "pitch_span_semitones": pitch_span,
                "lowest_note": midi_to_note_name(int(np.min(p_arr))),
                "highest_note": midi_to_note_name(int(np.max(p_arr))),
                "flat_ratio": round(flat_ratio, 3),
                "stepwise_ratio": round(stepwise_ratio, 3),
                "large_leap_ratio": round(leap_ratio, 3),
                "assessment": notes_hint,
            }

    # Pitch range overlap between non-drum tracks
    range_overlaps: list[dict[str, Any]] = []
    r_keys = list(pitch_ranges.keys())
    for i in range(len(r_keys)):
        for j in range(i + 1, len(r_keys)):
            a, b = r_keys[i], r_keys[j]
            lo1, hi1 = pitch_ranges[a]
            lo2, hi2 = pitch_ranges[b]
            ov_lo, ov_hi = max(lo1, lo2), min(hi1, hi2)
            if ov_hi - ov_lo >= 7:
                range_overlaps.append(
                    {
                        "track_a": a,
                        "track_b": b,
                        "overlap_semitones": ov_hi - ov_lo,
                        "overlap_range": f"{midi_to_note_name(ov_lo)}-{midi_to_note_name(ov_hi)}",
                    }
                )

    # Section contrast analysis
    bar_lufs_map = {item["bar"]: item["lufs"] for item in bar_curve}
    section_stats: list[dict[str, Any]] = []
    section_warnings: list[dict[str, Any]] = []
    for sec in project.sections:
        bars = list(range(sec.start_bar, sec.end_bar + 1))
        lufs_vals = [bar_lufs_map[b] for b in bars if b in bar_lufs_map]
        dens_vals = [bar_density.get(b, 0) for b in bars]
        mean_lufs = round(float(np.mean(lufs_vals)), 2) if lufs_vals else -70.0
        mean_dens = round(float(np.mean(dens_vals)), 2) if dens_vals else 0.0
        section_stats.append(
            {
                "name": sec.name,
                "start_bar": sec.start_bar,
                "end_bar": sec.end_bar,
                "mean_lufs": mean_lufs,
                "mean_notes_per_bar": mean_dens,
            }
        )
    for prev_s, curr_s in zip(section_stats, section_stats[1:]):
        d_lufs = abs(curr_s["mean_lufs"] - prev_s["mean_lufs"])
        denom = max(prev_s["mean_notes_per_bar"], 1.0)
        d_dens_pct = abs(curr_s["mean_notes_per_bar"] - prev_s["mean_notes_per_bar"]) / denom * 100.0
        if d_lufs < 1.2 and d_dens_pct < 15.0:
            section_warnings.append(
                {
                    "from_section": prev_s["name"],
                    "to_section": curr_s["name"],
                    "lufs_diff_db": round(d_lufs, 2),
                    "density_diff_pct": round(d_dens_pct, 1),
                    "message": (
                        f"Low contrast between '{prev_s['name']}' and '{curr_s['name']}' "
                        f"(ΔLUFS={d_lufs:.2f} dB, Δdensity={d_dens_pct:.1f}%). Vary instrumentation, register, or dynamics."
                    ),
                }
            )

    total_constraint_violations = sum(len(v) for v in constraint_violations.values())
    return {
        "scale_violations_count": len(scale_violations),
        "scale_violations": scale_violations[:30],
        "constraint_violations_count": total_constraint_violations,
        "constraint_violations": constraint_violations,
        "pitch_range_overlaps": range_overlaps,
        "repetition_warnings": repetition_warnings,
        "melody_contour": melody_contour,
        "section_contrast": section_stats,
        "section_contrast_warnings": section_warnings,
    }


def analyze_render(project: Project, render_res: RenderResult) -> dict[str, Any]:
    """Generate comprehensive quantitative acoustic & musicality JSON report."""
    audio = sanitize_audio(render_res.master_audio, hard_clamp=1.0)
    sr = render_res.sample_rate

    # Sample peak & 4x oversampled true peak
    sample_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    sample_peak_dbfs = round(float(20.0 * np.log10(max(sample_peak, 1e-9))), 2)
    os_audio = signal.resample_poly(audio, 4, 1, axis=0) if audio.shape[0] >= 16 else audio
    true_peak = float(np.max(np.abs(os_audio))) if os_audio.size else 0.0
    true_peak_dbtp = round(float(20.0 * np.log10(max(true_peak, 1e-9))), 2)

    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    rms_db = round(float(20.0 * np.log10(max(rms, 1e-9))), 2)
    crest_factor_db = round(sample_peak_dbfs - rms_db, 2)

    # Clipping detection (samples hitting digital full-scale or heavy pre-limiter overload)
    clip_mask = np.max(np.abs(audio), axis=1) >= 0.999
    clip_count = int(np.sum(clip_mask))
    clip_regions: list[dict[str, Any]] = []
    if clip_count > 0:
        idx = np.where(clip_mask)[0]
        sec_per_bar = (60.0 / render_res.bpm) * render_res.beats_per_bar
        first_sec = float(idx[0] / sr)
        clip_regions.append(
            {
                "time_sec": round(first_sec, 3),
                "bar": render_res.start_bar + int(first_sec / sec_per_bar),
                "clipped_samples": clip_count,
            }
        )

    # LUFS & per-bar curve
    integrated_lufs, lra_lu, bar_curve = _compute_lufs_and_curve(
        audio, sr, render_res.bpm, render_res.beats_per_bar, render_res.start_bar, render_res.end_bar
    )

    # 7-band energy & track masking
    bands_7 = _compute_7band_energy(audio, sr)
    track_bands_db, masking_warnings = _detect_masking(render_res.track_audios, sr)

    # Stereo width & phase correlation
    left, right = audio[:, 0], audio[:, 1]
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    mid_rms = float(np.sqrt(np.mean(mid ** 2)))
    side_rms = float(np.sqrt(np.mean(side ** 2)))
    stereo_width = round(side_rms / max(mid_rms + side_rms, 1e-9), 3)

    denom_corr = float(np.sqrt(np.sum(left ** 2) * np.sum(right ** 2)))
    phase_corr = round(float(np.sum(left * right) / max(denom_corr, 1e-12)), 3)
    mono_warning = phase_corr < 0.2

    # Musicality & arrangement diagnostics
    musicality = _analyze_musicality(project, bar_curve)

    # Limiter overload warning
    warnings_summary: list[str] = []
    if clip_count > 0:
        warnings_summary.append(f"Digital clipping detected ({clip_count} samples).")
    if render_res.master_stats.get("limiter_max_gr_db", 0.0) > 4.5:
        warnings_summary.append(
            f"Master limiter working hard ({render_res.master_stats['limiter_max_gr_db']} dB GR). Lower track faders for cleaner headroom."
        )
    if mono_warning:
        warnings_summary.append(
            f"Low phase correlation ({phase_corr}); mono compatibility risk. Reduce chorus/stereo spread."
        )
    for mw in masking_warnings:
        warnings_summary.append(f"Masking ({mw['severity']}): {mw['track_a']} vs {mw['track_b']} in {mw['band']} ({mw['center_hz']}Hz).")
    for rw in musicality["repetition_warnings"]:
        warnings_summary.append(rw["message"])
    for sw in musicality["section_contrast_warnings"]:
        warnings_summary.append(sw["message"])
    if musicality["constraint_violations_count"] > 0:
        warnings_summary.append(
            f"{musicality['constraint_violations_count']} performance/allowed_notes constraint violation(s) detected."
        )

    return {
        "project_id": project.id,
        "render_range": {"start_bar": render_res.start_bar, "end_bar": render_res.end_bar},
        "sample_rate": sr,
        "duration_sec": round(audio.shape[0] / sr, 3),
        "cache": {"hits": render_res.cache_hits, "misses": render_res.cache_misses},
        "loudness": {
            "integrated_lufs": integrated_lufs,
            "lra_lu": lra_lu,
            "rms_db": rms_db,
            "sample_peak_dbfs": sample_peak_dbfs,
            "true_peak_dbtp": true_peak_dbtp,
            "crest_factor_db": crest_factor_db,
            "pre_limiter_peak_dbfs": render_res.master_stats.get("pre_limiter_peak_dbfs", sample_peak_dbfs),
            "glue_max_gr_db": render_res.master_stats.get("glue_max_gr_db", 0.0),
            "limiter_max_gr_db": render_res.master_stats.get("limiter_max_gr_db", 0.0),
        },
        "clipping": {
            "clipped_samples": clip_count,
            "regions": clip_regions,
        },
        "stereo": {
            "width": stereo_width,
            "phase_correlation": phase_corr,
            "mono_compatibility_warning": mono_warning,
        },
        "frequency_bands_7": bands_7,
        "track_frequency_bands_db": track_bands_db,
        "masking_warnings": masking_warnings,
        "energy_curve_by_bar": bar_curve,
        "musicality": musicality,
        "warnings_summary": warnings_summary,
    }


def _style_dark_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("#161B22")
    ax.tick_params(colors="#C9D1D9", labelsize=9)
    ax.xaxis.label.set_color("#C9D1D9")
    ax.yaxis.label.set_color("#C9D1D9")
    ax.title.set_color("#F0F6FC")
    for spine in ax.spines.values():
        spine.set_color("#30363D")


def generate_visualizations(
    project: Project,
    render_res: RenderResult,
    report: dict[str, Any],
    output_dir: str | Path,
    spectrogram_filename: str = "spectrogram_waveform.png",
) -> dict[str, str]:
    """Generate all 4 hybrid-ear PNG visualizations and return their file paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    bpb = render_res.beats_per_bar
    start_b, end_b = render_res.start_bar, render_res.end_bar

    # 1. Piano Roll
    fig, ax = plt.subplots(figsize=(12, 5.2), facecolor="#0D1117")
    _style_dark_axes(ax)
    all_pitches: list[int] = []
    for t_idx, track in enumerate(project.tracks):
        if track.mute:
            continue
        color = TRACK_COLORS[t_idx % len(TRACK_COLORS)]
        labeled = False
        for n in track.notes:
            bar_pos = n.start_beat / bpb + 1.0
            if bar_pos + n.duration_beats / bpb < start_b or bar_pos > end_b + 1.0:
                continue
            alpha = 0.35 + 0.65 * (n.velocity / 127.0)
            ax.barh(
                y=n.pitch,
                width=n.duration_beats / bpb,
                left=bar_pos,
                height=0.78,
                color=color,
                alpha=alpha,
                edgecolor="#0D1117",
                linewidth=0.4,
                label=track.name if not labeled else None,
            )
            labeled = True
            all_pitches.append(n.pitch)

    for b in range(start_b, end_b + 2):
        ax.axvline(b, color="#30363D", linewidth=0.7, linestyle="--")
    for sec in project.sections:
        if start_b <= sec.start_bar <= end_b:
            ax.axvline(sec.start_bar, color="#F0F6FC", linewidth=1.2, alpha=0.6)
            y_top = (max(all_pitches) + 2) if all_pitches else 72
            ax.text(sec.start_bar + 0.08, y_top, sec.name, color="#F0F6FC", fontsize=8.5, va="top")

    if all_pitches:
        p_lo, p_hi = min(all_pitches) - 2, max(all_pitches) + 3
        ax.set_ylim(p_lo, p_hi)
        ticks = list(range(p_lo, p_hi + 1, max(1, (p_hi - p_lo) // 10)))
        ax.set_yticks(ticks)
        ax.set_yticklabels([midi_to_note_name(p) for p in ticks])
    ax.set_xlim(start_b, end_b + 1)
    ax.set_xlabel("Bar")
    ax.set_ylabel("Pitch")
    ax.set_title(f"Piano Roll — {project.name} ({project.bpm:.0f} BPM, {project.key} {project.scale})")
    if project.tracks:
        ax.legend(loc="upper right", facecolor="#161B22", edgecolor="#30363D", labelcolor="#C9D1D9", fontsize=8)
    pr_path = out_dir / "piano_roll.png"
    fig.tight_layout()
    fig.savefig(pr_path, dpi=130)
    plt.close(fig)
    paths["piano_roll"] = str(pr_path.resolve())

    # 2. Spectrogram & Stereo Waveform
    audio = render_res.master_audio
    sr = render_res.sample_rate
    t_sec = np.arange(audio.shape[0]) / sr
    fig, (ax_w, ax_s) = plt.subplots(2, 1, figsize=(12, 6.2), facecolor="#0D1117", gridspec_kw={"height_ratios": [1, 1.8]})
    _style_dark_axes(ax_w)
    _style_dark_axes(ax_s)

    # Downsample waveform for plotting speed
    step = max(1, audio.shape[0] // 4000)
    ax_w.plot(t_sec[::step], audio[::step, 0], color="#58A6FF", linewidth=0.6, alpha=0.85, label="L")
    ax_w.plot(t_sec[::step], audio[::step, 1], color="#F78166", linewidth=0.6, alpha=0.65, label="R")
    ax_w.axhline(0.999, color="#FF7B72", linestyle=":", linewidth=0.8)
    ax_w.axhline(-0.999, color="#FF7B72", linestyle=":", linewidth=0.8)
    ax_w.set_ylim(-1.08, 1.08)
    ax_w.set_ylabel("Amp")
    ax_w.set_title(
        f"Stereo Waveform & Log Spectrogram — LUFS: {report['loudness']['integrated_lufs']} | "
        f"TP: {report['loudness']['true_peak_dbtp']} dBTP | Phase: {report['stereo']['phase_correlation']}"
    )
    ax_w.legend(loc="upper right", facecolor="#161B22", edgecolor="#30363D", labelcolor="#C9D1D9", fontsize=8)

    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    nperseg = min(2048, max(256, mono.size // 8))
    f_spec, t_spec, Sxx = signal.spectrogram(mono, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    Sxx_db = 10.0 * np.log10(np.maximum(Sxx, 1e-12))
    vmax = float(np.percentile(Sxx_db, 99.5))
    vmin = vmax - 75.0
    ax_s.pcolormesh(t_spec, np.maximum(f_spec, 20.0), Sxx_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax_s.set_yscale("log")
    ax_s.set_ylim(25, min(sr * 0.48, 18000))
    ax_s.set_xlabel("Time (s)")
    ax_s.set_ylabel("Frequency (Hz)")
    sw_path = out_dir / spectrogram_filename
    fig.tight_layout()
    fig.savefig(sw_path, dpi=130)
    plt.close(fig)
    paths["spectrogram_waveform"] = str(sw_path.resolve())

    # 3. Track Frequency Collision Map
    band_names = [b[0] for b in FREQ_BANDS]
    tids = list(report["track_frequency_bands_db"].keys())
    fig, ax = plt.subplots(figsize=(10.5, max(3.6, 0.7 * max(len(tids), 1) + 2.0)), facecolor="#0D1117")
    _style_dark_axes(ax)
    if tids:
        mat = np.array(
            [[report["track_frequency_bands_db"][tid].get(bn, -90.0) for bn in band_names] for tid in tids],
            dtype=np.float64,
        )
        im = ax.imshow(mat, aspect="auto", cmap="inferno", vmin=-65.0, vmax=-10.0)
        ax.set_xticks(range(len(band_names)))
        ax.set_xticklabels(band_names)
        ax.set_yticks(range(len(tids)))
        ax.set_yticklabels(tids)
        for r in range(len(tids)):
            for c in range(len(band_names)):
                val = mat[r, c]
                ax.text(c, r, f"{val:.0f}", ha="center", va="center", color="#F0F6FC", fontsize=8)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Band Energy (dB)", color="#C9D1D9")
        cbar.ax.yaxis.set_tick_params(color="#C9D1D9", labelcolor="#C9D1D9")
    ax.set_title(f"Track Frequency Collision Map (Masking warnings: {len(report['masking_warnings'])})")
    fc_path = out_dir / "frequency_collision.png"
    fig.tight_layout()
    fig.savefig(fc_path, dpi=130)
    plt.close(fig)
    paths["frequency_collision"] = str(fc_path.resolve())

    # 4. Section Energy Curve
    curve = report["energy_curve_by_bar"]
    fig, ax = plt.subplots(figsize=(11, 4.0), facecolor="#0D1117")
    _style_dark_axes(ax)
    if curve:
        bars = [c["bar"] for c in curve]
        lufs_vals = [c["lufs"] for c in curve]
        rms_vals = [c["rms_db"] for c in curve]
        ax.plot(bars, lufs_vals, marker="o", color="#3FB950", linewidth=2.0, label="Short-Term LUFS")
        ax.plot(bars, rms_vals, marker="s", color="#58A6FF", linewidth=1.4, linestyle="--", alpha=0.8, label="RMS (dBFS)")
        for idx_s, sec in enumerate(project.sections):
            shade = "#21262D" if idx_s % 2 == 0 else "#161B22"
            ax.axvspan(sec.start_bar - 0.5, sec.end_bar + 0.5, color=shade, alpha=0.55)
            ax.text(
                0.5 * (sec.start_bar + sec.end_bar),
                max(lufs_vals) + 1.2,
                sec.name,
                ha="center",
                va="bottom",
                color="#F0F6FC",
                fontsize=8.5,
            )
        ax.set_ylim(min(min(lufs_vals), min(rms_vals)) - 4.0, max(max(lufs_vals), max(rms_vals)) + 4.0)
        ax.set_xticks(bars)
    ax.set_xlabel("Bar")
    ax.set_ylabel("Level (LUFS / dBFS)")
    ax.set_title(f"Energy & Dynamics Curve — {project.name}")
    ax.legend(loc="lower right", facecolor="#161B22", edgecolor="#30363D", labelcolor="#C9D1D9", fontsize=8.5)
    ec_path = out_dir / "energy_curve.png"
    fig.tight_layout()
    fig.savefig(ec_path, dpi=130)
    plt.close(fig)
    paths["energy_curve"] = str(ec_path.resolve())

    return paths
