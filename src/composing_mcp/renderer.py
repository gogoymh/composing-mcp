"""2-stage deterministic multitrack audio renderer with per-track caching and 24-bit WAV output."""

from __future__ import annotations

import hashlib
import json
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .dsp import (
    algorithmic_reverb,
    apply_track_effects,
    dc_block,
    process_master_bus,
    sanitize_audio,
    saturation,
    stereo_chorus,
    tempo_sync_delay,
)
from .models import AutomationCurve, EffectConfig, Project, Track
from .synth import apply_automated_filter, synthesize_note


PREVIEW_SR = 22050
MASTER_SR = 44100


@dataclass
class RenderResult:
    master_audio: np.ndarray  # float64 [samples, 2]
    track_audios: dict[str, np.ndarray]  # post-fader stereo stems [samples, 2]
    sample_rate: int
    start_bar: int
    end_bar: int
    beats_per_bar: float
    bpm: float
    cache_hits: list[str]
    cache_misses: list[str]
    master_stats: dict[str, Any]


def write_wav(path: str | Path, audio: np.ndarray, sr: int, bit_depth: Literal[16, 24] = 24) -> Path:
    """Write stereo float64 [-1, 1] array to 24-bit or 16-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(sanitize_audio(audio, hard_clamp=1.0), -1.0, 1.0)
    if clipped.ndim == 1:
        clipped = np.column_stack([clipped, clipped])

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setframerate(sr)
        if bit_depth == 16:
            wf.setsampwidth(2)
            pcm16 = np.round(clipped * 32767.0).astype("<i2")
            wf.writeframes(pcm16.tobytes())
        else:
            wf.setsampwidth(3)
            # Pack signed 24-bit little-endian using vectorized uint8 view of int32
            pcm32 = np.round(clipped * 8388607.0).astype("<i4")
            raw_bytes = pcm32.view(np.uint8).reshape(-1, 4)[:, :3]
            wf.writeframes(raw_bytes.tobytes())
    return out_path


def _evaluate_automation(
    curve: AutomationCurve,
    total_samples: int,
    sr: int,
    bpm: float,
    start_beat_offset: float,
    default_val: float,
) -> np.ndarray:
    """Evaluate automation curve across all samples using vectorized linear or exponential interpolation."""
    if not curve.points:
        return np.full(total_samples, default_val, dtype=np.float64)
    pts = sorted(curve.points, key=lambda p: p.beat)
    beats = np.array([p.beat for p in pts], dtype=np.float64)
    vals = np.array([p.value for p in pts], dtype=np.float64)
    t_beats = start_beat_offset + (np.arange(total_samples, dtype=np.float64) / sr) * (bpm / 60.0)
    if curve.interpolation == "exponential":
        if np.all(vals > 0):
            return np.exp(np.interp(t_beats, beats, np.log(vals)))
        # General exponential easing between segments (handles 0 and negative values smoothly)
        out = np.empty(total_samples, dtype=np.float64)
        out[t_beats <= beats[0]] = vals[0]
        out[t_beats >= beats[-1]] = vals[-1]
        k = 3.0
        denom = np.exp(k) - 1.0
        for i in range(len(beats) - 1):
            b0, b1 = beats[i], beats[i + 1]
            v0, v1 = vals[i], vals[i + 1]
            mask = (t_beats >= b0) & (t_beats <= b1)
            if not np.any(mask):
                continue
            span = max(b1 - b0, 1e-9)
            u = (t_beats[mask] - b0) / span
            eased = (np.exp(k * u) - 1.0) / denom
            out[mask] = v0 + (v1 - v0) * eased
        return out
    return np.interp(t_beats, beats, vals)


_FX_AUTO_MAP: dict[str, str] = {
    "reverb_wet": "reverb",
    "delay_wet": "delay",
    "chorus_wet": "chorus",
    "saturation_mix": "saturation",
}


def _apply_effect_with_mix_automation(
    buf: np.ndarray,
    sr: int,
    bpm: float,
    fx: EffectConfig,
    mix_arr: np.ndarray,
) -> np.ndarray:
    """Apply an effect with sample-accurate wet/dry mix automation."""
    mix_clamped = np.clip(mix_arr, 0.0, 0.95)
    p = fx.params
    if fx.type == "reverb":
        wet_full = algorithmic_reverb(
            buf,
            sr,
            decay=float(p.get("decay", 2.0)),
            damping=float(p.get("damping", 0.5)),
            mix=0.85,
        )
        # Extract pure wet signal approximation and blend smoothly
        wet_only = (wet_full - buf * (1.0 - 0.85 * 0.3)) / 0.85
        return sanitize_audio(buf * (1.0 - mix_clamped[:, None] * 0.3) + wet_only * mix_clamped[:, None])
    if fx.type == "delay":
        wet_full = tempo_sync_delay(
            buf,
            sr,
            bpm=bpm,
            division=float(p.get("division", 0.5)),
            feedback=float(p.get("feedback", 0.3)),
            mix=0.8,
            damping=float(p.get("damping", 0.45)),
        )
        wet_only = (wet_full - buf * (1.0 - 0.8 * 0.35)) / 0.8
        return sanitize_audio(buf * (1.0 - mix_clamped[:, None] * 0.35) + wet_only * mix_clamped[:, None])
    if fx.type == "chorus":
        wet_full = stereo_chorus(
            buf,
            sr,
            rate_hz=float(p.get("rate_hz", 0.6)),
            depth_ms=float(p.get("depth_ms", 3.0)),
            mix=0.85,
            feedback=float(p.get("feedback", 0.0)),
        )
        wet_only = (wet_full - buf * 0.15) / 0.85
        return sanitize_audio(buf * (1.0 - mix_clamped[:, None]) + wet_only * mix_clamped[:, None])
    if fx.type == "saturation":
        wet_full = saturation(
            buf,
            drive=float(p.get("drive", 1.8)),
            mix=1.0,
            warmth=float(p.get("warmth", 0.25)),
            mode=str(p.get("mode", "tape")),
        )
        return sanitize_audio(buf * (1.0 - mix_clamped[:, None]) + wet_full * mix_clamped[:, None])
    return buf


class ProjectRenderer:
    """Renders projects with per-track synthesis caching and deterministic seeding."""

    def __init__(self) -> None:
        # Cache maps track_id -> (content_hash, dry_audio_before_sidechain)
        self._track_cache: dict[str, tuple[str, np.ndarray]] = {}

    def clear_cache(self) -> None:
        self._track_cache.clear()

    def _compute_track_hash(
        self,
        track: Track,
        bpm: float,
        sr: int,
        seed: int,
        start_beat: float,
        end_beat: float,
        tail_sec: float,
    ) -> str:
        payload = {
            "id": track.id,
            "patch": track.patch.model_dump(),
            "notes": [n.model_dump() for n in track.notes],
            "effects_non_sc": [e.model_dump() for e in track.effects if e.type != "sidechain"],
            "pre_fader_automations": [
                a.model_dump()
                for a in track.automations
                if a.parameter not in ("volume_db", "pan")
            ],
            "bpm": bpm,
            "sr": sr,
            "seed": seed,
            "start_beat": start_beat,
            "end_beat": end_beat,
            "tail_sec": tail_sec,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _render_track_dry_and_local_fx(
        self,
        track: Track,
        bpm: float,
        sr: int,
        seed: int,
        start_beat: float,
        end_beat: float,
        total_samples: int,
    ) -> np.ndarray:
        """Synthesize all notes in range and apply non-sidechain effects."""
        sec_per_beat = 60.0 / bpm
        buf = np.zeros((total_samples, 2), dtype=np.float64)

        # Deterministic per-track RNG seeded by (project.seed, track.id)
        track_seed_int = int(
            hashlib.sha256(f"{seed}:{track.id}".encode("utf-8")).hexdigest()[:8], 16
        )

        for idx, note in enumerate(sorted(track.notes, key=lambda n: (n.start_beat, n.pitch, n.id))):
            # Skip notes completely outside the requested window (allow 2-beat lookback for tails)
            if note.start_beat >= end_beat:
                continue
            if note.start_beat + note.duration_beats < start_beat - 2.0:
                continue

            note_rng = np.random.default_rng(track_seed_int ^ ((idx + 1) * 2654435761 & 0xFFFFFFFF))
            dur_sec = max(note.duration_beats * sec_per_beat, 0.01)
            note_audio = synthesize_note(note, track.patch, dur_sec, sr, note_rng)

            onset_samp = int(round((note.start_beat - start_beat) * sec_per_beat * sr))
            if onset_samp >= total_samples:
                continue
            if onset_samp < 0:
                skip = -onset_samp
                if skip >= note_audio.shape[0]:
                    continue
                note_audio = note_audio[skip:]
                onset_samp = 0

            end_samp = min(onset_samp + note_audio.shape[0], total_samples)
            copy_len = end_samp - onset_samp
            if copy_len > 0:
                buf[onset_samp:end_samp] += note_audio[:copy_len]

        # Apply filter cutoff / resonance timeline automation if present
        fc_curve = next((a for a in track.automations if a.parameter == "filter_cutoff" and a.points), None)
        fr_curve = next((a for a in track.automations if a.parameter == "filter_resonance" and a.points), None)
        if fc_curve is not None or fr_curve is not None:
            ftype = track.patch.filter_type if track.patch.filter_type != "none" else "lowpass"
            fc_arr = (
                np.clip(
                    _evaluate_automation(fc_curve, total_samples, sr, bpm, start_beat, track.patch.filter_cutoff),
                    40.0,
                    0.45 * sr,
                )
                if fc_curve is not None
                else None
            )
            fr_arr = (
                np.clip(
                    _evaluate_automation(fr_curve, total_samples, sr, bpm, start_beat, track.patch.filter_resonance),
                    0.2,
                    6.0,
                )
                if fr_curve is not None
                else None
            )
            buf = apply_automated_filter(
                buf,
                sr,
                ftype,
                track.patch.filter_cutoff,
                track.patch.filter_resonance,
                cutoff_curve=fc_arr,
                resonance_curve=fr_arr,
            )

        # Apply non-sidechain insert effects (with optional wet/dry mix automation)
        local_fx = [fx for fx in track.effects if fx.type != "sidechain"]
        fx_mix_curves: dict[str, AutomationCurve] = {}
        generic_mix_curve: AutomationCurve | None = None
        for a in track.automations:
            if not a.points:
                continue
            if a.parameter in _FX_AUTO_MAP:
                fx_mix_curves[_FX_AUTO_MAP[a.parameter]] = a
            elif a.parameter == "effect_mix":
                generic_mix_curve = a

        handled_fx_types: set[str] = set()
        if local_fx:
            for fx_idx, fx in enumerate(local_fx):
                if not fx.enabled:
                    continue
                curve_for_fx: AutomationCurve | None = None
                if generic_mix_curve is not None and (
                    generic_mix_curve.effect_index == fx_idx
                    or (generic_mix_curve.effect_index is None and fx.type in ("reverb", "delay", "chorus", "saturation"))
                ):
                    curve_for_fx = generic_mix_curve
                elif fx.type in fx_mix_curves:
                    curve_for_fx = fx_mix_curves[fx.type]

                if curve_for_fx is not None and fx.type in ("reverb", "delay", "chorus", "saturation"):
                    default_mix = float(fx.params.get("mix", 0.25))
                    mix_arr = _evaluate_automation(curve_for_fx, total_samples, sr, bpm, start_beat, default_mix)
                    buf = _apply_effect_with_mix_automation(buf, sr, bpm, fx, mix_arr)
                    handled_fx_types.add(fx.type)
                else:
                    buf = apply_track_effects(buf, sr, bpm, [fx])

        # If an effect mix automation targets an effect not explicitly in track.effects, synthesize it with defaults
        for fx_type, curve in fx_mix_curves.items():
            if fx_type not in handled_fx_types:
                mix_arr = _evaluate_automation(curve, total_samples, sr, bpm, start_beat, 0.25)
                buf = _apply_effect_with_mix_automation(buf, sr, bpm, EffectConfig(type=fx_type, params={}), mix_arr)

        buf = dc_block(buf, sr)
        return sanitize_audio(buf)

    def render(
        self,
        project: Project,
        mode: Literal["preview", "master"] = "preview",
        start_bar: int = 1,
        end_bar: int | None = None,
        solo_track_ids: list[str] | None = None,
    ) -> RenderResult:
        sr = PREVIEW_SR if mode == "preview" else MASTER_SR
        bpb = project.time_signature.beats_per_bar
        end_b = min(end_bar if end_bar is not None else project.length_bars, project.length_bars)
        start_b = max(1, min(start_bar, end_b))

        start_beat = (start_b - 1) * bpb
        end_beat = end_b * bpb
        sec_per_beat = 60.0 / project.bpm
        tail_sec = 1.5 if mode == "master" else 0.75
        total_samples = max(int(round(((end_beat - start_beat) * sec_per_beat + tail_sec) * sr)), sr // 4)

        # Determine active tracks based on solo/mute
        if solo_track_ids:
            active_ids = set(solo_track_ids)
        else:
            any_solo = any(t.solo for t in project.tracks)
            if any_solo:
                active_ids = {t.id for t in project.tracks if t.solo and not t.mute}
            else:
                active_ids = {t.id for t in project.tracks if not t.mute}

        # Identify sidechain trigger tracks so they are rendered even if muted (standard DAW behavior)
        sc_sources: set[str] = set()
        for t in project.tracks:
            if t.id in active_ids:
                for fx in t.effects:
                    if fx.enabled and fx.type == "sidechain":
                        src = fx.params.get("source_track_id")
                        if src:
                            sc_sources.add(src)

        needed_ids = active_ids | sc_sources
        pre_sc_buffers: dict[str, np.ndarray] = {}
        cache_hits: list[str] = []
        cache_misses: list[str] = []

        for track in project.tracks:
            if track.id not in needed_ids:
                continue
            h = self._compute_track_hash(track, project.bpm, sr, project.seed, start_beat, end_beat, tail_sec)
            cached = self._track_cache.get(track.id)
            if cached is not None and cached[0] == h and cached[1].shape[0] == total_samples:
                pre_sc_buffers[track.id] = cached[1]
                cache_hits.append(track.id)
            else:
                buf = self._render_track_dry_and_local_fx(
                    track, project.bpm, sr, project.seed, start_beat, end_beat, total_samples
                )
                self._track_cache[track.id] = (h, buf)
                pre_sc_buffers[track.id] = buf
                cache_misses.append(track.id)

        # Second pass: sidechain compression + fader + pan + automation
        mix = np.zeros((total_samples, 2), dtype=np.float64)
        stems: dict[str, np.ndarray] = {}

        for track in project.tracks:
            if track.id not in active_ids:
                continue
            buf = pre_sc_buffers[track.id].copy()
            sc_fx = [fx for fx in track.effects if fx.enabled and fx.type == "sidechain"]
            if sc_fx:
                buf = apply_track_effects(buf, sr, project.bpm, sc_fx, track_audio_map=pre_sc_buffers)

            # Volume and pan (with optional automation)
            vol_curve = next((a for a in track.automations if a.parameter == "volume_db"), None)
            pan_curve = next((a for a in track.automations if a.parameter == "pan"), None)

            if vol_curve and vol_curve.points:
                vol_db_arr = _evaluate_automation(vol_curve, total_samples, sr, project.bpm, start_beat, track.volume_db)
                gain_arr = 10.0 ** (np.clip(vol_db_arr, -60.0, 12.0) / 20.0)
            else:
                gain_arr = np.full(total_samples, 10.0 ** (track.volume_db / 20.0), dtype=np.float64)

            if pan_curve and pan_curve.points:
                pan_arr = np.clip(_evaluate_automation(pan_curve, total_samples, sr, project.bpm, start_beat, track.pan), -1.0, 1.0)
            else:
                pan_arr = np.full(total_samples, track.pan, dtype=np.float64)

            # Constant-power pan law
            angle = (pan_arr + 1.0) * (np.pi * 0.25)
            left_g = np.cos(angle) * np.sqrt(2.0) * gain_arr
            right_g = np.sin(angle) * np.sqrt(2.0) * gain_arr

            buf[:, 0] *= left_g
            buf[:, 1] *= right_g
            buf = sanitize_audio(buf)
            stems[track.id] = buf
            mix += buf

        master_audio, master_stats = process_master_bus(mix, sr, project.master)
        return RenderResult(
            master_audio=master_audio,
            track_audios=stems,
            sample_rate=sr,
            start_bar=start_bar,
            end_bar=end_b,
            beats_per_bar=bpb,
            bpm=project.bpm,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            master_stats=master_stats,
        )
