"""Reference audio (WAV/etc.) & Standard MIDI (.mid) analysis and project comparison loop."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mido
import numpy as np
from scipy import signal
from scipy.io import wavfile

from .dsp import sanitize_audio
from .ear import FREQ_BANDS, _compute_7band_energy, _compute_lufs_and_curve, _style_dark_axes
from .models import Note, Project, TimeSignature, Track
from .presets import get_preset
from .renderer import PREVIEW_SR, ProjectRenderer, RenderResult
from .theory import NOTE_NAME_TO_SEMITONE, SEMITONE_TO_SHARP


# Krumhansl-Schmuckler tonal key profiles
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

_SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aif", ".aiff"}
_SUPPORTED_MIDI_EXTS = {".mid", ".midi"}


class ReferenceError(ValueError):
    """Structured error for invalid, corrupt, unsupported, or silent reference files."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ReferenceEntry:
    id: str
    source_path: str
    source_type: str  # "audio" or "midi"
    audio: np.ndarray  # float64 [samples, 2]
    sample_rate: int
    analysis: dict[str, Any]


def _read_wav_bytes(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM (8/16/24/32-bit) or IEEE float WAV into stereo float64 [-1, 1]."""
    try:
        with wave.open(str(path), "rb") as wf:
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            nframes = wf.getnframes()
            if nch < 1 or sr < 8000 or nframes <= 0:
                raise ReferenceError("CORRUPT_FILE", f"Invalid WAV header in '{path}'")
            raw = wf.readframes(nframes)
        if sw == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
        elif sw == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8)
            if b.size % 3 != 0:
                raise ReferenceError("CORRUPT_FILE", f"Truncated 24-bit WAV data in '{path}'")
            b = b.reshape(-1, 3)
            # Sign-extend 24-bit little-endian to int32
            padded = np.zeros((b.shape[0], 4), dtype=np.uint8)
            padded[:, 1:4] = b
            vals = padded.view("<i4").reshape(-1) >> 8
            data = vals.astype(np.float64) / 8388608.0
        elif sw == 4:
            data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ReferenceError("UNSUPPORTED_FORMAT", f"Unsupported WAV sample width: {sw * 8}-bit")
        if data.size < nch:
            raise ReferenceError("CORRUPT_FILE", f"WAV file '{path}' contains no sample frames")
        usable = (data.size // nch) * nch
        arr = data[:usable].reshape(-1, nch)
    except wave.Error:
        # Fallback to scipy.io.wavfile (handles IEEE float 32-bit WAV, etc.)
        try:
            sr, raw_arr = wavfile.read(str(path))
        except Exception as exc:
            raise ReferenceError("CORRUPT_FILE", f"Failed to decode WAV file '{path}': {exc}") from exc
        if raw_arr.size == 0:
            raise ReferenceError("CORRUPT_FILE", f"WAV file '{path}' is empty")
        if np.issubdtype(raw_arr.dtype, np.floating):
            arr = raw_arr.astype(np.float64)
        elif raw_arr.dtype == np.uint8:
            arr = (raw_arr.astype(np.float64) - 128.0) / 128.0
        elif raw_arr.dtype == np.int16:
            arr = raw_arr.astype(np.float64) / 32768.0
        elif raw_arr.dtype == np.int32:
            arr = raw_arr.astype(np.float64) / 2147483648.0
        else:
            raise ReferenceError("UNSUPPORTED_FORMAT", f"Unsupported WAV dtype: {raw_arr.dtype}")
        if arr.ndim == 1:
            arr = arr[:, None]
    except ReferenceError:
        raise
    except Exception as exc:
        raise ReferenceError("CORRUPT_FILE", f"Failed to read WAV file '{path}': {exc}") from exc

    if arr.shape[1] == 1:
        stereo = np.column_stack([arr[:, 0], arr[:, 0]])
    else:
        stereo = arr[:, :2].copy()
    return sanitize_audio(stereo, hard_clamp=2.0), int(sr)


def _transcode_to_wav(path: Path) -> tuple[np.ndarray, int]:
    """Attempt to decode compressed audio (MP3/FLAC/OGG/M4A) via ffmpeg or macOS afconvert."""
    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / "decoded.wav"
        ffmpeg = shutil.which("ffmpeg")
        afconvert = shutil.which("afconvert")
        if ffmpeg:
            cmd = [ffmpeg, "-y", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(PREVIEW_SR), str(tmp_wav)]
        elif afconvert:
            cmd = [afconvert, "-f", "WAVE", "-d", f"LEI16@{PREVIEW_SR}", "-c", "2", str(path), str(tmp_wav)]
        else:
            raise ReferenceError(
                "UNSUPPORTED_FORMAT",
                f"Cannot decode '{path.suffix}' without ffmpeg/afconvert. Provide a WAV or MIDI (.mid) file.",
            )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_wav.exists():
            raise ReferenceError(
                "CORRUPT_FILE",
                f"Audio decoder failed for '{path.name}': {(proc.stderr or proc.stdout).strip()[:200]}",
            )
        return _read_wav_bytes(tmp_wav)


def _load_audio_reference(path: Path) -> tuple[np.ndarray, int]:
    ext = path.suffix.lower()
    if ext == ".wav":
        audio, sr = _read_wav_bytes(path)
    elif ext in _SUPPORTED_AUDIO_EXTS:
        audio, sr = _transcode_to_wav(path)
    else:
        raise ReferenceError(
            "UNSUPPORTED_FORMAT",
            f"Unsupported reference format '{ext}'. Supported: WAV, MIDI (.mid), or ffmpeg-decodable audio.",
        )

    dur = audio.shape[0] / max(sr, 1)
    if dur < 0.1:
        raise ReferenceError("AUDIO_TOO_SHORT", f"Reference audio is too short ({dur:.3f}s; minimum 0.1s).")

    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))
    rms_db = 20.0 * np.log10(max(rms, 1e-12))
    if peak < 1e-5 or rms_db < -70.0:
        raise ReferenceError(
            "SILENT_AUDIO",
            f"Reference audio '{path.name}' appears to be silent (peak={peak:.2e}, rms={rms_db:.1f} dBFS).",
        )
    return audio, sr


def _estimate_key_from_pc_hist(pc_weights: np.ndarray) -> tuple[str, str, float]:
    """Estimate key and major/minor scale using Krumhansl-Schmuckler profile correlation."""
    total = float(np.sum(pc_weights))
    if total <= 1e-12:
        return "C", "major", 0.0
    vec = pc_weights / total
    vec_mean = np.mean(vec)
    vec_std = float(np.std(vec))
    if vec_std < 1e-9:
        return "C", "major", 0.0

    best_score = -2.0
    best_key = "C"
    best_scale = "major"
    for shift in range(12):
        for scale_name, profile in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            prof = np.roll(profile, shift)
            p_std = float(np.std(prof))
            corr = float(np.mean((vec - vec_mean) * (prof - np.mean(prof))) / max(vec_std * p_std, 1e-12))
            if corr > best_score:
                best_score = corr
                best_key = SEMITONE_TO_SHARP[shift]
                best_scale = scale_name
    return best_key, best_scale, round(float(np.clip(best_score, -1.0, 1.0)), 3)


def _estimate_key_from_audio(audio: np.ndarray, sr: int) -> tuple[str, str, float]:
    """Compute a 12-bin chromagram from STFT and estimate musical key."""
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    nperseg = min(4096, max(512, mono.size // 4))
    freqs, _, Zxx = signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mag2 = np.mean(np.abs(Zxx) ** 2, axis=1)
    mask = (freqs >= 65.0) & (freqs <= min(2093.0, sr * 0.45))
    valid_f = freqs[mask]
    valid_p = mag2[mask]
    chroma = np.zeros(12, dtype=np.float64)
    if valid_f.size > 0:
        midi_bins = np.round(12.0 * np.log2(valid_f / 440.0) + 69.0).astype(np.int64) % 12
        np.add.at(chroma, midi_bins, valid_p)
    return _estimate_key_from_pc_hist(chroma)


def _estimate_tempo_bpm(audio: np.ndarray, sr: int) -> float:
    """Estimate tempo in BPM using spectral-flux onset envelope and autocorrelation."""
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    if mono.size < sr // 2:
        return 120.0
    nperseg = 1024
    hop = 256
    _, _, Zxx = signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=nperseg - hop)
    mag = np.log1p(10.0 * np.abs(Zxx))
    flux = np.maximum(np.diff(mag, axis=1), 0.0).sum(axis=0)
    if flux.size < 16 or float(np.std(flux)) < 1e-7:
        return 120.0

    flux = flux - np.mean(flux)
    nfft = 1 << int(np.ceil(np.log2(flux.size * 2)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(flux, n=nfft)) ** 2, n=nfft)[: flux.size]
    if ac[0] > 0:
        ac /= ac[0]

    env_sr = sr / hop
    min_bpm, max_bpm = 60.0, 180.0
    lag_min = max(1, int(round(env_sr * 60.0 / max_bpm)))
    lag_max = min(flux.size - 1, int(round(env_sr * 60.0 / min_bpm)))
    if lag_max <= lag_min:
        return 120.0

    lags = np.arange(lag_min, lag_max + 1, dtype=np.float64)
    bpms = 60.0 * env_sr / lags
    # Gentle musical tempo prior centered around 105 BPM
    prior = np.exp(-0.5 * ((np.log2(bpms / 105.0)) / 0.65) ** 2)
    scores = ac[lag_min : lag_max + 1] * (0.7 + 0.3 * prior)
    best_idx = int(np.argmax(scores))
    return round(float(bpms[best_idx]), 1)


def _load_midi_reference(path: Path) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Parse a Standard MIDI file, extract tempo/key/notes, and synthesize a preview reference audio."""
    try:
        mid = mido.MidiFile(str(path))
    except Exception as exc:
        raise ReferenceError("CORRUPT_FILE", f"Failed to parse MIDI file '{path.name}': {exc}") from exc

    tpb = max(mid.ticks_per_beat, 1)
    bpm = 120.0
    ts_num, ts_den = 4, 4
    notes_by_role: dict[str, list[Note]] = {"drums": [], "bass": [], "chords": [], "melody": []}
    pc_weights = np.zeros(12, dtype=np.float64)
    max_end_beat = 0.0
    total_notes = 0

    for t_idx, track in enumerate(mid.tracks):
        abs_ticks = 0
        active: dict[tuple[int, int], tuple[float, int]] = {}
        for msg in track:
            abs_ticks += msg.time
            beat = abs_ticks / tpb
            if msg.is_meta:
                if msg.type == "set_tempo" and abs_ticks == 0:
                    bpm = float(np.clip(mido.tempo2bpm(msg.tempo), 30.0, 260.0))
                elif msg.type == "time_signature" and abs_ticks == 0:
                    ts_num = int(np.clip(msg.numerator, 1, 16))
                    ts_den = msg.denominator if msg.denominator in (1, 2, 4, 8, 16) else 4
                continue

            if msg.type == "note_on" and msg.velocity > 0:
                active[(msg.channel, msg.note)] = (beat, msg.velocity)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (msg.channel, msg.note)
                if key in active:
                    start_b, vel = active.pop(key)
                    dur = max(beat - start_b, 0.0625)
                    role = "drums" if msg.channel == 9 else ("bass" if msg.note < 48 else ("melody" if msg.note >= 67 else "chords"))
                    notes_by_role[role].append(
                        Note(
                            id=f"m_{t_idx}_{total_notes}",
                            pitch=int(np.clip(msg.note, 0, 127)),
                            start_beat=round(start_b, 4),
                            duration_beats=round(min(dur, 32.0), 4),
                            velocity=int(np.clip(vel, 1, 127)),
                        )
                    )
                    if msg.channel != 9:
                        pc_weights[msg.note % 12] += dur * (vel / 127.0)
                    max_end_beat = max(max_end_beat, start_b + dur)
                    total_notes += 1

        # Flush any dangling note_on events
        for (ch, pitch), (start_b, vel) in active.items():
            dur = 0.5
            role = "drums" if ch == 9 else ("bass" if pitch < 48 else ("melody" if pitch >= 67 else "chords"))
            notes_by_role[role].append(
                Note(
                    id=f"m_{t_idx}_{total_notes}",
                    pitch=int(np.clip(pitch, 0, 127)),
                    start_beat=round(start_b, 4),
                    duration_beats=dur,
                    velocity=int(np.clip(vel, 1, 127)),
                )
            )
            if ch != 9:
                pc_weights[pitch % 12] += dur * (vel / 127.0)
            max_end_beat = max(max_end_beat, start_b + dur)
            total_notes += 1

    if total_notes == 0:
        raise ReferenceError("EMPTY_MIDI", f"MIDI reference '{path.name}' contains no playable notes.")

    est_key, est_scale, key_conf = _estimate_key_from_pc_hist(pc_weights)
    bpb = ts_num * (4.0 / ts_den)
    length_bars = max(1, min(int(np.ceil(max_end_beat / bpb)), 64))

    # Synthesize internal preview render for spectral/loudness comparison
    preset_for_role = {
        "drums": "lofi_drums",
        "bass": "sub_bass",
        "chords": "electric_piano",
        "melody": "mellow_lead",
    }
    tracks: list[Track] = []
    for role, nlist in notes_by_role.items():
        if not nlist:
            continue
        pinfo = get_preset(preset_for_role[role])
        tracks.append(
            Track(
                id=f"ref_{role}",
                name=f"Ref {role}",
                role=role,
                preset=pinfo["id"],
                patch=pinfo["patch"],
                effects=pinfo["effects"],
                notes=nlist,
            )
        )
    ref_proj = Project(
        id=f"ref_{uuid.uuid4().hex[:6]}",
        name=path.stem,
        bpm=bpm,
        time_signature=TimeSignature(numerator=ts_num, denominator=ts_den),
        key=est_key,
        scale=est_scale,
        length_bars=length_bars,
        seed=42,
        tracks=tracks,
    )
    ref_renderer = ProjectRenderer()
    res = ref_renderer.render(ref_proj, mode="preview", start_bar=1, end_bar=length_bars)
    meta = {
        "estimated_bpm": round(bpm, 1),
        "estimated_key": est_key,
        "estimated_scale": est_scale,
        "key_confidence": key_conf,
        "midi_note_count": total_notes,
        "midi_tracks": len(mid.tracks),
        "length_bars": length_bars,
        "beats_per_bar": bpb,
    }
    return res.master_audio, res.sample_rate, meta


def _analyze_reference_audio(
    audio: np.ndarray,
    sr: int,
    override_bpm: float | None = None,
    override_key: tuple[str, str, float] | None = None,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Compute tempo, key, loudness, 7-band spectral profile, and segment energy curve."""
    bpm = override_bpm if override_bpm is not None else _estimate_tempo_bpm(audio, sr)
    if override_key is not None:
        est_key, est_scale, key_conf = override_key
    else:
        est_key, est_scale, key_conf = _estimate_key_from_audio(audio, sr)

    dur_sec = audio.shape[0] / sr
    sec_per_bar = (60.0 / max(bpm, 30.0)) * beats_per_bar
    num_bars = max(1, min(int(np.ceil(dur_sec / max(sec_per_bar, 0.25))), 64))

    lufs, lra, bar_curve = _compute_lufs_and_curve(audio, sr, bpm, beats_per_bar, 1, num_bars)
    bands_7 = _compute_7band_energy(audio, sr)

    peak = float(np.max(np.abs(audio)))
    peak_dbfs = round(float(20.0 * np.log10(max(peak, 1e-9))), 2)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    rms_db = round(float(20.0 * np.log10(max(rms, 1e-9))), 2)
    crest_db = round(peak_dbfs - rms_db, 2)

    return {
        "duration_sec": round(dur_sec, 3),
        "sample_rate": sr,
        "estimated_bpm": bpm,
        "estimated_key": est_key,
        "estimated_scale": est_scale,
        "key_confidence": key_conf,
        "loudness": {
            "integrated_lufs": lufs,
            "lra_lu": lra,
            "rms_db": rms_db,
            "sample_peak_dbfs": peak_dbfs,
            "crest_factor_db": crest_db,
        },
        "frequency_bands_7": bands_7,
        "energy_curve_by_segment": bar_curve,
    }


def _plot_reference_comparison(
    ref_entry: ReferenceEntry,
    proj_audio: np.ndarray,
    proj_sr: int,
    project_name: str,
    out_path: Path,
) -> Path:
    """Generate 3-panel PNG: average spectrum overlay + stacked Reference & Project log spectrograms."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref_mono = 0.5 * (ref_entry.audio[:, 0] + ref_entry.audio[:, 1])
    proj_mono = 0.5 * (proj_audio[:, 0] + proj_audio[:, 1])

    fig, (ax_ov, ax_ref, ax_proj) = plt.subplots(
        3,
        1,
        figsize=(12, 8.8),
        facecolor="#0D1117",
        gridspec_kw={"height_ratios": [1.2, 1.3, 1.3]},
    )
    for ax in (ax_ov, ax_ref, ax_proj):
        _style_dark_axes(ax)

    # 1. Average Spectrum Overlay (Welch PSD in dB)
    nper_r = min(4096, max(256, ref_mono.size))
    nper_p = min(4096, max(256, proj_mono.size))
    fr, pr = signal.welch(ref_mono, fs=ref_entry.sample_rate, nperseg=nper_r)
    fp, pp = signal.welch(proj_mono, fs=proj_sr, nperseg=nper_p)
    pr_db = 10.0 * np.log10(np.maximum(pr, 1e-14))
    pp_db = 10.0 * np.log10(np.maximum(pp, 1e-14))

    max_f = min(ref_entry.sample_rate * 0.48, proj_sr * 0.48, 18000.0)
    mask_r = (fr >= 25.0) & (fr <= max_f)
    mask_p = (fp >= 25.0) & (fp <= max_f)
    ax_ov.semilogx(fr[mask_r], pr_db[mask_r], color="#FFA657", linewidth=1.8, alpha=0.9, label=f"Reference ({Path(ref_entry.source_path).name})")
    ax_ov.semilogx(fp[mask_p], pp_db[mask_p], color="#58A6FF", linewidth=1.8, alpha=0.9, label=f"Current ({project_name})")

    # Band boundary guides
    band_colors = ["#21262D", "#161B22"]
    for idx_b, (bname, f_lo, f_hi) in enumerate(FREQ_BANDS):
        hi_c = min(f_hi, max_f)
        if f_lo >= max_f:
            continue
        ax_ov.axvspan(max(f_lo, 25.0), hi_c, color=band_colors[idx_b % 2], alpha=0.35)
        mid_f = np.sqrt(max(f_lo, 25.0) * hi_c)
        ax_ov.text(mid_f, 0.96, bname, transform=ax_ov.get_xaxis_transform(), ha="center", va="top", color="#8B949E", fontsize=7.5)

    ax_ov.set_xlim(25.0, max_f)
    ax_ov.set_ylabel("PSD (dB/Hz)")
    ax_ov.set_xlabel("Frequency (Hz)")
    ax_ov.set_title(f"Average Spectrum Overlay — Reference vs {project_name}")
    ax_ov.legend(loc="lower left", facecolor="#161B22", edgecolor="#30363D", labelcolor="#C9D1D9", fontsize=8.5)

    # 2. Reference Log Spectrogram
    def _draw_spec(ax: plt.Axes, mono: np.ndarray, sr: int, title: str) -> None:
        nper = min(2048, max(256, mono.size // 8))
        f_s, t_s, Sxx = signal.spectrogram(mono, fs=sr, nperseg=nper, noverlap=nper // 2)
        Sxx_db = 10.0 * np.log10(np.maximum(Sxx, 1e-12))
        vmax = float(np.percentile(Sxx_db, 99.5))
        vmin = vmax - 75.0
        ax.pcolormesh(t_s, np.maximum(f_s, 20.0), Sxx_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
        ax.set_yscale("log")
        ax.set_ylim(25.0, min(sr * 0.48, 18000.0))
        ax.set_ylabel("Freq (Hz)")
        ax.set_title(title)

    _draw_spec(
        ax_ref,
        ref_mono,
        ref_entry.sample_rate,
        f"Reference Spectrogram — {Path(ref_entry.source_path).name} "
        f"(Est. {ref_entry.analysis['estimated_bpm']} BPM, {ref_entry.analysis['estimated_key']} {ref_entry.analysis['estimated_scale']}, "
        f"{ref_entry.analysis['loudness']['integrated_lufs']} LUFS)",
    )
    _draw_spec(
        ax_proj,
        proj_mono,
        proj_sr,
        f"Current Project Spectrogram — {project_name}",
    )
    ax_proj.set_xlabel("Time (s)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path.resolve()


class ReferenceStore:
    """In-memory registry for analyzed reference tracks and project comparison."""

    def __init__(self) -> None:
        self._refs: dict[str, ReferenceEntry] = {}

    def register_and_analyze(self, path: str | Path, reference_id: str | None = None) -> dict[str, Any]:
        p = Path(path)
        if not p.exists() or not p.is_file():
            raise ReferenceError("FILE_NOT_FOUND", f"Reference file not found: '{p}'")
        if p.stat().st_size == 0:
            raise ReferenceError("CORRUPT_FILE", f"Reference file is empty (0 bytes): '{p}'")

        ext = p.suffix.lower()
        if ext in _SUPPORTED_MIDI_EXTS:
            audio, sr, midi_meta = _load_midi_reference(p)
            analysis = _analyze_reference_audio(
                audio,
                sr,
                override_bpm=midi_meta["estimated_bpm"],
                override_key=(midi_meta["estimated_key"], midi_meta["estimated_scale"], midi_meta["key_confidence"]),
                beats_per_bar=midi_meta["beats_per_bar"],
            )
            analysis["midi_info"] = {
                "note_count": midi_meta["midi_note_count"],
                "tracks": midi_meta["midi_tracks"],
                "length_bars": midi_meta["length_bars"],
            }
            src_type = "midi"
        elif ext in _SUPPORTED_AUDIO_EXTS:
            audio, sr = _load_audio_reference(p)
            analysis = _analyze_reference_audio(audio, sr)
            src_type = "audio"
        else:
            raise ReferenceError(
                "UNSUPPORTED_FORMAT",
                f"Unsupported reference file extension '{ext}'. Supported: WAV, MIDI (.mid), MP3/FLAC/OGG/M4A.",
            )

        rid = reference_id or f"ref_{uuid.uuid4().hex[:8]}"
        entry = ReferenceEntry(
            id=rid,
            source_path=str(p.resolve()),
            source_type=src_type,
            audio=audio,
            sample_rate=sr,
            analysis=analysis,
        )
        self._refs[rid] = entry
        return {
            "reference_id": rid,
            "source_path": entry.source_path,
            "source_type": src_type,
            "analysis": analysis,
        }

    def get(self, reference_id: str) -> ReferenceEntry:
        if reference_id not in self._refs:
            raise ReferenceError(
                "REFERENCE_NOT_FOUND",
                f"Reference '{reference_id}' not found. Registered references: {sorted(self._refs.keys())}",
            )
        return self._refs[reference_id]

    def list_references(self) -> list[dict[str, Any]]:
        return [
            {
                "reference_id": e.id,
                "source_path": e.source_path,
                "source_type": e.source_type,
                "estimated_bpm": e.analysis["estimated_bpm"],
                "estimated_key": f"{e.analysis['estimated_key']} {e.analysis['estimated_scale']}",
                "integrated_lufs": e.analysis["loudness"]["integrated_lufs"],
            }
            for e in self._refs.values()
        ]

    def compare_with_render(
        self,
        reference_id: str,
        project: Project,
        render_res: RenderResult,
        project_report: dict[str, Any],
        output_dir: str | Path,
        comparison_image_filename: str = "reference_comparison.png",
        save_report_json: str | None = None,
    ) -> dict[str, Any]:
        entry = self.get(reference_id)
        ref_an = entry.analysis

        # Tempo comparison (also check half/double time)
        ref_bpm = float(ref_an["estimated_bpm"])
        proj_bpm = float(project.bpm)
        bpm_diff = round(proj_bpm - ref_bpm, 2)
        tempo_ratio = proj_bpm / max(ref_bpm, 1.0)
        tempo_match = (
            abs(tempo_ratio - 1.0) <= 0.08
            or abs(tempo_ratio - 2.0) <= 0.08
            or abs(tempo_ratio - 0.5) <= 0.08
        )

        # Key comparison (handle enharmonic equivalents via semitone)
        ref_root = NOTE_NAME_TO_SEMITONE.get(ref_an["estimated_key"], -1)
        proj_root = NOTE_NAME_TO_SEMITONE.get(project.key.strip(), -2)
        proj_scale_norm = "minor" if "minor" in project.scale.lower() else ("major" if "major" in project.scale.lower() else project.scale.lower())
        key_match = (ref_root == proj_root) and (ref_an["estimated_scale"] == proj_scale_norm)

        # Loudness & dynamics comparison
        ref_l = ref_an["loudness"]
        proj_l = project_report["loudness"]
        lufs_diff = round(proj_l["integrated_lufs"] - ref_l["integrated_lufs"], 2)
        lra_diff = round(proj_l["lra_lu"] - ref_l["lra_lu"], 2)
        crest_diff = round(proj_l["crest_factor_db"] - ref_l["crest_factor_db"], 2)

        # 7-band energy comparison
        band_diff: dict[str, dict[str, float]] = {}
        suggestions: list[str] = []
        ref_bands = ref_an["frequency_bands_7"]
        proj_bands = project_report["frequency_bands_7"]
        for bname, _, _ in FREQ_BANDS:
            rb = ref_bands[bname]
            pb = proj_bands[bname]
            ddb = round(pb["energy_db"] - rb["energy_db"], 2)
            dpct = round(pb["ratio_pct"] - rb["ratio_pct"], 2)
            band_diff[bname] = {
                "project_db": pb["energy_db"],
                "reference_db": rb["energy_db"],
                "diff_db": ddb,
                "project_pct": pb["ratio_pct"],
                "reference_pct": rb["ratio_pct"],
                "diff_pct": dpct,
            }
            if ddb > 4.0 and pb["ratio_pct"] > 12.0:
                suggestions.append(f"{bname} is {ddb:+.1f} dB heavier than reference; consider gentle EQ cut or lowering tracks in this band.")
            elif ddb < -4.0 and rb["ratio_pct"] > 12.0:
                suggestions.append(f"{bname} is {ddb:+.1f} dB weaker than reference; consider brightening filter/EQ or adding presence.")

        if abs(lufs_diff) > 2.5:
            direction = "louder" if lufs_diff > 0 else "quieter"
            suggestions.append(f"Overall loudness is {abs(lufs_diff):.1f} LU {direction} than reference ({proj_l['integrated_lufs']} vs {ref_l['integrated_lufs']} LUFS).")
        if not tempo_match:
            suggestions.append(f"Tempo differs from reference ({proj_bpm} BPM vs estimated {ref_bpm} BPM).")

        # Energy curve correlation
        ref_curve = [c["lufs"] for c in ref_an.get("energy_curve_by_segment", [])]
        proj_curve = [c["lufs"] for c in project_report.get("energy_curve_by_bar", [])]
        curve_corr = 0.0
        if len(ref_curve) >= 2 and len(proj_curve) >= 2:
            n_pts = max(len(ref_curve), len(proj_curve))
            r_interp = np.interp(np.linspace(0, 1, n_pts), np.linspace(0, 1, len(ref_curve)), ref_curve)
            p_interp = np.interp(np.linspace(0, 1, n_pts), np.linspace(0, 1, len(proj_curve)), proj_curve)
            if float(np.std(r_interp)) > 1e-6 and float(np.std(p_interp)) > 1e-6:
                curve_corr = round(float(np.corrcoef(r_interp, p_interp)[0, 1]), 3)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        img_path = _plot_reference_comparison(
            entry,
            render_res.master_audio,
            render_res.sample_rate,
            project.name,
            out_dir / comparison_image_filename,
        )

        report = {
            "reference_id": entry.id,
            "reference_source": entry.source_path,
            "reference_type": entry.source_type,
            "project_id": project.id,
            "tempo_comparison": {
                "project_bpm": proj_bpm,
                "reference_bpm": ref_bpm,
                "diff_bpm": bpm_diff,
                "match": tempo_match,
            },
            "key_comparison": {
                "project_key": f"{project.key} {project.scale}",
                "reference_key": f"{ref_an['estimated_key']} {ref_an['estimated_scale']}",
                "match": key_match,
            },
            "loudness_comparison": {
                "project_lufs": proj_l["integrated_lufs"],
                "reference_lufs": ref_l["integrated_lufs"],
                "diff_lufs": lufs_diff,
                "project_lra_lu": proj_l["lra_lu"],
                "reference_lra_lu": ref_l["lra_lu"],
                "diff_lra_lu": lra_diff,
                "project_crest_db": proj_l["crest_factor_db"],
                "reference_crest_db": ref_l["crest_factor_db"],
                "diff_crest_db": crest_diff,
            },
            "band_energy_diff_db": band_diff,
            "energy_curve_correlation": curve_corr,
            "actionable_suggestions": suggestions,
            "comparison_image_path": str(img_path),
        }

        report_path: str | None = None
        if save_report_json:
            rp = Path(save_report_json)
            if not rp.is_absolute():
                rp = out_dir / rp
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            report_path = str(rp.resolve())

        return {
            "comparison_image_path": str(img_path),
            "report_json_path": report_path,
            "report": report,
        }
