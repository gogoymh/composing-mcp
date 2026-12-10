"""Core Pydantic data models for composing-mcp projects, tracks, notes, synths, and DSP."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


MAX_PROJECT_BARS = 256
MAX_TRACKS = 32
MAX_NOTES_PER_TRACK = 8192


class TimeSignature(BaseModel):
    numerator: int = Field(default=4, ge=1, le=16)
    denominator: int = Field(default=4, ge=1, le=16)

    @field_validator("denominator")
    @classmethod
    def _valid_denom(cls, v: int) -> int:
        if v not in (1, 2, 4, 8, 16):
            raise ValueError("denominator must be one of 1, 2, 4, 8, 16")
        return v

    @property
    def beats_per_bar(self) -> float:
        return self.numerator * (4.0 / self.denominator)


class Section(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    start_bar: int = Field(ge=1, le=MAX_PROJECT_BARS)
    end_bar: int = Field(ge=1, le=MAX_PROJECT_BARS)

    @field_validator("end_bar")
    @classmethod
    def _end_after_start(cls, v: int, info: Any) -> int:
        start = info.data.get("start_bar")
        if start is not None and v < start:
            raise ValueError(f"end_bar ({v}) must be >= start_bar ({start})")
        return v


class PerformanceConstraints(BaseModel):
    allowed_notes: list[int] | None = Field(
        default=None,
        description="Exact allowed MIDI pitches (0-127) for restricted-scale instruments.",
    )
    allowed_note_labels: dict[int, str] | None = Field(
        default=None,
        description="Optional display labels for allowed notes (e.g. {50: 'D', 57: '1', ...}).",
    )
    constraint_mode: Literal["reject", "snap", "warn"] = Field(
        default="reject",
        description="How to handle notes outside allowed_notes when adding notes.",
    )
    max_simultaneous_notes: int | None = Field(
        default=None,
        ge=1,
        le=16,
        description="Maximum simultaneous strikes (e.g., 2 for two-handed handpan).",
    )
    min_strike_interval_beats: float | None = Field(
        default=None,
        gt=0.0,
        le=4.0,
        description="Minimum time in beats between consecutive strikes (excluding simultaneous chords within tolerance).",
    )

    @field_validator("allowed_notes")
    @classmethod
    def _valid_allowed_notes(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        if len(v) == 0:
            raise ValueError("allowed_notes cannot be empty if provided")
        for p in v:
            if not (0 <= p <= 127):
                raise ValueError(f"MIDI pitch {p} in allowed_notes out of range 0..127")
        return sorted(set(v))


class Note(BaseModel):
    id: str = Field(min_length=1)
    pitch: int = Field(ge=0, le=127)
    start_beat: float = Field(ge=0.0, description="0-based beat offset from start of song (bar 1 beat 1 = 0.0)")
    duration_beats: float = Field(gt=0.0, le=64.0)
    velocity: int = Field(default=96, ge=1, le=127)
    pitch_bend: float = Field(default=0.0, ge=-12.0, le=12.0, description="Semitone pitch bend")
    hand: Literal["L", "R", ""] = Field(default="", description="Optional hand assignment for percussion/handpan")


class EnvelopeConfig(BaseModel):
    attack: float = Field(default=0.01, ge=0.0005, le=10.0)
    decay: float = Field(default=0.2, ge=0.001, le=10.0)
    sustain: float = Field(default=0.7, ge=0.0, le=1.0)
    release: float = Field(default=0.25, ge=0.002, le=15.0)


class SynthPatch(BaseModel):
    engine: Literal["subtractive", "fm", "resonant", "pluck", "drum"] = "subtractive"
    waveform: Literal["sine", "saw", "square", "triangle", "noise"] = "saw"
    pulse_width: float = Field(default=0.5, ge=0.05, le=0.95)
    unison: int = Field(default=1, ge=1, le=7)
    detune_cents: float = Field(default=8.0, ge=0.0, le=50.0)
    sub_osc_level: float = Field(default=0.0, ge=0.0, le=1.0)
    noise_level: float = Field(default=0.0, ge=0.0, le=1.0)
    amp_env: EnvelopeConfig = Field(default_factory=EnvelopeConfig)
    filter_type: Literal["lowpass", "highpass", "bandpass", "none"] = "lowpass"
    filter_cutoff: float = Field(default=3200.0, ge=40.0, le=18000.0)
    filter_resonance: float = Field(default=0.7, ge=0.1, le=8.0)
    filter_env_amount: float = Field(default=0.0, ge=-10000.0, le=10000.0)
    filter_env: EnvelopeConfig = Field(
        default_factory=lambda: EnvelopeConfig(attack=0.01, decay=0.25, sustain=0.2, release=0.2)
    )
    velocity_to_filter: float = Field(default=0.35, ge=0.0, le=1.0)
    lfo_rate_hz: float = Field(default=0.0, ge=0.0, le=20.0)
    lfo_depth: float = Field(default=0.0, ge=0.0, le=1.0)
    lfo_target: Literal["pitch", "filter", "amp"] = "pitch"
    # FM parameters
    fm_ratio: float = Field(default=2.0, ge=0.25, le=16.0)
    fm_index: float = Field(default=2.5, ge=0.0, le=20.0)
    fm_env_decay: float = Field(default=0.4, ge=0.01, le=10.0)
    fm_ratio2: float = Field(default=0.0, ge=0.0, le=16.0)
    fm_index2: float = Field(default=0.0, ge=0.0, le=10.0)
    # Resonant percussion parameters (handpan / kalimba / tongue drum)
    resonant_type: Literal["handpan", "kalimba", "tongue_drum", "mallet"] = "handpan"
    brightness: float = Field(default=0.5, ge=0.0, le=1.0)
    decay_time: float = Field(default=2.4, ge=0.1, le=10.0)
    mallet_hardness: float = Field(default=0.35, ge=0.0, le=1.0)
    # Karplus-Strong physical modeling parameters (pluck / guitar / harp)
    pluck_type: Literal["pluck", "guitar", "harp"] = "pluck"
    pluck_position: float = Field(default=0.28, ge=0.05, le=0.5)
    string_damping: float = Field(default=0.45, ge=0.05, le=0.95)
    body_resonance: float = Field(default=0.35, ge=0.0, le=1.0)
    # Drum kit character
    drum_style: Literal["lofi", "pop", "electronic"] = "lofi"
    # Analog drift
    analog_drift: float = Field(default=0.002, ge=0.0, le=0.02)
    gain_db: float = Field(default=0.0, ge=-24.0, le=12.0)


class EffectConfig(BaseModel):
    type: Literal[
        "eq",
        "compressor",
        "sidechain",
        "saturation",
        "chorus",
        "delay",
        "reverb",
    ]
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class AutomationPoint(BaseModel):
    beat: float = Field(ge=0.0)
    value: float


class AutomationCurve(BaseModel):
    parameter: Literal[
        "volume_db",
        "pan",
        "filter_cutoff",
        "filter_resonance",
        "reverb_wet",
        "delay_wet",
        "chorus_wet",
        "saturation_mix",
        "effect_mix",
    ]
    interpolation: Literal["linear", "exponential"] = "linear"
    effect_index: int | None = Field(default=None, ge=0)
    points: list[AutomationPoint] = Field(default_factory=list)


class Track(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=64)
    role: Literal["drums", "bass", "chords", "melody", "pad", "percussion", "fx", "solo"] = "melody"
    preset: str = "electric_piano"
    patch: SynthPatch = Field(default_factory=SynthPatch)
    volume_db: float = Field(default=-3.0, ge=-60.0, le=12.0)
    pan: float = Field(default=0.0, ge=-1.0, le=1.0)
    mute: bool = False
    solo: bool = False
    notes: list[Note] = Field(default_factory=list)
    effects: list[EffectConfig] = Field(default_factory=list)
    automations: list[AutomationCurve] = Field(default_factory=list)
    constraints: PerformanceConstraints | None = None


class MasterBusConfig(BaseModel):
    eq_bands: list[dict[str, Any]] = Field(default_factory=list)
    glue_enabled: bool = True
    glue_threshold_db: float = Field(default=-10.0, ge=-40.0, le=0.0)
    glue_ratio: float = Field(default=2.0, ge=1.0, le=10.0)
    glue_attack_ms: float = Field(default=15.0, ge=1.0, le=100.0)
    glue_release_ms: float = Field(default=120.0, ge=20.0, le=1000.0)
    glue_knee_db: float = Field(default=6.0, ge=0.0, le=18.0)
    glue_makeup_db: float = Field(default=0.0, ge=-6.0, le=12.0)
    limiter_ceiling_dbtp: float = Field(default=-1.0, ge=-6.0, le=-0.1)


class Project(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    bpm: float = Field(default=90.0, ge=30.0, le=260.0)
    time_signature: TimeSignature = Field(default_factory=TimeSignature)
    key: str = Field(default="C")
    scale: str = Field(default="major")
    length_bars: int = Field(default=16, ge=1, le=MAX_PROJECT_BARS)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    sections: list[Section] = Field(default_factory=list)
    tracks: list[Track] = Field(default_factory=list)
    master: MasterBusConfig = Field(default_factory=MasterBusConfig)
    project_constraints: PerformanceConstraints | None = None
    workspace_dir: str = Field(default=".")
