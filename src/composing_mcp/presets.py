"""Built-in instrument presets with mood tags, recommended ranges, and curated synth/DSP defaults."""

from __future__ import annotations

from typing import Any
from .models import EffectConfig, EnvelopeConfig, SynthPatch


PRESET_LIBRARY: dict[str, dict[str, Any]] = {
    "electric_piano": {
        "name": "Warm Electric Piano",
        "role": "chords",
        "tags": ["따뜻한", "부드러운", "로파이", "재즈", "차분한"],
        "recommended_range": ["C3", "C6"],
        "description": "Bell-tinted Rhodes-style FM electric piano with warm low-mid body and gentle chorus.",
        "patch": SynthPatch(
            engine="fm",
            fm_ratio=1.0,
            fm_index=1.8,
            fm_env_decay=0.55,
            fm_ratio2=14.0,
            fm_index2=0.35,
            amp_env=EnvelopeConfig(attack=0.006, decay=1.4, sustain=0.28, release=0.45),
            filter_type="lowpass",
            filter_cutoff=2800.0,
            filter_resonance=0.7,
            velocity_to_filter=0.55,
            lfo_rate_hz=3.2,
            lfo_depth=0.04,
            lfo_target="amp",
            analog_drift=0.0015,
            gain_db=-1.0,
        ),
        "effects": [
            EffectConfig(type="eq", params={"bands": [{"type": "highpass", "freq": 90.0, "q": 0.707}, {"type": "highshelf", "freq": 4500.0, "gain_db": -2.5}]}),
            EffectConfig(type="chorus", params={"rate_hz": 0.6, "depth_ms": 2.5, "mix": 0.22}),
            EffectConfig(type="reverb", params={"decay": 1.6, "damping": 0.55, "mix": 0.2}),
        ],
    },
    "sub_bass": {
        "name": "Deep Sub Bass",
        "role": "bass",
        "tags": ["묵직한", "깊은", "따뜻한", "안정적인"],
        "recommended_range": ["E1", "C3"],
        "description": "Clean sine/triangle hybrid sub bass with subtle second harmonic warmth.",
        "patch": SynthPatch(
            engine="subtractive",
            waveform="triangle",
            unison=1,
            sub_osc_level=0.75,
            amp_env=EnvelopeConfig(attack=0.01, decay=0.25, sustain=0.85, release=0.18),
            filter_type="lowpass",
            filter_cutoff=340.0,
            filter_resonance=0.7,
            velocity_to_filter=0.25,
            analog_drift=0.0005,
            gain_db=0.0,
        ),
        "effects": [
            EffectConfig(type="eq", params={"bands": [{"type": "highpass", "freq": 32.0, "q": 0.707}, {"type": "lowpass", "freq": 280.0, "q": 0.707}]}),
            EffectConfig(type="saturation", params={"drive": 1.3, "mix": 0.2}),
        ],
    },
    "synth_bass": {
        "name": "Warm Analog Synth Bass",
        "role": "bass",
        "tags": ["펀치감 있는", "레트로", "따뜻한", "그루비한"],
        "recommended_range": ["E1", "E3"],
        "description": "PolyBLEP sawtooth bass with snappy lowpass filter envelope and sub layer.",
        "patch": SynthPatch(
            engine="subtractive",
            waveform="saw",
            unison=2,
            detune_cents=6.0,
            sub_osc_level=0.5,
            amp_env=EnvelopeConfig(attack=0.006, decay=0.28, sustain=0.65, release=0.14),
            filter_type="lowpass",
            filter_cutoff=520.0,
            filter_resonance=1.4,
            filter_env_amount=1400.0,
            filter_env=EnvelopeConfig(attack=0.004, decay=0.18, sustain=0.15, release=0.12),
            velocity_to_filter=0.45,
            analog_drift=0.001,
            gain_db=-1.0,
        ),
        "effects": [
            EffectConfig(type="eq", params={"bands": [{"type": "highpass", "freq": 35.0, "q": 0.707}]}),
            EffectConfig(type="compressor", params={"threshold_db": -14.0, "ratio": 3.5, "attack_ms": 8.0, "release_ms": 90.0}),
        ],
    },
    "warm_pad": {
        "name": "Lush Analog Pad",
        "role": "pad",
        "tags": ["몽환적인", "따뜻한", "넓은", "차분한"],
        "recommended_range": ["C3", "G5"],
        "description": "Detuned PolyBLEP saw/triangle pad with slow swell, gentle lowpass, and spacious reverb.",
        "patch": SynthPatch(
            engine="subtractive",
            waveform="saw",
            unison=4,
            detune_cents=14.0,
            amp_env=EnvelopeConfig(attack=0.45, decay=0.8, sustain=0.78, release=1.4),
            filter_type="lowpass",
            filter_cutoff=1550.0,
            filter_resonance=0.8,
            lfo_rate_hz=0.35,
            lfo_depth=0.18,
            lfo_target="filter",
            analog_drift=0.0025,
            gain_db=-4.0,
        ),
        "effects": [
            EffectConfig(type="eq", params={"bands": [{"type": "highpass", "freq": 180.0, "q": 0.707}, {"type": "highshelf", "freq": 4000.0, "gain_db": -3.5}]}),
            EffectConfig(type="chorus", params={"rate_hz": 0.45, "depth_ms": 4.0, "mix": 0.35}),
            EffectConfig(type="reverb", params={"decay": 2.8, "damping": 0.6, "mix": 0.38}),
        ],
    },
    "mellow_lead": {
        "name": "Mellow Tape Lead",
        "role": "melody",
        "tags": ["감성적인", "레트로", "따뜻한", "선명한"],
        "recommended_range": ["C4", "C6"],
        "description": "Expressive triangle/pulse blend lead with subtle vibrato and tempo-synced echo.",
        "patch": SynthPatch(
            engine="subtractive",
            waveform="square",
            pulse_width=0.38,
            unison=2,
            detune_cents=7.0,
            amp_env=EnvelopeConfig(attack=0.015, decay=0.35, sustain=0.68, release=0.32),
            filter_type="lowpass",
            filter_cutoff=2400.0,
            filter_resonance=1.2,
            filter_env_amount=900.0,
            filter_env=EnvelopeConfig(attack=0.01, decay=0.22, sustain=0.3, release=0.2),
            velocity_to_filter=0.5,
            lfo_rate_hz=4.8,
            lfo_depth=0.06,
            lfo_target="pitch",
            analog_drift=0.002,
            gain_db=-2.0,
        ),
        "effects": [
            EffectConfig(type="eq", params={"bands": [{"type": "highpass", "freq": 220.0, "q": 0.707}]}),
            EffectConfig(type="delay", params={"division": 0.75, "feedback": 0.28, "mix": 0.22, "damping": 0.45}),
            EffectConfig(type="reverb", params={"decay": 1.8, "damping": 0.5, "mix": 0.22}),
        ],
    },
    "pluck": {
        "name": "Acoustic Karplus Pluck",
        "role": "melody",
        "tags": ["맑은", "어쿠스틱", "섬세한", "리드미컬한"],
        "recommended_range": ["C3", "E6"],
        "description": "Physical-modeling Karplus-Strong plucked string with natural high-frequency decay.",
        "patch": SynthPatch(
            engine="pluck",
            brightness=0.58,
            decay_time=2.0,
            amp_env=EnvelopeConfig(attack=0.002, decay=0.4, sustain=0.5, release=0.35),
            filter_type="lowpass",
            filter_cutoff=5200.0,
            gain_db=-1.0,
        ),
        "effects": [
            EffectConfig(type="eq", params={"bands": [{"type": "highpass", "freq": 120.0, "q": 0.707}]}),
            EffectConfig(type="reverb", params={"decay": 1.5, "damping": 0.5, "mix": 0.2}),
        ],
    },
    "handpan": {
        "name": "Resonant Steel Handpan",
        "role": "solo",
        "tags": ["몽환적인", "명상적인", "따뜻한", "어쿠스틱", "차분한"],
        "recommended_range": ["D3", "C5"],
        "description": "Modal-synthesis steel handpan with tuned fundamental, octave, and compound-fifth harmonics, soft hand strike, and warm shimmer.",
        "patch": SynthPatch(
            engine="resonant",
            resonant_type="handpan",
            brightness=0.48,
            decay_time=2.8,
            mallet_hardness=0.3,
            amp_env=EnvelopeConfig(attack=0.004, decay=2.6, sustain=0.02, release=0.8),
            filter_type="lowpass",
            filter_cutoff=4600.0,
            velocity_to_filter=0.55,
            analog_drift=0.001,
            gain_db=0.0,
        ),
        "effects": [
            EffectConfig(type="eq", params={"bands": [{"type": "highpass", "freq": 75.0, "q": 0.707}, {"type": "peaking", "freq": 320.0, "gain_db": -1.5, "q": 1.2}]}),
            EffectConfig(type="reverb", params={"decay": 2.3, "damping": 0.52, "mix": 0.26}),
        ],
    },
    "kalimba": {
        "name": "Thumb Piano Kalimba",
        "role": "solo",
        "tags": ["맑은", "아기자기한", "따뜻한", "어쿠스틱"],
        "recommended_range": ["C4", "E6"],
        "description": "Resonant metal-tine kalimba with crisp thumb attack and woody box resonance.",
        "patch": SynthPatch(
            engine="resonant",
            resonant_type="kalimba",
            brightness=0.62,
            decay_time=1.8,
            mallet_hardness=0.5,
            amp_env=EnvelopeConfig(attack=0.002, decay=1.6, sustain=0.01, release=0.45),
            filter_type="lowpass",
            filter_cutoff=5800.0,
            velocity_to_filter=0.45,
            gain_db=0.0,
        ),
        "effects": [
            EffectConfig(type="eq", params={"bands": [{"type": "highpass", "freq": 140.0, "q": 0.707}]}),
            EffectConfig(type="reverb", params={"decay": 1.7, "damping": 0.48, "mix": 0.22}),
        ],
    },
    "tongue_drum": {
        "name": "Steel Tongue Drum",
        "role": "solo",
        "tags": ["명상적인", "부드러운", "따뜻한", "차분한"],
        "recommended_range": ["C3", "C5"],
        "description": "Soft mallet steel tongue drum with pure fundamental and gentle bell-like overtones.",
        "patch": SynthPatch(
            engine="resonant",
            resonant_type="tongue_drum",
            brightness=0.35,
            decay_time=3.1,
            mallet_hardness=0.22,
            amp_env=EnvelopeConfig(attack=0.005, decay=3.0, sustain=0.02, release=0.9),
            filter_type="lowpass",
            filter_cutoff=3600.0,
            velocity_to_filter=0.4,
            gain_db=0.0,
        ),
        "effects": [
            EffectConfig(type="eq", params={"bands": [{"type": "highpass", "freq": 80.0, "q": 0.707}]}),
            EffectConfig(type="reverb", params={"decay": 2.4, "damping": 0.58, "mix": 0.28}),
        ],
    },
    "lofi_drums": {
        "name": "Dusty Lo-Fi Drum Kit",
        "role": "drums",
        "tags": ["로파이", "따뜻한", "레트로", "차분한"],
        "recommended_range": ["C2", "Bb4"],
        "description": "Synthesized warm lo-fi drum kit with soft punchy kick, papery snare, and muted hats.",
        "patch": SynthPatch(
            engine="drum",
            drum_style="lofi",
            gain_db=0.0,
        ),
        "effects": [
            EffectConfig(type="saturation", params={"drive": 1.35, "mix": 0.25}),
            EffectConfig(type="eq", params={"bands": [{"type": "highshelf", "freq": 7500.0, "gain_db": -3.0}]}),
            EffectConfig(type="compressor", params={"threshold_db": -12.0, "ratio": 3.0, "attack_ms": 10.0, "release_ms": 80.0}),
        ],
    },
    "pop_drums": {
        "name": "Clean Pop Drum Kit",
        "role": "drums",
        "tags": ["펀치감 있는", "선명한", "모던", "경쾌한"],
        "recommended_range": ["C2", "Bb4"],
        "description": "Synthesized clean punchy drum kit with tight kick, crisp snare, and shimmering hats.",
        "patch": SynthPatch(
            engine="drum",
            drum_style="pop",
            gain_db=0.0,
        ),
        "effects": [
            EffectConfig(type="compressor", params={"threshold_db": -10.0, "ratio": 3.2, "attack_ms": 8.0, "release_ms": 75.0}),
        ],
    },
    "electronic_drums": {
        "name": "Electronic 808/909 Drum Kit",
        "role": "drums",
        "tags": ["강렬한", "일렉트로닉", "펀치감 있는", "댄스"],
        "recommended_range": ["C2", "Bb4"],
        "description": "Synthesized sub-heavy electronic drum kit with snappy clap and metallic hats.",
        "patch": SynthPatch(
            engine="drum",
            drum_style="electronic",
            gain_db=0.0,
        ),
        "effects": [
            EffectConfig(type="saturation", params={"drive": 1.4, "mix": 0.2}),
            EffectConfig(type="compressor", params={"threshold_db": -10.0, "ratio": 4.0, "attack_ms": 5.0, "release_ms": 70.0}),
        ],
    },
}


def get_preset(name: str) -> dict[str, Any]:
    key = name.strip().lower()
    if key not in PRESET_LIBRARY:
        raise ValueError(f"Unknown preset '{name}'. Available presets: {sorted(PRESET_LIBRARY.keys())}")
    entry = PRESET_LIBRARY[key]
    return {
        "id": key,
        "name": entry["name"],
        "role": entry["role"],
        "tags": list(entry["tags"]),
        "recommended_range": list(entry["recommended_range"]),
        "description": entry["description"],
        "patch": entry["patch"].model_copy(deep=True),
        "effects": [e.model_copy(deep=True) for e in entry["effects"]],
    }


def list_presets(tag: str | None = None, role: str | None = None) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for key, entry in PRESET_LIBRARY.items():
        if tag and tag.strip().lower() not in [t.lower() for t in entry["tags"]]:
            continue
        if role and entry["role"].lower() != role.strip().lower():
            continue
        results.append(
            {
                "id": key,
                "name": entry["name"],
                "role": entry["role"],
                "tags": entry["tags"],
                "recommended_range": entry["recommended_range"],
                "description": entry["description"],
            }
        )
    return results
