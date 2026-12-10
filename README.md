<div align="center">

# 🎹 composing-mcp

### Give your agents a studio, instruments, and a pair of ears.

<img src="assets/hero-8bit.gif" width="640" alt="8-bit pixel art animation of an AI composer in a midnight music studio with equalizer and synthesizer">

<sub>8-bit studio banner painted frame by frame through <a href="https://github.com/gogoymh/drawing-mcp"><code>drawing-mcp</code></a> · <a href="https://gogoymh.github.io/composing-mcp/">🎧 listen to composed samples</a></sub>

Tracks, synths, DSP effects, and a hybrid ear — the same tools people compose with.<br>
Write arrangements note by note, listen back with acoustic diagnostics, and export WAV, stems, MIDI, or playing guides.

[![License: MIT](https://img.shields.io/badge/License-MIT-2563eb.svg?style=flat-square)](LICENSE)
[![Python >= 3.11](https://img.shields.io/badge/Python-%E2%89%A5%203.11-16a34a?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Pure Python DSP](https://img.shields.io/badge/Audio%20Engine-100%25%20Python-0d9488?style=flat-square)](pyproject.toml)
[![MCP Tools](https://img.shields.io/badge/MCP-22%20Tools-7c3aed?style=flat-square)](#tools)
[![Presets](https://img.shields.io/badge/Presets-19-ea580c?style=flat-square)](#instruments--dsp)
[![Audio Samples](https://img.shields.io/badge/Listen-Audio%20Samples-e11d48?style=flat-square)](https://gogoymh.github.io/composing-mcp/)

**Works with** Claude · Codex · Antigravity · Grok · Muse · OpenClaw · Hermes — and any MCP client

[Audio Samples](#audio-samples) · [Quick Start](#quick-start) · [Showcase](#showcase) · [Why composing-mcp?](#why-composing-mcp) · [How It Works](#how-it-works) · [Instruments &amp; DSP](#instruments--dsp) · [Tools](#tools) · [License](#license)

</div>

---

## Audio Samples

> [!TIP]
> **🎧 [Open the Interactive Listening Room](https://gogoymh.github.io/composing-mcp/)** to play every track directly in your browser (including the `v1` vs `v2` A/B refinement), or click any **▶ Play** link below to stream the MP4 audio + piano-roll preview right on GitHub.

| Track | Style &amp; Specs | Listen | Files |
|---|---|---|---|
| **Midnight Rain in Kyoto** | 86 BPM · D minor · 16 bars · 6 tracks · -18.77 LUFS | [▶ Play MP4](examples/v1_demo/preview.mp4) · [🎧 Web Player](https://gogoymh.github.io/composing-mcp/) | [24-bit WAV](examples/v1_demo/master.wav) · [MIDI](examples/v1_demo/song.mid) · [Stems](examples/v1_demo/stems/) |
| **D Kurd 9 Handpan Solo** | 78 BPM · D minor · 16 bars · 9-note constrained solo · -13.29 LUFS | [▶ Play MP4](examples/poc/handpan_d_kurd/preview.mp4) · [🎧 Web Player](https://gogoymh.github.io/composing-mcp/) | [24-bit WAV](examples/poc/handpan_d_kurd/master.wav) · [MIDI](examples/poc/handpan_d_kurd/song.mid) · [Play Guide](examples/poc/handpan_d_kurd/play_guide.md) |
| **Rainy Dawn Lo-Fi Sketch (`v2`)** | 82 BPM · F minor · 12 bars · 4 tracks · -18.95 LUFS | [▶ Play MP4](examples/poc/lofi_sketch/preview.mp4) · [🎧 Web Player (v1 vs v2)](https://gogoymh.github.io/composing-mcp/) | [v1 WAV](examples/poc/lofi_sketch/v1_initial.wav) · [v2 WAV](examples/poc/lofi_sketch/v2_refined.wav) · [MIDI](examples/poc/lofi_sketch/song.mid) |

---

## Why composing-mcp?

When people compose music, they don't get a finished track in one take. They sketch a chord progression, build a groove, write a melody, listen back, notice frequency mud or flat sections, and refine the arrangement and mix. `composing-mcp` started from a simple idea: **let an agent use a studio the way a musician does.** Every track, note, synth patch, effect, and mix adjustment is an editable tool call — paired with a hybrid "ear" that renders audio, measures loudness and masking, and plots visual diagnostics so the agent can hear and improve its own work.

| | |
|---|---|
| **🎹 5 Synth Engines &amp; 19 Presets** | Vectorized NumPy/SciPy synthesis — PolyBLEP subtractive, 2-operator FM, Karplus-Strong physical-modeling strings (`pluck`, `acoustic_guitar`, `concert_harp`), modal resonant percussion (`handpan`, `kalimba`, `tongue_drum`, `marimba`), and synthesized drum kits (`lofi`, `pop`, `electronic`). No external DAWs, synth binaries, or SoundFonts required. |
| **👂 Hybrid "Ear" Feedback Loop** | `render_and_listen` renders preview or 44.1 kHz 24-bit master audio alongside a quantitative JSON report (integrated LUFS, LRA, true peak, clipping, stereo phase correlation, 7-band spectrum, track masking warnings, scale/constraint checks, melody contour, section contrast) and 4 dark-mode PNG charts. |
| **🎛️ Studio DSP, Automation &amp; Mastering** | Per-track parametric EQ, compressor, sidechain ducking, saturation, stereo chorus, tempo-synced stereo delay, and algorithmic reverb — plus master bus glue compression, true-peak limiting, and linear/exponential timeline automation curves. |
| **🎼 Arrangement &amp; Motif Craft** | Batch chord progressions (`close`, `spread`, `drop2`), drum groove templates, arpeggios, motif variations (`ending_change`, `octave_shift`, `rhythmic_variation`, `invert`, `embellish`), multi-track section duplication with drum fills and melody turnarounds, deterministic humanization, undo/redo, and named snapshots. |
| **🪘 Physical Playability &amp; Custom Scales** | Constrain any track to real-world restricted instruments (`handpan_d_kurd_9`, `handpan_d_kurd_10`, `kalimba_c_17`) or custom allowed notes with `reject`/`snap`/`warn` modes, maximum simultaneous strikes, minimum strike intervals, and exported Markdown playing guides. |
| **🎯 Reference Track Analysis &amp; Matching** | Register any local audio or MIDI reference to extract estimated BPM, key, loudness, and 7-band spectral profile, then run `reference_compare` for a quantitative diff and overlaid spectrum + stacked spectrogram PNG. |
| **📦 Ready-to-Use Deliverables** | Export 44.1 kHz 24-bit master WAV, per-track stems WAV, Standard MIDI (`.mid`), and Markdown playing guides in a single call. |
| **🔌 Works With Any MCP Client** | Plug into Claude, Codex, Antigravity, Grok, Muse, OpenClaw, Hermes, Cursor, or any other Model Context Protocol host over `stdio`. |

---

## Quick start

```bash
git clone https://github.com/gogoymh/composing-mcp.git
cd composing-mcp
uv sync
```

### Claude Code · Codex

```bash
claude mcp add composing -- uv --directory /path/to/composing-mcp run composing-mcp
codex mcp add composing -- uv --directory /path/to/composing-mcp run composing-mcp
```

### Antigravity · Grok · Muse · OpenClaw · Hermes · any MCP client

Add the server to your agent's MCP config:

```json
{
  "mcpServers": {
    "composing": {
      "command": "uv",
      "args": ["--directory", "/path/to/composing-mcp", "run", "composing-mcp"]
    }
  }
}
```

> [!TIP]
> **Try your first prompt:**
> *"Compose a 16-bar warm lo-fi instrumental in D minor at 86 BPM with drums, bass, acoustic guitar, harp, string pad, and tape lead. Render and inspect the ear report to fix any masking or clipping, then export master WAV, stems, and MIDI."*

---

## Showcase

Every piece below was **composed, rendered, analyzed, and exported directly through `composing-mcp` tool calls** — 100% pure Python synthesis and DSP with zero external audio samples.

### 1. Multitrack Arrangement &amp; Hybrid-Ear Diagnostics (`examples/v1_demo`)

<p align="center"><a href="examples/v1_demo/preview.mp4"><img src="examples/v1_demo/piano_roll.png" width="760" alt="16-bar multitrack piano roll — click to play audio preview"></a><br><sub>Click the piano roll to <a href="examples/v1_demo/preview.mp4"><b>▶ play MP4 audio preview</b></a> · or open in the <a href="https://gogoymh.github.io/composing-mcp/"><b>🎧 Web Player</b></a></sub></p>

| Stereo Waveform &amp; Log Spectrogram | Track Frequency Collision Map |
|:---:|:---:|
| <a href="examples/v1_demo/spectrogram.png"><img src="examples/v1_demo/spectrogram.png" width="420" alt="Stereo waveform and log spectrogram of Midnight Rain in Kyoto"></a> | <a href="examples/v1_demo/frequency_collision.png"><img src="examples/v1_demo/frequency_collision.png" width="420" alt="7-band track frequency collision heatmap"></a> |

| Energy &amp; Dynamics Curve | Reference Spectrum Comparison |
|:---:|:---:|
| <a href="examples/v1_demo/energy_curve.png"><img src="examples/v1_demo/energy_curve.png" width="420" alt="Bar-by-bar LUFS and RMS energy curve across Intro, Verse, Chorus, and Outro"></a> | <a href="examples/v1_demo/reference_comparison.png"><img src="examples/v1_demo/reference_comparison.png" width="420" alt="Overlay spectrum and stacked spectrograms comparing project against a reference track"></a> |

<p align="center"><sub>86 BPM · D minor · 16 bars (Intro / Verse / Chorus / Outro) · 6 tracks (<code>lofi_drums</code>, <code>synth_bass</code>, <code>acoustic_guitar</code>, <code>concert_harp</code>, <code>string_pad</code>, <code>mellow_lead</code>) · -18.77 LUFS · -3.12 dBTP · 0 clipped samples<br><a href="examples/v1_demo/preview.mp4">▶ preview.mp4</a> · <a href="examples/v1_demo/master.wav">master.wav</a> · <a href="examples/v1_demo/song.mid">song.mid</a> · <a href="examples/v1_demo/stems/">stems/</a> · <a href="examples/v1_demo/ear_report.json">ear_report.json</a> · <a href="examples/v1_demo/reference_comparison.json">reference_comparison.json</a></sub></p>

### 2. Restricted-Scale Solo &amp; Playing Guide (`examples/poc/handpan_d_kurd`)

| D Kurd 9 Handpan Piano Roll (click to play) | Stereo Waveform &amp; Spectrogram |
|:---:|:---:|
| <a href="examples/poc/handpan_d_kurd/preview.mp4"><img src="examples/poc/handpan_d_kurd/piano_roll.png" width="420" alt="Piano roll constrained to the 9 notes of a D Kurd handpan — click to play"></a> | <a href="examples/poc/handpan_d_kurd/spectrogram_waveform.png"><img src="examples/poc/handpan_d_kurd/spectrogram_waveform.png" width="420" alt="Spectrogram of synthesized resonant steel handpan solo"></a> |

<p align="center"><sub>78 BPM · D minor · 16 bars · <code>handpan_d_kurd_9</code> (9 allowed notes: D3, A3, Bb3, C4, D4, E4, F4, G4, A4 · max 2 simultaneous strikes · 0 constraint violations) · -13.29 LUFS · -1.00 dBTP · 0 clipped samples<br><a href="examples/poc/handpan_d_kurd/preview.mp4">▶ preview.mp4</a> · <a href="examples/poc/handpan_d_kurd/master.wav">master.wav</a> · <a href="examples/poc/handpan_d_kurd/song.mid">song.mid</a> · <a href="examples/poc/handpan_d_kurd/play_guide.md">play_guide.md</a> · <a href="examples/poc/handpan_d_kurd/ear_report.json">ear_report.json</a></sub></p>

### 3. Iterative Listen-and-Refine Pass (`examples/poc/lofi_sketch`)

Using `render_and_listen` and `compare_ear_reports`, the agent diagnosed frequency collisions and repetitive loops in `v1`, then refined the arrangement, EQ, and gain staging in `v2`:

| Metric | `v1` Initial | `v2` Refined |
|---|---|---|
| Integrated Loudness | -13.64 LUFS | -18.95 LUFS |
| True Peak | -0.90 dBTP | -2.66 dBTP |
| Clipped Samples | 0 | 0 |
| Frequency Masking Warnings | 5 | 1 |
| Repetition Warnings | 1 | 0 |
| Total Warnings | 8 | 1 |

<p align="center"><sub>82 BPM · F minor · 12 bars · 4 tracks (<code>lofi_drums</code>, <code>synth_bass</code>, <code>electric_piano</code>, <code>mellow_lead</code>)<br><a href="examples/poc/lofi_sketch/preview.mp4">▶ preview.mp4</a> · <a href="https://gogoymh.github.io/composing-mcp/">🎧 A/B compare v1 vs v2</a> · <a href="examples/poc/lofi_sketch/v1_initial.wav">v1_initial.wav</a> → <a href="examples/poc/lofi_sketch/v2_refined.wav">v2_refined.wav</a> · <a href="examples/poc/lofi_sketch/song.mid">song.mid</a> · <a href="examples/poc/lofi_sketch/piano_roll.png">piano_roll.png</a> · <a href="examples/poc/lofi_sketch/frequency_collision.png">frequency_collision.png</a></sub></p>

---

## How it works

```mermaid
flowchart LR
    U["You (Prompt / Reference)"] --> A["AI Agent"]
    A -- "Compose (tracks, chords, grooves, motifs, constraints)" --> S["composing-mcp Studio"]
    S -- "Pure Python Synth & DSP Render" --> E["Hybrid Ear (WAV + JSON + 4 PNGs)"]
    E -- "LUFS, masking, contour, reference diff" --> A
    S -- "24-bit WAV · Stems · MIDI · Play Guide" --> O["Finished Track"]
```

1. **Set the stage.** Create a project with tempo, time signature, key/scale, length, and section markers (`project_create`), and optionally register a reference track (`reference_register_and_analyze`).
2. **Compose in layers.** Add tracks from 19 built-in presets (`track_manage`), lock physical instrument scales if needed (`track_set_constraints`), and build chords, drum grooves, arpeggios, melodies, and motif/section variations.
3. **Shape sound &amp; movement.** Fine-tune synth patches (`synth_tune_patch`), chain insert DSP effects, and draw parameter automation curves (`track_set_automation`) plus deterministic swing and timing humanization (`track_humanize`).
4. **Listen &amp; diagnose.** Call `render_and_listen` to render audio, inspect quantitative acoustic &amp; musicality metrics, and view the piano roll, spectrogram, frequency collision heatmap, and energy curve.
5. **Compare &amp; refine.** Diff iterations with `compare_ear_reports` or match a target spectrum with `reference_compare`, backed by full `undo`/`redo` and named checkpoint snapshots.
6. **Export deliverables.** Write 44.1 kHz 24-bit master WAV, per-track stems WAV, Standard MIDI (`.mid`), and Markdown playing guides via `export_deliverables`.

---

## Instruments &amp; DSP

### Built-in Presets (19)

| Family | Engine | Presets |
|---|---|---|
| **Chords &amp; Keys** | FM / Physical Pluck | `electric_piano` · `acoustic_guitar` |
| **Bass** | PolyBLEP Subtractive | `sub_bass` · `synth_bass` |
| **Melody &amp; Pluck** | Subtractive / FM / Pluck | `mellow_lead` · `bright_lead` · `pluck` · `concert_harp` · `fm_bell` · `synth_pluck` |
| **Pads** | PolyBLEP Unison | `warm_pad` · `string_pad` |
| **Resonant &amp; Solo** | Modal Synthesis | `handpan` · `kalimba` · `tongue_drum` · `marimba` |
| **Drums** | Drum Synth | `lofi_drums` · `pop_drums` · `electronic_drums` |

### DSP Effects, Master Bus &amp; Automation

- **Per-track insert effects (7):** `eq` (multi-band biquad: highpass, lowpass, peaking, lowshelf, highshelf) · `compressor` · `sidechain` · `saturation` · `chorus` · `delay` (tempo-synced stereo) · `reverb` (FDN/Schroeder)
- **Master bus:** Glue compressor + true-peak limiter with gain-reduction telemetry
- **Automation parameters (9):** `volume_db` · `pan` · `filter_cutoff` · `filter_resonance` · `reverb_wet` · `delay_wet` · `chorus_wet` · `saturation_mix` · `effect_mix` (`linear` or `exponential` interpolation)
- **Built-in restricted instrument scales:** `handpan_d_kurd_9` · `handpan_d_kurd_10` · `kalimba_c_17` (or any custom `allowed_notes` list)

---

## Tools

22 focused MCP tools covering project state, sound design, composition, hybrid-ear analysis, reference matching, and export.

| Category | Tools |
|---|---|
| **Project &amp; History** | `preset_list` · `project_create` · `project_get_summary` · `project_update_timeline` · `project_history_and_storage` |
| **Tracks, Synth &amp; Automation** | `track_manage` · `synth_tune_patch` · `track_set_automation` · `track_set_constraints` |
| **Composition &amp; Arrangement** | `notes_edit` · `compose_chord_progression` · `compose_drum_groove` · `compose_arpeggio` · `compose_motif_variation` · `compose_section_duplicate_and_vary` · `track_humanize` |
| **Hybrid Ear &amp; Reference** | `render_and_listen` · `compare_ear_reports` · `reference_register_and_analyze` · `reference_list` · `reference_compare` |
| **Export** | `export_deliverables` |

<details>
<summary><b>📖 Full 22-tool reference</b></summary>

<br>

| Tool | What it does |
|---|---|
| `preset_list` | List built-in instrument presets filtered by mood tag or track role, with recommended ranges and descriptions |
| `project_create` | Create and activate a new multitrack project with BPM, time signature, key/scale, bar length, seed, and sections |
| `project_get_summary` | Return a concise overview of the project's timeline, sections, tracks, effects, constraints, and snapshots |
| `project_update_timeline` | Update BPM (30–260), key/scale, bar length, section markers, or master bus configuration |
| `project_history_and_storage` | Save/load project JSON, `undo`/`redo`, inspect history status, or save/list/restore named snapshots |
| `track_manage` | `add`, `update`, `duplicate`, or `delete` a track — preset, patch overrides, volume, pan, mute/solo, effects, and automations |
| `synth_tune_patch` | Inspect or directly tune oscillator, filter, ADSR, LFO, FM, Karplus-Strong pluck, or resonant percussion parameters and insert DSP |
| `track_set_automation` | Add, update, or clear a `linear` or `exponential` automation curve on a track parameter by beat or bar/beat |
| `track_set_constraints` | Lock a track to a built-in instrument scale or custom `allowed_notes` with `reject`/`snap`/`warn` modes, max simultaneous strikes, and min strike interval |
| `notes_edit` | `add`, `delete`, `clear`, `transpose`, or `copy_bars` on a track while enforcing scale and playability constraints |
| `compose_chord_progression` | Batch-enter chord progressions with `close`/`spread`/`drop2` voicings and rhythmic patterns (`whole`, `half`, `lofi_syncopated`, `arpeggio_up`, `arpeggio_down`) |
| `compose_drum_groove` | Generate a drum groove (`lofi_chill`, `lofi_sparse`, `pop_basic`, `four_on_floor`) across a bar range |
| `compose_arpeggio` | Generate chord arpeggios (`up`, `down`, `up_down`, `down_up`, `broken`, `random`) with subdivision, octave span, and gate control |
| `compose_motif_variation` | Vary a melodic motif across bars (`ending_change`, `octave_shift`, `rhythmic_variation`, `invert`, `embellish`) |
| `compose_section_duplicate_and_vary` | Duplicate a multi-track section with track filtering, octave lifts, velocity shifts, automatic drum fills, and melody ending turnarounds |
| `track_humanize` | Apply deterministic swing, micro-timing jitter, and velocity variation to a track |
| `render_and_listen` | Render preview (16-bit) or master (44.1 kHz 24-bit) WAV, compute acoustic &amp; musicality JSON report, and generate 4 PNG visualizations |
| `compare_ear_reports` | Diff two saved ear report JSON files (`v1` vs `v2`) across loudness, true peak, limiter GR, clipping, masking, repetition, and section contrast |
| `reference_register_and_analyze` | Register and analyze a local audio or `.mid` reference file for estimated BPM, key, loudness, 7-band spectrum, and energy curve |
| `reference_list` | List all registered reference tracks |
| `reference_compare` | Compare the current project against a registered reference, returning a JSON diff and overlaid spectrum + stacked spectrogram PNG |
| `export_deliverables` | Export 44.1 kHz master WAV (16/24-bit), per-track stems WAV, Standard MIDI (`.mid`), and restricted-scale Markdown playing guides |

</details>

---

## Develop &amp; Contributing

```bash
uv sync --extra dev
uv run pytest
```

The server communicates over `stdio` JSON-RPC (`uv run composing-mcp`).

## License

Released under the [MIT License](LICENSE) © 2026 gogoymh.

---

Made by [Goyo Drive](https://goyodrive.com/).

<!-- yuniverse:start -->
<p align="center">
  <a href="https://github.com/gogoymh/yuniverse"><img src="https://raw.githubusercontent.com/gogoymh/yuniverse/main/assets/yuniverse-banner.svg" alt="Part of Yuniverse" width="100%"></a>
</p>
<!-- yuniverse:end -->
