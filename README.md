# composing-mcp

A self-contained Model Context Protocol (MCP) server for multitrack instrumental composition, synthesis, DSP mixing, and hybrid-ear audio analysis in Python.

## Features

- **100% Python Audio & DSP Engine**: Vectorized NumPy/SciPy synthesizers (subtractive with PolyBLEP, FM, resonant percussion/plucked, and drum synth) and built-in DSP effects (parametric EQ, compressor, sidechain compressor, saturation, chorus, tempo-synced stereo delay, FDN/Schroeder algorithmic reverb, and true-peak limiter) without external DAWs, synth binaries, or SoundFonts.
- **Composition ("Hands") Tools**: Project, timeline, section, track, and note CRUD, chord progression entry, drum groove templates, humanization, custom scale / allowed-note constraints, and physical instrument playability constraints.
- **Hybrid "Ear" Tools**: PNG visualizations (piano roll, spectrogram & waveform, track frequency collision map, section energy curve), quantitative JSON acoustic & arrangement reports, and section/full WAV rendering.
- **Exports**: Master WAV (44.1 kHz 24-bit), per-track stems WAV, Standard MIDI (`.mid`), and Markdown playing guides for restricted-scale instruments.

## Usage

```bash
uv sync --extra dev
uv run composing-mcp
```
