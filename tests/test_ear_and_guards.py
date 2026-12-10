"""Tests for hybrid 'Ear' analysis, visualizations, and invalid input / clipping guards."""

from pathlib import Path

from composing_mcp.ear import analyze_render, generate_visualizations
from composing_mcp.models import Note, Project, Section, Track
from composing_mcp.presets import get_preset
from composing_mcp.renderer import ProjectRenderer


def test_ear_analysis_and_visualizations(tmp_path: Path):
    ep = get_preset("electric_piano")
    bass = get_preset("sub_bass")

    # Create intentionally repetitive 4 bars to verify repetition detector triggers
    ep_notes = []
    bass_notes = []
    for bar in range(4):
        sb = bar * 4.0
        for idx, p in enumerate((60, 64, 67)):
            ep_notes.append(Note(id=f"e_{bar}_{idx}", pitch=p, start_beat=sb, duration_beats=3.5, velocity=88))
        bass_notes.append(Note(id=f"b_{bar}", pitch=48, start_beat=sb, duration_beats=3.5, velocity=95))

    proj = Project(
        id="ear_test",
        name="Ear Test",
        bpm=90.0,
        key="C",
        scale="major",
        length_bars=4,
        sections=[Section(name="A", start_bar=1, end_bar=2), Section(name="B", start_bar=3, end_bar=4)],
        tracks=[
            Track(id="ep", name="EP", role="chords", preset="electric_piano", patch=ep["patch"], effects=ep["effects"], notes=ep_notes),
            Track(id="bass", name="Bass", role="bass", preset="sub_bass", patch=bass["patch"], effects=bass["effects"], notes=bass_notes),
        ],
        workspace_dir=str(tmp_path),
    )

    renderer = ProjectRenderer()
    res = renderer.render(proj, mode="preview", start_bar=1, end_bar=4)
    report = analyze_render(proj, res)

    assert report["loudness"]["true_peak_dbtp"] <= -0.95
    assert report["clipping"]["clipped_samples"] == 0
    assert len(report["frequency_bands_7"]) == 7
    assert len(report["musicality"]["repetition_warnings"]) >= 1
    assert len(report["musicality"]["section_contrast_warnings"]) >= 1

    charts = generate_visualizations(proj, res, report, tmp_path / "charts")
    assert set(charts.keys()) == {"piano_roll", "spectrogram_waveform", "frequency_collision", "energy_curve"}
    for p in charts.values():
        assert Path(p).exists() and Path(p).stat().st_size > 2000
