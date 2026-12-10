"""Tests for FastMCP server tool exposure, end-to-end tool calls, and structured error handling."""

import json
from pathlib import Path
import pytest

from composing_mcp.server import (
    compose_chord_progression,
    compose_drum_groove,
    export_deliverables,
    mcp,
    notes_edit,
    preset_list,
    project_create,
    project_get_summary,
    render_and_listen,
    track_humanize,
    track_manage,
    track_set_constraints,
)


@pytest.mark.asyncio
async def test_mcp_lists_core_tools():
    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    assert len(tools) >= 8
    for expected in (
        "project_create",
        "track_manage",
        "track_set_constraints",
        "notes_edit",
        "compose_chord_progression",
        "compose_drum_groove",
        "render_and_listen",
        "export_deliverables",
    ):
        assert expected in names


def test_mcp_end_to_end_and_error_guards(tmp_path: Path):
    res_p = preset_list(role="solo")
    assert res_p["ok"] and len(res_p["presets"]) >= 3

    c = project_create(
        name="Server E2E",
        project_id="srv_e2e",
        bpm=88.0,
        key="D",
        scale="minor",
        length_bars=4,
        workspace_dir=str(tmp_path),
        sections=[{"name": "Main", "start_bar": 1, "end_bar": 4}],
    )
    assert c["ok"]

    assert track_manage(action="add", track_id="hp", name="Handpan", preset="handpan", project_id="srv_e2e")["ok"]
    assert track_set_constraints(track_id="hp", instrument_scale="handpan_d_kurd_9", project_id="srv_e2e")["ok"]

    # Reject disallowed note (Eb4) cleanly with structured error
    bad = notes_edit(
        track_id="hp",
        action="add",
        notes=[{"pitch": "Eb4", "bar": 1, "beat": 1.0, "duration_beats": 1.0, "velocity": 85}],
        project_id="srv_e2e",
    )
    assert not bad["ok"]
    assert "error" in bad and bad["error"]["code"] == "NOTES_ERROR"

    # Reject invalid bar/beat
    bad_bar = notes_edit(
        track_id="hp",
        action="add",
        notes=[{"pitch": "D3", "bar": -1, "beat": 1.0, "duration_beats": 1.0}],
        project_id="srv_e2e",
    )
    assert not bad_bar["ok"]

    # Reject missing track
    bad_trk = notes_edit(track_id="nonexistent", action="clear", project_id="srv_e2e")
    assert not bad_trk["ok"]

    # Add valid D Kurd notes
    ok_add = notes_edit(
        track_id="hp",
        action="add",
        notes=[
            {"pitch": "D3", "bar": 1, "beat": 1.0, "duration_beats": 1.0, "velocity": 95},
            {"pitch": "A3", "bar": 1, "beat": 2.0, "duration_beats": 1.0, "velocity": 84},
            {"pitch": "D4", "bar": 1, "beat": 3.0, "duration_beats": 1.0, "velocity": 88},
            {"pitch": "F4", "bar": 1, "beat": 4.0, "duration_beats": 1.0, "velocity": 90},
        ],
        project_id="srv_e2e",
    )
    assert ok_add["ok"]

    # Render & listen
    ear = render_and_listen(
        mode="preview",
        start_bar=1,
        end_bar=4,
        output_dir=str(tmp_path / "out"),
        save_report_json="ear_report.json",
        project_id="srv_e2e",
    )
    assert ear["ok"]
    assert Path(ear["wav_path"]).exists()
    assert Path(ear["report_json_path"]).exists()
    assert ear["report"]["musicality"]["constraint_violations_count"] == 0

    # Export deliverables
    exp = export_deliverables(
        output_dir=str(tmp_path / "export"),
        play_guide_track_id="hp",
        project_id="srv_e2e",
    )
    assert exp["ok"]
    assert Path(exp["artifacts"]["master_wav"]["path"]).exists()
    assert Path(exp["artifacts"]["midi"]["path"]).exists()
    assert Path(exp["artifacts"]["play_guide"]["path"]).exists()
