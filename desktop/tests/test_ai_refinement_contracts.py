from __future__ import annotations

import hashlib
import json

import pytest


def test_description_overlay_changes_only_description(tmp_path) -> None:
    from nova_services.ai_tool_overrides import (
        apply_tool_description_overrides,
        description_sha256,
        write_tool_description_override,
    )

    path = tmp_path / "overrides.json"
    original = [{
        "name": "observe_state",
        "description": "Observe the current deterministic workflow state.",
        "input_schema": {"type": "object", "properties": {}},
        "meta": {"confirmation_required": True},
    }]
    proposed = (
        "Observe the current deterministic workflow state. Use this after "
        "a processing action to decide which validated stage comes next."
    )
    write_tool_description_override(
        tool_scope="autonomy",
        tool_name="observe_state",
        built_in_description=original[0]["description"],
        proposed_description=proposed,
        expected_base_sha256=description_sha256(original[0]["description"]),
        path=path,
    )

    applied = apply_tool_description_overrides(
        original,
        tool_scope="autonomy",
        path=path,
    )

    assert applied[0]["description"] == proposed
    assert applied[0]["input_schema"] == original[0]["input_schema"]
    assert applied[0]["meta"] == original[0]["meta"]
    assert original[0]["description"] != proposed


def test_stale_description_overlay_is_rejected(tmp_path) -> None:
    from nova_services.ai_tool_overrides import (
        ToolOverrideError,
        apply_tool_description_overrides,
    )

    path = tmp_path / "overrides.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "updated_at": "2026-07-18T00:00:00Z",
        "overrides": [{
            "tool_scope": "autonomy",
            "tool_name": "observe_state",
            "base_description_sha256": hashlib.sha256(b"old").hexdigest(),
            "description": "Observe state with a concrete workflow usage example.",
        }],
    }), encoding="utf-8")

    with pytest.raises(ToolOverrideError, match="stale description override"):
        apply_tool_description_overrides(
            [{
                "name": "observe_state",
                "description": "A changed built-in description with enough text.",
            }],
            tool_scope="autonomy",
            path=path,
        )


def test_rejected_chat_overlay_is_reportable_to_the_user(tmp_path, monkeypatch) -> None:
    """A discarded manifest must leave a reason the chat UI can surface."""
    from nova_services import ai_chat_tools
    from nova_services import ai_tool_overrides

    path = tmp_path / "overrides.json"
    monkeypatch.setattr(ai_tool_overrides, "TOOL_OVERRIDE_PATH", path)
    path.write_text(json.dumps({
        "schema_version": 1,
        "updated_at": "2026-07-18T00:00:00Z",
        "overrides": [{
            "tool_scope": "chat",
            "tool_name": "set_detection_threshold",
            "base_description_sha256": hashlib.sha256(b"old").hexdigest(),
            "description": (
                "Set the detection threshold after reviewing the burden."
            ),
        }],
    }), encoding="utf-8")

    definitions = ai_chat_tools.get_provider_tool_definitions()

    built_in = {
        tool["name"]: tool.get("description", "")
        for tool in ai_chat_tools.TOOL_DEFINITIONS
    }
    assert all(
        tool.get("description", "") == built_in[tool["name"]]
        for tool in definitions
    )
    reason = ai_chat_tools.consume_tool_override_rejection()
    assert reason is not None and "stale description override" in reason
    assert ai_chat_tools.consume_tool_override_rejection() is None

    path.unlink()
    ai_chat_tools.get_provider_tool_definitions()
    assert ai_chat_tools.consume_tool_override_rejection() is None


def test_accepted_tool_proposal_becomes_runtime_overlay(
    tmp_path,
    monkeypatch,
) -> None:
    from nova_services import self_improve
    from nova_services.ai_tool_overrides import apply_tool_description_overrides
    from nova_services.autonomy_runtime import AUTONOMY_TOOL_DEFINITIONS

    proposals_path = tmp_path / "proposals.json"
    overrides_path = tmp_path / "overrides.json"
    monkeypatch.setattr(self_improve, "_PROPOSALS_PATH", proposals_path)
    monkeypatch.setattr(self_improve, "_TOOL_OVERRIDES_PATH", overrides_path)

    proposals = self_improve._propose_prompt_revisions({
        "issues": [{
            "title": "4/5 core tools never called",
            "detail": "Unused: observe_state",
            "unused_tools": ["observe_state"],
        }],
    })
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal["tool_scope"] == "autonomy"
    assert proposal["tool_name"] == "observe_state"
    assert proposal["current_text"] in proposal["proposed_text"]

    stored = json.loads(self_improve._PROPOSALS_PATH.read_text(encoding="utf-8"))
    stored[0]["status"] = "accepted"
    self_improve._PROPOSALS_PATH.write_text(
        json.dumps(stored), encoding="utf-8"
    )

    assert self_improve._apply_accepted_proposals() == 1
    updated = json.loads(
        self_improve._PROPOSALS_PATH.read_text(encoding="utf-8")
    )
    assert updated[0]["status"] == "applied"

    applied = apply_tool_description_overrides(
        AUTONOMY_TOOL_DEFINITIONS,
        tool_scope="autonomy",
        path=overrides_path,
    )
    observed = next(item for item in applied if item["name"] == "observe_state")
    assert observed["description"] == proposal["proposed_text"]
