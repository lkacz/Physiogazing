"""Tests for Phase 6 — Autonomy Memory (Layer A–E)."""

import pytest

from nova_services.autonomy_memory import (
    AutonomyMemoryStore,
    JournalEntry,
    MemoryEntry,
    RunJournal,
    clear_autonomy_memory,
    get_autonomy_memory_dir,
    _relevance_score,
    _safe_filename,
    _tokenize,
)


@pytest.fixture
def tmp_base(tmp_path):
    """Provide a temporary base directory for memory store."""
    return tmp_path


@pytest.fixture
def store(tmp_base):
    """Provide a fresh AutonomyMemoryStore."""
    return AutonomyMemoryStore(tmp_base)


# ── Directory structure ──────────────────────────────────────────────


class TestDirectoryStructure:
    def test_directories_created_on_init(self, store, tmp_base):
        auto_dir = tmp_base / ".physiogazing-autonomy"
        assert auto_dir.is_dir()
        assert (auto_dir / "runs").is_dir()
        assert (auto_dir / "studies").is_dir()

    def test_idempotent_init(self, tmp_base):
        AutonomyMemoryStore(tmp_base)
        s2 = AutonomyMemoryStore(tmp_base)
        assert s2.autonomy_dir.is_dir()

    def test_get_autonomy_memory_dir(self, tmp_base):
        assert get_autonomy_memory_dir(tmp_base) == tmp_base / ".physiogazing-autonomy"

    def test_clear_autonomy_memory_deletes_only_store(self, store, tmp_base):
        store.load_core_memory()
        store.save_durable_entry(
            MemoryEntry(key="k1", content="lesson", layer="durable")
        )
        journal = store.create_journal(study_name="Study")
        store.append_journal_entry(journal, "lesson", "Use conservative starts")
        store.save_study_entry(
            "Study",
            MemoryEntry(key="study_k", content="study lesson", layer="study"),
        )
        store.save_repository_entry(
            MemoryEntry(key="repo_k", content="repo lesson", layer="repository")
        )
        outside = tmp_base / "study.nova-study"
        outside.write_text("keep", encoding="utf-8")

        result = clear_autonomy_memory(tmp_base)

        assert result["errors"] == []
        assert result["missing"] is False
        assert ".physiogazing-autonomy" in result["deleted"]
        assert not (tmp_base / ".physiogazing-autonomy").exists()
        assert outside.exists()

    def test_clear_autonomy_memory_missing_is_noop(self, tmp_path):
        result = clear_autonomy_memory(tmp_path)
        assert result["deleted"] == []
        assert result["errors"] == []
        assert result["missing"] is True


# ── Layer A: Core Identity ───────────────────────────────────────────


class TestCoreMemory:
    def test_default_core_memory_created(self, store):
        content = store.load_core_memory()
        assert "Operating Policy" in content
        assert "Scientific Posture" in content

    def test_load_returns_same_content(self, store):
        first = store.load_core_memory()
        second = store.load_core_memory()
        assert first == second

    def test_save_and_reload(self, store):
        store.save_core_memory("Custom policy text.")
        untrusted = store.load_core_memory()
        assert "Custom policy text." not in untrusted
        assert "custom CORE_MEMORY.md exists" in untrusted
        assert store.load_core_memory(trust_custom=True) == "Custom policy text."

    def test_save_overwrites(self, store):
        store.save_core_memory("Version 1")
        store.save_core_memory("Version 2")
        assert store.load_core_memory(trust_custom=True) == "Version 2"


# ── Layer B: Durable Long-Term ───────────────────────────────────────


class TestDurableMemory:
    def test_empty_initially(self, store):
        assert store.load_durable_index() == []

    def test_save_and_load(self, store):
        entry = MemoryEntry(
            key="test_key",
            content="Test durable memory.",
            layer="durable",
            tags=["test"],
        )
        store.save_durable_entry(entry)
        loaded = store.load_durable_index()
        assert len(loaded) == 1
        assert loaded[0].key == "test_key"
        assert loaded[0].content == "Test durable memory."
        assert loaded[0].layer == "durable"
        assert loaded[0].created_at != ""

    def test_update_existing_entry(self, store):
        entry = MemoryEntry(key="k1", content="v1", layer="durable")
        store.save_durable_entry(entry)
        entry2 = MemoryEntry(key="k1", content="v2", layer="durable")
        store.save_durable_entry(entry2)
        loaded = store.load_durable_index()
        assert len(loaded) == 1
        assert loaded[0].content == "v2"

    def test_multiple_entries(self, store):
        for i in range(5):
            store.save_durable_entry(
                MemoryEntry(key=f"key_{i}", content=f"val_{i}", layer="durable")
            )
        loaded = store.load_durable_index()
        assert len(loaded) == 5

    def test_remove_entry(self, store):
        store.save_durable_entry(
            MemoryEntry(key="del_me", content="gone", layer="durable")
        )
        assert store.remove_durable_entry("del_me") is True
        assert len(store.load_durable_index()) == 0

    def test_remove_nonexistent_returns_false(self, store):
        assert store.remove_durable_entry("nope") is False


# ── Layer C: Session Journal ─────────────────────────────────────────


class TestJournal:
    def test_create_journal(self, store):
        j = store.create_journal(study_name="My Study", autonomy_profile="yolo")
        assert j.run_id != ""
        assert j.started_at != ""
        assert j.study_name == "My Study"
        assert j.autonomy_profile == "yolo"

    def test_append_and_reload(self, store):
        j = store.create_journal()
        store.append_journal_entry(j, "observation", "Detected high burden")
        store.append_journal_entry(j, "decision", "Lowered threshold to 5.0")

        loaded = store.load_journal(j.run_id)
        assert loaded is not None
        assert len(loaded.entries) == 2
        assert loaded.entries[0].event_type == "observation"
        assert loaded.entries[1].event_type == "decision"

    def test_finalize_journal(self, store):
        j = store.create_journal()
        store.finalize_journal(
            j, "success",
            lessons=["Lower threshold works for noisy data"],
            uncertainties=["Unclear if IBI method is optimal"],
        )
        loaded = store.load_journal(j.run_id)
        assert loaded.outcome == "success"
        assert loaded.finished_at != ""
        assert "Lower threshold" in loaded.lessons_learned[0]

    def test_list_journals(self, store):
        j1 = store.create_journal()
        # Force different run_id by modifying the second journal's ID
        import time
        time.sleep(0.01)
        j2 = store.create_journal()
        if j2.run_id == j1.run_id:
            # Same second — manually rename
            j2.run_id = j1.run_id + "_2"
            store._save_journal(j2)
        ids = store.list_journals()
        assert len(ids) >= 2

    def test_load_nonexistent_returns_none(self, store):
        assert store.load_journal("nonexistent") is None

    def test_journal_entry_trimming(self, store):
        """Journal entries are trimmed when exceeding max."""
        j = store.create_journal()
        for i in range(600):
            j.entries.append(JournalEntry(
                timestamp=f"t_{i}", event_type="observation",
                content=f"Entry {i}",
            ))
        store.append_journal_entry(j, "observation", "Final entry")
        # Should have been trimmed to 80% of max
        assert len(j.entries) <= 501  # 400 (80% of 500) + 1


# ── Layer D: Study-Specific ──────────────────────────────────────────


class TestStudyMemory:
    def test_empty_initially(self, store):
        assert store.load_study_memory("study_1") == []

    def test_save_and_load(self, store):
        entry = MemoryEntry(
            key="parser_choice",
            content="Use finapres_csv for this study",
            layer="study",
            tags=["parser"],
        )
        store.save_study_entry("study_1", entry)
        loaded = store.load_study_memory("study_1")
        assert len(loaded) == 1
        assert loaded[0].key == "parser_choice"

    def test_separate_studies_isolated(self, store):
        store.save_study_entry("study_A", MemoryEntry(
            key="k1", content="A data", layer="study",
        ))
        store.save_study_entry("study_B", MemoryEntry(
            key="k1", content="B data", layer="study",
        ))
        a = store.load_study_memory("study_A")
        b = store.load_study_memory("study_B")
        assert a[0].content == "A data"
        assert b[0].content == "B data"


# ── Layer E: Repository ──────────────────────────────────────────────


class TestRepositoryMemory:
    def test_empty_initially(self, store):
        assert store.load_repository_memory() == []

    def test_save_and_load(self, store):
        entry = MemoryEntry(
            key="lesson_1",
            content="Hampel works poorly on short signals",
            layer="repository",
            tags=["detection", "lesson"],
        )
        store.save_repository_entry(entry)
        loaded = store.load_repository_memory()
        assert len(loaded) == 1
        assert loaded[0].content == "Hampel works poorly on short signals"


# ── Search / Retrieval ───────────────────────────────────────────────


class TestSearch:
    def test_search_durable(self, store):
        store.save_durable_entry(MemoryEntry(
            key="ibi_strategy", content="IBI threshold 5.0 works well",
            layer="durable", tags=["ibi", "threshold"],
        ))
        store.save_durable_entry(MemoryEntry(
            key="sbp_strategy", content="SBP uses zscore method",
            layer="durable", tags=["sbp"],
        ))
        results = store.search("IBI threshold")
        assert len(results) >= 1
        assert results[0].key == "ibi_strategy"

    def test_search_empty_query(self, store):
        assert store.search("") == []

    def test_search_with_tag_filter(self, store):
        store.save_durable_entry(MemoryEntry(
            key="a", content="alpha beta", layer="durable", tags=["good"],
        ))
        store.save_durable_entry(MemoryEntry(
            key="b", content="alpha gamma", layer="durable", tags=["bad"],
        ))
        results = store.search("alpha", tags=["good"])
        assert len(results) == 1
        assert results[0].key == "a"

    def test_search_max_results(self, store):
        for i in range(10):
            store.save_durable_entry(MemoryEntry(
                key=f"entry_{i}", content=f"test content {i}",
                layer="durable",
            ))
        results = store.search("test content", max_results=3)
        assert len(results) == 3

    def test_search_across_layers(self, store):
        store.save_durable_entry(MemoryEntry(
            key="d1", content="durable detection lesson",
            layer="durable",
        ))
        store.save_repository_entry(MemoryEntry(
            key="r1", content="repository detection pattern",
            layer="repository",
        ))
        results = store.search("detection")
        assert len(results) == 2

    def test_search_specific_layers(self, store):
        store.save_durable_entry(MemoryEntry(
            key="d1", content="durable detection lesson",
            layer="durable",
        ))
        store.save_repository_entry(MemoryEntry(
            key="r1", content="repository detection pattern",
            layer="repository",
        ))
        results = store.search("detection", layers=["durable"])
        assert len(results) == 1
        assert results[0].layer == "durable"


# ── Promotion / Demotion ─────────────────────────────────────────────


class TestPromotion:
    def test_promote_to_durable(self, store):
        entry = store.promote_to_durable(
            "strategy_1",
            "Use mad with window=30 for noisy HR",
            tags=["hr", "strategy"],
            evidence_refs=["run-1:observation", "run-2:observation"],
            limitations="Observed in two local runs; study-specific.",
        )
        assert entry.evidence_count == 2
        loaded = store.load_durable_index()
        assert len(loaded) == 1

    def test_promote_increments_evidence(self, store):
        store.promote_to_durable(
            "s1",
            "Initial version",
            evidence_refs=["run-1:observation", "run-2:observation"],
            limitations="Observed in two local runs; study-specific.",
        )
        entry = store.promote_to_durable(
            "s1",
            "Updated version",
            evidence_refs=["run-2:observation", "run-3:observation"],
            limitations="Observed in three local runs; not externally validated.",
        )
        assert entry.evidence_count == 3
        assert entry.content == "Updated version"

    def test_promote_to_repository(self, store):
        entry = store.promote_to_repository(
            "global_lesson",
            "Always start with conservative thresholds",
            evidence_refs=["study-1:result", "study-2:result"],
            limitations="Observed locally; generalization remains unvalidated.",
        )
        assert entry.layer == "repository"
        assert entry.evidence_count == 2
        loaded = store.load_repository_memory()
        assert len(loaded) == 1

    def test_demote_creates_known_bad(self, store):
        store.demote_strategy("bad_strategy", "Caused data loss")
        loaded = store.load_durable_index()
        assert len(loaded) == 1
        assert "known_bad" in loaded[0].tags
        assert "KNOWN BAD" in loaded[0].content

    def test_demote_to_study(self, store):
        store.demote_strategy(
            "bad_for_this", "Only fails on this dataset",
            study_identifier="study_X",
        )
        loaded = store.load_study_memory("study_X")
        assert len(loaded) == 1
        assert "known_bad" in loaded[0].tags


# ── Run History ──────────────────────────────────────────────────────


class TestRunHistory:
    def test_get_previous_run_no_history(self, store):
        assert store.get_previous_run_result() is None

    def test_get_previous_run_returns_most_recent(self, store):
        j1 = store.create_journal(study_name="S1")
        store.finalize_journal(j1, "success")
        j2 = store.create_journal(study_name="S1")
        store.finalize_journal(j2, "failed")

        prev = store.get_previous_run_result()
        assert prev is not None
        # Most recent journal
        assert prev.outcome == "failed"

    def test_get_previous_run_with_study_filter(self, store):
        j1 = store.create_journal(study_name="S1")
        store.finalize_journal(j1, "success")
        # Ensure different run_id
        j2_id = j1.run_id + "_other"
        from nova_services.autonomy_memory import RunJournal
        j2 = RunJournal(
            run_id=j2_id,
            started_at=j1.started_at,
            study_name="S2",
            autonomy_profile="",
        )
        store.finalize_journal(j2, "failed")
        store._save_journal(j2)

        prev = store.get_previous_run_result(study_identifier="S1")
        assert prev is not None
        assert prev.study_name == "S1"


# ── Helpers ──────────────────────────────────────────────────────────


class TestHelpers:
    def test_tokenize(self):
        assert _tokenize("IBI threshold 5.0") == ["ibi", "threshold"]

    def test_tokenize_short_words_filtered(self):
        assert _tokenize("a b cd ef") == ["cd", "ef"]

    def test_safe_filename(self):
        result = _safe_filename("My Study / Name (2024)")
        assert "/" not in result
        assert len(result) <= 73  # 60 chars + _ + 12 hex

    def test_safe_filename_long_name(self):
        result = _safe_filename("a" * 200)
        assert len(result) <= 73

    def test_relevance_score_no_match(self):
        entry = MemoryEntry(key="k", content="alpha beta", layer="durable")
        score = _relevance_score(entry, ["gamma"], None)
        assert score == 0.0

    def test_relevance_score_full_match(self):
        entry = MemoryEntry(key="k", content="alpha beta", layer="durable")
        score = _relevance_score(entry, ["alpha", "beta"], None)
        assert score > 0.0

    def test_relevance_score_tag_filter_excludes(self):
        entry = MemoryEntry(
            key="k", content="alpha", layer="durable", tags=["wrong"],
        )
        score = _relevance_score(entry, ["alpha"], ["required_tag"])
        assert score == 0.0


# ── Serialization roundtrip ──────────────────────────────────────────


class TestSerialization:
    def test_memory_entry_roundtrip(self):
        entry = MemoryEntry(
            key="test", content="data", layer="durable",
            tags=["a", "b"], evidence_count=3,
        )
        d = entry.to_dict()
        restored = MemoryEntry.from_dict(d)
        assert restored.key == entry.key
        assert restored.tags == entry.tags
        assert restored.evidence_count == 3

    def test_journal_roundtrip(self):
        j = RunJournal(
            run_id="20260405T120000Z",
            started_at="2026-04-05T12:00:00Z",
            study_name="Test",
            outcome="success",
            entries=[
                JournalEntry(
                    timestamp="2026-04-05T12:00:01Z",
                    event_type="observation",
                    content="Initial state",
                ),
            ],
            lessons_learned=["lesson 1"],
        )
        d = j.to_dict()
        restored = RunJournal.from_dict(d)
        assert restored.run_id == j.run_id
        assert len(restored.entries) == 1
        assert restored.lessons_learned == ["lesson 1"]
