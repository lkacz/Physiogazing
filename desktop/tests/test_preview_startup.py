"""Check the launch buttons, study restoration and offline AI guidance."""
import time
from pathlib import Path

import pytest

from nova_desktop.preview_study import create_example_study
from nova_services.study_service import load_study, save_study


def test_demo_is_an_editable_study_and_reopening_preserves_edits(tmp_path, monkeypatch):
    from nova_desktop import preview_study
    monkeypatch.setattr(preview_study, "profile_directory", lambda: tmp_path)
    first = create_example_study()
    edited = load_study(str(first))
    edited.participants["SYNTHETIC"].sessions["ses01"].recordings[0].notes += " Review saved."
    save_study(edited)
    original = first.read_bytes()
    second = create_example_study()
    assert second.parent != first.parent
    assert first.read_bytes() == original
    study = load_study(str(first))
    recordings = study.participants["SYNTHETIC"].sessions["ses01"].recordings
    assert len(recordings) == 1
    recording = recordings[0]
    assert len(recording.source_paths) == 4
    assert all(Path(file).resolve().is_relative_to(first.parent) for file in recording.source_paths)
    assert "Invented" in recording.notes
    assert recording.notes.endswith("Review saved.")


@pytest.mark.parametrize(("recording_id", "next_number"), [
    ("rec_123abcdeffedcba123456789abcdef12", 2),
    ("rec_0017", 18),
])
def test_recording_id_repair_only_counts_sequential_ids(recording_id, next_number):
    from nova_services.study_model import study_from_dict
    study = study_from_dict({
        "study_name": "Synthetic",
        "next_recording_id": 2,
        "participants": {"SYNTHETIC": {
            "id": "SYNTHETIC",
            "sessions": {"ses01": {
                "label": "ses01",
                "recordings": [{"id": recording_id, "type": "single_file", "format": "edf"}],
            }},
        }},
    })
    assert study.next_recording_id == next_number


def test_workspace_button_opens_empty_study_without_example_or_restore(monkeypatch):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    from nova_desktop.finapres_window import FinapresWindow

    app = QApplication.instance() or QApplication([])
    errors = []
    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, kind, lambda *args: errors.append(args[2]))
    home = FinapresWindow()
    home.show()
    home.workspace_button.click()
    QTest.qWait(20)
    assert not errors
    workspace = home._study_window
    assert workspace and workspace.isVisible() and workspace._study is None
    assert workspace._act_new_study.isEnabled()
    workspace.hide()
    workspace.deleteLater()
    QTest.qWait(20)


def test_start_page_opens_study_and_builds_real_context_offline(monkeypatch, tmp_path):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    from nova_desktop import preview_study
    from nova_desktop.dialogs.llm_guidance_dialog import LLMGuidanceDialog
    from nova_desktop.finapres_window import FinapresWindow
    from nova_services.app_metadata import APP_NAME, APP_ORGANIZATION

    app = QApplication.instance() or QApplication([])
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_ORGANIZATION)
    errors = []

    def record_message(*args, **kwargs):
        errors.append(str(args[2]))
        return QMessageBox.StandardButton.Ok

    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, kind, record_message)
    monkeypatch.setattr(preview_study, "profile_directory", lambda: tmp_path)
    home = FinapresWindow()
    home.show()
    assert home.demo_study_button.isVisible()
    assert home.workspace_button.isVisible()
    assert home.workspace_button.y() < home.demo_study_button.y()
    home.demo_study_button.click()
    deadline = time.monotonic() + 15
    while home._opening_workspace and not errors and time.monotonic() < deadline:
        QTest.qWait(20)
    assert not errors
    workspace = home._study_window
    assert workspace and workspace.isVisible()
    assert len(workspace._state.native_session_signals.signals) == 9
    assert len(workspace._state.segment_defs) == 4
    assert workspace._act_ai_chat.isEnabled()
    for action in (workspace._act_llm_guidance, workspace._act_ai_chat,
                   workspace._act_ai_settings, workspace._act_autonomy):
        assert action in workspace._ai_menu.actions()
    prompts = []

    def inspect(dialog):
        assert not dialog._snapshot_generation_failed
        summary = dialog._context_summary.text()
        assert dialog._snapshot["study"] and "PREPROCESS" in summary
        assert "4 defined" in summary
        assert str(tmp_path) not in summary
        assert dialog._snapshot["study"]["name"].startswith("ST-")
        assert workspace._study.study_name not in dialog._prompt_text
        assert workspace._study.study_name not in summary
        prompts.append(dialog._prompt_text)
        return 0

    monkeypatch.setattr(LLMGuidanceDialog, "exec", inspect)
    workspace._act_llm_guidance.trigger()
    assert len(prompts) == 1 and len(prompts[0]) > 500
    assert "Physiogazing" in prompts[0]
    assert str(tmp_path) not in prompts[0]
    workspace.hide()
    workspace.deleteLater()
    QTest.qWait(20)


@pytest.mark.parametrize(("argv", "expected"), [
    ([], "study"),
    (["--demo"], "study"),
    (["--study-workspace"], "study"),
    (["study.nova-study"], "study"),
    (["--open-study", "study.nova-study"], "study"),
    (["--finapres"], "finapres"),
    (["--finapres-catalog", "index.json"], "finapres"),
    (["session.nova-workspace"], "finapres"),
    (["session"], "finapres"),
    (["a.csv", "b.csv"], "finapres"),
    (["--labchart-catalog", "index.json"], "labchart"),
])
def test_study_startup_keeps_explicit_targets(argv, expected):
    from nova_desktop.main import _parse_args, _startup_target

    args = _parse_args(argv)
    assert _startup_target(args) == expected
    if not argv:
        assert not args.study_workspace and not args.open_study


def test_full_workspace_welcome_and_editable_example(tmp_path, monkeypatch):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel, QMessageBox
    from nova_desktop import preview_study
    from nova_desktop.dialogs.llm_guidance_dialog import LLMGuidanceDialog
    from nova_desktop.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(preview_study, "profile_directory", lambda: tmp_path)
    errors = []
    for kind in ("warning", "critical", "information", "question"):
        monkeypatch.setattr(QMessageBox, kind, lambda *args, **kw: errors.append(args[2]))
    window = MainWindow()
    window.resize(1152, 720)
    window.show()
    page = window._welcome_screen
    assert page.isVisible() and window._study is None
    assert window._act_new_study.isEnabled() and window._act_open_study.isEnabled()
    explore = window._act_explore_patterns
    assert explore in window._ai_menu.actions() and not explore.isEnabled()
    for index, count in [(0, 5), (1, 6), (0, 5)]:
        page._guide_tabs.button(index).click()
        QTest.qWait(20)
        assert page._guide_pages.currentIndex() == index
        title = page.findChild(QLabel, "exploration")
        assert title.isVisible() and title.text() == "AI Physiogazing"
        assert any(explore.text().replace("&", "") in label.text()
                   for label in page.findChildren(QLabel) if label.isVisible())
        assert len(page._guide_pages.currentWidget().findChildren(QLabel, "rowTitle")) == count
        assert page.horizontalScrollBar().maximum() == 0
    page._btn_example.click()
    deadline = time.monotonic() + 15
    while window._active_worker is not None and time.monotonic() < deadline:
        QTest.qWait(20)
    QTest.qWait(30)
    assert not errors and window._study is not None
    assert not page.isVisible() and len(window._state.segment_defs) == 4
    assert window._act_ai_chat.isEnabled()
    assert explore.isEnabled()
    dialogs = []
    monkeypatch.setattr(LLMGuidanceDialog, "exec", lambda dialog: dialogs.append(dialog))
    explore.trigger()
    dialog, = dialogs
    question = dialog._question_edit.toPlainText()
    assert "unexpected patterns" in question and "hypothesis" in question
    assert not dialog._question_edit.isReadOnly() and question in dialog._prompt_text
    assert not dialog._snapshot_generation_failed and dialog._snapshot["study"]["name"].startswith("ST-")
    assert str(tmp_path) not in dialog._prompt_text and window._ai_chat_dialog is None
    window._act_close_study.trigger()
    QTest.qWait(20)
    assert not errors and window._study is None and page.isVisible()
    assert not explore.isEnabled()
    assert page._recent_list.count() > 0
    window.hide()
    window.deleteLater()
    QTest.qWait(20)


def test_reviewer_and_back_leaves_one_editor(monkeypatch):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox
    from nova_desktop.main_window import MainWindow
    from nova_desktop.finapres_window import FinapresWindow

    app = QApplication.instance() or QApplication([])
    errors = []
    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(QMessageBox, kind, lambda *args, **kw: errors.append(args[2]))
    home = MainWindow()
    home.show()
    home._welcome_screen._btn_reviewer.click()
    QTest.qWait(30)
    reviewer = app._physiogazing_window
    assert isinstance(reviewer, FinapresWindow) and reviewer.isVisible()
    reviewer.workspace_button.click()
    QTest.qWait(30)
    returned = app._physiogazing_window
    assert isinstance(returned, MainWindow) and returned._welcome_screen.isVisible()
    assert not errors
    assert [w for w in app.topLevelWidgets()
            if isinstance(w, (MainWindow, FinapresWindow)) and w.isVisible()] == [returned]
    del app._physiogazing_window
    returned.hide()
    returned.deleteLater()
    QTest.qWait(20)


@pytest.mark.parametrize("arg", ["--study-workspace", "--finapres", "unknown.nova-study", "sample.csv"])
def test_demo_cannot_silently_replace_another_open_request(arg):
    from nova_desktop.main import _parse_args
    with pytest.raises(SystemExit):
        _parse_args(["--demo", arg])
