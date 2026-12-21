"""Create an independent, editable example through the normal study handoff."""
from pathlib import Path
import tempfile

from nova_desktop.finapres_handoff import create_finapres_study
from nova_desktop.finapres_session import load_finapres_session
from nova_desktop.preview_demo import create_demo
from nova_services.app_metadata import profile_directory
from nova_services.finapres_processing import is_finapres_measurement
from nova_services.segment_source import SegmentSourceConfig, resolve_source_segments


def example_folder() -> Path:
    base = profile_directory() / "examples"
    base.mkdir(parents=True, exist_ok=True)
    # A new folder protects previous edits and keeps exported source paths valid.
    return Path(tempfile.mkdtemp(prefix="synthetic-", dir=base))


def create_example_study() -> Path:
    folder = example_folder()
    session = load_finapres_session(create_demo(folder / "recording"))
    config = SegmentSourceConfig(source_type="nova_region_markers")
    regions = resolve_source_segments(config, session)
    return create_finapres_study(
        folder / "Synthetic cardiovascular study.nova-study",
        session=session, source_session=session,
        selected_ids=[key for key, s in session.signals.items() if is_finapres_measurement(s)],
        active_signal="basic:reSYS(mmHg)", segments=regions,
        segment_source_config=config, participant_id="SYNTHETIC",
        session_notes=(
            "Invented six-minute recording for training. Inspect systolic pressure "
            "near 49 seconds and 210–216 seconds. Does heart rate show the same "
            "disturbance? Compare the effects of a pressure-only exclusion and "
            "an exclusion applied across signals."
        ),
        block_notes={}, exclusion_regions=[],
    )
