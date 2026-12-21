"""Shared application identity used in UI, packaging, and export metadata."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
import re


APP_NAME = "Physiogazing"
APP_ORGANIZATION = "Physiogazing Research"
APP_REPOSITORY_URL = "https://github.com/lkacz/Physiogazing"
APP_PUBLIC_SITE_URL = ""
APP_PUBLIC_CODE_URL = ""
APP_PRIVACY_URL = f"{APP_REPOSITORY_URL}#privacy"
APP_SUPPORT_URL = f"{APP_REPOSITORY_URL}#readme"
APP_FEEDBACK_URL = APP_SUPPORT_URL
APP_RELEASE_STAGE = "Research Preview"
APP_WINDOW_TITLE = f"{APP_NAME} - {APP_RELEASE_STAGE}"
APP_RESEARCH_PREVIEW_SHORT_NOTICE = (
    "Research Preview: released to collect user feedback; outputs require "
    "independent validation."
)
APP_RESEARCH_PREVIEW_NOTICE = (
    "Physiogazing is a research preview. Independently validate its workflows "
    "and results before research use. Do not use it for clinical diagnosis."
)


def profile_directory() -> Path:
    """Keep local state separate even when both desktop apps are installed."""
    return Path.home() / ".physiogazing"


def _version_from_pyproject() -> str:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return "0.0.0"
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    return match.group(1) if match else "0.0.0"


def get_app_version() -> str:
    """Return the installed package version with a source-tree fallback."""

    try:
        return metadata.version("physiogazing")
    except metadata.PackageNotFoundError:
        return _version_from_pyproject()


APP_VERSION = get_app_version()
