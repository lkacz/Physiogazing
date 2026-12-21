"""Locate recording catalogs and read NOVA inventories without opening workspaces."""

import json
from dataclasses import dataclass
from pathlib import Path

GROUPS = {
    "01_Sesje": "Główne",
    "02_Kontrola": "Do kontroli",
    "03_EPrime": "Szacunki E-Prime",
    "04_Bez_faz": "Bez faz",
}
_REVIEWS = "Korekty"


@dataclass(frozen=True)
class CatalogEntry:
    path: Path
    study_id: int
    pid: int
    visit: str
    session: str
    group: str
    start: str
    order: str
    notes: str
    segments: int
    signals: int

    @property
    def review_path(self) -> Path:
        """The editable copy lives apart from the checksummed initial workspaces."""
        return self.path.parent.parent / _REVIEWS / self.group / self.path.name

    def matches(self, query: str) -> bool:
        term = query.strip().casefold().removeprefix("id").removeprefix("nova").strip()
        if not term:
            return True
        if term.isdecimal():
            if term.lstrip("0") in (str(self.study_id), str(self.pid)):
                return True
            if len(term) < 4:  # An ID such as 12 must not match every December.
                return False
        return term in self.start or term in self.session.casefold()


def find_catalog(workspace: Path | None = None, *, saved=None) -> Path | None:
    """Only use a remembered choice for the chooser, never for a specific workspace."""
    if workspace is None:
        if not isinstance(saved, (str, Path)):
            return None
        path = Path(saved)
        if not path.is_absolute() or path.name.casefold() not in ("catalog.json", "inventory.json"):
            return None
        return path if path.is_file() else None
    root = Path(workspace).absolute().parent.parent
    if root.name.casefold() == _REVIEWS.casefold():
        root = root.parent
    index = root / "inventory.json"
    return index if index.is_file() else None


def published_labchart_catalog(path: Path) -> Path:
    """Resolve a run snapshot only when it is identical to the published catalog.

    The reviewer's notes and data paths are relative to the published file.
    Never open a second set of notes in a generated run directory.
    """
    published = path.parent.parent / "catalog.json"
    if not path.parent.name.startswith("run_") and not published.is_file():
        return path
    snapshot = path.read_bytes()
    if json.loads(snapshot)["run"] != path.parent.name:
        return path
    if not published.is_file() or published.resolve() != published or published.read_bytes() != snapshot:
        raise ValueError(f"This run snapshot is not the active catalog. Select the published file at {published}.")
    return published


def _sessions(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    rows = data.get("sessions") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) and isinstance(row.get("session"), str) and row["session"].strip()
        for row in rows
    ):
        raise ValueError(f"Nieprawidłowa lista nagrań w pliku {path.name}.")
    if len({row["session"] for row in rows}) != len(rows):
        raise ValueError(f"Powtórzona sesja w pliku {path.name}.")
    return rows


def _notes(row: dict, info: dict) -> str:
    messages = []
    if row["group"] == "02_Kontrola":
        messages.append("Przed analizą sprawdź przypisanie zdarzeń do nagrania.")
    if row["group"] == "03_EPrime":
        messages.append("Szacunkowe granice z E-Prime.")
    if not row["segments"]:
        messages.append("Brak potwierdzonych faz.")
    if row.get("missing"):
        messages.append("Brak części sygnałów.")
    if row.get("zero_only") or row.get("empty"):
        messages.append("Część kanałów jest pusta lub zawiera wyłącznie zera.")
    if info.get("notes"):
        messages.append(str(info["notes"]))
    return " ".join(messages)


def load_catalog(path: Path) -> tuple[CatalogEntry, ...]:
    """Preserve inventory order and initial counts. A missing workspace can be flagged by the UI."""
    path = Path(path).resolve()
    root = path.parent
    entries = []
    seen_paths, seen_visits = set(), set()
    for row in _sessions(path):
        group, visit, name = row.get("group"), row.get("visit"), row.get("path")
        if (not isinstance(group, str) or group not in GROUPS or not isinstance(name, str)
                or not isinstance(visit, str) or not visit.strip() or not isinstance(row.get("checked"), list)
                or any(type(row.get(key)) is not int or row[key] < 0 for key in ("study_id", "pid", "segments"))):
            raise ValueError(f"Nieprawidłowe dane sesji {row['session']}.")

        relative = Path(name.replace("\\", "/"))
        if ":" in name or relative.parent != Path(group) or relative.suffix.lower() != ".nova-workspace":
            raise ValueError(f"Nieprawidłowa ścieżka sesji {name}.")
        workspace = root / relative
        if workspace.resolve() != workspace:
            raise ValueError(f"Ścieżka sesji prowadzi do innego pliku {name}.")
        key = (row["study_id"], visit)
        if workspace in seen_paths or key in seen_visits:
            raise ValueError(f"Powtórzony plik lub numer wizyty w sesji {row['session']}.")
        seen_paths.add(workspace)
        seen_visits.add(key)

        session = row["session"]
        # Only the selected inventory may supply visit details.
        info = row
        # The time encoded in the NOVA folder name can precede the measurement by an hour.
        start = str(info.get("start") or session.split("_", 1)[0]).replace("_", " ")[:19]
        entries.append(CatalogEntry(
            path=workspace, study_id=row["study_id"], pid=row["pid"], visit=visit, session=session,
            group=group, start=start, order=str(info.get("order") or ""), notes=_notes(row, info),
            segments=row["segments"], signals=len(row["checked"]),
        ))
    return tuple(entries)
