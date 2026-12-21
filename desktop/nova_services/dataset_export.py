# nova_services/dataset_export.py
"""
Generate a BIDS-structured shareable dataset for researcher review.

The exporter targets BIDS and can run the official validator when available.
Compliance is conditional on a clean validator result; validation errors are
reported and do not silently become a compliance claim.

Assembles all components into a single folder:

    {output_dir}/
    ├── README.md                         # Researcher-review description
    ├── CHANGES                           # Version history
    ├── LICENSE                           # Full licence text
    ├── dataset_description.json          # BIDS root metadata
    ├── participants.tsv                  # Demographics (BIDS)
    ├── participants.json                 # Demographics sidecar
    ├── sub-{id}/                         # Raw data (BIDS)
    │   └── ses-{label}/
    │       └── {datatype}/
    │           ├── *_physio.json
    │           └── *_physio.{ext}
    ├── derivatives/
    │   └── supernova/
    │       ├── dataset_description.json  # Derivatives metadata
    │       ├── results/
    │       │   ├── desc-cleanedlong_summary.tsv   # Primary results table
    │       │   └── desc-cleanedlong_summary.xlsx  # (optional)
    │       ├── codebook/
    │       │   └── codebook.json         # Machine-readable data dict
    │       ├── provenance/
    │       │   ├── provenance.json       # Processing DAG
    │       │   ├── provenance.txt        # Human-readable summary
    │       │   └── export_manifest.json  # Audit trail
    │       └── methods/
    │           ├── methods_paragraph.txt # Provenance-aware methods draft
    │           ├── data_records.txt      # BIDS dataset description for Data Records section
    │           └── references.txt        # Reference list (with DOIs)
    └── code/
        └── qc_config.json               # QC configuration
"""

from __future__ import annotations

import json
import hashlib
import logging
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from nova_services.app_metadata import APP_NAME, APP_PUBLIC_CODE_URL, APP_VERSION
from nova_services.bids_export import (
    _export_bids_in_place,
    _participant_export_table,
    _study_with_public_demographics,
)
from nova_services.segment_review_artifacts import build_segment_review_artifacts
from nova_services.study_model import StudyFile, group_path, is_unfilled_builder_slot
from nova_services.tier1_export_metadata import (
    build_tier1_export_context,
    build_tier1_generated_by_description,
    build_tier1_study_export_readiness,
)

logger = logging.getLogger(__name__)

_SUPERNOVA_VERSION = APP_VERSION
_BIDS_VERSION = "1.11.1"


def _bids_safe(label: str) -> str:
    """Remove non-alphanumeric characters for BIDS labels.

    Returns ``"unknown"`` for empty results.  Participant/session entities are
    NOT sanitized here — they come from
    :func:`nova_services.bids_export.build_participant_bids_labels`, which is
    the single naming authority for every published ``sub-*`` reference.
    """
    result = re.sub(r"[^a-zA-Z0-9]", "", label)
    return result if result else "unknown"


def _study_recording_ids(study: StudyFile) -> set[str]:
    """Return authoritative recording IDs present in *study*."""
    recording_ids: set[str] = set()
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for recording in session.recordings:
                if is_unfilled_builder_slot(study, recording):
                    continue
                recording_id = str(recording.id or "").strip()
                if recording_id:
                    recording_ids.add(recording_id)
    return recording_ids


def _filter_analysis_cache_to_study_recordings(
    study: StudyFile,
    analysis_cache: dict[str, Any] | None,
) -> dict[str, Any]:
    """Drop cache entries for recordings that are not in the study."""
    if not analysis_cache:
        return {}
    recording_ids = _study_recording_ids(study)
    return {
        str(recording_id): rec_data
        for recording_id, rec_data in analysis_cache.items()
        if str(recording_id) in recording_ids
    }


def _participant_ids_from_results_rows(rows: Iterable[dict[str, Any]]) -> list[str]:
    """Return sorted participant IDs represented in exported results rows."""
    participant_ids = {
        str(row.get("participant_id", "")).strip()
        for row in rows
        if isinstance(row, dict) and str(row.get("participant_id", "")).strip()
    }
    return sorted(participant_ids)


def _results_participant_sources(
    participant_ids: list[str],
    *,
    participant_labels: dict[str, str],
    append_warning: Callable[[str], None],
) -> list[str]:
    """Render derivative ``Sources`` from the authoritative BIDS label map.

    A results-row participant that has no exported ``sub-*`` directory is
    omitted and reported: sanitizing it independently can silently point the
    derivative at a different participant's raw data.
    """
    sources: list[str] = []
    for participant_id in participant_ids:
        label = participant_labels.get(participant_id)
        if label is None:
            append_warning(
                f"Dataset derivative results reference participant "
                f"{participant_id!r}, which has no exported sub-* directory; "
                "it was omitted from the results Sources list."
            )
            continue
        entry = f"bids::sub-{label}"
        if entry not in sources:
            sources.append(entry)
    return sorted(sources)


def _infer_stats_computed_from_rows(rows: Iterable[dict[str, Any]]) -> set[str]:
    """Infer broad metric families from exported result columns."""
    columns: set[str] = set()
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        columns.update(str(key).strip().lower() for key in row if str(key).strip())
    if not columns:
        return set()

    families: set[str] = set()
    time_tokens = (
        "_mean",
        "_sd",
        "_cv",
        "_arv",
        "_median",
        "_min",
        "_max",
        "_n_valid",
        "_pct_valid",
    )
    if any(token in col for col in columns for token in time_tokens):
        families.add("time_domain")

    if any(
        "prv_" in col and token in col
        for col in columns
        for token in ("sdnn", "rmssd", "pnn", "mean_ibi", "meanrr", "mean_hr")
    ):
        families.add("prv_time")

    if any(
        "prv_" in col and token in col
        for col in columns
        for token in ("vlf", "lf_", "hf_", "total_power", "lf_hf")
    ):
        families.add("prv_frequency")

    if any(
        "prv_" in col and token in col
        for col in columns
        for token in ("sd1", "sd2", "apen", "sampen", "dfa")
    ):
        families.add("prv_nonlinear")

    bp_prefixes = ("sbp", "dbp", "map", "resys", "redia", "remap")
    if any(
        (
            col.startswith(bp_prefixes)
            or any(f"_{prefix}_" in col for prefix in bp_prefixes)
        )
        and token in col
        for col in columns
        for token in ("vlf", "lf_power", "hf_power", "total_power", "lf_hf")
    ):
        families.add("bpv_frequency")

    if any("stationarity" in col for col in columns):
        families.add("stationarity")

    if any(
        token in col
        for col in columns
        for token in ("ci_lower", "ci_upper", "se_bootstrap", "bootstrap")
    ):
        families.add("bootstrap_ci")

    return families


def _normalise_stats_computed(
    metadata: dict[str, Any],
    rows: Iterable[dict[str, Any]],
) -> set[str]:
    """Return explicit or inferred metric families for report artifacts."""
    explicit = metadata.get("stats_computed")
    if explicit is None:
        explicit = metadata.get("metric_families")
    if explicit is not None:
        if isinstance(explicit, str):
            return {explicit} if explicit.strip() else set()
        try:
            return {str(item) for item in explicit if str(item).strip()}
        except TypeError:
            return set()
    return _infer_stats_computed_from_rows(rows)


def _count_recordings_with_exportable_results(
    study: StudyFile,
    analysis_cache: dict[str, Any] | None,
) -> int:
    """Return the number of study recordings with substantive segment results."""
    filtered = _filter_analysis_cache_to_study_recordings(study, analysis_cache)
    return sum(
        1
        for rec_data in filtered.values()
        if rec_data.get("segment_results")
    )


def _group_folder_paths(study: StudyFile) -> dict[str, tuple[str, ...]]:
    """Return unique non-BIDS folder paths for structural groups."""
    groups = getattr(study, "groups", {}) or {}
    if not groups:
        return {}
    paths: dict[str, tuple[str, ...]] = {}

    def _assign_children(parent_id: str | None, parent_path: tuple[str, ...]) -> None:
        children = sorted(
            (
                group
                for group in groups.values()
                if getattr(group, "parent_id", None) == parent_id
            ),
            key=lambda group: ((group.label or group.id).lower(), group.id),
        )
        seen: dict[str, int] = {}
        for group in children:
            base = f"group-{_bids_safe(group.label or group.id)}"
            seen[base] = seen.get(base, 0) + 1
            folder_name = base if seen[base] == 1 else f"{base}{seen[base]}"
            path = (*parent_path, folder_name)
            paths[group.id] = path
            _assign_children(group.id, path)

    _assign_children(None, ())
    return paths


def _write_group_folder_index(
    output_dir: str,
    study: StudyFile,
    *,
    participant_labels: dict[str, str],
) -> list[str]:
    """Write opt-in non-BIDS group folders with participant index files.

    *participant_labels* is the authoritative map from the BIDS writer; the
    links must resolve to the ``sub-*`` directories that were actually
    created, not to an independently sanitized guess.
    """
    folder_paths = _group_folder_paths(study)
    if not folder_paths:
        return []

    rows_by_folder: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for participant_id, participant in sorted(study.participants.items()):
        participant_group_id = getattr(participant, "group_id", None)
        folder_path = folder_paths.get(participant_group_id or "")
        if not folder_path:
            continue
        labels = group_path(study.groups, participant_group_id)
        cohort = "/".join(labels)
        bids_label = participant_labels[str(participant_id)]
        for depth in range(1, len(folder_path) + 1):
            ancestor_path = folder_path[:depth]
            rows_by_folder.setdefault(ancestor_path, []).append(
                {
                    "participant_id": str(participant_id),
                    "bids_subject": f"sub-{bids_label}",
                    "cohort": cohort,
                    "bids_participant_dir": (
                        ("../" * depth) + f"sub-{bids_label}"
                    ),
                }
            )

    written: list[str] = []
    for folder_path, rows in sorted(rows_by_folder.items()):
        abs_dir = os.path.join(output_dir, *folder_path)
        os.makedirs(abs_dir, exist_ok=True)
        readme_path = os.path.join(abs_dir, "README.md")
        with open(readme_path, "w", encoding="utf-8") as fh:
            fh.write(
                "# Non-BIDS Group Index\n\n"
                "This folder is an opt-in Physiogazing navigation index for a "
                "structural group. The BIDS-targeted participant data remain "
                "in the root `sub-*` directories; use the relative paths in "
                "`participants.tsv` to locate them.\n"
            )
        written.append(readme_path)

        tsv_path = os.path.join(abs_dir, "participants.tsv")
        header = [
            "participant_id",
            "bids_subject",
            "cohort",
            "bids_participant_dir",
        ]
        with open(tsv_path, "w", encoding="utf-8", newline="") as fh:
            fh.write("\t".join(header) + "\n")
            for row in sorted(rows, key=lambda r: r["participant_id"]):
                fh.write("\t".join(row[column] for column in header) + "\n")
        written.append(tsv_path)

    return written


# ── Licence full texts ─────────────────────────────────────────────

_LICENSE_TEXTS: dict[str, str] = {
    "CC0-1.0": (
        "CC0 1.0 Universal\n"
        "\n"
        "Statement of Purpose\n"
        "\n"
        "The laws of most jurisdictions throughout the world automatically\n"
        "confer exclusive Copyright and Related Rights (defined below) upon\n"
        "the creator and subsequent owner(s) (each and all, an \"owner\") of\n"
        "an original work of authorship and/or a database (each, a \"Work\").\n"
        "\n"
        "Certain owners wish to permanently relinquish those rights to a\n"
        "Work for the purpose of contributing to a commons of creative,\n"
        "cultural and scientific works (\"Commons\") that the public can\n"
        "reliably and without fear of later claims of infringement build\n"
        "upon, modify, incorporate in other works, reuse and redistribute\n"
        "as freely as possible in any form whatsoever and for any purposes,\n"
        "including without limitation commercial purposes. These owners may\n"
        "contribute to the Commons to promote the ideal of a free culture\n"
        "and the further production of creative, cultural and scientific\n"
        "works, or to gain reputation or greater distribution for their\n"
        "Work in part through the use and efforts of others.\n"
        "\n"
        "For these and/or other purposes and motivations, and without any\n"
        "expectation of additional consideration or compensation, the\n"
        "person associating CC0 with a Work (the \"Affirmer\"), to the\n"
        "extent that he or she is an owner of Copyright and Related Rights\n"
        "in the Work, voluntarily elects to apply CC0 to the Work and\n"
        "publicly distribute the Work under its terms, with knowledge of\n"
        "his or her Copyright and Related Rights in the Work and the\n"
        "meaning and intended legal effect of CC0 on those rights.\n"
        "\n"
        "1. Copyright and Related Rights.\n"
        "\n"
        "A Work made available under CC0 may be protected by copyright and\n"
        "related or neighboring rights (\"Copyright and Related Rights\").\n"
        "Copyright and Related Rights include, but are not limited to, the\n"
        "following:\n"
        "\n"
        "  i.   the right to reproduce, adapt, distribute, perform,\n"
        "       display, communicate, and translate a Work;\n"
        "  ii.  moral rights retained by the original author(s) and/or\n"
        "       performer(s);\n"
        "  iii. publicity and privacy rights pertaining to a person's\n"
        "       image or likeness depicted in a Work;\n"
        "  iv.  rights protecting against unfair competition in regards to\n"
        "       a Work, subject to the limitations in paragraph 4(a),\n"
        "       below;\n"
        "  v.   rights protecting the extraction, dissemination, use and\n"
        "       reuse of data in a Work;\n"
        "  vi.  database rights (such as those arising under Directive\n"
        "       96/9/EC of the European Parliament and of the Council of\n"
        "       11 March 1996 on the legal protection of databases, and\n"
        "       under any national implementation thereof, including any\n"
        "       amended or successor version of such directive); and\n"
        "  vii. other similar, equivalent or corresponding rights\n"
        "       throughout the world based on applicable law or treaty,\n"
        "       and any national implementations thereof.\n"
        "\n"
        "2. Waiver.\n"
        "\n"
        "To the greatest extent permitted by, but not in contravention of,\n"
        "applicable law, Affirmer hereby overtly, fully, permanently,\n"
        "irrevocably and unconditionally waives, abandons, and surrenders\n"
        "all of Affirmer's Copyright and Related Rights and associated\n"
        "claims and causes of action, whether now known or unknown\n"
        "(including existing as well as future claims and causes of\n"
        "action), in the Work (i) in all territories worldwide, (ii) for\n"
        "the maximum duration provided by applicable law or treaty\n"
        "(including future time extensions), (iii) in any current or\n"
        "future medium and for any number of copies, and (iv) for any\n"
        "purpose whatsoever, including without limitation commercial,\n"
        "advertising or promotional purposes (the \"Waiver\").\n"
        "\n"
        "Affirmer makes the Waiver for the benefit of each member of the\n"
        "public at large and to the detriment of Affirmer's heirs and\n"
        "successors, fully intending that such Waiver shall not be subject\n"
        "to revocation, rescission, cancellation, termination, or any\n"
        "other legal or equitable action to disrupt the quiet enjoyment of\n"
        "the Work by the public as contemplated by Affirmer's express\n"
        "Statement of Purpose.\n"
        "\n"
        "3. Public License Fallback.\n"
        "\n"
        "Should any part of the Waiver for any reason be judged legally\n"
        "invalid or ineffective under applicable law, then the Waiver\n"
        "shall be preserved to the maximum extent permitted taking into\n"
        "account Affirmer's express Statement of Purpose. In addition, to\n"
        "the extent the Waiver is so judged Affirmer hereby grants to each\n"
        "affected person a royalty-free, non transferable, non\n"
        "sublicensable, non exclusive, irrevocable and unconditional\n"
        "license to exercise Affirmer's Copyright and Related Rights in\n"
        "the Work (i) in all territories worldwide, (ii) for the maximum\n"
        "duration provided by applicable law or treaty (including future\n"
        "time extensions), (iii) in any current or future medium and for\n"
        "any number of copies, and (iv) for any purpose whatsoever,\n"
        "including without limitation commercial, advertising or\n"
        "promotional purposes (the \"License\"). The License shall be\n"
        "deemed effective as of the date CC0 was applied by Affirmer to\n"
        "the Work. Should any part of the License for any reason be judged\n"
        "legally invalid or ineffective under applicable law, such partial\n"
        "invalidity or ineffectiveness shall not invalidate the remainder\n"
        "of the License, and in such case Affirmer hereby affirms that he\n"
        "or she will not (i) exercise any of his or her remaining\n"
        "Copyright and Related Rights in the Work or (ii) assert any\n"
        "associated claims and causes of action with respect to the Work,\n"
        "in either case contrary to Affirmer's express Statement of\n"
        "Purpose.\n"
        "\n"
        "4. Limitations and Disclaimers.\n"
        "\n"
        "  a. No trademark or patent rights held by Affirmer are waived,\n"
        "     abandoned, surrendered, licensed or otherwise affected by\n"
        "     this document.\n"
        "  b. Affirmer offers the Work as-is and makes no representations\n"
        "     or warranties of any kind concerning the Work, express,\n"
        "     implied, statutory or otherwise, including without limitation\n"
        "     warranties of title, merchantability, fitness for a\n"
        "     particular purpose, non infringement, or the absence of\n"
        "     latent or other defects, accuracy, or the present or absence\n"
        "     of errors, whether or not discoverable, all to the greatest\n"
        "     extent permissible under applicable law.\n"
        "  c. Affirmer disclaims responsibility for clearing rights of\n"
        "     other persons that may apply to the Work or any use thereof,\n"
        "     including without limitation any person's Copyright and\n"
        "     Related Rights in the Work. Further, Affirmer disclaims\n"
        "     responsibility for obtaining any necessary consents,\n"
        "     permissions or other rights required for any use of the\n"
        "     Work.\n"
        "  d. Affirmer understands and acknowledges that Creative Commons\n"
        "     is not a party to this document and has no duty or\n"
        "     obligation with respect to this CC0 or use of the Work.\n"
        "\n"
        "For more information, please see\n"
        "<https://creativecommons.org/publicdomain/zero/1.0/>\n"
    ),
    "CC-BY-4.0": (
        "Creative Commons Attribution 4.0 International\n"
        "\n"
        "  SPDX: CC-BY-4.0\n"
        "  Full text: https://creativecommons.org/licenses/by/4.0/legalcode\n"
        "\n"
        "You are free to:\n"
        "\n"
        "  Share — copy and redistribute the material in any medium or\n"
        "  format for any purpose, including commercial.\n"
        "\n"
        "  Adapt — remix, transform, and build upon the material for any\n"
        "  purpose, including commercial.\n"
        "\n"
        "Under the following terms:\n"
        "\n"
        "  Attribution — You must give appropriate credit, provide a link\n"
        "  to the license, and indicate if changes were made. You may do\n"
        "  so in any reasonable manner, but not in any way that suggests\n"
        "  the licensor endorses you or your use.\n"
        "\n"
        "  No additional restrictions — You may not apply legal terms or\n"
        "  technological measures that legally restrict others from doing\n"
        "  anything the license permits.\n"
    ),
    "CC-BY-SA-4.0": (
        "Creative Commons Attribution-ShareAlike 4.0 International\n"
        "\n"
        "  SPDX: CC-BY-SA-4.0\n"
        "  Full text: https://creativecommons.org/licenses/by-sa/4.0/legalcode\n"
    ),
    "CC-BY-NC-4.0": (
        "Creative Commons Attribution-NonCommercial 4.0 International\n"
        "\n"
        "  SPDX: CC-BY-NC-4.0\n"
        "  Full text: https://creativecommons.org/licenses/by-nc/4.0/legalcode\n"
    ),
    "CC-BY-NC-SA-4.0": (
        "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International\n"
        "\n"
        "  SPDX: CC-BY-NC-SA-4.0\n"
        "  Full text: https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode\n"
    ),
    "PDDL-1.0": (
        "Open Data Commons Public Domain Dedication and License (PDDL) v1.0\n"
        "\n"
        "  Full text: https://opendatacommons.org/licenses/pddl/1-0/\n"
    ),
    "ODC-By-1.0": (
        "Open Data Commons Attribution License (ODC-By) v1.0\n"
        "\n"
        "  Full text: https://opendatacommons.org/licenses/by/1-0/\n"
    ),
    "ODbL-1.0": (
        "Open Data Commons Open Database License (ODbL) v1.0\n"
        "\n"
        "  Full text: https://opendatacommons.org/licenses/odbl/1-0/\n"
    ),
}


# ── Codebook builder ───────────────────────────────────────────────


def _build_codebook(
    wide_rows: list[dict[str, Any]],
    *,
    float_precision: int | None = None,
    signal_units: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a machine-readable codebook (data dictionary).

    Returns a JSON-serialisable dict describing every column in the
    export, including: name, description, type, unit, value range,
    and example values.
    """
    if not wide_rows:
        return {"columns": []}

    # Collect all unique keys across rows, preserving insertion order
    all_keys: list[str] = []
    for row in wide_rows:
        for k in row:
            if k not in all_keys:
                all_keys.append(k)

    columns: list[dict[str, Any]] = []
    for key in all_keys:
        col_info = _describe_column(key, wide_rows, signal_units=signal_units)
        columns.append(col_info)

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_rows": len(wide_rows),
        "n_columns": len(all_keys),
        "columns": columns,
    }


def _describe_column(
    key: str,
    rows: list[dict[str, Any]],
    *,
    signal_units: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Describe a single column based on its name and observed values."""
    import numpy as np

    values = [r.get(key) for r in rows if r.get(key) is not None]
    # Filter NaN
    clean_values = []
    for v in values:
        try:
            if isinstance(v, (float, np.floating)) and not np.isfinite(float(v)):
                continue
        except (TypeError, ValueError):
            pass
        clean_values.append(v)

    info: dict[str, Any] = {
        "name": key,
        "description": _infer_description(key),
        "type": _infer_type(clean_values, key=key),
        "n_non_missing": len(clean_values),
        "n_missing": len(rows) - len(clean_values),
    }

    unit = _infer_unit(key, signal_units=signal_units)
    if unit:
        info["unit"] = unit

    if clean_values and info["type"] == "numeric":
        numeric = [float(v) for v in clean_values if _is_numeric(v)]
        if numeric:
            info["min"] = min(numeric)
            info["max"] = max(numeric)
            info["example"] = numeric[0]
    elif clean_values and info["type"] == "string":
        unique = sorted(set(str(v) for v in clean_values))
        if len(unique) <= 10:
            info["levels"] = unique
        info["example"] = str(clean_values[0])

    return info


def _is_numeric(v: Any) -> bool:
    if isinstance(v, (int, float)):
        return True
    try:
        float(v)
        return True
    except (ValueError, TypeError):
        return False


_CODEBOOK_STRING_EXACT = frozenset({
    "participant_id", "measurement_id", "recording_id", "session_key",
    "session", "session_label", "recording_label", "segment", "segment_id",
    "segment_name", "row_key_unique", "row_group_unique", "measurement_date",
    "source_filename", "source_relpath", "analysis_mode",
    "analysis_fingerprint", "reference", "sex", "status", "error_message",
})
_CODEBOOK_STRING_SUFFIXES = (
    "_id", "_key", "_label", "_name", "_status", "_filename",
    "_relpath", "_fingerprint", "_profile", "_origin", "_method",
    "_unit", "_source", "_type", "_mode", "_notes", "_filter",
    "_convention", "_reason", "_availability",
)


def _infer_type(values: list[Any], *, key: str = "") -> str:
    lower = str(key or "").strip().lower()
    if lower in _CODEBOOK_STRING_EXACT or lower.endswith(
        _CODEBOOK_STRING_SUFFIXES
    ):
        return "string"
    if not values:
        return "unknown"
    numeric_count = sum(1 for v in values if _is_numeric(v))
    if numeric_count > len(values) * 0.8:
        return "numeric"
    return "string"


# ── Column description catalogue ──────────────────────────────────

_COLUMN_DESCRIPTIONS: dict[str, str] = {
    "participant_id": "Unique participant identifier",
    "measurement_date": "Date of measurement (ISO 8601)",
    "measurement_id": "Unique measurement identifier",
    "session_key": "Session key (participant + session label)",
    "session_label": "Session label within the study",
    "recording_label": "Recording label within the session",
    "analysis_mode": "Analysis mode (cleaned, raw)",
    "analysis_fingerprint": (
        "Truncated deterministic label derived from the declared analysis "
        "payload; useful for comparison but not proof of output identity"
    ),
    "age_yrs": "Age of participant in years",
    "height_cm": "Height in centimetres",
    "weight_kg": "Weight in kilograms",
    "sex": "Biological sex (male, female, other)",
    "source_filename": "Original source data file name",
    "source_relpath": "Relative path to source file within study",
    "review_status": "Manual review status assigned by operator",
    "detection_profile": "Detection profile used for artifact removal",
    "n_valid": "Number of valid (non-flagged) beats in segment",
    "n_total": "Total number of beats in segment",
    "n_missing": "Number of missing or flagged beats",
    "n_interpolated": "Number of interpolated beats",
    "pct_valid": "Percentage of valid beats",
    "pct_missing": "Percentage of missing beats",
    "pct_interpolated": "Percentage of interpolated beats",
    "mean": "Arithmetic mean",
    "sd": "Standard deviation",
    "cv": (
        "Coefficient of variation (SD/mean x 100); available only when the "
        "documented ratio-scale, nonnegative-value, and positive-mean gates pass"
    ),
    "arv": "Beat-to-beat blood-pressure Average Real Variability",
    "median": "Median value",
    "min": "Minimum value",
    "max": "Maximum value",
}

_DEFAULT_SIGNAL_UNITS: dict[str, str] = {
    "sbp": "mmHg", "dbp": "mmHg", "map": "mmHg", "hr": "bpm",
    "ibi": "ms", "sv": "mL", "co": "L/min", "ci": "L/min/m²",
    "svr": "dyn·s/cm⁵", "lvet": "ms", "dpdt": "mmHg/s",
    "brs": "ms/mmHg",
}
_UNIT_BEARING_SIGNAL_STATS = frozenset({
    "mean", "sd", "arv", "median", "min", "max",
})


_SIGNAL_DISPLAY: dict[str, str] = {
    "sbp": "systolic blood pressure (SBP)",
    "dbp": "diastolic blood pressure (DBP)",
    "map": "mean arterial pressure (MAP)",
    "hr": "heart rate (HR)",
    "ibi": "inter-beat interval (IBI)",
    "sv": "stroke volume (SV)",
    "co": "cardiac output (CO)",
    "ci": "cardiac index (CI)",
    "svr": "systemic vascular resistance (SVR)",
    "lvet": "left ventricular ejection time (LVET)",
    "dpdt": "dP/dt",
    "brs": "baroreflex sensitivity (BRS)",
}

_STAT_DISPLAY: dict[str, str] = {
    "mean": "Mean",
    "sd": "Standard deviation",
    "cv": "Coefficient of variation",
    "arv": "BP Average Real Variability",
    "median": "Median",
    "min": "Minimum",
    "max": "Maximum",
    "n_valid": "Number of valid beats",
    "n_total": "Total number of beats",
    "n_missing": "Number of missing beats",
    "n_interpolated": "Number of interpolated beats",
    "pct_valid": "Percentage valid",
    "pct_missing": "Percentage missing",
    "pct_interpolated": "Percentage interpolated",
}


def _infer_description(key: str) -> str:
    lower = key.lower()
    # Direct match
    if lower in _COLUMN_DESCRIPTIONS:
        return _COLUMN_DESCRIPTIONS[lower]

    # Try to parse compound names: {signal}_{stat}_{segment}
    # or {signal}_{stat}
    for sig_key, sig_name in _SIGNAL_DISPLAY.items():
        if lower.startswith(sig_key + "_"):
            remainder = lower[len(sig_key) + 1:]
            # Check if remainder starts with a known stat
            for stat_key, stat_name in _STAT_DISPLAY.items():
                if remainder == stat_key:
                    return f"{stat_name} of {sig_name}"
                if remainder.startswith(stat_key + "_"):
                    segment = remainder[len(stat_key) + 1:]
                    return f"{stat_name} of {sig_name}, segment: {segment}"

    # Check if any known key is a suffix
    for known_key, desc in _COLUMN_DESCRIPTIONS.items():
        if lower.endswith(f"_{known_key}"):
            signal_part = lower[: -(len(known_key) + 1)]
            return f"{desc} for {signal_part}"
    # Segment info
    if "segment_start" in lower:
        return "Segment start time (seconds)"
    if "segment_stop" in lower:
        return "Segment stop time (seconds)"
    if "segment_duration" in lower:
        return "Segment duration (seconds)"
    return key


def _infer_unit(
    key: str,
    *,
    signal_units: dict[str, str] | None = None,
) -> str:
    """Infer units from exact schema tokens, preferring measured metadata."""
    lower = str(key or "").strip().lower()
    if not lower or lower in _CODEBOOK_STRING_EXACT or lower.endswith(
        _CODEBOOK_STRING_SUFFIXES
    ):
        return ""

    structural_units = {
        "age_yrs": "years",
        "height_cm": "cm",
        "weight_kg": "kg",
        "start_sec": "s",
        "stop_sec": "s",
        "duration_sec": "s",
    }
    if lower in structural_units:
        return structural_units[lower]
    if re.search(r"(?:^|_)(?:start|stop|duration)_sec(?:_|$)", lower):
        return "s"
    if re.search(r"(?:^|_)pct(?:_|$)", lower) or lower.startswith("pct_"):
        return "%"
    if re.search(r"(?:^|_)cv(?:_|$)", lower):
        return "%"
    if re.search(
        r"(?:^|_)(?:n_total|n_valid|n_missing|n_interpolated|"
        r"n_excluded|n_qc_excluded|n_user_excluded|n_rows_missing_any|"
        r"n_rows_complete_case)(?:_|$)",
        lower,
    ):
        return ""

    encoded_suffix_units = (
        (r"(?:^|_)(?:sdnn|rmssd|meanrr|sd1|sd2)_ms(?:_|$)", "ms"),
        (
            r"(?:^|_)(?:meanhr|reciprocalmeanrr|"
            r"meaninstantaneousrate)_bpm(?:_|$)",
            "bpm",
        ),
        (r"(?:^|_)(?:vlf|lf|hf|total_power)_ms2(?:_|$)", "ms²"),
        (r"(?:^|_)(?:vlf|lf|hf|total)_mmhg2(?:_|$)", "mmHg²"),
    )
    for pattern, unit in encoded_suffix_units:
        if re.search(pattern, lower):
            return unit

    resolved_units = dict(_DEFAULT_SIGNAL_UNITS)
    for alias, unit in (signal_units or {}).items():
        alias_text = re.sub(
            r"[^a-z0-9]+", "_", str(alias).lower(),
        ).strip("_")
        unit_text = str(unit or "").strip()
        if alias_text and unit_text:
            resolved_units[alias_text] = unit_text

    for alias in sorted(resolved_units, key=len, reverse=True):
        match = re.search(
            rf"(?:^|_){re.escape(alias)}_"
            r"(mean|sd|arv|median|min|max|cv)(?:_|$)",
            lower,
        )
        if not match:
            continue
        stat = match.group(1)
        if stat == "cv":
            return "%"
        if stat in _UNIT_BEARING_SIGNAL_STATS:
            return resolved_units[alias]
    return ""


# ── README generator ───────────────────────────────────────────────


def _generate_readme(
    study: StudyFile,
    metadata: dict[str, Any],
    *,
    participant_labels: dict[str, str],
    n_recordings: int = 0,
    analysis_cache_size: int = 0,
    derivative_coverage_text: str | None = None,
) -> str:
    """Generate a README.md draft for researcher review.

    *participant_labels* is the authoritative map from the BIDS writer, so the
    participant table names the same ``sub-*`` subjects the dataset contains.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    name = metadata.get("dataset_name", study.study_name)
    version = metadata.get("dataset_version", "1.0.0")
    n_participants = len(study.participants)

    sections: list[str] = []

    # Title
    sections.append(f"# {name}\n")

    # Overview table
    overview_lines = [
        f"| Field | Value |",
        f"|-------|-------|",
        f"| **Version** | {version} |",
        f"| **License** | {metadata.get('license', 'not specified')} |",
        f"| **Participants** | {n_participants} |",
        f"| **Recordings** | {n_recordings} |",
        f"| **BIDS Version** | {_BIDS_VERSION} |",
        f"| **Generated** | {now} |",
    ]
    if metadata.get("doi"):
        overview_lines.append(f"| **DOI** | {metadata['doi']} |")
    if metadata.get("repo_url"):
        overview_lines.append(f"| **Repository** | {metadata['repo_url']} |")
    if metadata.get("include_derivatives", True):
        derivative_coverage = derivative_coverage_text or (
            f"{analysis_cache_size} recording(s) contributed analyzed derivatives"
            if analysis_cache_size
            else "No analyzed recordings were available at export time"
        )
        overview_lines.append(
            f"| **Derivative coverage** | {derivative_coverage} |"
        )
    sections.append("\n".join(overview_lines))

    # Description
    desc = metadata.get("description", "")
    if desc:
        sections.append(f"## Description\n\n{desc}")

    # Keywords
    keywords = metadata.get("keywords", [])
    if keywords:
        sections.append(
            "## Keywords\n\n" + ", ".join(f"*{k}*" for k in keywords)
        )

    # Authors
    authors = metadata.get("authors", [])
    if authors:
        author_lines = []
        for a in authors:
            line = f"- **{a['name']}**"
            if a.get("affiliation"):
                line += f", {a['affiliation']}"
            if a.get("orcid"):
                line += f" (ORCID: {a['orcid']})"
            author_lines.append(line)
        sections.append("## Authors\n\n" + "\n".join(author_lines))

    # Task
    task_name = metadata.get("task_name", "")
    task_desc = metadata.get("task_description", "")
    if task_name or task_desc:
        task_section = "## Task\n"
        if task_name:
            task_section += f"\n**Task name:** {task_name}\n"
        if task_desc:
            task_section += f"\n{task_desc}"
        sections.append(task_section)

    # Ethics
    ethics_parts: list[str] = []
    if metadata.get("ethics_committee"):
        ethics_parts.append(
            f"This study was approved by {metadata['ethics_committee']}"
        )
        if metadata.get("ethics_approval"):
            ethics_parts[-1] += f" ({metadata['ethics_approval']})"
        ethics_parts[-1] += "."
    if metadata.get("consent_statement"):
        ethics_parts.append(metadata["consent_statement"])
    if ethics_parts:
        sections.append("## Ethics\n\n" + " ".join(ethics_parts))

    # Funding
    funding = metadata.get("funding", [])
    if funding:
        funding_lines = [f"- {f}" for f in funding]
        sections.append("## Funding\n\n" + "\n".join(funding_lines))

    # Dataset structure
    structure = (
        "## Dataset Structure\n\n"
        "This dataset follows the [Brain Imaging Data Structure "
        f"(BIDS)](https://bids.neuroimaging.io/) v{_BIDS_VERSION} "
        "specification for physiological and behavioral data.\n\n"
        "```\n"
        ".\n"
        "├── README.md                      # This file\n"
        "├── CHANGES                        # Version history\n"
        "├── LICENSE                        # License text\n"
        "├── dataset_description.json       # BIDS metadata\n"
        "├── participants.tsv               # Participant demographics\n"
        "├── participants.json              # Demographics column descriptions\n"
        "├── sub-<participant>/             # Per-participant raw data\n"
        "│   └── ses-<session>/\n"
        "│       └── beh/\n"
        "│           ├── *_physio.json      # Recording sidecar\n"
        "│           └── *_physio.<ext>     # Raw data file\n"
    )
    if metadata.get("include_derivatives", True):
        structure += (
            "├── derivatives/\n"
            "│   └── supernova/\n"
            "│       ├── dataset_description.json\n"
            "│       ├── results/            # Cleaned export tables\n"
            "│       ├── codebook/           # Data dictionary\n"
            "│       ├── provenance/         # Processing audit trail\n"
            "│       └── methods/            # Auto-generated methods text\n"
        )
    structure += (
        "└── code/\n"
        "    └── qc_config.json             # QC pipeline configuration\n"
        "```"
    )
    sections.append(structure)

    # Participant table
    if study.participants:
        demo_keys: list[str] = []
        for p in study.participants.values():
            for k in p.demographics:
                if k not in demo_keys:
                    demo_keys.append(k)

        if demo_keys:
            header = "| participant_id | " + " | ".join(demo_keys) + " |"
            sep = "|---|" + "|".join("---" for _ in demo_keys) + "|"
            columns, public_rows = _participant_export_table(
                study, participant_labels=participant_labels,
            )
            indexes = [0, *(columns.index(key) for key in demo_keys)]
            rows_md = [
                "| " + " | ".join(row[index].replace("|", r"\|") for index in indexes) + " |"
                for row in public_rows
            ]

            sections.append(
                "## Participants\n\n"
                + header + "\n" + sep + "\n" + "\n".join(rows_md)
            )

    # Processing pipeline
    sections.append(
        "## Processing Pipeline\n\n"
        "Signals were processed using the Physiogazing automated QC pipeline. "
        "The default signal-review gate retains three user-facing evidence checks:\n\n"
        "1. **No Beat** — device-reported missing beat/pulse detection\n"
        "2. **Physiologic Range** — physiologic plausibility and cross-channel consistency\n"
        "3. **Rhythm** — IBI range and successive beat-to-beat delta checks\n\n"
        "Detailed processing parameters are documented in `code/qc_config.json` "
        "and the auto-generated methods section in `derivatives/supernova/methods/`."
    )

    # Data access
    if metadata.get("data_access"):
        sections.append(
            f"## Data Access\n\n{metadata['data_access']}"
        )

    # How to cite
    if metadata.get("how_to_cite"):
        sections.append(
            f"## How to Cite\n\n{metadata['how_to_cite']}"
        )
    elif metadata.get("doi"):
        author_names = metadata.get("author_names", [])
        cite_authors = ", ".join(author_names[:3]) if author_names else "Authors"
        if len(author_names) > 3:
            cite_authors += " et al."
        year = datetime.now().year
        sections.append(
            f"## How to Cite\n\n"
            f"{cite_authors} ({year}). {name}. "
            f"doi:{metadata['doi']}"
        )

    # Acknowledgements
    if metadata.get("acknowledgements"):
        sections.append(
            f"## Acknowledgements\n\n{metadata['acknowledgements']}"
        )

    # Software
    software_name = (
        f"[{APP_NAME}]({APP_PUBLIC_CODE_URL})"
        if APP_PUBLIC_CODE_URL
        else APP_NAME
    )
    sections.append(
        "## Software\n\n"
        f"This dataset was generated by {software_name} "
        f"v{_SUPERNOVA_VERSION}."
    )

    return "\n\n".join(sections) + "\n"


# ── CHANGES generator ──────────────────────────────────────────────


def _generate_changes(version: str) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return (
        f"{version}  {now}\n"
        f"\n"
        f"  - Initial release of the dataset.\n"
    )


# ── CITATION.cff generator ─────────────────────────────────────────


def _cff_quote(value: str) -> str:
    """Escape a string for safe embedding in a YAML double-quoted value."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _generate_citation_cff(metadata: dict[str, Any]) -> str:
    """Generate a CITATION.cff file following the Citation File Format spec.

    BIDS says CITATION.cff takes precedence over dataset_description.json
    for citation metadata.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    title = _cff_quote(metadata.get("dataset_name", "Dataset"))
    version = _cff_quote(metadata.get("dataset_version", "1.0.0"))
    # ``message`` is a REQUIRED field in the Citation File Format (cff v1.2.0);
    # omitting it makes the file invalid (BIDS CITATION_CFF_VALIDATION_ERROR).
    # Prefer the user's how-to-cite text; otherwise use a standard prompt.
    cite_message = (
        str(metadata.get("how_to_cite", "")).strip()
        or "If you use this dataset, please cite it using these metadata."
    )
    lines: list[str] = [
        "cff-version: 1.2.0",
        "",
        "message: >-",
        f"  {cite_message}",
        "",
        f'title: "{title}"',
        "",
        "type: dataset",
        "",
        f'version: "{version}"',
        "",
        f'date-released: "{now}"',
        "",
    ]

    # License
    license_id = metadata.get("license", "")
    if license_id:
        lines.append(f'license: "{_cff_quote(license_id)}"')
        lines.append("")

    # DOI
    doi = metadata.get("doi", "")
    if doi:
        doi_clean = doi.replace("doi:", "").strip()
        lines.append(f'doi: "{_cff_quote(doi_clean)}"')
        lines.append(f'url: "https://doi.org/{_cff_quote(doi_clean)}"')
        lines.append("")

    # Repository
    repo_url = metadata.get("repo_url", "")
    if repo_url:
        lines.append(f'repository-code: "{_cff_quote(repo_url)}"')
        lines.append("")

    # Abstract
    desc = metadata.get("description", "")
    if desc:
        # YAML block scalar for multi-line
        lines.append("abstract: >-")
        # Wrap to ~78 chars per line
        words = desc.split()
        current_line = "  "
        for word in words:
            if len(current_line) + len(word) + 1 > 78:
                lines.append(current_line)
                current_line = "  " + word
            else:
                current_line += (" " if current_line.strip() else "") + word
        if current_line.strip():
            lines.append(current_line)
        lines.append("")

    # Keywords
    keywords = metadata.get("keywords", [])
    if keywords:
        lines.append("keywords:")
        for kw in keywords:
            lines.append(f'  - "{_cff_quote(kw)}"')
        lines.append("")

    # Authors
    authors = metadata.get("authors", [])
    if authors:
        lines.append("authors:")
        for a in authors:
            name_parts = a.get("name", "").split(",", 1)
            family = name_parts[0].strip()
            given = name_parts[1].strip() if len(name_parts) > 1 else ""
            lines.append(f'  - family-names: "{_cff_quote(family)}"')
            if given:
                lines.append(f'    given-names: "{_cff_quote(given)}"')
            if a.get("affiliation"):
                lines.append(f'    affiliation: "{_cff_quote(a["affiliation"])}"')
            if a.get("orcid"):
                orcid = a["orcid"]
                if not orcid.startswith("https://"):
                    orcid = f"https://orcid.org/{orcid}"
                lines.append(f'    orcid: "{_cff_quote(orcid)}"')
        lines.append("")

    return "\n".join(lines) + "\n"


# ── Derivatives dataset_description ────────────────────────────────


def _write_derivatives_description(
    output_dir: str,
    metadata: dict[str, Any],
    *,
    raw_dataset_relpath: str = "..",
    tier1_settings_report: Any | None = None,
    tier1_manual_edits: Any | None = None,
) -> None:
    description = build_tier1_generated_by_description(
        (
            "Retained NB / physiologic-range / rhythm QC evidence, "
            "artifact removal, and statistical analysis."
        ),
        tier1_settings_report=tier1_settings_report,
        tier1_manual_edits=tier1_manual_edits,
    )
    generated_by: dict[str, Any] = {
        "Name": "supernova",
        "Version": _SUPERNOVA_VERSION,
        "Description": description,
    }
    if APP_PUBLIC_CODE_URL:
        generated_by["CodeURL"] = APP_PUBLIC_CODE_URL
    desc: dict[str, Any] = {
        "Name": f"{metadata.get('dataset_name', 'Physiogazing')} — Derivatives",
        "BIDSVersion": _BIDS_VERSION,
        "DatasetType": "derivative",
        "GeneratedBy": [generated_by],
        "SourceDatasets": [
            {"URL": raw_dataset_relpath}
        ],
    }
    # Inherit authors so the derivatives dataset is not flagged
    # NO_AUTHORS / TOO_FEW_AUTHORS when validated on its own. Prefer the
    # plain name list; only emit when at least one non-blank author exists.
    deriv_authors = [
        str(name).strip()
        for name in (metadata.get("author_names") or metadata.get("authors") or [])
        if str(name).strip()
    ]
    if deriv_authors:
        desc["Authors"] = deriv_authors
    path = os.path.join(output_dir, "dataset_description.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(desc, fh, indent=2)
    # README is RECOMMENDED at the root of every BIDS dataset.
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as fh:
        fh.write(_build_derivatives_readme_text(metadata))


def _build_derivatives_readme_text(metadata: dict[str, Any]) -> str:
    """README for the shareable ``derivatives/supernova`` dataset."""
    from datetime import datetime, timezone

    name = metadata.get("dataset_name") or "Physiogazing"
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return (
        f"# {name} — Derivatives\n"
        "\n"
        "Physiogazing-derived results for the raw dataset in `..`.\n"
        "\n"
        "## Contents\n"
        "\n"
        "- `results/` — long-format physiological summary statistics after\n"
        "  quality control and artifact handling. The `_summary` suffix and\n"
        "  `desc-<…>` label are Physiogazing-specific (non-standard BIDS) tabular\n"
        "  outputs.\n"
        "- `code/` — processing configuration.\n"
        "- `provenance/` — settings provenance, manual edits, segment review,\n"
        "  methods text, and the export manifest (with data hashes).\n"
        "\n"
        "## Note on BIDS compliance\n"
        "\n"
        "This is a derivatives dataset. Summary tables use non-standard\n"
        "suffixes, so a strict BIDS validator pointed at this folder will report\n"
        "them as unrecognized. Per the BIDS specification, a `derivatives/`\n"
        "directory may contain non-compliant derivatives; this does not affect\n"
        "the validity of the raw dataset in `..`.\n"
        "\n"
        f"Generated by Physiogazing on {date_str}.\n"
    )


# ── Root-level BIDS inheritance sidecar ────────────────────────────


def _write_root_sidecar(output_dir: str, metadata: dict[str, Any]) -> None:
    """Write a root-level JSON sidecar with institution metadata.

    Per the BIDS Inheritance Principle, fields in a root-level sidecar
    are inherited by all matching files in subdirectories, so this
    effectively sets InstitutionName/Address for every recording.
    """
    sidecar: dict[str, Any] = {}
    if metadata.get("institution_name"):
        sidecar["InstitutionName"] = metadata["institution_name"]
    if metadata.get("institution_address"):
        sidecar["InstitutionAddress"] = metadata["institution_address"]
    if metadata.get("institution_department"):
        sidecar["InstitutionalDepartmentName"] = metadata["institution_department"]
    if not sidecar:
        return
    # Write as a physio sidecar at root (inherits to all _physio.json)
    path = os.path.join(output_dir, "physio.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(sidecar, fh, indent=2)


# ── Source datasets helper ─────────────────────────────────────────


def _build_source_datasets(study: StudyFile) -> list[dict[str, str]]:
    """Build SourceDatasets entries from recording manufacturers.

    Per BIDS spec, valid keys are ``URL``, ``DOI``, and ``Version``.
    We use ``Version`` to carry the manufacturer/model info since
    ``URL`` and ``DOI`` are not known at this level.
    """
    seen: set[str] = set()
    sources: list[dict[str, str]] = []
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for recording in session.recordings:
                if is_unfilled_builder_slot(study, recording):
                    continue
                key = f"{recording.manufacturer}|{recording.manufacturer_model}"
                if key in seen or not recording.manufacturer:
                    continue
                seen.add(key)
                parts = []
                if recording.manufacturer:
                    parts.append(recording.manufacturer)
                if recording.manufacturer_model:
                    parts.append(recording.manufacturer_model)
                sources.append({"Version": " ".join(parts)})
    return sources


# ── Enriched dataset_description.json ──────────────────────────────


def _write_enriched_dataset_description(
    output_dir: str,
    study: StudyFile,
    metadata: dict[str, Any],
    *,
    omit_authors: bool = False,
) -> None:
    """Overwrite dataset_description.json with all BIDS optional fields."""
    generated_by: dict[str, Any] = {
        "Name": APP_NAME,
        "Version": _SUPERNOVA_VERSION,
        "Description": (
            "Retained NB / physiologic-range / rhythm QC evidence, artifact "
            "removal, and statistical analysis pipeline."
        ),
    }
    if APP_PUBLIC_CODE_URL:
        generated_by["CodeURL"] = APP_PUBLIC_CODE_URL

    desc: dict[str, Any] = {
        "Name": metadata.get("dataset_name") or study.study_name,
        "BIDSVersion": _BIDS_VERSION,
        "DatasetType": "raw",
        "GeneratedBy": [generated_by],
    }
    # ``omit_authors`` is set by the shareable path, which always writes a
    # CITATION.cff. Per the BIDS spec, when CITATION.cff is present the
    # ``Authors`` field MUST be omitted here and ``License`` /
    # ``HowToAcknowledge`` SHOULD be omitted (validator:
    # SINGLE_SOURCE_CITATION_FIELDS), deferring to the CITATION.cff fields.
    citation_cff_present = omit_authors
    if not omit_authors:
        desc["Authors"] = metadata.get("author_names", [])
    if not citation_cff_present and metadata.get("license"):
        desc["License"] = metadata.get("license", "")

    # RECOMMENDED fields
    if metadata.get("keywords"):
        desc["Keywords"] = metadata["keywords"]

    if metadata.get("acknowledgements"):
        desc["Acknowledgements"] = metadata["acknowledgements"]

    if metadata.get("how_to_cite") and not citation_cff_present:
        # Deferred to CITATION.cff's ``message`` when that file is present.
        desc["HowToAcknowledge"] = metadata["how_to_cite"]

    if metadata.get("funding"):
        desc["Funding"] = metadata["funding"]

    ethics_approvals: list[str] = []
    if metadata.get("ethics_committee"):
        entry = metadata["ethics_committee"]
        if metadata.get("ethics_approval"):
            entry += f" ({metadata['ethics_approval']})"
        ethics_approvals.append(entry)
    if ethics_approvals:
        desc["EthicsApprovals"] = ethics_approvals

    refs_and_links: list[str] = []
    if metadata.get("doi"):
        refs_and_links.append(f"doi:{metadata['doi']}")
    if metadata.get("repo_url"):
        refs_and_links.append(metadata["repo_url"])
    if refs_and_links:
        desc["ReferencesAndLinks"] = refs_and_links

    if metadata.get("doi"):
        doi_val = metadata["doi"]
        if not doi_val.startswith("doi:"):
            doi_val = f"doi:{doi_val}"
        desc["DatasetDOI"] = doi_val

    # SourceDatasets: list source recordings by manufacturer
    source_datasets = _build_source_datasets(study)
    if source_datasets:
        desc["SourceDatasets"] = source_datasets

    path = os.path.join(output_dir, "dataset_description.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(desc, fh, indent=2)


# ── Main export orchestrator ──────────────────────────────────────


def _derive_dataset_provenance_inputs(
    metadata: dict[str, Any],
    analysis_cache: dict[str, Any],
    qc_config: Any | None,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, Any] | None,
    dict[str, Any],
]:
    """Recover lineage fields omitted by the desktop metadata dialog."""
    explicit_detection = metadata.get("detection_summary")
    if explicit_detection is not None and not isinstance(explicit_detection, dict):
        raise TypeError("detection_summary metadata must be a dict when provided")
    detection_summary = dict(explicit_detection or {})
    default_detection = metadata.get("default_detection_settings")
    if not detection_summary and isinstance(default_detection, dict):
        detection_summary = {
            "study_default": {
                "settings": dict(default_detection),
                "scope": "configuration_snapshot",
                "runtime_burden": "unavailable",
            },
        }

    explicit_interpolation = metadata.get("interpolation_summary")
    if explicit_interpolation is not None and not isinstance(
        explicit_interpolation,
        dict,
    ):
        raise TypeError("interpolation_summary metadata must be a dict when provided")
    interpolation_summary = dict(explicit_interpolation or {})
    if not interpolation_summary:
        totals: dict[str, float] = {}
        for recording_id, cached in sorted((analysis_cache or {}).items()):
            if not isinstance(cached, dict):
                continue
            for result in cached.get("segment_results", []) or []:
                if not isinstance(result, dict):
                    continue
                for signal_id, stats in (result.get("signal_stats") or {}).items():
                    if not isinstance(stats, dict):
                        continue
                    value = stats.get("n_interpolated", 0)
                    try:
                        numeric = float(value or 0)
                    except (TypeError, ValueError, OverflowError):
                        continue
                    key = f"{recording_id}:{signal_id}"
                    totals[key] = totals.get(key, 0.0) + numeric
        method = ""
        enabled = False
        imputation = getattr(qc_config, "imputation", None)
        if imputation is not None:
            method = str(getattr(imputation, "method", "") or "")
            enabled = bool(getattr(imputation, "enabled", False))
        interpolation_summary = {
            key: {
                "method": method or "unavailable",
                "enabled": enabled,
                "n_interpolated_across_exported_segments": int(total),
            }
            for key, total in totals.items()
        }
        if not interpolation_summary and imputation is not None:
            interpolation_summary = {
                "study_default": {
                    "method": method or "unavailable",
                    "enabled": enabled,
                    "runtime_counts": "unavailable",
                },
            }

    explicit_source = metadata.get("segment_source_config")
    if explicit_source is not None:
        if isinstance(explicit_source, dict):
            segment_source_config = dict(explicit_source)
        elif callable(getattr(explicit_source, "to_dict", None)):
            segment_source_config = explicit_source.to_dict()
        else:
            raise TypeError(
                "segment_source_config metadata must be a dict or expose to_dict()"
            )
    else:
        per_recording: dict[str, Any] = {}
        flattened_delays: dict[str, float] = {}
        for recording_id, cached in sorted((analysis_cache or {}).items()):
            if not isinstance(cached, dict):
                continue
            source_config = cached.get("segment_source_config")
            if callable(getattr(source_config, "to_dict", None)):
                source_config = source_config.to_dict()
            if not isinstance(source_config, dict):
                continue
            per_recording[str(recording_id)] = dict(source_config)
            for source, delay in (source_config.get("source_delays") or {}).items():
                try:
                    flattened_delays[f"{recording_id}:{source}"] = float(delay)
                except (TypeError, ValueError, OverflowError):
                    continue
        segment_source_config = (
            {
                "source_type": "per_recording",
                "reference_source_tag": "per_recording",
                "source_delays": flattened_delays,
                "per_recording": per_recording,
            }
            if per_recording
            else None
        )

    availability = {
        "detection": (
            "runtime_summary"
            if explicit_detection
            else (
                "configuration_only_runtime_burden_unavailable"
                if detection_summary
                else "unavailable"
            )
        ),
        "interpolation": (
            "runtime_summary"
            if explicit_interpolation
            else (
                "derived_from_exported_segment_counts"
                if interpolation_summary
                else "unavailable"
            )
        ),
        "segment_source": (
            "available" if segment_source_config else "unavailable"
        ),
        "segment_config": (
            "available" if metadata.get("segment_config") else "unavailable"
        ),
    }
    return (
        detection_summary,
        interpolation_summary,
        segment_source_config,
        availability,
    )


def _collect_codebook_signal_units(
    metadata: dict[str, Any],
    analysis_cache: dict[str, Any],
) -> dict[str, str]:
    """Collect canonical signal units retained in export metadata/cache."""
    collected: dict[str, set[str]] = {}

    def _unit_text(value: Any) -> str:
        if isinstance(value, dict):
            for field in ("canonical_unit", "unit", "units", "original_unit"):
                text = str(value.get(field, "") or "").strip()
                if text:
                    return text
            return ""
        return str(value or "").strip()

    def _register(signal_id: Any, value: Any) -> None:
        unit = _unit_text(value)
        raw = str(signal_id or "").strip()
        if not raw or not unit:
            return
        tail = raw.split(":", 1)[-1]
        candidates = {
            raw,
            tail,
            re.sub(r"\([^)]*\)\s*$", "", tail).strip(),
        }
        for candidate in candidates:
            alias = re.sub(
                r"[^a-z0-9]+", "_", candidate.lower(),
            ).strip("_")
            if alias:
                collected.setdefault(alias, set()).add(unit)

    def _consume(mapping: Any) -> None:
        if isinstance(mapping, dict):
            for signal_id, unit in mapping.items():
                _register(signal_id, unit)

    for field in ("signal_units", "unit_provenance"):
        _consume(metadata.get(field))
    for cached in (analysis_cache or {}).values():
        if not isinstance(cached, dict):
            continue
        for field in ("signal_units", "unit_provenance"):
            _consume(cached.get(field))
        for result in cached.get("segment_results", []) or []:
            result_meta = result.get("metadata") if isinstance(result, dict) else None
            if not isinstance(result_meta, dict):
                continue
            for field in ("signal_units", "unit_provenance"):
                _consume(result_meta.get(field))

    resolved: dict[str, str] = {}
    for alias, units in collected.items():
        ordered = sorted(units, key=str.casefold)
        resolved[alias] = (
            ordered[0]
            if len(ordered) == 1
            else "{" + ", ".join(ordered) + "} (varies by source)"
        )
    return resolved


def _clean_previous_shareable_export(output_dir: str) -> None:
    """Remove files owned by an earlier shareable-dataset manifest."""
    manifest_path = os.path.join(
        output_dir,
        "derivatives",
        "supernova",
        "provenance",
        "export_manifest.json",
    )
    if not os.path.isfile(manifest_path):
        return
    root = os.path.abspath(output_dir)
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError):
        manifest = {}

    for raw_path in manifest.get("written_files", []) or []:
        candidate = str(raw_path or "").strip()
        if not candidate:
            continue
        if not os.path.isabs(candidate):
            candidate = os.path.join(root, candidate)
        candidate = os.path.abspath(candidate)
        try:
            confined = os.path.commonpath([root, candidate]) == root
        except ValueError:
            confined = False
        if not confined or not os.path.lexists(candidate):
            continue
        if os.path.isdir(candidate) and not os.path.islink(candidate):
            shutil.rmtree(candidate)
        else:
            os.unlink(candidate)

    for name in ("CHANGES", "CITATION.cff", "LICENSE", "physio.json"):
        path = os.path.join(root, name)
        if os.path.isfile(path) or os.path.islink(path):
            os.unlink(path)


def _export_shareable_dataset_in_place(
    *,
    study: StudyFile,
    output_dir: str,
    metadata: dict[str, Any],
    analysis_cache: dict[str, Any],
    qc_config: Any | None = None,
    session_snapshots_by_recording: dict[str, Any] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Generate a complete shareable-dataset draft for researcher review.

    Parameters
    ----------
    study : StudyFile
        The study to export.
    output_dir : str
        Root directory for the dataset output.
    metadata : dict
        Metadata from :class:`DatasetMetadataDialog.get_metadata`.
    analysis_cache : dict
        Maps recording_id -> dict with segment_results, review_status.
    qc_config : QCConfig or None
        The QC configuration (for provenance and methods).
    session_snapshots_by_recording : dict or None
        Maps recording_id to the already-ingested ``SessionSignals`` snapshot
        used for the embedded BIDS datatype TSVs.  Without it the embedded
        writer can only use the hash-validated parsed-session disk cache.
    progress_callback : callable or None
        ``(current, total, message)`` progress reporter.

    Returns
    -------
    dict
        Summary with keys: output_dir, n_participants, n_recordings,
        n_results_rows, written_files, warnings.
    """

    def _progress(current: int, total: int, msg: str) -> None:
        if progress_callback:
            progress_callback(current, total, msg)

    from nova_services.diagnostic_recorder import diag

    total_steps = 10
    warnings: list[str] = []
    issues: list[dict[str, Any]] = []
    written_files: list[str] = []
    provenance_record: Any | None = None
    manifest_written = False
    provenance_written = False
    methods_written = False
    diag.event("export.dataset.started", {
        "output_dir": output_dir,
        "participants": len(study.participants),
        "analysis_cache_recordings": len(analysis_cache or {}),
    })
    derivatives_written = False

    def _append_issue(issue: dict[str, Any]) -> None:
        from nova_services.export_service import format_export_issue

        issues.append(issue)
        line = format_export_issue(issue)
        if line and line not in warnings:
            warnings.append(line)

    def _append_warning(message: str) -> None:
        if message not in warnings:
            warnings.append(message)

    tier1_context = build_tier1_export_context(
        tier1_settings_report=metadata.get("tier1_settings_report"),
        tier1_manual_edits=metadata.get("tier1_manual_edits"),
    )

    _clean_previous_shareable_export(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    filtered_analysis_cache = _filter_analysis_cache_to_study_recordings(
        study,
        analysis_cache,
    )
    if filtered_analysis_cache:
        from nova_services.export_service import (
            study_recording_data_availability_issues,
        )

        for issue in study_recording_data_availability_issues(
            study,
            filtered_analysis_cache,
            context_label="Dataset export",
        ):
            _append_issue(issue)
    raw_segment_notes = study.analysis_state.get("segment_notes", {})
    segment_notes_snapshot = (
        dict(raw_segment_notes) if isinstance(raw_segment_notes, dict) else {}
    )
    recording_notes_snapshot: dict[str, str] = {}
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for rec in session.recordings:
                if is_unfilled_builder_slot(study, rec):
                    continue
                note = getattr(rec, "notes", "")
                if note:
                    recording_notes_snapshot[rec.id] = str(note)
    derivatives_blocking_errors: list[str] = []
    tier1_settings_report = metadata.get("tier1_settings_report")
    analytical_outputs_requested = bool(
        filtered_analysis_cache
        and (
            metadata.get("include_derivatives", True)
            or (metadata.get("include_provenance", True) and qc_config is not None)
            or (metadata.get("include_methods", True) and qc_config is not None)
        )
    )
    if analytical_outputs_requested:
        tier1_export_readiness = build_tier1_study_export_readiness(
            study=study,
            tier1_settings_report=tier1_settings_report,
            analysis_state=getattr(study, "analysis_state", None),
        )
        derivatives_blocking_errors = [
            str(message).strip()
            for message in tier1_export_readiness.get("blocking_errors", []) or []
            if str(message).strip()
        ]
    analyzed_recording_count = _count_recordings_with_exportable_results(
        study,
        filtered_analysis_cache,
    )
    if derivatives_blocking_errors:
        for message in derivatives_blocking_errors:
            warnings.append(
                "Dataset analytical derivatives were withheld because "
                + message[0].lower()
                + message[1:]
            )
        diag.event("export.dataset.blocked", {
            "stage": "tier1_readiness",
            "blocking_errors": list(derivatives_blocking_errors),
        }, level="warn")
        derivative_coverage_text = (
            "Derivative results were withheld because Tier 1 export readiness "
            "is not current: "
            + " ".join(derivatives_blocking_errors)
        )
    else:
        derivative_coverage_text = (
            f"{analyzed_recording_count} recording(s) contributed analyzed derivatives"
            if analyzed_recording_count
            else "No analyzed recordings were available at export time"
        )

    # ── Step 1: Raw BIDS structure ────────────────────────────────
    _progress(1, total_steps, "Writing BIDS raw data structure...")

    # The shareable-dataset wrapper already owns the outer transaction, so
    # build the embedded BIDS tree directly inside that stage.  Nesting the
    # public transactional wrapper would create a second ``.stage`` tree and
    # expose validators/progress hooks to transient double-staged paths.
    copy_source_files = metadata.get("copy_source_files", False)
    preserve_sourcedata = metadata.get("preserve_sourcedata")
    if preserve_sourcedata is None:
        preserve_sourcedata = copy_source_files
    bids_result = _export_bids_in_place(
        study,
        output_dir,
        copy_source_files=copy_source_files,
        preserve_sourcedata=preserve_sourcedata,
        analysis_cache=filtered_analysis_cache or None,
        session_snapshots_by_recording=session_snapshots_by_recording,
        segment_source_config=metadata.get("segment_source_config"),
        # The analysis cache is forwarded only so the embedded writer emits
        # session `_events.tsv`; this function owns the derivatives tree.
        write_derivatives=False,
    )
    # bids_export already formatted each of its issues into its warnings, so
    # take the raw issue records here rather than re-formatting them.
    for line in bids_result.get("warnings", []):
        _append_warning(line)
    issues.extend(bids_result.get("issues", []))
    n_recordings = bids_result["n_recordings"]
    participant_labels: dict[str, str] = bids_result["participant_labels"]

    bids_error_issues = [
        issue for issue in bids_result.get("issues", [])
        if str(issue.get("severity", "")).lower() == "error"
    ]
    if bids_error_issues:
        # The raw BIDS tree is incomplete (e.g. a recording has source files
        # but no validated parsed snapshot, so no *_physio.tsv.gz was
        # written). Publishing the remaining nine steps on top of that would
        # ship a complete-looking dataset root over missing data.
        diag.event("export.dataset.blocked", {
            "stage": "embedded_bids",
            "error_issue_count": len(bids_error_issues),
            "categories": sorted({
                str(issue.get("category", "")) for issue in bids_error_issues
            }),
        }, level="error")
        diag.event("export.dataset.completed", {
            "output_dir": output_dir,
            "success": False,
            "written_files": len(written_files),
            "warnings": len(warnings),
            "issues": len(issues),
            "derivatives_written": derivatives_written,
            "provenance_written": provenance_written,
            "methods_written": methods_written,
        }, level="error")
        return {
            "output_dir": output_dir,
            "n_participants": len(study.participants),
            "n_recordings": n_recordings,
            "n_results_rows": 0,
            "written_files": written_files,
            "warnings": warnings,
            "issues": issues,
            "success": False,
            "derivatives_written": derivatives_written,
            "provenance_written": provenance_written,
            "manifest_written": manifest_written,
            "methods_written": methods_written,
            "validation": None,
            "group_folders_written": 0,
        }

    # Segment timing is published as BIDS `_events.tsv` by the embedded
    # writer. Report the gap rather than shipping derivative rows labelled
    # `segment=<name>` with no way to locate that segment in the raw data.
    if not list(Path(output_dir).rglob("*_events.tsv")):
        _append_warning(
            "No _events.tsv was written: no segment definitions were "
            "available at export time, so the published dataset does not "
            "carry segment onsets for the derivative rows."
        )
        diag.event("export.dataset.events_omitted", {
            "analysis_cache_recordings": len(filtered_analysis_cache),
        }, level="warn")

    # Overwrite dataset_description.json with enriched metadata
    _write_enriched_dataset_description(
        output_dir,
        study,
        metadata,
        omit_authors=True,
    )

    # Write root-level inheritance sidecar with institution info
    # (BIDS Inheritance Principle: applies to all files beneath)
    _write_root_sidecar(output_dir, metadata)

    group_index_files: list[str] = []
    group_index_folder_count = 0
    if metadata.get("include_group_folders", False):
        group_index_files = _write_group_folder_index(
            output_dir,
            study,
            participant_labels=participant_labels,
        )
        group_index_folder_count = len(
            {os.path.dirname(path) for path in group_index_files}
        )
        written_files.extend(group_index_files)
        if group_index_files:
            _append_warning(
                "Non-BIDS group folder index was written; this export is a "
                "shareable Physiogazing package rather than a strict BIDS root."
            )

    # ── Step 2: README ────────────────────────────────────────────
    _progress(2, total_steps, "Generating README...")

    readme_text = _generate_readme(
        study,
        metadata,
        participant_labels=participant_labels,
        n_recordings=n_recordings,
        analysis_cache_size=analyzed_recording_count,
        derivative_coverage_text=derivative_coverage_text,
    )
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as fh:
        fh.write(readme_text)
    written_files.append(readme_path)

    # CITATION.cff (BIDS says this takes precedence for citation metadata)
    cff_text = _generate_citation_cff(metadata)
    cff_path = os.path.join(output_dir, "CITATION.cff")
    with open(cff_path, "w", encoding="utf-8") as fh:
        fh.write(cff_text)
    written_files.append(cff_path)

    # ── Step 3: CHANGES ───────────────────────────────────────────
    _progress(3, total_steps, "Writing CHANGES...")

    changes_path = os.path.join(output_dir, "CHANGES")
    with open(changes_path, "w", encoding="utf-8") as fh:
        fh.write(_generate_changes(metadata.get("dataset_version", "1.0.0")))
    written_files.append(changes_path)

    # ── Step 4: LICENSE ───────────────────────────────────────────
    _progress(4, total_steps, "Writing LICENSE...")

    license_id = metadata.get("license", "")
    license_text = _LICENSE_TEXTS.get(license_id, "")
    if not license_text and license_id:
        license_text = f"License: {license_id}\n\nSee the full text of this license for details.\n"
    if license_text:
        license_path = os.path.join(output_dir, "LICENSE")
        with open(license_path, "w", encoding="utf-8") as fh:
            fh.write(license_text)
        written_files.append(license_path)

    # ── Step 5: code/ directory (QC config) ───────────────────────
    _progress(5, total_steps, "Writing QC configuration...")

    code_dir = os.path.join(output_dir, "code")
    os.makedirs(code_dir, exist_ok=True)

    if qc_config is not None:
        try:
            from dataclasses import asdict
            config_dict = asdict(qc_config)
            config_path = os.path.join(code_dir, "qc_config.json")
            with open(config_path, "w", encoding="utf-8") as fh:
                json.dump(config_dict, fh, indent=2, default=str)
            written_files.append(config_path)
        except Exception as exc:
            _append_issue(
                {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "qc_config",
                    "message": (
                        "Dataset QC configuration sidecar could not be "
                        f"written: {exc}"
                    ),
                }
            )

    # ── Step 6: Build results rows ────────────────────────────────
    _progress(6, total_steps, "Building export results...")

    results_format = metadata.get("results_format", "long")
    float_precision = metadata.get("float_precision", 6)
    derivative_precision = None
    wide_rows: list[dict[str, Any]] = []
    results_build_failed = False

    if filtered_analysis_cache and not derivatives_blocking_errors:
        from nova_services.export_service import (
            build_study_export_rows,
            export_csv_bulk,
            export_xlsx_bulk,
        )
        try:
            wide_rows = build_study_export_rows(
                _study_with_public_demographics(study),
                filtered_analysis_cache,
                format=results_format,
                long_row_organization="segment",
            )
        except Exception as exc:
            results_build_failed = True
            _append_issue(
                {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "results",
                    "message": f"Dataset results rows could not be built: {exc}",
                }
            )

    # ── Step 7: Derivatives ───────────────────────────────────────
    if analyzed_recording_count and not wide_rows and not derivatives_blocking_errors:
        if results_build_failed:
            derivative_coverage_text = (
                "Derivative results were not exported because results rows "
                "could not be built; see export warnings."
            )
        else:
            warnings.append(
                "No derivative result rows were produced from the analyzed "
                "recordings."
            )
            derivative_coverage_text = (
                "Derivative results were not exported because no exportable "
                "result rows were produced; see export warnings."
            )

        with open(readme_path, "w", encoding="utf-8") as fh:
            fh.write(
                _generate_readme(
                    study,
                    metadata,
                    participant_labels=participant_labels,
                    n_recordings=n_recordings,
                    analysis_cache_size=analyzed_recording_count,
                    derivative_coverage_text=derivative_coverage_text,
                ),
            )

    if (
        metadata.get("include_derivatives", True)
        and wide_rows
        and not derivatives_blocking_errors
    ):
        _progress(7, total_steps, "Writing derivatives...")

        deriv_dir = os.path.join(output_dir, "derivatives", "supernova")
        os.makedirs(deriv_dir, exist_ok=True)
        _write_derivatives_description(
            deriv_dir,
            metadata,
            tier1_settings_report=metadata.get("tier1_settings_report"),
            tier1_manual_edits=metadata.get("tier1_manual_edits"),
        )

        # Results
        results_dir = os.path.join(deriv_dir, "results")
        os.makedirs(results_dir, exist_ok=True)
        segment_review_artifacts = build_segment_review_artifacts(
            study,
            filtered_analysis_cache,
        )
        has_segment_review_cells = bool(
            segment_review_artifacts["summary"]["signal_segment_cell_count"]
        )

        summary_stem = f"desc-{_bids_safe('cleaned' + results_format)}_summary"
        tsv_path = os.path.join(results_dir, f"{summary_stem}.tsv")
        try:
            export_csv_bulk(
                wide_rows,
                tsv_path,
                delimiter="\t",
                precision=derivative_precision,
            )
            written_files.append(tsv_path)
            derivatives_written = True
        except Exception as exc:
            _append_warning(f"TSV export failed: {exc}")
            _append_issue(
                {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "derivative_results_tsv",
                    "message": (
                        "Dataset derivative TSV export failed after results "
                        f"rows were built: {exc}"
                    ),
                }
            )

        try:
            xlsx_path = os.path.join(results_dir, f"{summary_stem}.xlsx")
            export_xlsx_bulk(wide_rows, xlsx_path, precision=derivative_precision)
            written_files.append(xlsx_path)
        except Exception as exc:
            _append_warning(f"XLSX export skipped: {exc}")
            _append_issue(
                {
                    "severity": "warning",
                    "category": "artifact_generation",
                    "artifact": "derivative_results_xlsx",
                    "message": f"Dataset derivative XLSX export was skipped: {exc}",
                }
            )

        # Description sidecar for results (BIDS derivatives RECOMMENDED)
        results_desc = {
            "Description": (
                "Cleaned metrics after retained NB / physiologic-range / "
                "rhythm QC evidence and artifact removal. Contains per-participant, "
                "per-session, per-segment summary statistics."
            ),
            "MetricWithholdingPolicy": (
                "Segment-scoped review status columns document whether each "
                "signal contributed metrics within each segment. Metrics are "
                "withheld for segment-signal cells marked rejected or "
                "not_applicable."
            ),
            "Sources": _results_participant_sources(
                _participant_ids_from_results_rows(wide_rows),
                participant_labels=participant_labels,
                append_warning=_append_warning,
            ),
        }
        if has_segment_review_cells:
            results_desc.update({
                "SegmentSignalReviewSchemaVersion": (
                    segment_review_artifacts["schema_version"]
                ),
                "SegmentSignalReviewMapHash": (
                    segment_review_artifacts["review_map_hash"]
                ),
                "SegmentSignalReviewProvenance": (
                    "../provenance/segment_signal_review.json"
                ),
            })
        results_json_path = os.path.join(
            results_dir, f"{summary_stem}.json",
        )
        with open(results_json_path, "w", encoding="utf-8") as fh:
            json.dump(results_desc, fh, indent=2)
        written_files.append(results_json_path)
        diag.event("export.dataset.derivatives_written", {
            "rows": len(wide_rows),
            "results_tsv": tsv_path,
            "results_json": results_json_path,
        })

        # Codebook
        if metadata.get("include_codebook", True):
            _progress(7, total_steps, "Writing codebook...")
            codebook_dir = os.path.join(deriv_dir, "codebook")
            os.makedirs(codebook_dir, exist_ok=True)

            codebook = _build_codebook(
                wide_rows,
                float_precision=float_precision,
                signal_units=_collect_codebook_signal_units(
                    metadata,
                    filtered_analysis_cache,
                ),
            )
            codebook_path = os.path.join(codebook_dir, "codebook.json")
            with open(codebook_path, "w", encoding="utf-8") as fh:
                json.dump(codebook, fh, indent=2, default=str)
            written_files.append(codebook_path)

            # Human-readable codebook (TSV)
            codebook_tsv_path = os.path.join(codebook_dir, "codebook.tsv")
            _write_codebook_tsv(codebook, codebook_tsv_path)
            written_files.append(codebook_tsv_path)

        if tier1_context.study_default_payload:
            deriv_code_dir = os.path.join(deriv_dir, "code")
            os.makedirs(deriv_code_dir, exist_ok=True)
            tier1_config_path = os.path.join(deriv_code_dir, "tier1_config.json")
            with open(tier1_config_path, "w", encoding="utf-8") as fh:
                json.dump(
                    tier1_context.study_default_payload,
                    fh,
                    indent=2,
                    sort_keys=True,
                )
            written_files.append(tier1_config_path)

        tier1_report = metadata.get("tier1_settings_report")
        tier1_manual_edits_payload = (
            metadata.get("tier1_manual_edits")
            or tier1_context.manual_edit_summary
        )
        if tier1_report or tier1_manual_edits_payload:
            deriv_prov_dir = os.path.join(deriv_dir, "provenance")
            os.makedirs(deriv_prov_dir, exist_ok=True)
            if tier1_report:
                tier1_prov_path = os.path.join(
                    deriv_prov_dir,
                    "tier1_settings_provenance.json",
                )
                with open(tier1_prov_path, "w", encoding="utf-8") as fh:
                    json.dump(tier1_report, fh, indent=2, sort_keys=True)
                written_files.append(tier1_prov_path)
            if tier1_manual_edits_payload:
                tier1_edits_path = os.path.join(
                    deriv_prov_dir,
                    "tier1_manual_edits.json",
                )
                with open(tier1_edits_path, "w", encoding="utf-8") as fh:
                    json.dump(
                        tier1_manual_edits_payload,
                        fh,
                        indent=2,
                        sort_keys=True,
                        default=str,
                    )
                written_files.append(tier1_edits_path)

        # Recording and segment notes
        all_notes = segment_notes_snapshot
        recording_notes = recording_notes_snapshot
        if all_notes or recording_notes:
            notes_prov_dir = os.path.join(deriv_dir, "provenance")
            os.makedirs(notes_prov_dir, exist_ok=True)
            notes_path = os.path.join(notes_prov_dir, "researcher_notes.json")
            with open(notes_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "recording_notes": recording_notes,
                        "segment_notes": all_notes,
                    },
                    fh,
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
            written_files.append(notes_path)

        user_exclusion_regions = {
            str(recording_id): rec_data.get("user_exclusion_regions")
            for recording_id, rec_data in filtered_analysis_cache.items()
            if isinstance(rec_data, dict)
            and rec_data.get("user_exclusion_regions")
        }
        if user_exclusion_regions:
            exclusion_prov_dir = os.path.join(deriv_dir, "provenance")
            os.makedirs(exclusion_prov_dir, exist_ok=True)
            exclusions_path = os.path.join(
                exclusion_prov_dir,
                "user_exclusion_regions.json",
            )
            with open(exclusions_path, "w", encoding="utf-8") as fh:
                json.dump(
                    user_exclusion_regions,
                    fh,
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
            written_files.append(exclusions_path)

        if has_segment_review_cells:
            review_prov_dir = os.path.join(deriv_dir, "provenance")
            os.makedirs(review_prov_dir, exist_ok=True)
            review_path = os.path.join(
                review_prov_dir,
                "segment_signal_review.json",
            )
            with open(review_path, "w", encoding="utf-8") as fh:
                json.dump(
                    segment_review_artifacts,
                    fh,
                    indent=2,
                    sort_keys=True,
                    default=str,
                )
            written_files.append(review_path)

    else:
        if derivatives_blocking_errors:
            _progress(
                7,
                total_steps,
                "Skipping derivatives (Tier 1 readiness blocked)...",
            )
        else:
            _progress(7, total_steps, "Skipping derivatives (no results)...")

    segment_results_computed = bool(analyzed_recording_count)
    stats_computed = (
        _normalise_stats_computed(metadata, wide_rows)
        if segment_results_computed
        else set()
    )
    if wide_rows:
        derivative_export_status = "completed"
        derivative_export_reason = ""
    elif results_build_failed:
        derivative_export_status = "blocked"
        derivative_export_reason = (
            "derivative result rows could not be built; see export warnings"
        )
    elif analyzed_recording_count:
        derivative_export_status = "blocked"
        derivative_export_reason = "no exportable derivative result rows were produced"
    else:
        derivative_export_status = "not_run"
        derivative_export_reason = "no analyzed recordings were available at export time"

    # ── Step 8: Provenance ────────────────────────────────────────
    if (
        metadata.get("include_provenance", True)
        and qc_config is not None
        and not derivatives_blocking_errors
    ):
        _progress(8, total_steps, "Writing provenance records...")

        prov_dir = os.path.join(
            output_dir, "derivatives", "supernova", "provenance",
        )
        os.makedirs(prov_dir, exist_ok=True)

        try:
            from nova_research.segment_reports.provenance import (
                build_provenance_record,
                format_provenance_json,
                format_provenance_text,
            )
            from nova_services.export_service import _gather_library_versions
            from nova_services.segment_result_persistence import (
                collect_raw_parent_lineage,
            )
            # Collect signal aliases and segment defs from analysis state
            signal_aliases = _collect_signal_aliases(
                study,
                filtered_analysis_cache,
            )
            segment_defs = _collect_segment_defs(
                study,
                filtered_analysis_cache,
            )
            device_manufacturer, _ = _collect_device_identity(
                study,
                recording_ids=filtered_analysis_cache.keys(),
            )
            device_format = _collect_recording_format(
                study,
                recording_ids=filtered_analysis_cache.keys(),
            )
            (
                provenance_detection_summary,
                provenance_interpolation_summary,
                provenance_segment_source_config,
                provenance_lineage_availability,
            ) = _derive_dataset_provenance_inputs(
                metadata,
                filtered_analysis_cache,
                qc_config,
            )
            row_fingerprints = sorted({
                str(row.get("analysis_fingerprint", "") or "")
                for row in wide_rows
                if str(row.get("analysis_fingerprint", "") or "")
            })
            analysis_fingerprint = str(
                metadata.get("analysis_fingerprint", "") or "",
            )
            if not analysis_fingerprint and len(row_fingerprints) == 1:
                analysis_fingerprint = row_fingerprints[0]
            elif not analysis_fingerprint and row_fingerprints:
                analysis_fingerprint = hashlib.sha256(
                    "|".join(row_fingerprints).encode("utf-8"),
                ).hexdigest()[:16]

            provenance_record = build_provenance_record(
                qc_config=qc_config,
                source_files=_collect_source_files(
                    study, include_names=preserve_sourcedata,
                ),
                signal_aliases=signal_aliases,
                segment_defs=segment_defs,
                device_manufacturer=device_manufacturer,
                device_format=device_format,
                detection_summary=provenance_detection_summary,
                interpolation_summary=provenance_interpolation_summary,
                tier1_settings_report=metadata.get("tier1_settings_report"),
                tier1_edits_summary=tier1_context.manual_edit_summary,
                tier1_config=metadata.get("tier1_config"),
                tier1_n_derived=int(metadata.get("tier1_n_derived", 0) or 0),
                segment_config=metadata.get("segment_config"),
                segment_source_config=provenance_segment_source_config,
                stats_computed=stats_computed,
                software_versions=(
                    metadata.get("software_versions")
                    if isinstance(metadata.get("software_versions"), dict)
                    else _gather_library_versions()
                ),
                analysis_fingerprint=analysis_fingerprint,
                lineage_availability=provenance_lineage_availability,
                raw_parent_lineage=collect_raw_parent_lineage(
                    filtered_analysis_cache,
                ),
                segment_results_computed=segment_results_computed,
                export_status=derivative_export_status,
                export_reason=derivative_export_reason,
            )

            prov_json_path = os.path.join(prov_dir, "provenance.json")
            with open(prov_json_path, "w", encoding="utf-8") as fh:
                fh.write(format_provenance_json(provenance_record))
            written_files.append(prov_json_path)

            prov_txt_path = os.path.join(prov_dir, "provenance.txt")
            with open(prov_txt_path, "w", encoding="utf-8") as fh:
                fh.write(format_provenance_text(provenance_record))
            written_files.append(prov_txt_path)
            provenance_written = True

        except Exception as exc:
            _append_warning(f"Provenance generation failed: {exc}")
            _append_issue(
                {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "provenance",
                    "message": (
                        "Dataset provenance generation failed after data "
                        f"files were written: {exc}"
                    ),
                }
            )

        # Export manifest
        try:
            from nova_services.export_service import (
                build_export_manifest,
                write_export_manifest,
            )
            manifest_options = {
                "scope": "shareable_dataset",
                "format_orientation": str(results_format),
                "results_format": str(results_format),
                "float_precision": derivative_precision,
            }
            manifest_scope = metadata.get("segment_processing_scope")
            manifest_segment_defs = metadata.get("segment_defs")
            if not isinstance(manifest_segment_defs, list):
                manifest_segment_defs = _collect_segment_defs(
                    study,
                    filtered_analysis_cache,
                    allow_incomplete=True,
                )
            if not isinstance(manifest_scope, dict) and manifest_segment_defs:
                manifest_scope = {
                    "schema_version": "supernova_dataset_segment_scope.v1",
                    "scope": "shareable_dataset",
                    "recording_count": len(filtered_analysis_cache),
                    "segment_count": len(manifest_segment_defs),
                    "source": "analysis_cache_segment_results",
                }
            manifest = build_export_manifest(
                written_paths=written_files,
                wide_rows=wide_rows or None,
                session_keys=sorted(str(k) for k in filtered_analysis_cache.keys()),
                export_options=manifest_options,
                qc_config=qc_config,
                segment_defs=(
                    manifest_segment_defs if manifest_segment_defs else None
                ),
                segment_processing_scope=(
                    manifest_scope
                    if isinstance(manifest_scope, dict)
                    else None
                ),
                validation_warnings=warnings,
                validation_issue_details=issues,
                provenance_record=provenance_record,
            )
            manifest_path = os.path.join(prov_dir, "export_manifest.json")
            manifest_path = write_export_manifest(manifest, manifest_path)
            written_files.append(manifest_path)
            manifest_written = True
        except Exception as exc:
            _append_warning(f"Manifest generation failed: {exc}")
            _append_issue(
                {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "export_manifest",
                    "message": (
                        "Dataset export manifest generation failed after "
                        f"data files were written: {exc}"
                    ),
                }
            )

    else:
        if derivatives_blocking_errors:
            _progress(
                8,
                total_steps,
                "Skipping provenance (Tier 1 readiness blocked)...",
            )
        else:
            _progress(8, total_steps, "Skipping provenance...")

    # ── Step 9: Methods section ───────────────────────────────────
    if (
        metadata.get("include_methods", True)
        and qc_config is not None
        and not derivatives_blocking_errors
    ):
        _progress(9, total_steps, "Generating methods section...")

        methods_dir = os.path.join(
            output_dir, "derivatives", "supernova", "methods",
        )
        os.makedirs(methods_dir, exist_ok=True)

        try:
            from nova_research.segment_reports.methods_emitter import (
                generate_methods_paragraph,
                generate_references_list,
            )
            from nova_research.segment_reports.provenance import (
                format_verification_warnings,
                verify_methods_against_provenance,
            )
            signal_aliases = _collect_signal_aliases(
                study,
                filtered_analysis_cache,
            )
            segment_defs = _collect_segment_defs(
                study,
                filtered_analysis_cache,
            )

            _signal_cats = _collect_signal_categories(
                study,
                filtered_analysis_cache,
            )
            _mfr, _model = _collect_device_identity(
                study,
                recording_ids=filtered_analysis_cache.keys(),
            )
            _format = _collect_recording_format(
                study,
                recording_ids=filtered_analysis_cache.keys(),
            )

            # Counts for Data Records section. Exclude unfilled builder slots so
            # the published README does not overstate recordings-with-data.
            from nova_services.study_service import count_real_recordings
            n_sessions = sum(
                len(p.sessions) for p in study.participants.values()
            )
            n_recs = count_real_recordings(study)

            default_detection_settings = metadata.get("default_detection_settings")
            if default_detection_settings is None:
                raise ValueError(
                    "default_detection_settings metadata is required for "
                    "methods export. Physiogazing will not substitute "
                    "FALLBACK_SETTINGS because the methods text must reflect "
                    "the actual detection settings used."
                )

            # Full unified methods snippet (all sections)
            methods_text = generate_methods_paragraph(
                qc_config=qc_config,
                tier1_config=metadata.get("tier1_config"),
                signal_aliases=signal_aliases,
                signal_categories=_signal_cats or None,
                segment_defs=segment_defs,
                device_manufacturer=_mfr,
                device_model=_model,
                device_format=_format,
                n_participants=len(study.participants),
                n_sessions=n_sessions,
                n_recordings=n_recs,
                has_derivatives=bool(wide_rows),
                stats_computed=stats_computed,
                default_detection_settings=default_detection_settings,
                tier1_settings_report=metadata.get("tier1_settings_report"),
                segment_config=metadata.get("segment_config"),
                segment_results_computed=segment_results_computed,
            )

            methods_path = os.path.join(methods_dir, "methods_paragraph.txt")
            with open(methods_path, "w", encoding="utf-8") as fh:
                fh.write(methods_text)
            written_files.append(methods_path)

            verification_warnings = []
            verification_internal_error = False
            if provenance_record is not None:
                try:
                    verification_warnings = verify_methods_against_provenance(
                        methods_text,
                        provenance_record,
                    )
                except Exception as exc:
                    verification_internal_error = True
                    verification_warnings = [
                        "Verification could not be completed because the "
                        "verifier raised an internal error: "
                        f"{exc.__class__.__name__}: {exc}"
                    ]
                    warnings.append(
                        f"Methods verification: {verification_warnings[0]}"
                    )
            else:
                verification_warnings = [
                    "Verification skipped because no provenance record was available.",
                ]

            verify_path = os.path.join(methods_dir, "verification_warnings.txt")
            with open(verify_path, "w", encoding="utf-8") as fh:
                fh.write(format_verification_warnings(verification_warnings))
            written_files.append(verify_path)
            if (
                verification_warnings
                and provenance_record is not None
                and not verification_internal_error
            ):
                warnings.extend(
                    f"Methods verification: {warning}"
                    for warning in verification_warnings
                )

            # References (include Tier 1 and BIDS tags)
            ref_tags = set(stats_computed or set())
            if _signal_cats & {"ECG_RAW"}:
                ref_tags.add("tier1_ecg")
            if _signal_cats & {"RESPIRATORY"}:
                ref_tags.add("tier1_resp")
            if _signal_cats & {"PPG"}:
                ref_tags.add("tier1_ppg")
            if _signal_cats:
                ref_tags.add("bids_dataset")
            refs_text = generate_references_list(ref_tags or None)
            refs_path = os.path.join(methods_dir, "references.txt")
            with open(refs_path, "w", encoding="utf-8") as fh:
                fh.write(refs_text)
            written_files.append(refs_path)
            methods_written = True

        except Exception as exc:
            _append_warning(f"Methods generation failed: {exc}")
            _append_issue(
                {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "methods",
                    "message": (
                        "Dataset methods generation failed after data files "
                        f"were written: {exc}"
                    ),
                }
            )

    else:
        if derivatives_blocking_errors:
            _progress(
                9,
                total_steps,
                "Skipping methods (Tier 1 readiness blocked)...",
            )
        else:
            _progress(9, total_steps, "Skipping methods...")

    # ── Step 10a: optional official BIDS validation (opt-in) ──────
    # Runs only after the *complete* dataset (raw + enriched root files +
    # derivatives + methods/provenance) is on disk, so the validator sees the
    # final structure. Report-only: validator errors are surfaced but never
    # flip export success.
    validation: dict[str, Any] | None = None
    if metadata.get("validate_after_export", False) and group_index_files:
        validation = {
            "ran": False,
            "reason_not_run": (
                "non-BIDS group folder index was requested for this shareable "
                "export"
            ),
            "error_count": None,
            "warning_count": None,
            "report_path": None,
        }
        _append_warning(
            "Automatic BIDS validation was skipped because non-BIDS group "
            "folders were requested. Export without group folders to validate "
            "the strict BIDS root."
        )
        diag.event(
            "export.dataset.validation",
            {
                "ran": False,
                "error_count": None,
                "warning_count": None,
                "reason_not_run": validation["reason_not_run"],
            },
            level="warn",
        )
    elif metadata.get("validate_after_export", False):
        _progress(total_steps, total_steps, "Validating BIDS dataset...")
        from nova_services.bids_validation import (
            MANUAL_VALIDATE_HINT,
            validate_and_record,
        )

        validation = validate_and_record(output_dir, enabled=True)
        if validation.get("ran"):
            if validation.get("error_count"):
                _append_warning(
                    "BIDS validator reported "
                    f"{validation.get('error_count')} error(s) and "
                    f"{validation.get('warning_count')} warning(s). The dataset "
                    "does not pass the official BIDS validation gate until "
                    "these errors are resolved; see "
                    "code/bids_validator_report.txt."
                )
            else:
                _append_warning(
                    validation.get("summary")
                    or "BIDS validation completed; see "
                    "code/bids_validator_report.txt."
                )
        else:
            _append_warning(
                "Automatic BIDS validation was not run: "
                f"{validation.get('reason_not_run')}. Validate manually with "
                f"'{MANUAL_VALIDATE_HINT}' before sharing or publishing."
            )
        if validation.get("report_path"):
            written_files.append(validation["report_path"])
        diag.event(
            "export.dataset.validation",
            {
                "ran": bool(validation.get("ran")),
                "error_count": validation.get("error_count"),
                "warning_count": validation.get("warning_count"),
                "reason_not_run": validation.get("reason_not_run"),
            },
            level="warn" if validation.get("error_count") else "info",
        )

    # ── Step 10: Done ─────────────────────────────────────────────
    _progress(total_steps, total_steps, "Dataset generation complete.")

    success = not any(
        str(issue.get("severity", "")).lower() == "error"
        for issue in issues
    )
    diag.event("export.dataset.completed", {
        "output_dir": output_dir,
        "success": success,
        "written_files": len(written_files),
        "warnings": len(warnings),
        "issues": len(issues),
        "derivatives_written": derivatives_written,
        "provenance_written": provenance_written,
        "methods_written": methods_written,
    }, level="info" if success else "error")

    return {
        "output_dir": output_dir,
        "n_participants": len(study.participants),
        "n_recordings": n_recordings,
        "n_results_rows": len(wide_rows),
        "written_files": written_files,
        "warnings": warnings,
        "issues": issues,
        "success": success,
        "derivatives_written": derivatives_written,
        "provenance_written": provenance_written,
        "manifest_written": manifest_written,
        "methods_written": methods_written,
        "validation": validation,
        "group_folders_written": group_index_folder_count,
    }


def export_shareable_dataset(
    *,
    study: StudyFile,
    output_dir: str,
    metadata: dict[str, Any],
    analysis_cache: dict[str, Any],
    qc_config: Any | None = None,
    session_snapshots_by_recording: dict[str, Any] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Build the shareable dataset in a sibling stage, then publish it."""
    from nova_services.bids_export import (
        _is_supernova_export_destination,
        _publish_staged_directory,
        _remap_export_result_paths,
        _report_legacy_recovery,
        _rewrite_staged_json_paths,
        _write_failed_export_report,
    )

    target = Path(output_dir).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    existing_entries = list(target.iterdir()) if target.is_dir() else []
    owned_destination = _is_supernova_export_destination(target)
    if existing_entries and not owned_destination:
        preview = ", ".join(entry.name for entry in existing_entries[:8])
        raise ValueError(
            "Shareable-dataset destination is non-empty and is not a "
            "recognized Physiogazing export. Choose an empty directory or a "
            f"prior Physiogazing destination. Existing entries: {preview}"
        )

    stage = Path(tempfile.mkdtemp(
        prefix=f".{target.name}.stage-",
        dir=str(target.parent),
    ))
    try:
        result = _export_shareable_dataset_in_place(
            study=study,
            output_dir=str(stage),
            metadata=metadata,
            analysis_cache=analysis_cache,
            qc_config=qc_config,
            session_snapshots_by_recording=session_snapshots_by_recording,
            progress_callback=progress_callback,
        )
        if not bool(result.get("success")):
            result = _remap_export_result_paths(result, stage, target)
            result["published"] = False
            result["failure_report_path"] = _write_failed_export_report(
                target,
                result,
                export_kind="dataset",
            )
            return result
        required = (
            stage / "dataset_description.json",
            stage / "participants.tsv",
            stage / "participants.json",
            stage / "README.md",
            stage / "CHANGES",
        )
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise RuntimeError(
                "Staged shareable export failed structural validation; "
                "missing: " + ", ".join(missing)
            )
        _rewrite_staged_json_paths(stage, target)
        recovery = _publish_staged_directory(
            stage,
            target,
            preserve_unknown_root_entries=owned_destination,
        )
        result = _remap_export_result_paths(result, stage, target)
        result["published"] = True
        _report_legacy_recovery(result, recovery)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


# ── Helpers ────────────────────────────────────────────────────────


def _write_codebook_tsv(codebook: dict[str, Any], path: str) -> None:
    """Write a human-readable TSV version of the codebook."""

    def _esc(val: object) -> str:
        """Escape tabs, newlines, and carriage returns for TSV safety."""
        return str(val).replace("\t", " ").replace("\n", " ").replace("\r", "")

    columns = codebook.get("columns", [])
    header = "name\ttype\tunit\tdescription\tn_non_missing\tmin\tmax\tlevels\n"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(header)
        for col in columns:
            levels = ";".join(
                _esc(value).replace(";", ",")
                for value in col.get("levels", [])
            )
            row = (
                f"{_esc(col.get('name', ''))}\t"
                f"{_esc(col.get('type', ''))}\t"
                f"{_esc(col.get('unit', ''))}\t"
                f"{_esc(col.get('description', ''))}\t"
                f"{_esc(col.get('n_non_missing', ''))}\t"
                f"{_esc(col.get('min', ''))}\t"
                f"{_esc(col.get('max', ''))}\t"
                f"{levels}\n"
            )
            fh.write(row)


def _collect_device_identity(
    study: StudyFile,
    *,
    recording_ids: Iterable[str] | None = None,
) -> tuple[str, str]:
    """Return the first available (manufacturer, model) pair."""
    allowed_recording_ids = None
    if recording_ids is not None:
        allowed_recording_ids = {
            str(recording_id).strip()
            for recording_id in recording_ids
            if str(recording_id).strip()
        }
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for recording in session.recordings:
                if is_unfilled_builder_slot(study, recording):
                    continue
                if (
                    allowed_recording_ids is not None
                    and str(recording.id or "").strip() not in allowed_recording_ids
                ):
                    continue
                if recording.manufacturer or recording.manufacturer_model:
                    return recording.manufacturer, recording.manufacturer_model
    return "", ""


def _collect_recording_format(
    study: StudyFile,
    *,
    recording_ids: Iterable[str] | None = None,
) -> str:
    """Return the first available recording import format."""
    allowed_recording_ids = None
    if recording_ids is not None:
        allowed_recording_ids = {
            str(recording_id).strip()
            for recording_id in recording_ids
            if str(recording_id).strip()
        }
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for recording in session.recordings:
                if is_unfilled_builder_slot(study, recording):
                    continue
                if (
                    allowed_recording_ids is not None
                    and str(recording.id or "").strip() not in allowed_recording_ids
                ):
                    continue
                rec_format = str(recording.format or "").strip()
                if rec_format:
                    return rec_format
    return ""


def _collect_signal_categories(
    study: StudyFile,
    analysis_cache: dict[str, Any],
) -> set[str]:
    """Collect signal categories for authoritative analyzed recordings only."""
    allowed_recording_ids = set(
        _filter_analysis_cache_to_study_recordings(study, analysis_cache)
    )
    if not allowed_recording_ids:
        return set()

    signal_categories: set[str] = set()
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for recording in session.recordings:
                if is_unfilled_builder_slot(study, recording):
                    continue
                recording_id = str(recording.id or "").strip()
                if recording_id not in allowed_recording_ids:
                    continue
                if not recording.column_mapping:
                    continue
                for col_info in recording.column_mapping.values():
                    cat = (
                        col_info.get("category")
                        if isinstance(col_info, dict)
                        else None
                    )
                    if cat:
                        signal_categories.add(cat)
    return signal_categories


def _collect_signal_aliases(
    study: StudyFile,
    analysis_cache: dict[str, Any],
) -> list[str]:
    """Collect all signal aliases across the study's analysis results."""
    analysis_cache = _filter_analysis_cache_to_study_recordings(study, analysis_cache)
    aliases: list[str] = []
    for rec_id, rec_data in analysis_cache.items():
        seg_results = rec_data.get("segment_results")
        if not seg_results:
            continue
        # segment_results may be stored as serialized dicts
        for sr in (seg_results if isinstance(seg_results, list) else [seg_results]):
            if isinstance(sr, dict):
                for sig_key in sr.get("signal_stats", {}):
                    if sig_key not in aliases:
                        aliases.append(sig_key)
            elif hasattr(sr, "signal_stats"):
                for sig_key in sr.signal_stats:
                    if sig_key not in aliases:
                        aliases.append(sig_key)
    return aliases


def _collect_segment_defs(
    study: StudyFile,
    analysis_cache: dict[str, Any],
    *,
    allow_incomplete: bool = False,
) -> list[Any]:
    """Collect segment definitions from the study analysis state."""
    analysis_cache = _filter_analysis_cache_to_study_recordings(study, analysis_cache)
    # Try to get from analysis state
    seg_defs_raw = study.analysis_state.get("segment_defs", [])
    if seg_defs_raw:
        return seg_defs_raw

    # Fallback: extract from first recording's segment results
    for rec_id, rec_data in analysis_cache.items():
        seg_results = rec_data.get("segment_results")
        if seg_results and isinstance(seg_results, list):
            defs = []
            for sr in seg_results:
                if isinstance(sr, dict) and "segment_def" in sr:
                    defs.append(sr["segment_def"])
                elif isinstance(sr, dict):
                    name = sr.get("segment_name") or sr.get("name")
                    start = sr.get("start_sec")
                    stop = sr.get("stop_sec") or sr.get("end_sec")
                    if name and (allow_incomplete or (start is not None and stop is not None)):
                        from types import SimpleNamespace

                        defs.append(SimpleNamespace(
                            name=name,
                            start_sec=start,
                            stop_sec=stop,
                            duration_sec=sr.get("duration_sec"),
                            source=sr.get("source"),
                        ))
                elif hasattr(sr, "segment_def"):
                    defs.append(sr.segment_def)
            if defs:
                return defs
    return []


def _collect_source_files(
    study: StudyFile, *, include_names: bool = False,
) -> list[dict[str, str]]:
    """Keep provenance hashes and file types without exposing local paths.

    Even basenames can identify participants. Use numbered labels unless the
    researcher chose to include the original files in this dataset.
    """
    files: list[dict[str, str]] = []
    seen: set[str] = set()
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for recording in session.recordings:
                for src_path in recording.source_paths:
                    if src_path in seen:
                        continue
                    seen.add(src_path)
                    entry: dict[str, str] = {
                        "path": (
                            os.path.basename(src_path) if include_names
                            else f"source-{len(files) + 1:04d}"
                        ),
                        "type": (
                            Path(src_path).suffix.lstrip(".").lower() or "unknown"
                        ),
                    }
                    if recording.source_hashes and src_path in recording.source_hashes:
                        # `hash` is the key the provenance formatter reads.
                        entry["hash"] = recording.source_hashes[src_path]
                    files.append(entry)
    return files
