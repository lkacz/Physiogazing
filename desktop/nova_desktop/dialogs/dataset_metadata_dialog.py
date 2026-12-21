"""
DatasetMetadataDialog — collect publication-level metadata for a
shareable BIDS dataset.

Gathers information that cannot be derived from the data itself:
dataset description, authors with affiliations, funding, ethics,
license, acknowledgements, and how-to-cite.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip
from nova_services.study_model import BIDSMetadata, StudyFile

# ── Licence catalogue ──────────────────────────────────────────────

_LICENSES: list[tuple[str, str]] = [
    ("CC0-1.0", "CC0 1.0 Universal (Public Domain)"),
    ("CC-BY-4.0", "Creative Commons Attribution 4.0"),
    ("CC-BY-SA-4.0", "Creative Commons Attribution-ShareAlike 4.0"),
    ("CC-BY-NC-4.0", "Creative Commons Attribution-NonCommercial 4.0"),
    ("CC-BY-NC-SA-4.0", "CC Attribution-NonCommercial-ShareAlike 4.0"),
    ("PDDL-1.0", "Open Data Commons Public Domain Dedication"),
    ("ODC-By-1.0", "Open Data Commons Attribution License"),
    ("ODbL-1.0", "Open Data Commons Open Database License"),
    ("", "(custom — specify in the field below)"),
]


class DatasetMetadataDialog(QDialog):
    """Modal dialog for entering publication-level dataset metadata.

    Pre-populates from the study's existing :class:`BIDSMetadata` and
    returns a flat dict of all fields via :meth:`get_metadata`.
    """

    def __init__(
        self,
        study: StudyFile,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._study = study
        self.setWindowTitle("Shareable Dataset — Metadata")
        self.setMinimumSize(680, 580)
        self._build_ui()
        self._populate(study)
        self._connect_signals()

    # ── UI construction ───────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        header = QLabel(
            "<b>Enter metadata for a BIDS-structured shareable-dataset "
            "draft.</b><br>"
            "Fields marked with <b>*</b> are required by the BIDS "
            "specification or strongly recommended for data sharing. A clean "
            "official-validator result and researcher review are still required "
            "before claiming compliance or publication readiness.<br>"
            "<b>Privacy check</b> Review participant labels, demographics and "
            "signals for identifying details before sharing, even when original "
            "files are excluded."
        )
        header.setWordWrap(True)
        root.addWidget(header)

        self._tabs = QTabWidget()
        root.addWidget(self._tabs, stretch=1)

        # ── Tab 1: General ────────────────────────────────────────
        self._tabs.addTab(self._build_general_tab(), "General")
        # ── Tab 2: Authors & Funding ──────────────────────────────
        self._tabs.addTab(self._build_authors_tab(), "Authors && Funding")
        # ── Tab 3: Ethics & Access ────────────────────────────────
        self._tabs.addTab(self._build_ethics_tab(), "Ethics && Access")
        # ── Tab 4: Export options ─────────────────────────────────
        self._tabs.addTab(self._build_options_tab(), "Export Options")

        # ── Button box ────────────────────────────────────────────
        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
        )
        self._btn_box.button(QDialogButtonBox.StandardButton.Ok).setText(
            "Generate Dataset"
        )
        root.addWidget(self._btn_box)

    # ── Tab builders ──────────────────────────────────────────────

    def _build_general_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        self._edit_dataset_name = QLineEdit()
        self._edit_dataset_name.setPlaceholderText(
            "e.g. Hemodynamic Responses to Orthostatic Stress"
        )
        apply_tooltip(
            self._edit_dataset_name,
            "Human-readable name for the dataset — written to the BIDS Name field.",
            "Required by BIDS (dataset_description.json). Appears in the generated README "
            "title and in citation blocks. Use a descriptive study-level label, not a "
            "filename (e.g. 'Hemodynamic Responses to Orthostatic Stress', not 'study1').",
        )
        form.addRow("Dataset name *:", self._edit_dataset_name)

        self._edit_dataset_version = QLineEdit()
        self._edit_dataset_version.setPlaceholderText("1.0.0")
        apply_tooltip(
            self._edit_dataset_version,
            "Semantic version of this dataset release (MAJOR.MINOR.PATCH).",
            "Written to dataset_description.json and referenced by the generated CHANGES "
            "file. Increment MAJOR for breaking changes, MINOR for additive content, PATCH "
            "for metadata fixes. If you publish updates, reviewers and citation tools rely "
            "on this field to distinguish releases.",
        )
        form.addRow("Version:", self._edit_dataset_version)

        self._edit_description = QPlainTextEdit()
        self._edit_description.setPlaceholderText(
            "A 2-5 sentence description of the dataset: what was "
            "measured, the study design, and the population."
        )
        self._edit_description.setMaximumHeight(100)
        apply_tooltip(
            self._edit_description,
            "Free-text summary of the dataset; rendered verbatim into the generated "
            "README.md and into dataset_description.json's Description field.",
            "Required by BIDS. Aim for 2–5 sentences covering: what signals were recorded, "
            "what population was studied, what protocol was used, and (optionally) why the "
            "data were collected. This is the text future readers will skim first, so lead "
            "with the scientific question.",
        )
        form.addRow("Description *:", self._edit_description)

        self._edit_task_name = QLineEdit()
        self._edit_task_name.setPlaceholderText('e.g. "rest", "tilt"')
        form.addRow("Task name:", self._edit_task_name)

        self._edit_task_description = QPlainTextEdit()
        self._edit_task_description.setPlaceholderText(
            "Describe the experimental task or protocol."
        )
        self._edit_task_description.setMaximumHeight(80)
        form.addRow("Task description:", self._edit_task_description)

        self._edit_keywords = QLineEdit()
        self._edit_keywords.setPlaceholderText(
            "Comma-separated, e.g. hemodynamics, blood pressure variability, tilt table"
        )
        form.addRow("Keywords:", self._edit_keywords)

        # License
        self._combo_license = QComboBox()
        for spdx, label in _LICENSES:
            self._combo_license.addItem(f"{spdx}  —  {label}" if spdx else label, spdx)
        self._combo_license.setPlaceholderText("Choose a license")
        self._combo_license.setCurrentIndex(-1)
        form.addRow("License *:", self._combo_license)

        self._edit_license_custom = QLineEdit()
        self._edit_license_custom.setPlaceholderText(
            "SPDX identifier or URL if custom"
        )
        self._edit_license_custom.setVisible(False)
        form.addRow("", self._edit_license_custom)

        self._edit_doi = QLineEdit()
        self._edit_doi.setPlaceholderText("e.g. 10.5281/zenodo.1234567")
        apply_tooltip(
            self._edit_doi,
            "Digital Object Identifier for citing this dataset.",
            "If the dataset already has a DOI (e.g. via Zenodo, Dryad, OSF, or an "
            "institutional repository), enter it here — it will appear in the generated "
            "README citation block and in dataset_description.json. Leave blank for "
            "pre-publication drafts; you can add it in a later release and re-export.",
        )
        form.addRow("Dataset DOI:", self._edit_doi)

        self._edit_how_to_cite = QPlainTextEdit()
        self._edit_how_to_cite.setPlaceholderText(
            "Preferred citation string, e.g. APA-style reference."
        )
        self._edit_how_to_cite.setMaximumHeight(60)
        form.addRow("How to cite:", self._edit_how_to_cite)

        return page

    def _build_authors_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Authors
        grp_auth = QGroupBox("Authors *")
        auth_layout = QVBoxLayout(grp_auth)
        auth_layout.setSpacing(4)

        note = QLabel(
            "One author per line.  Format: <b>LastName, FirstName  |  "
            "Affiliation  |  ORCID</b>  (affiliation and ORCID optional)."
        )
        note.setWordWrap(True)
        auth_layout.addWidget(note)

        self._edit_authors = QPlainTextEdit()
        self._edit_authors.setPlaceholderText(
            "Doe, Jane  |  University of Example  |  0000-0001-2345-6789\n"
            "Smith, John  |  Other Institute"
        )
        auth_layout.addWidget(self._edit_authors, stretch=1)
        layout.addWidget(grp_auth, stretch=1)

        # Funding
        grp_fund = QGroupBox("Funding")
        fund_layout = QVBoxLayout(grp_fund)
        fund_layout.setSpacing(4)
        fund_note = QLabel("One funding source per line.")
        fund_note.setWordWrap(True)
        fund_layout.addWidget(fund_note)

        self._edit_funding = QPlainTextEdit()
        self._edit_funding.setPlaceholderText(
            "e.g. NIH R01-HL123456\ne.g. Dutch Heart Foundation 2020-B001"
        )
        self._edit_funding.setMaximumHeight(80)
        fund_layout.addWidget(self._edit_funding)
        layout.addWidget(grp_fund)

        # Acknowledgements
        grp_ack = QGroupBox("Acknowledgements")
        ack_layout = QVBoxLayout(grp_ack)
        self._edit_acknowledgements = QPlainTextEdit()
        self._edit_acknowledgements.setPlaceholderText(
            "Any additional acknowledgements for the dataset."
        )
        self._edit_acknowledgements.setMaximumHeight(60)
        ack_layout.addWidget(self._edit_acknowledgements)
        layout.addWidget(grp_ack)

        return page

    def _build_ethics_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        self._edit_institution_name = QLineEdit()
        self._edit_institution_name.setPlaceholderText(
            "e.g. Amsterdam University Medical Center"
        )
        apply_tooltip(
            self._edit_institution_name,
            "Name of the institution responsible for the recordings "
            "(BIDS RECOMMENDED for beh/ and motion/ sidecars)",
        )
        form.addRow("Institution name:", self._edit_institution_name)

        self._edit_institution_address = QLineEdit()
        self._edit_institution_address.setPlaceholderText(
            "e.g. Meibergdreef 9, 1105 AZ Amsterdam, The Netherlands"
        )
        form.addRow("Institution address:", self._edit_institution_address)

        self._edit_institution_dept = QLineEdit()
        self._edit_institution_dept.setPlaceholderText(
            "e.g. Department of Internal Medicine"
        )
        form.addRow("Department:", self._edit_institution_dept)

        form.addRow(QLabel(""))  # spacer

        self._edit_ethics_committee = QLineEdit()
        self._edit_ethics_committee.setPlaceholderText(
            "e.g. Medical Ethics Review Board, Amsterdam UMC"
        )
        form.addRow("Ethics committee:", self._edit_ethics_committee)

        self._edit_ethics_approval = QLineEdit()
        self._edit_ethics_approval.setPlaceholderText(
            "e.g. Approval #2024-0123"
        )
        form.addRow("Approval ID:", self._edit_ethics_approval)

        self._edit_consent = QLineEdit()
        self._edit_consent.setPlaceholderText(
            "e.g. Written informed consent was obtained from all participants."
        )
        form.addRow("Consent statement:", self._edit_consent)

        form.addRow(QLabel(""))  # spacer

        self._edit_repo_url = QLineEdit()
        self._edit_repo_url.setPlaceholderText(
            "e.g. https://github.com/org/study-dataset"
        )
        form.addRow("Repository URL:", self._edit_repo_url)

        self._edit_data_access = QPlainTextEdit()
        self._edit_data_access.setPlaceholderText(
            "Describe how others can access this dataset "
            "(e.g. open access, request required, embargo until 2027)."
        )
        self._edit_data_access.setMaximumHeight(80)
        form.addRow("Data access:", self._edit_data_access)

        return page

    def _build_options_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        self._chk_copy_source = QCheckBox("Include original source files in sourcedata/")
        self._chk_copy_source.setChecked(False)
        apply_tooltip(
            self._chk_copy_source,
            "Copy the complete files in addition to the exported signal tables.",
        )
        form.addRow(self._chk_copy_source)
        warning = QLabel(
            "<b>Original files can identify participants.</b> Selecting this option "
            "copies the full recordings with their original filenames and embedded "
            "metadata. Check permission for the entire contents before sharing."
        )
        warning.setWordWrap(True)
        form.addRow(warning)

        self._chk_include_derivatives = QCheckBox(
            "Include processed results (derivatives)"
        )
        self._chk_include_derivatives.setChecked(True)
        apply_tooltip(
            self._chk_include_derivatives,
            "Export cleaned data, statistics, and analysis artifacts "
            "into a BIDS derivatives/ folder",
        )
        form.addRow(self._chk_include_derivatives)

        self._chk_include_provenance = QCheckBox(
            "Include provenance records"
        )
        self._chk_include_provenance.setChecked(True)
        form.addRow(self._chk_include_provenance)

        self._chk_include_methods = QCheckBox(
            "Include auto-generated Methods section"
        )
        self._chk_include_methods.setChecked(True)
        form.addRow(self._chk_include_methods)

        self._chk_include_codebook = QCheckBox(
            "Include codebook / data dictionary"
        )
        self._chk_include_codebook.setChecked(True)
        form.addRow(self._chk_include_codebook)

        self._chk_include_group_folders = QCheckBox(
            "Add non-BIDS group index folders"
        )
        self._chk_include_group_folders.setChecked(False)
        apply_tooltip(
            self._chk_include_group_folders,
            "Write optional group-* folders for browsing structural cohorts.",
            "These folders are a Physiogazing shareable-package convenience and "
            "are not part of strict BIDS. Automatic BIDS validation is skipped "
            "when this option is enabled.",
        )
        form.addRow(self._chk_include_group_folders)

        form.addRow(QLabel(""))  # spacer

        self._spin_precision = QSpinBox()
        self._spin_precision.setRange(0, 15)
        self._spin_precision.setValue(6)
        form.addRow("Float precision:", self._spin_precision)

        self._combo_csv_format = QComboBox()
        self._combo_csv_format.addItems(["Long (one row per session \u00d7 segment)",
                                          "Wide (one row per participant)"])
        form.addRow("Results format:", self._combo_csv_format)

        form.addRow(QLabel(""))  # spacer

        self._chk_validate_after_export = QCheckBox(
            "Validate dataset with the official BIDS validator after export"
        )
        self._chk_validate_after_export.setChecked(False)
        apply_tooltip(
            self._chk_validate_after_export,
            "Run the official BIDS validator on the exported dataset and save "
            "the report under code/.",
            "Requires a local Deno or Node.js runtime. If none is found, a "
            "VALIDATION_NOT_RUN notice is written instead. Validation is "
            "advisory: validator errors are reported but never block or undo "
            "the export.",
        )
        form.addRow(self._chk_validate_after_export)

        return page

    # ── Population ────────────────────────────────────────────────

    def _populate(self, study: StudyFile) -> None:
        bids = study.bids_metadata

        self._edit_dataset_name.setText(
            bids.dataset_name or study.study_name
        )
        if bids.dataset_version:
            self._edit_dataset_version.setText(bids.dataset_version)
        if bids.description:
            self._edit_description.setPlainText(bids.description)
        self._edit_task_name.setText(bids.task_name)
        self._edit_task_description.setPlainText(bids.task_description)
        if bids.keywords:
            self._edit_keywords.setText(", ".join(bids.keywords))
        if bids.doi:
            self._edit_doi.setText(bids.doi)
        if bids.how_to_cite:
            self._edit_how_to_cite.setPlainText(bids.how_to_cite)

        # License — try to select by SPDX id
        if bids.license:
            for i in range(self._combo_license.count()):
                if self._combo_license.itemData(i) == bids.license:
                    self._combo_license.setCurrentIndex(i)
                    break
            else:
                self._combo_license.setCurrentIndex(
                    self._combo_license.count() - 1
                )
                self._edit_license_custom.setText(bids.license)

        # Authors — convert list to multi-line
        if bids.authors:
            self._edit_authors.setPlainText("\n".join(bids.authors))
        if bids.funding:
            self._edit_funding.setPlainText("\n".join(bids.funding))
        if bids.acknowledgements:
            self._edit_acknowledgements.setPlainText(bids.acknowledgements)

        # Institution
        if bids.institution_name:
            self._edit_institution_name.setText(bids.institution_name)
        if bids.institution_address:
            self._edit_institution_address.setText(bids.institution_address)
        if bids.institution_department:
            self._edit_institution_dept.setText(bids.institution_department)

        # Ethics
        if bids.ethics_committee:
            self._edit_ethics_committee.setText(bids.ethics_committee)
        if bids.ethics_approval:
            self._edit_ethics_approval.setText(bids.ethics_approval)
        if bids.consent_statement:
            self._edit_consent.setText(bids.consent_statement)
        if bids.repo_url:
            self._edit_repo_url.setText(bids.repo_url)
        if bids.data_access:
            self._edit_data_access.setPlainText(bids.data_access)

    # ── Signals ───────────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._btn_box.accepted.connect(self._validate_and_accept)
        self._btn_box.rejected.connect(self.reject)
        self._combo_license.currentIndexChanged.connect(
            self._on_license_changed
        )
        self._on_license_changed(self._combo_license.currentIndex())

    def _on_license_changed(self, index: int) -> None:
        spdx = self._combo_license.itemData(index)
        self._edit_license_custom.setVisible(spdx == "")

    def _selected_license(self) -> str:
        spdx = self._combo_license.currentData()
        if spdx == "":
            return self._edit_license_custom.text().strip()
        return spdx or ""

    def _validate_and_accept(self) -> None:
        """Validate required fields before accepting."""
        errors: list[str] = []
        if not self._edit_dataset_name.text().strip():
            errors.append("Dataset name is required.")
        if not self._edit_description.toPlainText().strip():
            errors.append("Dataset description is required.")
        if not self._edit_authors.toPlainText().strip():
            errors.append("At least one author is required.")
        if not self._selected_license():
            errors.append("A license must be selected or specified.")
        if errors:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self,
                "Required Fields Missing",
                "\n".join(errors),
            )
            return
        self.accept()

    # ── Public API ────────────────────────────────────────────────

    def get_metadata(self) -> dict[str, Any]:
        """Return all entered metadata as a flat dict."""
        license_spdx = self._selected_license()

        # Parse authors
        authors_raw = self._edit_authors.toPlainText().strip()
        authors: list[dict[str, str]] = []
        author_names: list[str] = []
        for line in authors_raw.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split("|")]
            entry: dict[str, str] = {"name": parts[0]}
            if len(parts) > 1 and parts[1]:
                entry["affiliation"] = parts[1]
            if len(parts) > 2 and parts[2]:
                entry["orcid"] = parts[2]
            authors.append(entry)
            author_names.append(parts[0])

        # Parse funding
        funding_raw = self._edit_funding.toPlainText().strip()
        funding = [
            ln.strip() for ln in funding_raw.splitlines() if ln.strip()
        ]

        # Parse keywords
        kw_raw = self._edit_keywords.text().strip()
        keywords = [k.strip() for k in kw_raw.split(",") if k.strip()] if kw_raw else []

        return {
            "dataset_name": self._edit_dataset_name.text().strip(),
            "dataset_version": self._edit_dataset_version.text().strip() or "1.0.0",
            "description": self._edit_description.toPlainText().strip(),
            "task_name": self._edit_task_name.text().strip(),
            "task_description": self._edit_task_description.toPlainText().strip(),
            "keywords": keywords,
            "license": license_spdx,
            "doi": self._edit_doi.text().strip(),
            "how_to_cite": self._edit_how_to_cite.toPlainText().strip(),
            "authors": authors,
            "author_names": author_names,
            "funding": funding,
            "acknowledgements": self._edit_acknowledgements.toPlainText().strip(),
            "institution_name": self._edit_institution_name.text().strip(),
            "institution_address": self._edit_institution_address.text().strip(),
            "institution_department": self._edit_institution_dept.text().strip(),
            "ethics_committee": self._edit_ethics_committee.text().strip(),
            "ethics_approval": self._edit_ethics_approval.text().strip(),
            "consent_statement": self._edit_consent.text().strip(),
            "repo_url": self._edit_repo_url.text().strip(),
            "data_access": self._edit_data_access.toPlainText().strip(),
            # Export options
            "copy_source_files": self._chk_copy_source.isChecked(),
            "include_derivatives": self._chk_include_derivatives.isChecked(),
            "include_provenance": self._chk_include_provenance.isChecked(),
            "include_methods": self._chk_include_methods.isChecked(),
            "include_codebook": self._chk_include_codebook.isChecked(),
            "include_group_folders": (
                self._chk_include_group_folders.isChecked()
            ),
            "float_precision": self._spin_precision.value(),
            "results_format": (
                "wide" if self._combo_csv_format.currentIndex() == 1 else "long"
            ),
            "validate_after_export": (
                self._chk_validate_after_export.isChecked()
            ),
        }
