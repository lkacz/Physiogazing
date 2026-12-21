# NOVA Outliers Remover — Export & Segment Specification

> **Schema Version**: 2.0.0
> **Date**: 2026-07-11
> **Purpose**: Implementation-oriented specification of the current export file
> structure, naming conventions, and segment contracts for compatibility work.
> It does not by itself reproduce the full runtime environment or establish
> scientific equivalence; source code, emitted manifests, and tests remain
> authoritative where implementation details differ.

### How to Read This Document

This spec serves two audiences:

1. **Rebuild audience** (building a compatible app from scratch): Focus on
   sections marked **[CONTRACT]** — these define exact output formats, naming
   rules, invariants, and schemas that must be reproduced for compatibility.
   These sections are framework/language agnostic.

2. **Reference audience** (understanding the current implementation): Sections
   marked **[IMPL-REF]** document the current Python/PySide6 architecture,
   module paths, and function names. A rewrite may use different technology but
   must produce the same outputs.

Sections without a marker are relevant to both audiences.

---

## Table of Contents

1. [Architecture & Module Ownership](#1-architecture--module-ownership)
2. [Application Pipeline Overview](#2-application-pipeline-overview)
3. [Input Data Format](#3-input-data-format)
4. [Session Identity & Row Keys](#4-session-identity--row-keys)
5. [Segment Definition Files (.json)](#5-segment-definition-files-json)
6. [Segment Text Format](#6-segment-text-format)
7. [JSON-Native Segment Storage](#7-json-native-segment-storage)
8. [Outlier Detection & Data Cleaning](#8-outlier-detection--data-cleaning)
9. [Signal Alias Registry](#9-signal-alias-registry)
10. [Export File Types & Formats](#10-export-file-types--formats)
11. [Long CSV Format (One Row Per Segment)](#11-long-csv-format-one-row-per-segment)
12. [Wide CSV Format (One Row Per Participant)](#12-wide-csv-format-one-row-per-participant)
13. [Column Naming Conventions](#13-column-naming-conventions)
14. [Segment Label Generation](#14-segment-label-generation)
15. [Bin (Subsegment) System](#15-bin-subsegment-system)
16. [Raw vs Cleared (Cleaned) Data](#16-raw-vs-cleared-cleaned-data)
17. [Native-Time Heterogeneous Rows](#17-native-time-heterogeneous-rows)
18. [QC Flags & Count Algebra](#18-qc-flags--count-algebra)
19. [Per-Signal Statistics](#19-per-signal-statistics)
20. [PRV Metrics (Pulse Rate Variability)](#20-prv-metrics-pulse-rate-variability)
21. [BPV Metrics (Blood Pressure Variability)](#21-bpv-metrics-blood-pressure-variability)
22. [Bootstrap Confidence Intervals](#22-bootstrap-confidence-intervals)
23. [Provenance & Interpretation Notes](#23-provenance--interpretation-notes)
24. [Sibling Export Artifacts](#24-sibling-export-artifacts)
25. [Run Bundle Structure](#25-run-bundle-structure)
26. [Comparison PNG Artifacts](#26-comparison-png-artifacts)
27. [Blocked Export Behavior](#27-blocked-export-behavior)
28. [Study Directory Structure](#28-study-directory-structure)
29. [Validation & Data Integrity](#29-validation--data-integrity)
30. [Report Formats (HTML / Markdown)](#30-report-formats-html--markdown)
31. [Key Data Structures (Reference)](#31-key-data-structures-reference)
32. [Minimal Recreation Blueprint](#32-minimal-recreation-blueprint)
33. [Recommended Parity Tests](#33-recommended-parity-tests)

---

## 1. Architecture & Module Ownership

### Conceptual Layers [CONTRACT]

Any compatible implementation must separate concerns into three logical layers.
The boundaries determine where validation, transformation, and I/O happen:

| Layer | Intended responsibility |
|-------|-----------|
| **Presentation** | Owns user interaction, dialogs, progress feedback, and orchestration; delegates scientific computation and most artifact writing. |
| **Service/Facade** | Converts loaded session data into export payloads, parses segment definitions, resolves session identifiers, manages the structured segment store, and performs export/bundle file I/O. |
| **Domain** | Owns validated data contracts (SegmentDef, SegmentResult, SignalSeries), signal alias rules, CSV column naming, wide/long row emitters, and validation. Domain helpers are UI-independent; not every dataclass is immutable. |

### Current Implementation [IMPL-REF]

| Layer | Path | Responsibility |
|-------|------|----------------|
| **Desktop** | `nova_desktop/` | PySide6 UI, worker orchestration, export dialogs, progress, export gating, and calls into service writers |
| **Services** | `nova_services/` | Service/facade and export-I/O layer that converts loaded session data into export payloads, writes manifests/bundles, parses segment text/JSON, manages JSON-native segment-store serialization, resolves sessions, and bridges desktop state to domain emitters |
| **Research** | `nova_research/` | Stable domain contracts and emitters. Defines segment contracts, signal alias rules, wide/long CSV emitters, and validation helpers |
| **Tests** | `tests/` | The strongest executable contract for export naming, segment JSON behavior, manifests, comparison PNG artifacts, and run bundles |

### Key Modules [IMPL-REF]

| Module | Purpose |
|--------|---------|
| `nova_desktop/main_window.py` | Main export orchestration. Launches session exports, drives study-wide CSV export, and coordinates saved study state |
| `nova_desktop/workers/export_worker.py` | Background worker for session export. Writes selected formats, export manifests, blocked diagnostics, and comparison PNG artifacts |
| `nova_services/export_service.py` | Builds session/study export payloads, writes manifests, and emits validation/diagnostic artifacts |
| `nova_services/segments.py` | Parses segment text/JSON, resolves study session IDs, manages JSON-native segment store serialization (`segment_store_to_json`, `segment_store_from_json`) |
| `nova_services/detection.py` | Core outlier detection algorithms (MAD, Z-Score, Boxplot, Hampel), burden stats |
| `nova_services/io_service.py` | File I/O, CSV parsing, encoding fallback |
| `nova_services/signal_model.py` | SignalSeries, SessionSignals dataclasses |
| `nova_research/segment_reports/csv_emitter.py` | Wide-row segment label naming and per-signal column naming |
| `nova_research/segment_reports/schema.py` | Schema version, column validation, column dictionary |
| `nova_research/segment_reports/html_emitter.py` | HTML report generation |
| `nova_research/segment_reports/markdown_emitter.py` | Markdown report generation |
| `nova_research/study_mode.py` | Row identity, participant/context export columns, study-wide column ordering, wide CSV validation |
| `nova_research/signal_identity.py` | Stable signal aliases used in export headers |
| `nova_research/segmenting/contracts.py` | SegmentDef, SegmentResult, SegmentConfig, ColumnStats, SegmentQCFlags (user-exclusion/discrepancy only), `segment_def_to_dict`, `segment_def_from_dict` |
| `nova_research/segmenting/parsing.py` | Time parsing, text format parsing, subsegment generation |
| `nova_research/segmenting/validation.py` | Boundary checks, overlap detection |
| `nova_research/reports.py` | QC report, download_segment_report API |
| `nova_desktop/app_state.py` | Application state management |
| `nova_desktop/workers/detection_worker.py` | Detection orchestration, enriched stats |

---

## 2. Application Pipeline Overview [CONTRACT]

```
INPUT FILES (.csv)
    |
    v
[Scan & Parse]
    - Discover CSV files in study root
    - Auto-detect delimiter (tab, semicolon, comma)
    - Encoding fallback: utf-8-sig -> utf-8 -> cp1250 -> latin-1
    - Extract metadata header lines (first ~7 lines before "Time(sec)")
    |
    v
[Load into SessionSignals]
    - Build SignalSeries per signal column
    - Parse time axis (x_time_sec) from Time(sec) column
    - Extract markers and annotations (noBeat, gaps, device/provenance flags)
    |
    v
[User Configuration]
    - Select signals to process
    - Configure detection: method, window, threshold, interpolation
    - Define segments (text or JSON)
    |
    v
[Outlier Detection]
    - Methods: MAD, Z-Score, Boxplot, Hampel
    - Produces: outlier_flags (boolean masks per signal)
    - Interpolation: linear, spline, forward_fill
    |
    v
[Manual Editing] (optional)
    - User can modify flags and interpolation
    - Undo/redo stack maintained
    |
    v
[Segment Analysis]
    - Compute per-segment statistics on cleaned data
    - Compute frequency-domain metrics (PRV, BPV)
    - Count algebra: n_total = n_valid + n_excluded + n_missing_anchor
    |
    v
[Export]
    - Long CSV: one row per segment
    - Wide CSV: one row per participant/session (study-wide)
    - HTML / Markdown / QC reports
    - Sibling artifacts: manifest, run bundle, comparison PNGs
```

**Stage Transitions**: UPLOAD -> PREPROCESS -> QC -> REVIEW -> EXPORT

### Two Session-Payload Builders

Both produce the same outer payload shape but operate on different data models:

| Builder | Path |
|---------|------|
| `build_session_export_payload(...)` | DataFrame-based path using merged session tables |
| `build_session_export_payload_for_signal_collection(...)` | Native `SignalSeries` path for heterogeneous/native-time signal collections |

Payload shape:

```json
{
  "session_key": "participant|timestamp",
  "status": "ok",
  "row": { "wide_export_columns": "..." },
  "warnings": [],
  "errors": []
}
```

---

## 3. Input Data Format [CONTRACT]

NOVA CSV files have a metadata header followed by data:

```
<metadata line 1>
<metadata line 2>
...
<metadata line 7>
Time(sec)	reSYS(mmHg)	reDIA(mmHg)	reMAP(mmHg)	HR(1/min)	IBI(ms)	...
0.000	120.5	80.2	93.6	72.1	832.0	...
0.200	121.0	80.4	93.9	72.3	830.5	...
```

- **Delimiter**: auto-detected (tab, semicolon, or comma)
- **Time column**: `Time(sec)` — seconds from recording start
- **Metadata lines**: typically 7 lines before the data header
- **Signals**: hemodynamic parameters (SBP, DBP, MAP, HR, IBI, etc.)
- **European decimal handling**: comma-decimal `"1,23"` coerced to `1.23`

---

## 4. Session Identity & Row Keys [CONTRACT]

### Canonical Session Key

```
row_key_unique = participant_id|measurement_date
```

If two sessions collide, the app disambiguates deterministically:

```
participant|timestamp__1
participant|timestamp__2
```

### Session Resolution Priority (for JSON `id` field)

1. Exact `row_key_unique` match (with timestamp alias normalization)
2. Composite format: `Participant_<id>_Session_<timestamp>`
3. Participant token: `Participant_<id>` or `Participant_3`
4. Bare numeric participant id: `3`

If resolution is ambiguous, the desktop UI prompts the user to choose a target
session, skip the token, or cancel import.

If a token cannot be resolved, the row is skipped with warning
`JSON_SESSION_UNRESOLVED_ROW_SKIPPED`.

### Measurement Timestamp Pattern

```
YYYY-MM-DD_HH.MM.SS    (or with : or - separators)
```

Regex: `\d{4}-\d{2}-\d{2}_\d{2}[.:]\d{2}[.:]\d{2}`

---

## 5. Segment Definition Files (.json) [CONTRACT]

### Full JSON Schema

```json
[
  {
    "id": "<session_identifier>",
    "segments": [
      {
        "name": "<segment_name>",
        "start": "<number_or_time_string>",
        "stop": "<number_or_time_string>",
        "duration": "<number_or_time_string>",
        "bin": "<number_or_array>",
        "bins": "<array_or_number>"
      }
    ]
  }
]
```

The top-level JSON **must** be an array. If the root is not an array, import
fails.

### Field Reference

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string/number | **yes** | Session identifier (resolved via priority chain) |
| `segments` | array | **yes** | Array of segment objects |
| `name` | string | **yes** | Human-readable segment name |
| `start` | number or time string | **yes** | Start time (inclusive) |
| `stop` | number or time string | no | Stop time (exclusive). Takes precedence over `duration`. **Canonical field**. |
| `end` | any | no | **Unsupported legacy field.** Import rejects the segment; use `stop` or `duration`. |
| `duration` | number or time string | no | Duration. Used only if `stop` is absent |
| `bin` | number or array | no | Single bin size or array of bin sizes |
| `bins` | array or number | no | Array of bin sizes (merged with `bin` if both present) |

### Time Format Support

All time fields (`start`, `stop`, `duration`) accept:

| Format | Example | Seconds |
|--------|---------|---------|
| Pure seconds (int) | `120` | 120.0 |
| Pure seconds (float) | `120.5` | 120.5 |
| Pure seconds (string) | `"123"`, `"123.5"` | 123.0, 123.5 |
| MM:SS | `"2:03"`, `"90:00"` | 123.0, 5400.0 |
| HH:MM:SS | `"1:02:03"` | 3723.0 |
| HH:MM:SS.fraction | `"00:15:42.118"` | 942.118 |

### Boundary Resolution Rules

1. `start` is **mandatory**.
2. `end` is unsupported; if present, the segment is rejected with an error.
3. `stop` wins if present and valid.
4. Otherwise `duration` is used: `stop_sec = start_sec + duration`.
5. If both `stop` and `duration` exist: `stop` wins, warning
   `JSON_STOP_DURATION_BOTH_PRESENT` emitted.
6. If `stop` is invalid but `duration` is valid: duration is used with warning.
7. If `duration` is invalid but `stop` is valid: stop is used with warning.
8. Final `stop_sec` must be greater than `start_sec`.
9. If neither `stop` nor `duration`: error `JSON_END_UNRESOLVABLE`.

The resulting segment is a **half-open interval**: `[start_sec, stop_sec)`

### Validation

- `start < stop` (strict inequality)
- `stop - start >= 1.0` second minimum duration
- Times must be finite (not NaN/Infinity)
- Heuristic warning if value > 86,400 seconds (24 hours)

### Complete Example

```json
[
  {
    "id": "Participant_1_Session_2000-01-02_12.00.00",
    "segments": [
      {
        "name": "baseline",
        "start": 14.899,
        "duration": 300
      },
      {
        "name": "task",
        "start": "5:14.899",
        "stop": "15:14.899",
        "bins": [60, 120, 300]
      },
      {
        "name": "recovery",
        "start": 914.899,
        "stop": 1214.899
      }
    ]
  },
  {
    "id": 73,
    "segments": [
      {
        "name": "baseline",
        "start": 18.197,
        "duration": 300,
        "bin": 60
      },
      {
        "name": "task",
        "start": 318.197,
        "stop": 918.197
      }
    ]
  }
]
```

### Canonical Normalized Row Model

After normalization, each imported row becomes:

```json
{
  "source_id": "15",
  "name": "baseline",
  "start_sec": 10.0,
  "stop_sec": 70.0,
  "bins": [60.0, 300.0],
  "entry_index": 1,
  "segment_index": 1
}
```

### Import Diagnostics

After successful JSON import the app stores structured diagnostics:

| Field | Description |
|-------|-------------|
| `source` | `"json"` |
| `filename` | Source file name |
| `rows_total` | Total entries in JSON |
| `rows_normalized` | Successfully normalized |
| `rows_emitted` | Emitted as text lines |
| `rows_resolved` | Resolved to sessions |
| `rows_skipped` | Skipped (unresolvable) |
| `ambiguous_tokens_count` | Ambiguous session IDs |
| `parse_errors_count` | Parse errors |
| `parse_warnings_count` | Parse warnings |
| `sessions_without_segments_count` | Sessions with zero resolved segments |
| `warnings_count` | Total warnings |

---

## 6. Segment Text Format [CONTRACT]

Semicolon-delimited, one segment per line:

```
<name>;<start>;<stop>[;<subsegment_duration>]
```

Or with session key prefix:

```
<session_id>;<name>;<start>;<stop>[;<subsegment_duration>]
```

### Examples

```
baseline;0;300
task;5:00;10:00
recovery;600;900;60
Participant_3_Session_2000-01-03_12-00-00;baseline;1000;1300
3;task;1300;1600;60
```

When the 4th field is specified (e.g., `60`), the segment is divided into
equal-duration subsegments.

---

## 7. JSON-Native Segment Storage

### Data Contract [CONTRACT]

The **single source of truth** for segment definitions is a structured,
session-keyed store. Conceptually:

```
Store = Map<session_key: string, segments: List<SegmentDef>>
```

All consumers (export, validation, table preview, worker dispatch) read from
this store directly. No text re-parsing occurs at consumption time.

#### Persistence Schema

Segment definitions are persisted inside the `.nova-study` file under
`analysis_state.segment_definitions` as a JSON array of dicts — one dict per
segment with an explicit `session_key`:

```json
{
  "segment_definitions": [
    {
      "session_key": "15|2000-01-01_10.00.00",
      "name": "baseline",
      "start_sec": 10.0,
      "stop_sec": 310.0,
      "id": "a1b2c3d4e5f6a1b2",
      "source": "manual"
    },
    {
      "session_key": "15|2000-01-01_10.00.00",
      "name": "task",
      "start_sec": 310.0,
      "stop_sec": 610.0,
      "id": "e5f6g7h8i9j0k1l2",
      "source": "json_import",
      "tags": ["cognitive"]
    }
  ]
}
```

#### Persisted Segment Dict — Field Schema

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `session_key` | string | **yes** | `row_key_unique` of the owning session. Must be non-empty. |
| `name` | string | **yes** | Human-readable segment name. |
| `start_sec` | float | **yes** | Start time in seconds (inclusive). `>= 0`. |
| `stop_sec` | float | **yes** | Stop time in seconds (exclusive). Must be `> start_sec`. |
| `id` | string | **yes** | Deterministic stable identifier. See [ID Generation](#segment-id-generation). |
| `source` | string | no | Origin of the definition. Default: `"manual"`. See [Source Vocabulary](#segment-source-vocabulary). |
| `tags` | array of strings | no | Optional grouping/filtering labels. Omitted if empty. |

**Round-trip invariant**: Serializing a `SegmentDef` to dict and deserializing
back must produce an identical object (same `id`, `name`, boundaries, `source`,
`tags`).

#### Segment ID Generation

The `id` field is a **deterministic stable hash** derived from the segment's
defining properties. Algorithm:

```
input_string = f"{name}|{start_sec:.6f}|{stop_sec:.6f}"
id = SHA256(input_string.encode("utf-8")).hexdigest()[:16]
```

If a caller provides an explicit `segment_id`, it is used as-is (e.g. when
restoring from persisted state). Otherwise the hash is computed from the
name and boundaries. This means two segments with identical name and
boundaries always get the same `id`, regardless of when or where they are
created.

#### Segment Source Vocabulary

| Value | Meaning |
|-------|---------|
| `"manual"` | User typed or pasted in the text editor |
| `"json_import"` | Loaded from a `.json` segment definition file |
| `"markers"` | Derived from device markers/annotations |
| `"batch"` | Generated programmatically (e.g. bin expansion) |
| `"api"` | Created via external API or automation |

Implementations should preserve the `source` value through round-trips but
may treat it as informational — it does not affect computation.

#### Study Restore Expectations

Saved `analysis_state.segment_definitions` should already be in structured
list-of-dicts form. Restore validation sanitizes invalid rows before hydrating
the structured store and syncing the text/UI views.

#### Recording-Scoped Segment Store

Segments are stored under real recording/session keys within the active study.
Text serialization and JSON import operate against the active recording context;
the primary workflow does not rely on a synthetic sentinel key.

### Data Flow [CONTRACT]

```text
+-------------------------------+
| Structured Store              |
| Map<session_key,              |
|     List<SegmentDef>>         |
+---------------+---------------+
                |
        +-------+-------+    +----------------------------------+
        | UI View       |    | .nova-study                      |
        | (synced,      |    | analysis_state.segment_          |
        | read/write)   |    | definitions on disk              |
        +---------------+    +----------------------------------+
```

All mutation flows:

| Flow | Steps |
|------|-------|
| **User types text** | Parse text → update store → persist to disk |
| **JSON file import** | Parse JSON → resolve sessions → build SegmentDefs → update store → sync UI → persist |
| **Marker import** | Extract markers → build SegmentDefs → update store → sync UI → persist |
| **Programmatic edit** (remove, clear) | Mutate store → sync UI → persist |
| **State load** | Read `.nova-study` → deserialize `analysis_state.segment_definitions` → populate store → sync UI |

The UI text view and the structured store must stay in sync. The implementation
must prevent re-entrant loops (e.g. store-update triggers UI-update which
triggers store-update). Use a guard flag, signal blocking, or equivalent
mechanism appropriate to your framework.

### JSON Import Pipeline [CONTRACT]

```
JSON file
  → Parse & validate JSON structure       → normalized rows (structured dicts)
  → Resolve session IDs + expand bins     → Map<session_key, List<SegmentDef>>
  → Update store                          → persist + sync UI
```

No text intermediary. Structured `SegmentDef` objects flow directly into
the store.

### Bin Expansion [CONTRACT]

Bins are expanded at the structured level. Each bin duration produces
subsegments named with `_part` followed directly by a one-based index:

```
task_bin60_part1:   310.0 - 370.0
task_bin60_part2:   370.0 - 430.0
task_bin120_part1:  310.0 - 430.0
task_bin120_part2:  430.0 - 550.0
```

No metadata is encoded in segment names. No regex parsing needed downstream.

### Current Implementation Reference [IMPL-REF]

| Function | Layer | Purpose |
|----------|-------|---------|
| `segment_def_to_dict(seg, session_key=)` | Research | Serialize one `SegmentDef` to a JSON-safe dict |
| `segment_def_from_dict(d)` | Research | Deserialize a dict back to a `SegmentDef` |
| `segment_store_to_json(defs_by_session)` | Services | Flatten store → JSON list (for saved study state) |
| `segment_store_from_json(rows)` | Services | JSON list → session-keyed store (on state load) |
| `segment_defs_to_session_keyed_text(store)` | Services | Render store → text (for UI display only) |
| `_sync_segment_store_from_text()` | Desktop | Text widget → store sync (on `textChanged` signal) |
| `_sync_segment_text_from_store()` | Desktop | Store → text widget sync (on programmatic update) |
| `_set_segment_store(defs)` | Desktop | Atomic update: store + UI sync + table refresh + persist |

### Restore Normalization [IMPL-REF]

- The structured store remains the source of truth for persisted segment
  definitions.
- Study restore sanitizes persisted `segment_definitions` before hydrating the
  store and syncing the UI.

---

## 8. Outlier Detection & Data Cleaning [CONTRACT]

### Detection Methods

| Method | Description | Default Threshold |
|--------|-------------|-------------------|
| **MAD** | Median Absolute Deviation (Leys et al., 2013) | 3.0 MAD units |
| **Z-Score** | Rolling or global robust z-scoring | 2.0 SD |
| **Boxplot** | Tukey IQR-based | 1.5 x IQR |
| **Hampel** | Sliding window robust filter | configurable |

### Per-Signal Detection Settings

```python
{
    "signal_name": {
        "method": "mad" | "zscore" | "boxplot" | "hampel",
        "window": int,                    # Window size
        "window_unit": "samples" | "seconds" | "beats",
        "threshold": float,              # Detection threshold
        "interpolation": "linear" | "spline" | "forward_fill",
        "filter": "none" | "lowpass_butterworth_2hz" | ...,
        "gap_limit_sec": float,          # Max gap in time after removal
        "gap_limit_beats": int,          # Max consecutive NaNs
        "selected": bool                 # Whether to process this signal
    }
}
```

### Processing Flow (per signal)

1. **Filter** (optional): Apply signal filter
2. **Detect**: Run outlier detection method -> outlier_flags
3. **Interpolate**: Fill detected outliers with interpolation
4. **Gap Analysis**: Compute max gap metrics
5. **Burden Stats**: Calculate original vs cleaned statistics

### Burden Statistics (per signal)

| Field | Description |
|-------|-------------|
| `n_orig_valid` | Valid values before cleaning |
| `n_outliers` | Outliers removed |
| `pct_removed` | % of original valid data removed |
| `n_interpolated` | Values filled by interpolation |
| `pct_interpolated` | % interpolated |
| `n_remaining_nan` | Final NaN count |
| `pct_remaining_nan` | % remaining NaN |
| `max_gap_sec` | Largest time gap in data |
| `max_gap_beats` | Longest run of NaNs |
| `gap_count` | Number of separate gaps |
| `needs_review` | Flagged if suspicious |

### Enriched Comparison Metrics (Red Flags)

| Metric | Description | Red Flag Threshold |
|--------|-------------|--------------------|
| `mean_shift_std` | Mean change relative to original SD | >= 0.5 |
| `variance_reduction_pct` | % variance removed | >= 30% (warn), >= 50% (strong) |
| `skew_shift` | Change in skewness | >= 1.0 |
| `kurtosis_shift` | Change in tail behavior | >= 2.0 |
| `cohen_d` | Effect size (mean diff / pooled SD) | >= 0.5 (medium), >= 0.8 (large) |
| `one_sided_ratio` | Asymmetry of removed values | >= 80% from one tail |
| `no_outliers_detected` | Zero outliers in >100-point series | flagged |

---

## 9. Signal Alias Registry [CONTRACT]

Known signals are mapped to **protected short aliases** for export headers.
Unknown signals are sanitized to lowercase tokens.

### Alias Mapping Table

| Source Column | Alias |
|---------------|-------|
| `reSYS(mmHg)` / `sbp_recon_mmhg` | `sbp` |
| `fiSYS(mmHg)` / `sbp_finger_mmhg` | `sbp_finger` |
| `reDIA(mmHg)` / `dbp_recon_mmhg` | `dbp` |
| `fiDIA(mmHg)` / `dbp_finger_mmhg` | `dbp_finger` |
| `reMAP(mmHg)` / `map_recon_mmhg` | `map` |
| `fiMAP(mmHg)` / `map_finger_mmhg` | `map_finger` |
| `IBI(ms)` / `ibi_ms` | `ibi` |
| `HR AP(bpm)` / `hr_bpm` | `hr` |
| `SV(ml)` / `sv_ml` | `sv` |
| `CO(l/min)` / `co_l_min` | `co` |
| `CI(l/min/m^2)` / `ci_l_min_m2` | `ci` |
| `SVR(mmHg*s/ml)` / `svr_vendor` | `svr` |
| `SVRI(mmHg.s/ml.m^2)` / `svri_vendor` | `svri` |

### Collision Rules

- If an **unknown** signal would sanitize to a protected alias, it is forced
  to `raw_<alias>`.
- If aliases still collide after that, numeric suffixes are added.

### Sanitization Function

```python
token = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
```

---

## 10. Export File Types & Formats [CONTRACT]

### Primary and Sibling Files

| Artifact | Filename Pattern |
|----------|------------------|
| **Primary CSV** | `<stem>.csv` |
| **Long CSV** | `<stem>_long.csv` |
| **Export manifest** | `export_manifest.json` |
| **Run bundle** | `<stem>_run_bundle_<YYYYMMDDTHHMMSSZ>/` |
| **Comparison PNGs** | `<stem>_session_signal_comparison_png/` |
| **Excel** | `<stem>.xlsx` |
| **SPSS** | `<stem>.sav` |
| **HTML** | `<stem>.html` |
| **Markdown** | `<stem>.md` |
| **Blocked CSV** | `<stem>__CORRUPTED_BLOCKED.csv` |
| **Failed report** | `<stem>__FAILED_EXPORT_REPORT.json` |

The saved CSV path stem drives all sibling artifact names.

### CSV Header

All CSV exports include a schema version header and data hash:

```text
# Schema_Version,2.0.0
# Data_Hash,a1b2c3d4e5f6g7h8
participant_id,measurement_date,...
```

### Delimiter Options

- Comma `,` (default)
- Semicolon `;`
- Tab `\t`

### Encoding

- UTF-8 (with optional BOM for Excel compatibility)

### Float Formatting Rules [CONTRACT]

All numeric values in CSV exports follow deterministic rounding rules. The
default formatting function:

```
format_float(value, decimals=3):
    if value is None  → emit None (empty cell)
    if value is NaN   → emit "" (empty string)
    otherwise         → round(value, decimals)
```

**Per-metric decimal precision:**

| Metric Category | Decimals | Examples |
|-----------------|----------|---------|
| Central tendency (mean, median, min, max) | 3 | `120.500` |
| Dispersion (SD, ARV) | 3 | `8.312` |
| Eligible coefficient of variation (CV) | 2 | `6.92` |
| Percentages (pct_valid, pct_missing, pct_interpolated, pct_*_flag) | 2 | `96.67` |
| PRV time-domain (SDNN, RMSSD, mean_IBI, etc.) | 3 | `45.123` |
| PRV/BPV frequency-domain (LF_power, HF_power, etc.) | 4 | `1234.5678` |
| Bootstrap CI (ci_lower, ci_upper, se_bootstrap) | 4 | `119.2345` |
| Integer counts (n_total, n_valid, etc.) | 0 (int) | `1500` |

**Study-wide override**: When `float_precision` is specified at export time,
all float values are formatted with `f"{value:.{float_precision}f}"`,
overriding the per-metric defaults. If `None` or unset, per-metric defaults
apply.

**Segment boundary times** in the segment dict persistence use raw float
precision (no rounding) — e.g. `14.899`, `314.899`.

---

## 11. Long CSV Format (One Row Per Segment) [CONTRACT]

Each segment produces one row. Column order is fixed.

### Column Groups (in order)

#### 1. Segment Identification

| Column | Type | Description |
|--------|------|-------------|
| `segment_name` | string | Human-readable name |
| `start_sec` | float | Start time (seconds, inclusive) |
| `stop_sec` | float | Stop time (seconds, exclusive) |
| `duration_sec` | float | `stop_sec - start_sec` |

#### 2. Count Algebra

| Column | Type | Description |
|--------|------|-------------|
| `n_total` | int | Total rows in segment |
| `n_valid` | int | Valid rows (non-excluded, non-NaN) |
| `n_excluded` | int | Explicitly excluded rows |
| `n_missing_anchor` | int | Rows with missing time anchor |
| `n_user_excluded` | int | Rows removed by user-defined exclusion regions |
| `n_rows_missing_any` | int | Rows missing any signal value |
| `n_rows_complete_case` | int | Rows with all signals present |
| `pct_valid` | float | `(n_valid / n_total) * 100` |
| `pct_excluded` | float | `(n_excluded / n_total) * 100` |
| `pct_missing_anchor` | float | `(n_missing_anchor / n_total) * 100` |

**Invariant**: `n_total = n_valid + n_excluded + n_missing_anchor`

#### 3. Segment-Scoped QC Evidence

Long CSV rows no longer advertise per-layer QC counts unless those counts are
computed from the same segment-scoped masks used for review. The current export
contract keeps QC evidence in review/status fields and keeps user-defined
exclusions in `n_user_excluded`. No PhysioCal, robust-outlier/Hampel, or
hemodynamic-review columns are emitted by default.

#### 4. Per-Signal Statistics (dynamic, one block per signal)

See [Section 19](#19-per-signal-statistics).

#### 5. BPV Frequency Metrics (dynamic)

See [Section 21](#21-bpv-metrics-blood-pressure-variability).

#### 6. PRV Metrics (dynamic)

See [Section 20](#20-prv-metrics-pulse-rate-variability).

#### 7. Analysis Metadata

| Column | Type | Description |
|--------|------|-------------|
| `analysis_mode` | string | Always `"inferential"` |
| `analysis_fingerprint` | string | 8-character truncated prepared-result comparison label; not a reproducibility proof or unique identifier |
| `interpretation_notes` | string | Export-path-specific diagnostics; may be empty or `"none"` and does not automatically contain LF/HF warnings |

---

## 12. Wide CSV Format (One Row Per Participant) [CONTRACT]

Used for study-wide export. Each participant/session generates one row with
all segment metrics flattened into columns.

### Column Order (deterministic)

1. **Participant block** (fixed order)
2. **Context/status block**
3. **Non-segment remainder** (lexical order)
4. **Segment blocks** grouped by segment label

### Participant Block

| Column | Description |
|--------|-------------|
| `participant_id` | Participant identifier |
| `measurement_date` | Date of measurement |
| `row_key_unique` | Unique session key |
| `measurement_id` | Measurement identifier |
| `age_yrs` | Age in years |
| `height_cm` | Height in centimeters |
| `weight_kg` | Weight in kilograms |
| `sex` | Sex |
| `reference` | Reference code |
| `source_relpath` | Relative path to source file |
| `source_filename` | Source filename |

### Context/Status Block

| Column | Description |
|--------|-------------|
| `analysis_mode` | `"inferential"` |
| `analysis_fingerprint` | 8-character truncated prepared-result comparison label |
| `status` | `"ok"` or `"export_error"` |
| `error_message` | Error message (if status is error) |

### Segment Block Columns (per segment label)

Each segment block contains, in order:

**Segment core:**

| Column Pattern | Description |
|----------------|-------------|
| `segment_start_sec_{label}` | Start time |
| `segment_stop_sec_{label}` | Stop time |
| `segment_duration_sec_{label}` | Duration |
| `n_total_{label}` | Total rows |
| `n_valid_{label}` | Valid rows |
| `n_excluded_{label}` | Excluded rows |
| `n_missing_anchor_{label}` | Missing anchor rows |
| `pct_valid_{label}` | % valid |
| `pct_excluded_{label}` | % excluded |
| `pct_missing_anchor_{label}` | % missing anchor |
| `n_user_excluded_{label}` | User excluded count |
| `n_rows_missing_any_{label}` | Rows missing any signal |
| `n_rows_complete_case_{label}` | Complete case rows |

**Per-signal metrics:**

| Column Pattern | Description |
|----------------|-------------|
| `{alias}_mean_{label}` | Mean |
| `{alias}_sd_{label}` | Standard deviation |
| `{alias}_cv_{label}` | Coefficient of variation when the ratio-scale and retained-data gates pass; otherwise unavailable |
| `{alias}_arv_{label}` | Average real variability |
| `{alias}_arv_n_pairs_{label}` | ARV denominator K (eligible adjacent-pair count) |
| `{alias}_arv_method_{label}` | Executed ARV gap policy |
| `{alias}_median_{label}` | Median |
| `{alias}_min_{label}` | Minimum |
| `{alias}_max_{label}` | Maximum |
| `{alias}_n_valid_{label}` | Valid count (per signal) |
| `{alias}_n_total_{label}` | Total count (per signal) |
| `{alias}_n_missing_{label}` | Missing count (per signal) |
| `{alias}_n_interpolated_{label}` | Interpolated count (per signal) |
| `{alias}_pct_valid_{label}` | % valid (per signal) |
| `{alias}_pct_missing_{label}` | % missing (per signal) |
| `{alias}_pct_interpolated_{label}` | % interpolated (per signal) |

### Segment Label Sorting

Labels are sorted deterministically:
1. Shorter duration first
2. Segment base name (alphabetical)
3. Chunk/bin index (0 if absent)
4. Full label as tie-breaker

### Internal Lineage Validation

Session-wide emitters temporarily include lineage columns:

```
signal_source_<alias>_<segment_label>
```

These are used for validation only and **stripped** before the final wide export CSV.

---

## 13. Column Naming Conventions [CONTRACT]

### Sanitization Rules

1. **Lowercase**: All names are lowercased
2. **Token sanitization**: Non-alphanumeric characters replaced with `_`,
   leading/trailing `_` stripped
3. **Signal prefix sanitization** (raw mode): parentheses and spaces converted
   - `reSYS(mmHg)` -> `resys_mmhg`
   - `HR(1/min)` -> `hr_1_min`
   - `IBI(ms)` -> `ibi_ms`

### Duration Token

| Duration | Token |
|----------|-------|
| 300.0 seconds | `300s` |
| 120.0 seconds | `120s` |
| 100.4 seconds | `100p4s` |
| 60.5 seconds | `60p5s` |

Format: Integer if whole number, otherwise decimal with dot replaced by `p`,
trailing zeros stripped.

### Metric Suffixes (Long CSV)

| Suffix | Precision | Description |
|--------|-----------|-------------|
| `_mean` | 3 decimals | Arithmetic mean |
| `_sd` | 3 decimals | Standard deviation |
| `_cv` | 2 decimals | Eligible coefficient of variation (`100 * SD / mean`) |
| `_arv` | 3 decimals | Average real variability |
| `_median` | 3 decimals | Median |
| `_min` | 3 decimals | Minimum |
| `_max` | 3 decimals | Maximum |
| `_n_valid` | integer | Valid value count |
| `_pct_valid` | 2 decimals | % valid |
| `_pct_missing` | 2 decimals | % missing |
| `_pct_interpolated` | 2 decimals | % interpolated |

### Signal Naming Modes (Long CSV)

| Mode | Description | Example |
|------|-------------|---------|
| `raw` (default) | Sanitized source names | `resys_mmhg_mean` |
| `alias` | Deterministic short aliases | `sbp_mean` |

Configured via `long_csv_signal_naming: "raw" | "alias"` in `SegmentConfig`.

---

## 14. Segment Label Generation [CONTRACT]

Segment labels used in wide exports come from
`csv_emitter._build_segment_labels(...)`.

### Standard Labels

For a normal segment named `baseline` with duration 300s:

```
baseline_300s
```

If multiple same-base same-duration siblings exist:

```
baseline_100s_1
baseline_100s_2
baseline_100s_3
```

### Bin-Expanded Labels

Generated bin/chunk segment names are converted to readable export labels:

- Internal/generated: `baseline_bin60_part1`, `baseline_bin60_part2`, ...
- Export labels:
  - `baseline_60s_bin_1of6`
  - `baseline_60s_bin_2of6`
  - ...
  - `baseline_60s_bin_6of6`

**Important**: The label duration token reflects the **realized chunk
duration**, not the original segment duration. The `bin` token becomes the
readable `bin_<i>of<n>` position marker.

### Full Wide Column Examples

```
segment_duration_sec_baseline_300s
segment_start_sec_task_120s
sbp_mean_baseline_300s
hr_sd_task_120s_1
ibi_arv_recovery_60s_bin_1of5
raw_sbp_mean_baseline_300s
```

---

## 15. Bin (Subsegment) System [CONTRACT]

Bins divide segments into sub-windows for temporal analysis.

### JSON Bin Input Formats

All normalize to a canonical array:

| Input | Canonical |
|-------|-----------|
| `"bin": 60` | `bins: [60.0]` |
| `"bins": [60]` | `bins: [60.0]` |
| `"bin": [60, 120]` | `bins: [60.0, 120.0]` |
| `"bins": 60` | `bins: [60.0]` |
| Both: `"bin": 60, "bins": [120, 300]` | `bins: [60.0, 120.0, 300.0]` |

### Normalization Rules

1. Always an array
2. Numeric values only (non-numeric -> error `JSON_BIN_INVALID`)
3. Positive values only (<=0 -> error `JSON_BIN_INVALID`)
4. Finite only (NaN/Infinity -> error)
5. Sorted ascending
6. Unique (duplicates removed)

### How Bins Generate Sub-Segments

For segment `task` (100s to 400s) with `bins: [60, 120, 300]`:

```
task_bin60_part1:   100-160s   (60s window)
task_bin60_part2:   160-220s
task_bin60_part3:   220-280s
task_bin60_part4:   280-340s
task_bin60_part5:   340-400s

task_bin120_part1:  100-220s   (120s window)
task_bin120_part2:  220-340s

task_bin300_part1:  100-400s   (entire 300s segment)
```

Each bin is analyzed independently with the same metrics as a full segment.
Different duration schedules overlap by design (for example, a 120-second bin
contains two 60-second bins). Overlap does not block computation: every window
is evaluated independently, overlapping samples may contribute to more than
one result, and the result provenance records
`segment_overlap_policy=allowed_independent_analysis_windows`, the overlap-pair
total count, and an exact incident-pair count for each result. Pair identities,
boundaries, and overlap durations are bounded to the first 20 incident examples
per result so dense schedules cannot create quadratic persisted JSON. The
`segment_overlap_pair_details_limit`,
`segment_overlap_pair_details_omitted_count`, and
`segment_overlap_pair_details_truncated` fields disclose that bound; exact
counts remain authoritative when examples are omitted. The application emits a
warning so researchers can distinguish intentional schedules from accidental
overlap.

The editable parent container is excluded from analysis only when at least one
contained child has verified generated-bin identity—`source="batch"`, a
canonical bin name, and the deterministic ID for that name and interval—and
that child has exactly one containing same-name parent match. Ambiguous
duplicate-name parents are retained. A user-authored segment whose name merely
resembles a bin never suppresses its parent.

### Text Format for Bins

```
task;100;400;60
```

The 4th field (60) creates subsegments of 60-second duration.

---

## 16. Raw vs Cleared (Cleaned) Data [CONTRACT]

### Cleaned Data (primary)

- Source: `y_cleaned` from `SignalSeries` (or `data_cleaned` DataFrame)
- Outliers detected and replaced by interpolation
- Detection/interpolation corrections and retained review-gate QC exclusions
  are applied when their explicit masks are available.
- User manual edits applied

### Raw Data

- Source: `y_original` from `SignalSeries` (or `data_original` DataFrame)
- Unprocessed data as imported from source file
- No outlier removal, no interpolation, no exclusions

### Side-by-Side Export

When `include_raw_features=True`:

1. Cleaned/corrected session wide row is built first
2. Raw session wide row is built second
3. All non-context raw columns are merged back with `raw_` prefix

```csv
sbp_mean_baseline_300s,...,raw_sbp_mean_baseline_300s,...
120.5,...,121.2,...
```

**Rules**:
- Context/participant columns are NOT duplicated
- If a `raw_` column name would collide, numeric suffixes `_2`, `_3` are added

### Merging Logic

```python
merged = dict(cleaned_row)
passthrough = {participant_columns, context_columns}
for raw_col, raw_value in raw_row.items():
    if col in passthrough:
        if col not in merged:
            merged[col] = raw_value
    else:
        merged[f"raw_{col}"] = raw_value
```

---

## 17. Native-Time Heterogeneous Rows [CONTRACT]

For heterogeneous native-time signal collections (signals with different native
timestamps), the wide row shape changes:

| Column Pattern | Value |
|----------------|-------|
| `segment_axis_mode_{label}` | `"heterogeneous_native"` |
| `segment_signal_count_{label}` | Number of signals in this segment |

Some shared count fields are intentionally blank because signals do not share a
single row-wise time axis.

---

## 18. QC Flags & Count Algebra [CONTRACT]

### Core Invariant

```
n_total = n_valid + n_excluded + n_missing_anchor
```

These three categories are **mutually exclusive and exhaustive**.

### Review-Gate QC Types

Only the retained review gates are presented as user-facing QC evidence:

| Gate | Source | Description |
|------|--------|-------------|
| `no_beat` | Device | No beat detected by device |
| `physio_range` | Algorithm | Outside predefined physiological range |
| `rhythm` | Algorithm | Rhythm/beat-interval consistency issue |
| `user_excluded` | User | Manual exclusion region |

PhysioCal, robust-outlier/Hampel, and hemodynamic consistency outputs are not
default review gates. Statistical outlier detection remains owned by the
detection/interpolation path and is represented by detection provenance and
cleaned/raw feature outputs, not by segment-QC count columns.

---

## 19. Per-Signal Statistics [CONTRACT]

### Long CSV Columns

| Column | Precision | Description |
|--------|-----------|-------------|
| `{prefix}_mean` | 3 | Arithmetic mean of valid values |
| `{prefix}_sd` | 3 | Standard deviation (ddof=1) |
| `{prefix}_cv` | 2 | `100 * SD / mean` only when the ratio-scale and retained-data gates pass; otherwise unavailable |
| `{prefix}_arv` | 3 | Average Real Variability: mean absolute difference over K gap-eligible adjacent pairs |
| `{prefix}_median` | 3 | Median value |
| `{prefix}_min` | 3 | Minimum value |
| `{prefix}_max` | 3 | Maximum value |
| `{prefix}_n_valid` | int | Valid (non-NaN, non-excluded) count |
| `{prefix}_pct_valid` | 2 | % valid |
| `{prefix}_pct_missing` | 2 | % missing (NaN) |
| `{prefix}_pct_interpolated` | 2 | % interpolated |

### Coefficient-of-Variation Eligibility

CV is computed only when the signal is a known ratio-scale category or its
metadata explicitly documents a ratio scale with a meaningful zero, every
retained value is nonnegative, and the retained mean is strictly positive.
Unknown/custom channels fail closed unless strict boolean metadata declares
`cv_ratio_scale=true`; a text value such as `"true"` is invalid.

Native-time per-signal results expose these diagnostics:

| Field | Meaning |
|-------|---------|
| `cv_eligible` | Whether the signal category or explicit metadata establishes the required ratio-scale measurement contract |
| `cv_eligibility_source` | Source of that decision, such as the known-category allowlist or explicit signal metadata |
| `cv_note` | Reason CV is unavailable, including an unestablished ratio scale, negative retained values, or a nonpositive retained mean |

`cv_eligible=true` records the measurement-scale decision; it does not bypass
the retained-value or positive-mean checks. Consequently, `cv` can remain
unavailable while `cv_eligible` is true, with the reason in `cv_note`.

### Additional Wide CSV Columns (per signal per segment)

| Column | Description |
|--------|-------------|
| `{alias}_arv_n_pairs_{label}` | Denominator K: number of gap-eligible adjacent pairs used for ARV |
| `{alias}_arv_method_{label}` | Executed ARV gap policy (`break` or `bridge`) |
| `{alias}_arv_note_{label}` | Optional warning, including automatic fallback to bridge mode when no temporal anchors were available |
| `{alias}_n_total_{label}` | Total count for this signal |
| `{alias}_n_missing_{label}` | Missing count for this signal |
| `{alias}_n_interpolated_{label}` | Interpolated count for this signal |

### ARV Computation

Average Real Variability measures beat-to-beat variability. Let P be the set
of adjacent retained observation pairs accepted by the executed gap policy and
let K = |P|:

```
ARV = (1 / K) * sum(|x[j] - x[i]| for (i, j) in P)
arv_n_pairs = K
```

The familiar denominator N-1 applies only when all N-1 successive pairs are
eligible. In break mode K can be smaller; ARV is unavailable when K=0.

Gap handling modes:

- `auto`: use `break` when beat indices or timestamps are available; otherwise use `bridge` and emit an `arv_note`
- `break`: retain only forward, gap-eligible adjacent pairs; reversed/duplicate anchors and pairs beyond configured limits are excluded
- `bridge`: remove non-finite values and average all successive differences in the retained sequence, which can bridge omitted rows

Whenever the service exporter includes `{alias}_arv`, it also includes the
available `arv_n_pairs`, `arv_method`, and `arv_note` fields even if generic
extra-stat export was not selected.

---

## 20. PRV Metrics (Pulse Rate Variability) [CONTRACT]

Computed when IBI (inter-beat interval) signal is available.

### Time-Domain PRV

| Column | Unit | Description |
|--------|------|-------------|
| `PRV_MeanRR_ms` | ms | Arithmetic mean of retained physiologic pulse intervals |
| `PRV_MeanHR_bpm` | bpm | `60000 / mean(retained IBI)`; rate over accumulated retained interval duration |
| `PRV_ReciprocalMeanRR_bpm` | bpm | Explicit alias of `PRV_MeanHR_bpm` |
| `PRV_MeanInstantaneousRate_bpm` | bpm | `mean(60000 / retained IBI_i)`; a distinct estimand that is not labelled mean HR |
| `PRV_MeanHR_estimator` | string | Machine-readable estimator label |
| `PRV_SDNN_ms` | ms | Sample standard deviation of retained intervals (`ddof=1`) |
| `PRV_RMSSD_ms` | ms | Root mean square of genuine adjacent retained differences |
| `PRV_pNN50_pct` | % | Eligible genuine successive retained differences >50 ms divided by the number K of those eligible pairs; excluded/over-gap rows are not bridged |
| `PRV_pNN20_pct` | % | Same eligible-pair denominator and adjacency rule with a 20 ms threshold |
| `PRV_pNN_denominator_n` | count | The executed K denominator shared by pNN50 and pNN20 |
| `PRV_pNN_denominator_convention` | text | `eligible_genuine_successive_pairs` |
| `PRV_pNN_threshold_convention` | text | `strictly_greater_than_threshold_ms` |
| `PRV_n_valid` | count | Number of retained physiologic intervals |
| `PRV_n_successive_pairs` | count | Number of eligible genuine successive pairs; identical to the executed pNN denominator K |
| `PRV_pair_max_gap_sec` | s | Effective timestamp separation cap for adjacency |
| `PRV_pair_max_gap_sec_source` | string | Whether the cap was explicit or derived from the configured maximum IBI |

### Frequency-Domain PRV

| Column | Unit | Description |
|--------|------|-------------|
| `PRV_VLF_ms2` | ms² | Integrated power below 0.04 Hz; values from records ≤5 min are not physiologically interpreted |
| `PRV_LF_ms2` | ms² | Integrated power from 0.04 to 0.15 Hz; a mixed, descriptive interval-variability band, not a direct sympathetic measure |
| `PRV_HF_ms2` | ms² | Integrated power from 0.15 to 0.40 Hz |
| `PRV_total_power_ms2` | ms² | Sum of VLF, LF, and HF only when all requested bands are estimable |
| `PRV_LF_HF_ratio` | ratio | Descriptive LF/HF power ratio; not interpreted as sympathovagal balance |
| `PRV_LF_nu` | n.u. | LF normalized units |
| `PRV_HF_nu` | n.u. | HF normalized units |

### PRV Provenance/Gating Columns

| Column | Type | Description |
|--------|------|-------------|
| `PRV_freq_eligible` | bool | Whether all software eligibility checks passed |
| `PRV_freq_method` | string | Executed estimator label or explicit skip reason |
| `PRV_freq_resample_method` | string/None | Executed uniform-grid interpolation method |
| `PRV_freq_method_note` | string/None | Ineligibility/estimator note |
| `PRV_freq_band_note` | string/None | VLF or Nyquist interpretation note |

### Nonlinear PRV

| Column | Unit/type | Description |
|--------|-----------|-------------|
| `PRV_SD1_ms` / `PRV_SD2_ms` | ms | Sample dispersions perpendicular/parallel to the identity line of the directly rotated retained adjacent-pair cloud |
| `PRV_SD1_SD2_ratio` | ratio | Descriptive ratio of those retained-pair dispersions |
| `PRV_poincare_n_pairs` | count | Number of genuine adjacent pairs in the Poincaré cloud |
| `PRV_ApEn` / `PRV_SampEn` | dimensionless | NeuroKit2 entropy estimates with `m=2` and SD-scaled tolerance, only with at least 250 contiguous retained intervals |
| `PRV_DFA_alpha1` / `PRV_DFA_alpha2` | dimensionless | DFA estimates over scales 4–16 / 16–64 with separate 64 / 256 contiguous-interval software gates |
| `PRV_entropy_*` / `PRV_nonlinear_*` | mixed | Explicit eligibility, parameter, sequence, status, and note fields; software gates are not claims of scientific sufficiency |

### Requirements

- Minimum segment duration: `min_freq_duration_sec` (default: 300s)
- Minimum effective native-time coverage: 80%
- Effective coverage is the minimum of retained-row coverage and retained-time-span coverage against the supplied reference axis
- Without a reference axis, effective coverage is explicitly 100% because omissions cannot be inferred from irregular event timestamps alone; the maximum-gap gate still applies
- Cadence-derived coverage is descriptive only on irregular event axes and is not part of the effective-coverage gate
- Maximum native-time gap: 5s by default; a larger gap makes the spectrum ineligible
- Can be disabled: `compute_frequency: false`

The structured time-base diagnostics use these fields:

| Field | Meaning |
|-------|---------|
| `estimated_coverage_pct` | Effective coverage used by the software gate |
| `retained_row_coverage_pct` | Retained rows divided by rows on the supplied reference axis |
| `retained_time_span_coverage_pct` | Retained time span divided by the supplied reference-axis span |
| `estimated_cadence_coverage_pct` | Cadence-derived diagnostic; descriptive only on irregular event axes |
| `cadence_coverage_role` | `descriptive_only_irregular_event_axis` |
| `max_native_gap_sec` | Largest separation between consecutive retained native timestamps |
| `max_gap_limit_sec` | Configured upper bound applied to `max_native_gap_sec` |

---

## 21. BPV Metrics (Blood Pressure Variability) [CONTRACT]

Computed for blood pressure signals (SBP, DBP, MAP).

Default short-term Finometer-oriented bands are VLF 0.01–0.04 Hz, LF
0.04–0.15 Hz, and HF 0.15–0.45 Hz. These defaults follow the convention
used by Maestri et al. (2005) and are explicit, protocol-dependent
parameters rather than universal BPV standards.

### BPV Frequency Columns

| Column | Unit | Description |
|--------|------|-------------|
| `{signal}_VLF_mmHg2` | mmHg² | Integrated VLF power |
| `{signal}_LF_mmHg2` | mmHg² | Integrated LF power |
| `{signal}_HF_mmHg2` | mmHg² | Integrated HF power |
| `{signal}_total_mmHg2` | mmHg² | VLF + LF + HF only when every requested band is estimable |
| `{signal}_LF_HF` | ratio | Descriptive BPV LF/HF ratio with no implied autonomic-balance interpretation |
| `{signal}_LF_nu_pct` / `{signal}_HF_nu_pct` | % | Descriptive LF/(LF+HF) and HF/(LF+HF) percentages |

### BPV Provenance Columns

| Column | Description |
|--------|-------------|
| `{signal}_freq_duration_sec` | Retained analysis duration |
| `{signal}_freq_n_samples_resampled` | Number of samples on the executed uniform grid |
| `{signal}_freq_eligible` | Whether all software eligibility checks passed |
| `{signal}_freq_timebase` | Structured effective, cadence, retained-row, retained-time-span, and maximum-native-gap diagnostics; cadence coverage is descriptive only on irregular event axes |
| `BPV_freq_method_note` | Note if frequency was skipped |

Detailed estimator settings (actual resampling rate, Welch window/overlap,
bands, interpolation method, coverage components, and gap limit) are retained
in the computation result's structured `provenance` object. Not every nested
field is flattened into the long CSV.

---

## 22. Bootstrap Confidence Intervals [CONTRACT]

When enabled (`bootstrap_n_samples > 0`), confidence intervals per signal:

| Column | Precision | Description |
|--------|-----------|-------------|
| `{prefix}_mean_ci_lower` | 4 | Lower CI bound |
| `{prefix}_mean_ci_upper` | 4 | Upper CI bound |
| `{prefix}_mean_se_bootstrap` | 4 | Bootstrap standard error |
| `{prefix}_bootstrap_method` | string | Method (e.g., "block") |
| `{prefix}_bootstrap_block_length` | int | Block length for time series |

### Configuration

```python
SegmentConfig(
    bootstrap_seed=42,        # Deterministic seed (None for random)
    bootstrap_n_samples=1000, # Number of resamples (0 = disabled)
)
```

---

## 23. Provenance & Interpretation Notes [CONTRACT]

### Interpretation-Note Semantics

The current emitters do **not** automatically insert LF/HF interpretation text
into `interpretation_notes`. Metric definitions and the generated methods draft
carry those cautions instead.

- The contract-level `emit_long_csv_row` copies
  `SegmentResult.method_provenance["interpretation_notes"]` verbatim and emits
  an empty string when that key is absent.
- The heterogeneous service long-row path composes notes about the chosen
  reference signal for segment-level counts, unavailable complete-case counts
  on heterogeneous native axes, and unavailable QC-check masks. It emits
  `"none"` when none of those conditions applies.

Consumers must therefore treat this column as optional diagnostic context, not
as an exhaustive interpretation or safety-warning channel.

### Analysis Fingerprint [CONTRACT]

A deterministic 8-character (32-bit truncated) prepared-result comparison
label. Equal prepared payloads produce equal labels; equal labels
do not prove payload identity because truncation permits collisions, and the
label does not by itself reproduce software, dependencies, hardware, external
services, or input acquisition.

**Service-export algorithm (`_compute_fingerprint`):**

1. Serialize the prepared segment results into an internal comparison string:
   segment name/start/stop in result order, then signal IDs and statistic keys
   in lexical order. Hash that string with SHA-256 and retain its first 16 hex
   characters as the internal `data_hash`.
2. Build an outer payload containing that `data_hash`, segment boundaries,
   `fingerprint_scope="export_result"`, recorded segment-result metadata except
   `qc_group_counts`, and the application/schema versions available to the
   writer. No source-file bytes or full pipeline configuration are inspected by
   this wrapper.
3. The shared `compute_analysis_fingerprint` helper recursively sorts mapping
   keys and sorts segment descriptors by start before canonical JSON encoding.

Canonical JSON uses:
   ```
   json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
   ```

4. Hash with SHA-256 and take **first 8 hex characters**:
   ```
   SHA256(json_bytes).hexdigest()[:8]
   ```

The service-produced label appears in `analysis_fingerprint` columns and can be
passed to `export_manifest.json`. Its scope is the prepared export result, not
raw acquisition data or the complete execution environment.

---

## 24. Sibling Export Artifacts [CONTRACT]

### export_manifest.json

Written only when the export is **not** gate-blocked and the primary CSV was
saved. Important top-level fields:

| Field | Description |
|-------|-------------|
| `generated_at_utc` | Timestamp |
| `nova_version` | Application version |
| `segment_schema_version` | Schema version string |
| `analysis_mode` | `"inferential"` |
| `replay_mode` | Whether replay mode was active |
| `override_mode` | Override mode details |
| `settings_hash` | Hash of effective settings |
| `override_map_hash` | Hash of override map |
| `settings_snapshot` | Effective UI/config state |
| `state_fingerprint` | Caller-supplied truncated comparison label (typically the prepared-result `analysis_fingerprint`); legacy field name does not imply complete state coverage |
| `libraries_used` | Library versions |
| `computation_profile` | Runtime/export profile |
| `data_hash` | SHA256 of export data |
| `included_session_keys` | List of included sessions |
| `failed_session_keys` | List of failed sessions |
| `segment_source_mode` | How segments were loaded |
| `validation_summary` | Validation results |
| `qc_summary` | Quality control summary |
| `validation_errors` | List of errors |
| `validation_warnings` | List of warnings |
| `override_map` | Override payload and hash |
| `override_summary` | In-scope vs out-of-scope overrides |
| `ica_diagnostic_evidence_preflight` | ICA diagnostics |
| `review_artifacts` | Review artifact metadata |
| `artifact_warnings` | Warnings about artifacts |
| `export_gate` | Gate blocking conditions |
| `artifacts` | List of sibling artifact entries |

The `artifacts` list always contains at least:

```json
[
  { "path": "<saved_csv_name>", "format": "csv" },
  { "path": "export_manifest.json", "format": "json" }
]
```

May also contain: `xlsx`, `tsv`, `sav`, `parquet`, `comparison_png_dir`,
`comparison_png_manifest`.

### Extra Format Files

Optional sibling files with the same stem as the main CSV:

| Extension | Format |
|-----------|--------|
| `.xlsx` | Excel |
| `.tsv` | Tab-separated values |
| `.sav` | SPSS |
| `.parquet` | Apache Parquet |

---

## 25. Run Bundle Structure [CONTRACT]

### Directory Naming

```
<saved_csv_stem>_run_bundle_<YYYYMMDDTHHMMSSZ>
```

Example: `study_export_run_bundle_20260317T101530Z`

If the directory already exists, numeric suffixes are appended:
`..._20260317T101530Z_2`

### Contents

| File | Description |
|------|-------------|
| `resolved_config.json` | Effective configuration |
| `verification_snapshot.json` | Verification state |
| `review_artifacts_manifest.json` | Review artifact metadata |
| `input_manifest.json` | Input sessions/files included |
| `output_manifest.json` | Produced output artifacts + checksums |
| `override_map.json` | Override settings |
| `qc_report.json` | Quality control report |
| `logs.json` | Runtime logs |
| `export_report.json` | Export validation report |
| `run_bundle_manifest.json` | Bundle manifest (ties everything together) |

May also contain: `evidence/ica_diagnostics/<session_token>/<source_name>_<sha12>.<ext>`

### run_bundle_manifest.json

| Field | Description |
|-------|-------------|
| `schema_version` | Manifest schema version |
| `bundle_type` | `"nova_study_export_run_bundle"` |
| `generated_at_utc` | Timestamp |
| `bundle_root` | Directory path |
| `session_scope` | Included sessions |
| `hash_links` | Cross-references to other hashes |
| `external_refs` | External references |
| `refs` | Pointers to all internal JSON files |

### input_manifest.json

Per-session entry fields:

| Field | Description |
|-------|-------------|
| `session_key` | Session identifier |
| `participant_id` | Participant ID |
| `measurement_date` | Measurement date |
| `measurement_id` | Measurement ID |
| `row_count` | Rows in data |
| `column_count` | Columns in data |
| `native_summary_cached` | Whether native summary is cached |
| `native_signal_catalog_count` | Number of signals |
| `native_catalog_signal_names` | Signal name list |
| `native_sources_present` | Source types (basic/advanced/AT) |
| `native_marker_count` | Marker count |
| `native_annotation_count` | Annotation count |
| `native_annotation_kinds_present` | Annotation types |
| `files` | Array of file records (path, sha256, etc.) |

### output_manifest.json

Per-artifact entry fields: `label`, `format`, `path`, `exists`, `sha256`.

Labels include: `session_export_csv`, `session_export_long_csv`,
`export_manifest`, `comparison_png_manifest`, `comparison_png_dir`.

---

## 26. Comparison PNG Artifacts [CONTRACT]

### Directory

```
<saved_csv_stem>_session_signal_comparison_png/
```

### File Naming

**Full-session waveform comparison** (per session/signal):

```
participant_<participant_token>__session_<session_token>__signal_<signal_token>__raw_vs_corrected.png
```

**Segment-only waveform comparison** (per session/signal):

```
participant_<participant_token>__session_<session_token>__signal_<signal_token>__segments_only_raw_vs_corrected.png
```

**Invalid-session placeholder**:

```
participant_<participant_token>__session_<session_token>__invalid_export_payload.png
```

### comparison_plots_manifest.json

| Field | Description |
|-------|-------------|
| `generated_at_utc` | Timestamp |
| `source_export_csv` | Source CSV path |
| `output_dir` | PNG output directory |
| `files_generated` | Total files written |
| `sessions_generated` | Sessions with PNGs |
| `signals_generated` | Signals with PNGs |
| `invalid_sessions_generated` | Invalid session placeholders |
| `files` | Array of file entries |

File entry fields: `file_name`, `session_key`, `signal`, `view`
(`full_session` | `segments_only` | `invalid_session`), optionally `status`,
`details`.

---

## 27. Blocked Export Behavior [CONTRACT]

Blocked export is a first-class path. If validation gate logic blocks the export:

**NOT written:**
- Canonical selected export files (for example `<stem>.csv` or
  `<stem>_long.csv`)
- `export_manifest.json`
- Run bundle

**May still be written:**
- `<stem>__CORRUPTED_BLOCKED.csv` — diagnostic CSV
- `<stem>__FAILED_EXPORT_REPORT.json` — failure report

If comparison PNG generation was explicitly requested, valid-session PNGs and
invalid-session placeholder PNGs may still be written.

A future version must preserve the distinction between canonical successful
export artifacts and blocked diagnostic artifacts.

---

## 28. Study Directory Structure [CONTRACT]

```text
study_root/
|-- study.nova-study
|-- .physiogazing-study-cache/
|-- Participant_1/
|   `-- Session_2000-01-02_12.00.00/
|       `-- data.csv
|-- Participant_2/
|   `-- ...
|-- study_export.csv
|-- study_export_long.csv
|-- export_manifest.json
|-- study_export_run_bundle_20260317T101530Z/
|   |-- run_bundle_manifest.json
|   |-- resolved_config.json
|   |-- verification_snapshot.json
|   |-- review_artifacts_manifest.json
|   |-- input_manifest.json
|   |-- output_manifest.json
|   |-- override_map.json
|   |-- qc_report.json
|   |-- logs.json
|   `-- export_report.json
|-- study_export_session_signal_comparison_png/
|   |-- comparison_plots_manifest.json
|   `-- participant_1__session_...png
|-- study_export.xlsx
|-- study_export.sav
|-- study_export.html
`-- study_export.md
```

### .nova-study Schema

```json
{
  "schema_version": 3,
  "study_name": "Example Study",
  "created_at": "2026-03-30T09:15:00+00:00",
  "updated_at": "2026-03-30T09:45:00+00:00",
  "next_recording_id": 3,
  "bids_metadata": {
    "dataset_name": "Example Study",
    "bids_version": "1.11.1",
    "dataset_type": "raw",
    "authors": ["Researcher Name"]
  },
  "participants": {
    "P01": {
      "id": "P01",
      "demographics": {},
      "sessions": {
        "2000-01-01_10.00.00": {
          "label": "2000-01-01_10.00.00",
          "task_label": "",
          "recordings": [
            {
              "id": "rec_0001",
              "type": "nova_bundle",
              "format": "finapres_csv",
              "source_paths": ["Participant_1/Session_2000-01-01_10.00.00/basic_nova.csv"]
            }
          ]
        }
      }
    }
  },
  "analysis_state": {
    "pipeline_stage": "review",
    "segment_definitions": [
      {
        "session_key": "P01|2000-01-01_10.00.00",
        "name": "baseline",
        "start_sec": 0.0,
        "stop_sec": 300.0,
        "id": "<deterministic_hash>",
        "source": "manual",
        "tags": []
      }
    ]
  },
  "ui_state": {
    "panel_visibility": {
      "recordings": true,
      "signal_review": true
    }
  }
}
```

> `study_path` is runtime-only and is not serialized into `.nova-study`.
> Structured segment definitions live under `analysis_state.segment_definitions`.

---

## 29. Validation & Data Integrity [CONTRACT]

### Export Validation Report

```python
{
    "ok": bool,
    "rows": int,
    "included_sessions": int,
    "failed_sessions": int,
    "cancelled": bool,
    "note": str,
    "delimiter": str,
    "float_precision": int | None,
    "data_hash": str,               # SHA256 first 16 chars
    "validation_summary": dict,
    "validation_errors": list,
    "validation_warnings": list,
    "failed_session_keys": list,
    "session_warnings": dict,
    "failure_details": dict,
    "export_gate": {
        "blocked": bool,
        "blocking_errors": list
    }
}
```

### Column Schema Construction

Long-format headers are constructed by
`nova_research.segment_reports.csv_emitter.build_long_csv_header`; numeric
formatting is governed by `nova_research.segment_reports.schema`. There is no
runtime `column_dictionary.json` validator and no strict/compatibility-mode
column filter in the current implementation. Consumers should use the emitted
`Schema_Version` value and fail closed on unsupported columns or versions.

### Schema Compatibility Levels

| Version | Level | Notes |
|---------|-------|-------|
| 2.0.0 | `full` | Breaking pNN semantic update: pNN50/pNN20 use eligible genuine successive-pair denominator K; adds explicit pNN denominator/threshold provenance and pair-count columns |
| 1.4.0 | `partial` | Uses the legacy retained-interval pNN denominator and lacks explicit pNN denominator/threshold provenance; adds explicit mean-rate estimands and PRV nonlinear eligibility/provenance columns |
| 1.3.0 | `partial` | Does not expose the new mean-rate distinction or complete PRV nonlinear gating fields |
| 1.2.0 | `partial` | Missing: `n_rows_missing_any`, VLF band, stationarity |
| 1.1.0 | `minimal` | Legacy counting only |

These compatibility labels are documentation for consumers, not an automated
reader/migration guarantee in Physiogazing.

---

## 30. Report Formats (HTML / Markdown) [CONTRACT]

### HTML Report

- Styled with embedded CSS
- Segment cards with stat boxes
- Color-coded quality metrics (green >90%, yellow 80-90%, red <80%)
- Grid layout for statistics tables
- Generated by: `emit_segments_html_report()`

### Markdown Report

- Human-readable tables with sections for segment time ranges, count algebra,
  QC flags, per-signal statistics, frequency domain, methods, references
- Generated by: `emit_full_report_markdown()`

### QC Report (Markdown)

- Input files metadata, data summary, valid data % by parameter, QC flag
  counts/%, quality summary, configuration, references
- Generated by: `generate_qc_report()`

---

## 31. Key Data Structures (Reference) [CONTRACT]

### SegmentDef (immutable)

```python
@dataclass(frozen=True)
class SegmentDef:
    id: str                    # Stable UUID or deterministic hash
    name: str                  # Human-readable name
    start_sec: float           # Start time (inclusive, seconds)
    stop_sec: float            # Stop time (exclusive, half-open interval)
    source: str                # "manual" | "batch" | "markers" | "api"
    tags: tuple[str, ...]      # Optional filtering/grouping tags
    # Computed: duration_sec = stop_sec - start_sec
```

### SegmentConfig

```python
@dataclass(frozen=True)
class SegmentConfig:
    analysis_mode: str = "inferential"
    arv_gap_handling: str = "auto"          # "auto" | "break" | "bridge"
    min_freq_duration_sec: float = 300.0
    compute_frequency: bool = True
    bootstrap_seed: int | None = 42
    bootstrap_n_samples: int = 0            # 0 = disabled
    schema_compat_level: str = "strict"     # "strict" | "backward_compatible"
    long_csv_signal_naming: str = "raw"     # "raw" | "alias"
```

### SegmentResult

```python
@dataclass
class SegmentResult:
    segment_def: SegmentDef
    n_total: int
    n_valid: int
    n_excluded: int
    n_missing_anchor: int
    n_rows_missing_any: int = 0
    n_rows_complete_case: int = 0
    pct_valid: float = 0.0
    pct_excluded: float = 0.0
    pct_missing_anchor: float = 0.0
    qc_flags: SegmentQCFlags
    per_signal_stats: dict[str, ColumnStats]
    prv_time: dict | None
    prv_freq: dict | None
    prv_nonlinear: dict | None
    bpv_freq: dict | None
    prv_freq_status: str | None
    prv_freq_eligible: bool
    prv_freq_skip_reasons: list[str]
    bpv_freq_eligible: bool
    bpv_freq_skip_reasons: list[str]
    analysis_mode: str
    analysis_fingerprint: str
    method_provenance: dict
```

### ColumnStats

```python
@dataclass
class ColumnStats:
    column_name: str
    n_total: int = 0
    n_valid: int = 0
    n_missing: int = 0
    n_interpolated: int = 0
    mean: float | None = None
    sd: float | None = None       # ddof=1
    cv: float | None = None       # 100*SD/mean when CV eligibility/data gates pass
    arv: float | None = None
    median: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    arv_method: str | None = None
    arv_n_pairs: int | None = None
    # Computed: pct_valid, pct_missing, pct_interpolated
```

### SegmentQCFlags

```python
@dataclass
class SegmentQCFlags:
    n_user_excluded: int = 0
    count_discrepancy: int = 0
```

### SignalSeries

```python
@dataclass
class SignalSeries:
    signal_id: str                              # "source:name"
    name: str
    source: str                                 # "basic"/"advanced"/"at"/"derived"
    x_time_sec: np.ndarray                      # Time axis (seconds)
    y_original: np.ndarray                      # Original values (raw)
    y_cleaned: np.ndarray | None = None         # After detection/interpolation
    outlier_flags: np.ndarray | None = None
    interpolation_eligible_mask: np.ndarray | None = None
    metadata: dict[str, Any]
```

---

## 32. Minimal Recreation Blueprint [CONTRACT]

To recreate the current app behavior, implement in this order:

1. Recreate session identity and row-key rules.
2. Recreate signal alias rules from `signal_identity.py`.
3. Recreate segment label generation from `csv_emitter.py`.
4. Recreate JSON-native segment storage: `segment_def_to_dict` / `segment_def_from_dict` round-trip, `segment_store_to_json` / `segment_store_from_json` for study-state persistence, and restore sanitization.
5. Recreate one-session wide-row building for cleaned/corrected data.
6. Add optional raw-feature mirroring with `raw_` prefix.
7. Recreate deterministic study-wide column ordering.
8. Recreate canonical wide CSV export (`<stem>.csv`) plus validation report.
9. Recreate sibling artifacts:
   - `export_manifest.json`
   - Extra formats (`*_long.csv`, `.xlsx`, `.sav`, `.html`, `.md`)
   - Comparison PNG directory + manifest
10. Recreate run-bundle directory and manifest-linked JSON payloads.
11. Recreate blocked-export diagnostic artifacts as a separate non-canonical path.

### Contracts to Preserve

| Contract | Location |
|----------|----------|
| Module responsibilities | UI saves files; services build payloads; research owns aliases/labels/emitters |
| File/folder naming | CSV stem drives siblings; exact suffixes for blocked/comparison/bundle |
| Column/header semantics | Participant -> context -> segment blocks; `{alias}_{metric}_{label}` |
| Segment label semantics | Duration-based labels; `_1`, `_2` for siblings; `_bin_<i>of<n>` for bins |
| JSON import semantics | Array root; `start` required; `stop` wins over `duration`; bin normalization |
| JSON-native storage | Structured store is source of truth; state persists as JSON list-of-dicts; text widget is synced view only |
| Provenance and replay support | Export manifest + run bundle + hash links; coverage and exact reproducibility are not guaranteed |

---

## 33. Recommended Parity Tests [CONTRACT]

At minimum, a rewrite should assert:

- JSON root must be an array.
- `bin` and `bins` merge into sorted-unique positive bins.
- Both `stop` and `duration` produce warnings but deterministic output.
- `end` is rejected as an unsupported legacy field; only `stop` or `duration`
  can define the exclusive boundary.
- Canonical JSON-to-text emission is stable and deterministic.
- `segment_def_to_dict` / `segment_def_from_dict` round-trips preserve identity (`id`, `name`, boundaries, `source`, `tags`).
- `segment_store_to_json` / `segment_store_from_json` round-trips preserve full session-keyed store.
- Persisted `.nova-study` analysis state restores structured `segment_definitions` into the session-keyed store.
- Session-resolution ambiguity is surfaced, not silently guessed.
- Wide export columns are deterministic.
- Bin-expanded labels look like `baseline_bin60_part1`.
- Raw-feature exports prefix metrics with `raw_`.
- Unknown signals cannot claim protected aliases (forced to `raw_<alias>`).
- Saved export writes canonical selected export files, `export_manifest.json`, and run bundle.
- Comparison PNG export writes both PNGs and `comparison_plots_manifest.json`.
- Blocked exports write only blocked debug artifacts, not canonical manifest/run bundle.
- Count algebra invariant holds: `n_total = n_valid + n_excluded + n_missing_anchor`.
- Segment QC count columns are emitted only when populated from explicit
  segment-scoped masks. The default long/wide exports do not emit legacy
  PhysioCal, robust-outlier/Hampel, or hemodynamic QC count columns.
- Lineage columns (`signal_source_*`) are stripped from final wide export CSV.

---

## Appendix A: Illustrative Long CSV Example

```csv
# Schema_Version,2.0.0
segment_name,start_sec,stop_sec,duration_sec,n_total,n_valid,n_excluded,n_missing_anchor,n_user_excluded,n_rows_missing_any,n_rows_complete_case,pct_valid,pct_excluded,pct_missing_anchor,resys_mmhg_mean,resys_mmhg_sd,...,analysis_mode,analysis_fingerprint,interpretation_notes
baseline,0.0,300.0,300.0,1500,1450,30,20,0,5,1445,96.67,2.0,1.33,120.500,8.300,...,inferential,a1b2c3d4,"none"
```

## Appendix B: Wide CSV Column Header Example

```csv
# Schema_Version,2.0.0
# Data_Hash,a1b2c3d4e5f6g7h8
participant_id,measurement_date,row_key_unique,measurement_id,age_yrs,height_cm,weight_kg,sex,reference,source_relpath,source_filename,analysis_mode,analysis_fingerprint,status,error_message,segment_start_sec_baseline_300s,segment_stop_sec_baseline_300s,segment_duration_sec_baseline_300s,n_total_baseline_300s,n_valid_baseline_300s,...,sbp_mean_baseline_300s,sbp_sd_baseline_300s,...,raw_sbp_mean_baseline_300s,...
```

## Appendix C: Complete Segment JSON Example

```json
[
  {
    "id": "Participant_1_Session_2000-01-02_12.00.00",
    "segments": [
      {
        "name": "baseline",
        "start": 14.899,
        "duration": 300
      },
      {
        "name": "task",
        "start": "5:14.899",
        "stop": "15:14.899",
        "bins": [60, 120, 300]
      },
      {
        "name": "recovery",
        "start": 914.899,
        "stop": 1214.899
      }
    ]
  },
  {
    "id": 73,
    "segments": [
      {
        "name": "baseline",
        "start": 18.197,
        "duration": 300,
        "bin": 60
      },
      {
        "name": "task",
        "start": 318.197,
        "stop": 918.197
      }
    ]
  }
]
```
