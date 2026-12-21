# Physiogazing Method Cards

Last updated: 2026-12-12

Physiogazing is a research preview. These method cards explain the deterministic
analysis surfaces in plain language so researchers, reviewers, and support
triage can quickly see what each stage does, what evidence is recorded, and
what still requires study-specific validation.

These cards are not a scientific validation report. They are release-level
method notes for transparent review.

## Readiness Labels

| Label | Meaning |
| --- | --- |
| Research preview | Implemented and tested in software, but not independently validated for a scientific claim. |
| Review required | Output is intended for researcher inspection before interpretation or publication. |
| Export evidenced | Exported artifacts include settings, provenance, or validation metadata that can be audited. |

## Detection

The Finapres session window uses a centered rolling MAD detector on each
measurement's native clock. The default window is 100 seconds with a multiplier
of 3. Check the original trace before treating a flag as an artifact.
Device QC runs separately in the study workspace.

The original mean covers finite measurements outside exclusion regions,
before filtering or manual edits. Compare it with the processed mean whenever
an intervention could cause an abrupt change. A short response can be
removed in full. A longer shift can survive because the rolling median
adapts. Review notes flag either complete loss or runs of pressure readings
on the same side of the recording median beyond the selected MAD threshold.
The latter uses the recording-wide scaled MAD of eligible values, the
detector's zero-variability floor, and more consecutive observations than
the configured maximum fill length (at least two). These prompts never
classify the cause or override the chosen filter.

The pressure-order check compares systolic and diastolic measurements with
matching source, unit, site and timestamp. The device flag count uses the
union of active PhysioCal and no-beat indicators at matching timestamps.
Review matched counts alongside conflict counts. A zero match count means
the comparison was unavailable.

### Waveforms and interval support

The waveform rating describes the input. Review detected events and retained
intervals separately. Each interval ends at the second event. Both endpoints
must pass the artifact and ectopic screen. Coverage sums retained durations
and divides by the recording duration. It does not span discarded gaps.
The recording-wide counts precede segment selection and later QC. Support
below 80% by count or time triggers a review prompt. This is a software
reminder, not a scientific acceptance threshold.

The default ECG route checks repetitive competing peaks and large gaps on
the native waveform. Review the additional markers and any removed or moved
candidates. A plausible average rate can coexist with incorrect timing.
For NeuroKit PPG below 50 Hz, the app linearly interpolates the cleaned
waveform to at least 100 Hz for peak search on good inputs. On lower-quality
inputs this step also requires a peak normalized autocorrelation of at least
0.5 in the configured pulse-period range. Otherwise the detector searches
native samples. Marker positions always return to the native sample grid.
Interpolation adds no measured information. Check low-rate pulse readings
against a separate reference, especially during movement.

Purpose: identify candidate outliers or suspect beats before interpolation,
QC, review, and export.

Inputs:

- Beat-level signals and their native time axes.
- Per-signal detection settings, including method, threshold, and local window
  parameters where applicable.

Methods:

- MAD, Z-score, boxplot/IQR, Hampel, and NeuroKit-backed RR correction when
  NeuroKit is available.
- Detection marks candidate points; it does not silently rewrite the raw
  signal.

Outputs and Evidence:

- Per-signal outlier flags.
- Detection settings in study state, AI snapshots, methods text, and export
  provenance where applicable.
- Downstream QC, segment, and review state is invalidated when detection
  changes.

Research-Preview Limits:

- Detection thresholds are defaults and starting points, not universal truth.
- No detection method should be treated as validated for a new population,
  device, or protocol without local review.

## Interpolation

Purpose: fill short gaps after detection while preserving evidence about what
was retained, missing, excluded, or imputed.

Inputs:

- Original signal values.
- Missing-value masks, outlier flags, run-break information, and interpolation
  settings.

Methods:

- Gap-aware interpolation, including PCHIP where configured.
- Configured maximum gap limits prevent long gaps from being filled by default.
- For reviewed Finapres signals, an exclusion touching an anchor or crossing
  the interpolation span prevents the fill from contributing to a mean.
  The sample export keeps the estimate, anchor indices and inclusion decision.

Outputs and Evidence:

- Cleaned signal values plus masks for interpolated, excluded, and missing
  points.
- Interpolation counts and percentages for export and review.

Research-Preview Limits:

- Interpolation can make downstream statistics easier to compute, but it cannot
  recover unobserved physiology.
- Researchers should review high interpolation percentages and long gaps before
  interpreting segment statistics.

## Quality Control

Purpose: summarize whether a signal or recording is ready for review and
export.

Inputs:

- Raw/cleaned values, detection flags, interpolation masks, time axes,
  no-beat masks, physiologic ranges, and rhythm constraints.

Methods:

- Retained review checks cover no-beat evidence, physiologic range, and
  rhythm plausibility. Detection outliers remain owned by the detection stage.
- QC produces review evidence and export readiness state; it does not replace
  researcher approval.

Outputs and Evidence:

- Segment-scoped QC evidence, burden statistics, review blockers, and export
  readiness state.
- QC results are marked stale when upstream settings or detection outputs
  change.

Research-Preview Limits:

- QC thresholds are designed for transparent review, not clinical diagnosis.
- Unexpected protocols, devices, or participant groups may require adjusted
  thresholds and external validation.

## Segmentation And Statistics

Finapres session means give equal weight to every usable sample, including
linear fills. Windows include the start and exclude the stop. Complete bins
omit any remainder, which still contributes to the whole block. A blank mean
indicates zero usable samples. Compare `n_used_assessed` with `n_used` to check
MAD coverage of contributors. The broader `n_assessed` count includes assessed
samples excluded from the mean.

The study workspace normally uses recording-wide decisions. Segment-local
processing reruns detection and fills on original values around each segment,
then computes statistics inside its exact bounds. Time exclusions and
recording QC still apply. Use recording-wide mode for manual point edits and
source delays.

Purpose: compute reviewable summary statistics over task, baseline, recovery,
or user-defined intervals.

Inputs:

- Segment definitions from markers, region markers, or manual ranges.
- Cleaned signals, QC masks, interpolation masks, and segment configuration.

Methods:

- Segment coverage checks.
- Time-domain and segment-level summary statistics.
- Interval calculations preserve missing-pair boundaries. Native sample
  differences are used where the sampling grid is authoritative. Exact
  threshold ties do not count as pNN20 or pNN50 exceedances. Near-zero
  denominators can make SD1/SD2 unavailable.
- Frequency-band powers use trapezoidal integration with interpolated band
  edges. Recompute older results before comparing spectral estimates.
- Optional frequency, nonlinear, and bootstrap outputs depending on settings
  and available data.

Outputs and Evidence:

- Segment tables in wide, long, HTML, Markdown, XLSX, SPSS, and BIDS exports.
- Segment coverage and issue rows where outputs are blocked or incomplete.

Research-Preview Limits:

- Segment statistics depend on marker quality, segment duration, signal
  stationarity, and missingness.
- Short, sparse, or heavily interpolated segments should be treated as review
  prompts rather than validated conclusions.

## Export And Provenance

Purpose: make results inspectable after they leave the app.

Inputs:

- Study identity, recording metadata, review decisions, detection/QC settings,
  segment definitions, and computed statistics.

Methods:

- Export preflight, issue reporting, provenance manifests, checksums, and
  deterministic methods text where enabled.
- BIDS and shareable dataset paths add package-level metadata and review files.

Outputs and Evidence:

- CSV, long CSV, XLSX, SPSS, HTML, Markdown, BIDS, and shareable dataset
  artifacts.
- Methods text and verification warnings when generated.
- Release-stage metadata identifying the app as a research preview.

Research-Preview Limits:

- Export success means the artifact was written and structurally checked; it
  does not mean the scientific interpretation is externally validated.
- Researchers remain responsible for reviewing settings, exclusions, segment
  definitions, and protocol fit before publication.

## AI Assistance And Autonomy

Purpose: help users inspect state, understand blockers, draft review notes, and
optionally run bounded or maximum-autonomy workflows.

Inputs:

- Privacy-preserving study snapshots and user prompts.
- Optional provider credentials configured by the user.

Methods:

- Direct AI chat, guidance prompt export, tool-aware chat, and autonomous runs.
- Deterministic validators and action logs remain part of AI-driven workflows.

Outputs and Evidence:

- Local AI reports and autonomy traces.
- Full autonomy traces include stated intentions, planned actions, dispatched
  actions, results, and validator verdicts.
- Help-menu controls can clear saved chats, local AI reports, and current-study
  autonomy memory.

Research-Preview Limits:

- AI output is advisory unless the user explicitly starts an autonomy run.
- Maximum-autonomy mode is a stress-test path that requires explicit risk
  acknowledgement and still requires researcher review.
