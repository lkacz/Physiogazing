# Physiogazing Scientific-Grade Hardening Roadmap

Last updated: 2026-07-11

## Purpose

Physiogazing is a research-preview desktop app. The goal of hardening is not to
pretend the app is already externally validated; it is to make every result
easier to inspect, reproduce, challenge, and improve.

This roadmap defines the path from "useful research preview" toward a
scientific-grade analysis environment with a shallow learning curve. It covers
science, UX, privacy, release quality, and validation evidence as one product
surface.

## Current Posture

Physiogazing already has strong foundations:

- deterministic local signal-processing services
- multi-format import, study persistence, QC, manual review, export provenance,
  BIDS/shareable-dataset support, and optional AI assistance
- broad local regression coverage and release-gated CI for critical milestones
- research-preview notices in the app, documentation, public site, Store
  listing draft, and packaging artifacts
- Windows Store/MSIX and standalone installer release automation

What it does not yet have:

- independent multi-site scientific validation
- locked validation datasets and release-by-release validation packets
- a complete usability study showing that new users can reach reviewable
  results without expert coaching
- full external certification beyond package/platform checks

Until those are complete, Physiogazing should continue to describe itself as a
research preview released to collect feedback.

## Hardening Principles

1. Evidence beats confidence.
   Every scientific claim needs a versioned test, report, benchmark, or
   validation artifact. Marketing language must never outrun evidence.

2. The researcher remains accountable.
   The app may recommend, preflight, summarize, and warn, but final scientific
   interpretation belongs to a qualified reviewer.

3. Progressive disclosure over hidden complexity.
   Defaults should be conservative and readable. Advanced settings should be
   discoverable when needed, with method notes and consequence warnings close to
   the control.

4. Reproducibility is a feature, not a side effect.
   Exported results should carry enough configuration, software version,
   source identity, QC state, and review state to rerun or audit the result.

5. AI is advisory unless explicitly scoped.
   AI guidance and autonomy must never replace deterministic validators,
   provenance, privacy controls, or researcher approval gates.

6. Failure should teach.
   Import failures, QC blockers, export blockers, and release blockers should
   explain what happened, why it matters, and what the next safe action is.

## Readiness Levels

| Level | Name | Meaning | Required Evidence |
| --- | --- | --- | --- |
| L0 | Development build | Local experiments and feature work. | Passing focused tests only. |
| L1 | Research preview | Suitable for feedback with review and caution. | Full local suite, local release preflight, release-gated CI, support bundle, preview notices, known limitations. |
| L2 | Reproducible research workflow | Suitable for internal lab workflows after local verification. | Golden datasets, deterministic reruns, export validation dossier, usability checks. |
| L3 | Validation-ready release | Suitable for formal study-specific validation. | Frozen validation corpus, independent comparator reports, signed release artifacts, preregistered acceptance thresholds. |
| L4 | Externally validated workflow | Specific claims validated by independent review or multi-site study. | Public validation report, locked methods, statistical agreement analysis, external sign-off. |

The current target is to make L1 excellent and to build the evidence pipeline
for L2. L3 and L4 require external data and reviewers.

### July 2026 implementation status

The repository now contains the L1 implementation baseline: research-preview
notices, Help-accessible method and limitation documents, fail-closed replay of
persisted scientific settings, export previews and provenance, redacted support
bundles, a synthetic import/export smoke, constrained dependency installs, and
a release packet that requires machine-readable test evidence. These controls
make a release candidate *auditable*; they do not by themselves make it
scientifically validated or Store-ready.

Each candidate must still prove the baseline on its own commit by passing the
full suite and local release preflight. A public Windows candidate additionally
requires current signed artifacts, Partner Center identity, source-workflow
provenance, and WACK evidence. Those release-instance checks are deliberately
not recorded as permanently complete in this roadmap.

## Workstreams

### 1. Scientific Correctness

Goal: every algorithmic output is numerically defensible, deterministic, and
clearly scoped.

Near-term work:

- Maintain cross-validation tests for core metrics against independent
  implementations where possible.
- Convert scientific assumptions into explicit constants, config validators,
  and method notes.
- Keep mask algebra invariant tests for raw values, cleaned values, missing
  values, excluded beats, and interpolated gaps.
- Lock conventions for frequency bands, nonlinear metrics, segment-empty
  behavior, missingness, and precision.
- Maintain release-level method cards for detection, QC, interpolation,
  segmentation, exports, and AI boundaries.

Acceptance gates:

- no silent fallback changes a numeric result
- every invalid scientific config fails early with a readable error
- every exported metric can be traced to method, parameters, signal, segment,
  and software version
- method cards are included in release evidence and exposed from Help

### 2. Validation Evidence

Goal: every release can answer "what did we test, against what, and what passed?"

Near-term work:

- Define a versioned validation corpus:
  - synthetic recordings with known injected artifacts
  - small non-sensitive fixture studies
  - optional external held-out datasets when rights allow
- Generate a release validation packet with:
  - test summary
  - synthetic import/export smoke evidence
  - simulation validity summary
  - golden-result hashes
  - comparator deltas
  - known limitations
  - WACK/package validation for Windows builds
- Separate "software regression passed" from "scientific claim validated" in
  release notes and Store copy.
- Add acceptance thresholds before calling any workflow L2 or L3.

Acceptance gates:

- a release cannot claim validation without a validation packet
- validation thresholds are documented before running the evaluation
- failed or inconclusive validation is visible in the packet, not hidden in CI

### 3. User Experience And Learning Curve

Goal: a new research user can reach a reviewable result without learning the
whole system at once.

Implemented workflow scaffold (external novice testing remains outstanding):

- The Pipeline Studio **First Study** mode provides an ordered path:
  - create/open study
  - add files or data folder
  - inspect mappings
  - run detection
  - review QC
  - define segments
  - export with preview
- Put plain-language explanations next to blocking states:
  - why export is blocked
  - why a signal is unreviewed
  - why QC is stale
  - why Tier 1 must rerun
- Prefer one clear next action per stage over dense instruction text.
- Keep expert tools available but behind panels, dialogs, or advanced toggles.
- Build task-oriented UI checks around the actual happy path, not just
  import-time smoke tests.

Acceptance gates:

- a first-time user can identify the current stage and next safe action
- all blocking dialogs include cause, consequence, and next action
- no export path writes analytical outputs without a preview or validation
  summary

### 4. Provenance, Auditability, And Export Quality

Goal: results should be inspectable after leaving the app.

Near-term work:

- Expand export manifests so each exported table has:
  - source file identity and hash where available
  - study, participant, session, recording identifiers
  - detection/QC/interpolation settings
  - signal review status
  - segment definitions and coverage
  - app version and release stage
- Make the validation dossier easy to attach to a manuscript, internal review,
  or support ticket.
- Keep support bundles redacted by default and separate from analytical exports.
- Preserve local path redaction and participant pseudonymization in AI and
  support contexts.

Acceptance gates:

- exported artifacts are self-describing enough for another reviewer to audit
  method choices
- support bundles do not include raw recordings, credentials, AI prompts, or
  unredacted local paths by default
- checksums are generated for release artifacts and important export bundles

### 5. AI Safety And Scientific Boundaries

Goal: optional AI features should help users reason, not silently mutate
science.

Near-term work:

- Keep privacy-preserving snapshots as the default for provider-bound context.
- Keep destructive tool actions gated by metadata, validation, and user
  approval unless the user explicitly starts an autonomy scope.
- Treat YOLO/maximum-autonomy runs as opt-in stress tests: require visible
  risk acknowledgement, record the notice version in run metadata, and keep
  deterministic validators, stop controls, and provenance active.
- Preserve a local full autonomy trace for every run: AI stated intentions,
  planned tool calls, dispatched actions, action results, and deterministic
  validator verdicts.
- Add AI prompt and tool-call regression tests for:
  - stale context
  - target hallucination
  - invalid stage transitions
  - privacy redaction
  - malformed provider responses
- Make AI uncertainty visible in language and state transitions.
- Treat AI autonomy evals as product tests, not demonstrations.

Acceptance gates:

- AI cannot bypass deterministic validators
- AI-visible context excludes raw signals and identifiable metadata by default
- every AI-driven mutation records what changed and what was invalidated
- maximum-autonomy runs cannot start without explicit acknowledgement and
  must remain labeled as research-preview behavior
- users can review a complete local trace of AI intentions and actions after
  each autonomous run

### 6. Reliability, Performance, And Scale

Goal: large studies should remain responsive and recoverable.

Near-term work:

- Keep worker cancellation and generation guards around long-running jobs.
- Profile pan/zoom, overlay refresh, large-study tree updates, and export
  preflight.
- Add stress tests for large studies, long recordings, permission errors,
  partial writes, and corrupted study files.
- Continue decomposing the largest UI orchestration modules when a change
  touches them for functional reasons.

Acceptance gates:

- long jobs are cancelable or clearly bounded
- no stale worker result can overwrite newer state
- load, review, and export paths remain usable on large representative studies

### 7. Release, Store, And Installer Quality

Goal: distribution should be boring, repeatable, and honest.

Near-term work:

- Keep local release preflight green during development and run GitHub-hosted
  CI only for manual release checks or version tags.
- Use the Store submission packet and Partner Center copy sheet for every
  Store candidate.
- Build the research-preview validation packet in local preflight and
  release-gated CI so every release candidate carries evidence, known
  limitations, and a clear "not independently validated" boundary.
- Require exact Partner Center identity values and WACK pass for final Store
  candidates.
- Require production signing secrets for direct-download production installers.
- Keep release notes explicit that platform certification is not scientific
  validation.

Acceptance gates:

- final Store candidate uses `require_store_candidate=true`
- direct-download production installer uses `require_signing=true`
- every public release has checksums, provenance, support/privacy links, and
  research-preview language
- every release candidate has a research-preview validation packet

### 8. Maintainability

Goal: hardening should lower future cost, not create another layer of drift.

Near-term work:

- Consolidate duplicate policy text into shared constants or generated docs
  where practical.
- Reduce historical audit-doc drift by treating this roadmap as the current
  product-hardening index.
- Add tests for docs that must remain present in release materials.
- Continue extracting narrowly scoped helpers from the largest modules when
  doing related work.

Acceptance gates:

- tests defend critical release, privacy, and research-preview language
- new hardening work links back to a roadmap item or acceptance gate
- outdated historical docs are clearly archived or superseded

## Evidence Matrix

| Claim Type | Example Claim | Required Evidence | Preferred Artifact |
| --- | --- | --- | --- |
| Regression safety | Export row counts are stable. | Automated tests and golden hashes. | Local preflight or release CI report plus validation packet. |
| Numeric correctness | RMSSD/SDNN/spectral metrics match convention. | Cross-validation tests and method card. | Scientific validation report. |
| Workflow usability | New users can complete a reviewable export. | Task study or scripted UI walkthrough. | UX validation note with observed blockers. |
| Privacy posture | Support bundle omits sensitive data. | Redaction tests and manual sample inspection. | Support-bundle privacy checklist. |
| Store readiness | MSIX package is ready for Partner Center. | WACK pass, Store packet, exact identity values. | Store submission packet zip. |
| Scientific validation | A workflow is validated for a population/task. | Predefined threshold, held-out data, external review. | Versioned validation dossier. |

## Suggested Milestones

### Milestone A: Excellent Research Preview

Scope:

- publish this roadmap and expose it from Help
- keep release and Store packets green
- add readable blocker messages to the highest-friction dialogs
- ensure all public materials say research preview and feedback

Exit criteria:

- users can understand status, limitations, and feedback path in-app
- release artifacts include checksums, support links, and Store handoff files
- local full suite and release preflight remain green; GitHub CI is run
  manually or on version tags before public release

### Milestone B: Reproducible Internal Research Workflow

Scope:

- release validation packet
- frozen synthetic fixture corpus
- methods cards
- export validation dossier
- guided first-study path

Exit criteria:

- a lab can rerun the same release on the same fixture corpus and get identical
  validation artifacts
- exports include enough provenance for internal review
- beginner workflow friction is measured and tracked

### Milestone C: Validation-Ready Release Candidate

Scope:

- held-out validation datasets
- comparator reports against established tools or independently implemented
  formulas
- formal acceptance thresholds
- production signing and Store candidate gates

Exit criteria:

- release can be submitted for scientific review without relying on informal
  developer knowledge
- remaining limitations are written as known bounds, not surprises

### Milestone D: Externally Validated Workflow

Scope:

- independent reviewers
- multi-site or externally held-out validation
- public validation report
- locked claims per version and workflow

Exit criteria:

- specific workflows can move from research-preview language to validated-claim
  language, while unvalidated workflows remain clearly labeled

## Immediate Backlog

P0:

- Run the full suite and local release preflight on every reviewed release
  commit, and attach their machine-readable summaries to the validation packet.
- Rebuild Windows artifacts from the reviewed commit; verify checksums, Help
  resources, Store handoff contents, source provenance, and startup smoke.
- Supply the external Partner Center identity/signing inputs and obtain a WACK
  pass before declaring a Windows Store candidate ready.

P1:

- [x] Add versioned preregistration and hash-locked comparator-corpus contracts;
  acquiring/licensing an external corpus and registering the completed protocol
  remain external study work.
- [x] Add a First Study workflow spanning create/import, mapping, signals,
  detection, QC/review, segments, results, metadata, validated preview, and
  export. Novice/expert usability measurement remains outstanding.
- [x] Add a scheduled, resource-measured large-study detection stress lane with
  machine-readable latency, throughput, result-integrity, and RSS thresholds.
  Broader cancellation and corrupt-file recovery workloads remain to be added.
- [x] Attach locked comparator deltas to the validation packet when governed
  comparator artifacts are supplied. No external dataset is bundled or claimed.

P2:

- Create a publishable validation dossier format for L3/L4 claims.
- Continue module decomposition around main-window orchestration and workflow
  actions.
- Extract a shared Qt-free analysis-state core so desktop and headless replay
  use identical invariants.
- Run preregistered independent and multi-site validation before making any
  workflow-specific validated claim.

## Non-Goals For The Research Preview

- Do not market Physiogazing as clinically validated.
- Do not imply Microsoft Store certification validates scientific behavior.
- Do not let AI outputs become scientific conclusions without human review.
- Do not make hidden automatic corrections that cannot be audited.
- Do not block feedback releases on external validation that has not yet been
  funded, scoped, or performed.
