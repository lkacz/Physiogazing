# Physiogazing AI Features -- Comprehensive Guide

Physiogazing ships with a multi-layered AI system that spans interactive advice, autonomous analysis, and developer-facing self-improvement tooling. This document covers every layer in depth.

**Research preview notice:** Physiogazing and its AI features are currently released to collect user feedback and still require independent scientific and workflow validation. Treat AI responses, autonomy plans, QC labels, exports, and generated text as review aids rather than validated behavior or clinical diagnostic guidance.

---

The **AI** menu and the original **Help** menu both open Guidance, Chat, Settings and Autonomous Analysis. See [desktop privacy](PRIVACY.md) before connecting a provider. Original study files require a separate local export choice. Autonomous BIDS requests cannot opt in to copying them.

## Table of Contents

1. [Overview: Three Layers of AI](#1-overview-three-layers-of-ai)
2. [Layer 1: AI Guidance Prompt Export](#2-layer-1-ai-guidance-prompt-export)
3. [Layer 2: In-App AI Chat](#3-layer-2-in-app-ai-chat)
4. [Layer 3: Autonomous Analysis](#4-layer-3-autonomous-analysis)
5. [Contextual AI Entry Points](#5-contextual-ai-entry-points)
6. [Agent Evaluation Framework](#6-agent-evaluation-framework)
7. [AI Tools Reference](#7-ai-tools-reference)
8. [Configuration and Settings](#8-configuration-and-settings)
9. [Privacy and Security](#9-privacy-and-security)
10. [Architecture Reference](#10-architecture-reference)
11. [Developer Guide: AI-Driven Self-Improvement](#11-developer-guide-ai-driven-self-improvement)

---

## 1. Overview: Three Layers of AI

Physiogazing's AI operates at three distinct levels. Each builds on the one below it.

| Layer | Name | Provider Access | User Interaction | What It Does |
|-------|------|-----------------|------------------|--------------|
| **1** | AI Guidance Prompt Export | No | Copy/paste to external LLM | Generates a self-contained Markdown prompt with your full study state |
| **2** | In-App AI Chat | Anthropic API key or Codex CLI signed in with ChatGPT | Conversational with request-dependent streaming for Anthropic | Interactive advisor inside Physiogazing with tool-use actions |
| **3** | Autonomous Analysis | Same provider access as chat | Configure-and-launch | AI plans, executes, and validates a full analysis pipeline without manual steps |

All three layers share the same **context engine**: a dynamic snapshot of your study state (settings, QC flags, burden statistics, segment results, review decisions) serialized as structured data. Provider-bound chat and autonomy use pseudonymized, path-redacted summary context by default. Raw signal values and source-file contents are withheld unless you explicitly enable the bounded-snippet autonomy option described below.

---

## 2. Layer 1: AI Guidance Prompt Export

**Shortcut:** Ctrl+Shift+G | **Menu:** Help > Get AI Guidance

### What It Does

Generates a self-contained Markdown document you paste into any external LLM (ChatGPT, Claude, Gemini, or any other model). The prompt includes everything the LLM needs to act as a Physiogazing expert who has reviewed your study.

### How to Use It

1. Open your study and load a recording.
2. Press **Ctrl+Shift+G** (or click the **Ask AI** toolbar button).
3. Type your question in the text box, or click a **quick-question chip** for common queries:
   - "Review my detection settings"
   - "Interpret QC flags"
   - "Check if ready to export"
   - "Is my BIDS metadata complete?"
4. Adjust optional settings (see below).
5. Check the full request, then use **Copy Prompt to Clipboard** if your provider is authorized to receive it.
6. Alternatively, click **Save to File...** or **Save with JSON...** to keep a record.

### Configuration Options

The Guidance dialog builds a detailed study snapshot containing settings, per-signal and per-segment summaries, and recorded provenance. Check all included sections and privacy choices before sharing. The current recording can be one of several in that snapshot.

**Section Toggles** -- Include or exclude specific sections to control prompt size:
- Science reference (~3,500 tokens) -- Detection methods, retained QC evidence, frequency analysis formulas
- State snapshot -- Your current study settings, flags, burden stats, segments
- Methods text -- Auto-generated reproducibility narrative
- Provenance records -- Who changed what and when
- Export specification -- Column definitions and decimal precision rules
- Segment tutorial -- How segments work and how to define them
- Readiness matrix -- Pass/fail checks for export readiness

**Privacy Options:**
- Pseudonymize IDs -- Replace participant/session names with generic labels
- Omit demographics -- Strip demographic metadata

### Study context and readiness

The panel summarizes the current snapshot. Inspect the full request in the preview.
- Study name, participant count, recording count
- Current pipeline stage
- Selected signals
- Detection and QC status
- Segment definitions
- A **readiness score** with color-coded pass/fail indicators

### Chat Handoff

Click **"Chat with AI..."** to seamlessly hand off your question and context to the In-App AI Chat (Layer 2). Your question becomes the opening message, and the snapshot becomes the system context.

### No API Key Required

This feature generates text locally. Nothing is sent to any server. You control where the prompt goes.

---

## 3. Layer 2: In-App AI Chat

**Shortcut:** Ctrl+Shift+A | **Menu:** Help > AI Chat

### What It Does

An interactive conversation panel inside Physiogazing. The AI sees your full study state as its system message and can propose concrete changes to your analysis through tool-use actions.

### Getting Started

1. Open **Help > AI Chat Settings** and select a provider.
   - Choose **Anthropic** and paste an Anthropic API key or set `PHYSIOGAZING_ANTHROPIC_API_KEY` before starting Physiogazing.
   - Choose **OpenAI (Codex)** after installing the Codex CLI and running `codex login`. Select **Sign in with ChatGPT** to use your ChatGPT plan. Codex manages its own sign-in.
2. Open **Help > AI Chat** or press **Ctrl+Shift+A**.

### Supported Providers and Models

Available models depend on your provider, account and local configuration. The Codex option can follow the CLI default.

Use **Refresh** in **AI Chat Settings** to request a model list from the selected provider. Refreshing keeps your saved or manually entered model ID.

For Anthropic, a successful fetch lists models returned for the current API key. The built-in list is available without a key or when the first fetch fails. If a later fetch fails, the dialog keeps the last successful list for that key. For OpenAI, the picker reads the catalog from the signed-in Codex CLI and can always offer **Codex default**. Codex may supply cached model choices.

### Max Output Tokens Per Model

Anthropic settings let you configure max response tokens from 256 to 128,000. The runtime clamps requests to known model-specific output limits. Claude Fable 5.2, Opus 5.5, Sonnet 5.5, and Haiku 5.5 support the 128,000-token ceiling. Haiku 4.5 is capped at 64,000. Codex manages its response limits.

### Extended Thinking and Reasoning

For Anthropic, Fable 5.2 and Opus 5.5 always use adaptive thinking. When Model Reasoning is off, Sonnet 5.5 limits thinking to between tool calls, and Haiku 5.5 disables thinking. Supported Anthropic models let you choose an effort. New desktop settings start with reasoning off where the model supports it and use the provider's default effort.

For OpenAI (Codex), the CLI supplies the selected model's reasoning defaults. AI Chat Settings shows Anthropic-specific reasoning controls only for Anthropic.

### Core Features

**Request-dependent streaming** -- Normal tool-enabled sends collect the response before displaying proposed actions. Anthropic streams advisory, post-tool follow-up, and progress-report turns. OpenAI (Codex) displays the response when the CLI finishes.

**Tool-use actions** -- The AI can propose concrete changes to your analysis:
- Adjust detection thresholds, methods, or window sizes
- Change interpolation methods
- Run detection (F5), QC (F6), or refresh segment results (F7)
- Add or remove segments
- Review QC evidence through signal approval/rejection
- Set signal or recording review status
- Configure Tier 1 raw signal processing (ECG peak detectors, bandpass filters)
- Re-run Tier 1 processing

Each proposal appears with **Apply** and **Skip** buttons. The AI never makes changes without your explicit confirmation.

**Context refresh** -- Click **Refresh Context** after making manual changes so the AI sees the updated state. The AI's system message is rebuilt with a fresh snapshot.

**Progress reports** -- Click **Progress Report** and the AI compares your current state to when the conversation started (and since the last progress check). It tells you what you've accomplished, where you stand, and what to do next. The dialog maintains two internal snapshots:
- A *baseline snapshot* captured when the dialog first opens (reset on New Chat or Load Chat)
- A *last progress snapshot* updated each time you request a progress report

The AI receives a structured diff of both (baseline-to-now and last-check-to-now), so it can distinguish "what changed overall" from "what changed since I last looked."

**Conversation persistence** -- Save conversations to your study's `.physiogazing-study-chat/` folder. Load previous conversations to continue where you left off.

**Auto-trim** -- Long conversations are automatically trimmed to stay within the model's context window. The system message and most recent messages are always preserved.

**Keyboard shortcuts in chat:** Enter sends the message. Shift+Enter inserts a newline.

**Retry logic:** If an API call fails due to rate limiting, connection error, or timeout, the service retries up to 3 times with exponential backoff (1s, 2s, 4s, capped at 16s). Authentication failures and bad requests are not retried.

**Token estimation:** The live token counter in the Guidance dialog uses a rough estimate (~4 characters per token). This is an approximation, not the exact count from the LLM API.

### Embedded AI Assist Tab

The right panel includes an **AI Assist** tab alongside the Segments tab. When a study is loaded, this tab embeds the same AI Chat interface as the standalone dialog (Ctrl+Shift+A), but docked inside the main window. The embedded chat:

- Shares the same features as the standalone chat (tool-aware normal sends, streaming where applicable, context refresh, progress reports)
- Strips the window frame and embeds as a plain widget
- Populates lazily (only when a recording is loaded)
- Shows a placeholder message ("Load a study to enable the AI assistant") when no study is active

### Example Conversations

**Reviewing detection quality:**
> **You:** "Is my SBP burden acceptable for this protocol?"
> **AI:** "Your SBP has 4.2% of points removed by detection, which is within the typical 1-10% range for resting protocols. However, I notice a 12-beat consecutive gap at t=145s that might warrant inspection..."

**Adjusting settings with tool-use:**
> **You:** "The detection is too aggressive on my IBI signal. Try threshold 4.0."
> **AI:** "I'll adjust the detection threshold for IBI to 4.0." [Proposes `set_detection_threshold(signal="IBI", value=4.0)`]
> **You:** [Clicks Apply]
> **AI:** "Done. The burden dropped from 8.1% to 3.4%. Would you like me to re-run QC to see how this affects the flags?"

**Understanding QC flags:**
> **You:** "Why does PR flag so many points on my DBP?"
> **AI:** "The physiologic-range check flagged 127 points where DBP fell below 20 mmHg. This typically indicates cuff recalibration or device dropout context in Finapres data. Looking at your recording, these cluster around t=300-310s, which aligns with a calibration marker..."

### How the AI Sees Your Study

The AI receives a dynamically-built system message containing:

1. **Role preamble** -- Expert advisor for Physiogazing's 5-stage signal analysis pipeline, with instructions to ground recommendations in data and never fabricate statistics.

2. **Science reference** -- A bounded methods summary covering detection rules (MAD, Hampel, Z-Score, Boxplot, NK2-SD, NK2-RR-Fix), retained QC evidence (no-beat, physiologic range, rhythm), frequency-domain analysis (VLF/LF/HF bands, Welch PSD), and nonlinear metrics (SD1/SD2, ApEn, SampEn, DFA). The generated context is not a substitute for the full methods/provenance record or study-specific review.

3. **Dynamic state snapshot** (YAML format) -- Your complete analysis state:
   - Study metadata (name, stage, participants)
   - Current recording (format, sampling rate, duration)
   - Selected signals (names, categories, units)
   - Detection profiles (method, threshold, window per signal)
   - Tier 1 settings (ECG/PPG/respiratory bandpass, peak detectors)
   - QC results (per-layer flag counts and specific violations)
   - Signal burden statistics (removal %, interpolation %, gap sizes)
   - Segment definitions and computed results
   - Signal review status (approved/rejected/pending)
   - Export configuration (columns, naming, BIDS metadata)
   - Methods text (auto-generated reproducibility narrative)
   - Provenance (who changed what and when)

4. **Evidence priority hierarchy** -- The AI is instructed to prefer: machine-generated data > live app state > persisted study data > documentation > inference.

---

## 4. Layer 3: Autonomous Analysis

**Menu:** Help > Autonomous Analysis

### What It Does

The AI autonomously plans and executes a configured analysis workflow and runs deterministic contract checks after actions. It loads recordings, runs detection, evaluates retained QC evidence, adjusts settings when needed, approves or rejects signals, computes segments, and optionally exports results -- all without manual steps. These checks do not establish scientific validity.

You configure the run (scope, profile, budget, instructions), click **Start**, and watch the AI work in a live log. When it encounters ambiguity or risk, it escalates to you with a specific question.

### Autonomy Dialog

The dialog has five sections:

**1. Briefing Panel**

- **Scope toggle** -- What to analyze:
  - *Current recording* -- Process just the loaded recording
  - *Entire study* -- Process all recordings sequentially
  - *Ingest from folder* -- Scan a folder, organize files into participants/sessions, create a study
  - *Export study* -- Run the export pipeline with preview and confirmation gates
  - *Evaluate agent* -- Run internal regression fixtures with known injected labels

- **Autonomy profile** -- How much freedom the AI has:
  - *Recommended* (default) -- Conservative: bounded action space, explicit escalation on ambiguity, finite retry budgets (3 per action), confirm-before-write for exports
  - *YOLO* -- Maximum autonomy: larger retry budgets (10 per action), post-export re-iteration, persistent memory across runs, auto-confirm exports, wall-clock limit (2 hours). Selecting YOLO shows a risk notice and requires explicit acknowledgement before the run starts.

YOLO is intended for stress-testing maximum autonomy in the research preview.
It may process signals unattended, change detection/QC/review/segment/export
state, write files, consume API tokens, and store telemetry or autonomy memory.
Use it only after reviewing the risk notice; exported results still require
human scientific review and validation.

- **Instructions** -- Free-text guidance. Examples:
  - "Analyze all recordings to review-ready state"
  - "Use MAD detection with threshold 2.5 for all blood pressure signals"
  - "Skip respiratory signals, focus on hemodynamics"
  - "Export in BIDS format after analysis"

- **Clarification policy** -- When the AI pauses to ask questions:
  - *Bounded questions* (default) -- Small number of targeted questions allowed
  - *Hard blocks only* -- Only asks when deterministic validators prevent safe progress
  - *Best effort, no questions* -- Never pauses; proceeds with best effort and logs uncertainties

- **Provider data-snippet consent** -- Unchecked by default. Unless you explicitly enable **Allow bounded raw signal or source-file snippets to be sent to the selected AI provider**, autonomy does not expose the data-inspection tools or ingest file-classification snippet. Enabling it permits at most 200 signal values, 200 source-file lines, or 50 lines / 5,000 characters for ingest classification. Treat all such content as sensitive research data. YOLO mode does not imply this consent.

**2. Token Budget Panel**

Controls how much LLM capacity the run consumes:

| Preset | Output/Turn | History | Input Cap | Output Cap | Best For |
|--------|-------------|---------|-----------|------------|----------|
| Frugal | 2,048 | 6 turns | 500K | 100K | Quick single-recording analysis |
| Moderate | 4,096 | 10 turns | 2M | 500K | Standard multi-recording studies |
| Generous (default) | 8,192 | 14 turns | 10M | 2M | Complex studies with many signals |
| Unlimited | 16,384 | 20 turns | None | None | Extended research sessions |
| Custom | Configurable | Configurable | Configurable | Configurable | Fine-tuned control |

Custom mode exposes individual controls: max output tokens per turn, conversation history depth, total input/output budgets, and content flags (science reference, methods text, provenance).

Live usage displays cumulative input/output tokens, LLM turn count, remaining budget percentage, and—when the exact provider/model has a rate row—a USD estimate. The bundled contract records its ID, effective date, source URL, and standard uncached input/output API rates. Unknown or alias models remain unavailable rather than being guessed. Estimates exclude caching, batch/priority pricing, regional or negotiated rates, tax, and subscription billing. Exact-model overrides can be supplied through the versioned `~/.physiogazing/config/ai_pricing.json` contract.

**3. Live Log**

A scrolling text area showing every action, outcome, and decision in real time. Up to 2,000 entries. Example output:

```
[14:23:01] Observing current state...
[14:23:01] Pipeline stage: PREPROCESS, 3 signals loaded
[14:23:03] Planning: run Tier 1 processing (ECG raw signal detected)
[14:23:05] Action: run_tier1 -> Success (IBI and HR derived, 842 beats)
[14:23:07] Planning: run detection on all signals
[14:23:09] Action: run_detection -> Success (SBP: 3.2% removed, DBP: 2.8%, IBI: 1.4%)
[14:23:11] Planning: run QC pipeline
[14:23:13] Action: run_qc -> Success (NB/PR/Rh evidence current)
[14:23:15] Planning: approve or reject signals together with retained QC evidence
[14:23:17] Action: set_signal_review -> Success (signal and QC evidence reviewed)
[14:23:19] Planning: refresh segment statistics for inspection
[14:23:21] Action: compute_segments -> Success (3 segments, all computed)
[14:23:23] Terminal success: all scoped signals reviewed, QC evidence current
```

**4. Escalation Area**

Hidden by default. Appears when the AI needs human input:
- The AI's question is displayed
- You can type an answer and click **Answer**, or click **Skip** to let the AI proceed with best effort
- Common escalation triggers:
  - Detection burden exceeds the configured 50% high-burden warning (an operational escalation rule, not a diagnosis)
  - Ambiguous participant/session grouping during ingest
  - Missing parse settings for text file import
  - Export confirmation gate (preview before writing files)

**5. Controls**

- **Start Autonomy** -- Begin the run
- **Pause** -- Pause after the current action completes
- **Resume** -- Continue from where paused
- **Stop** -- Halt the run (current action finishes, no new actions started)

### How Autonomous Analysis Works

The autonomy system uses a **planner/executor/critic** architecture:

1. **Observe** -- The AI receives a compact JSON snapshot of the current analysis state (same data as Layer 2, optimized for token efficiency).

2. **Plan** -- The LLM decides what to do next and proposes one or more tool calls. The system message includes:
   - Pipeline action order (load → Tier 1 → detection → QC → signal review → segments → export)
   - 14 operating rules (e.g., always check Tier 1 before detection, observe after every action, respect invalidation cascades)
   - The user's charter (scope, profile, instructions)
   - Recent audit history (last 5 actions with outcomes)

3. **Execute** -- Each proposed action is dispatched to deterministic code. No GUI driving -- all actions are structured domain operations through the same tool system as Layer 2.

4. **Validate** -- A 6-layer deterministic validator checks each action result:
   - **Layer A (Execution):** Did the action complete? Did the worker finish?
   - **Layer B (Structure):** Are signals loaded? Settings resolved? No stale state?
   - **Layer C (Configured review rules):** Did detection burden cross the operational warning threshold? Are QC flags present?
   - **Layer D (Dependencies):** After Tier 1 changes, is Tier 2 invalidated?
   - **Layer E (Comparison):** Did metrics change? Is there stagnation?
   - **Layer F (Export):** No blocked gates? Metadata present? Artifacts exist?

5. **Verdict** -- Each validation produces a verdict:
   - `success` -- Action worked as intended
   - `improved` -- Metrics improved compared to previous state
   - `no_change` -- Action had no measurable effect (potential stagnation)
   - `degraded` -- Metrics worsened
   - `failed` -- Hard failure, triggers retry (up to retry budget)

6. **Loop** -- Steps 1-5 repeat until:
   - **Terminal success** -- Pipeline stage is REVIEW or EXPORT, retained QC evidence exists for selected signals, segment-scoped QC evidence exists when segments are defined, all selected signals have been reviewed (approved or rejected), and segment results are current when segments are defined
   - **Budget exhausted** -- Token or step budget depleted
   - **Escalation** -- AI asks a question and waits for human input
   - **Repeated failure** -- Same action fails repeatedly, or 4 identical actions detected in 10 steps (loop detection)

### Five-Layer Memory System

In YOLO mode, the autonomy system maintains persistent memory across runs:

| Layer | Storage | Lifetime | Purpose |
|-------|---------|----------|---------|
| **A: Core Identity** | `.physiogazing-autonomy/CORE_MEMORY.md` | Permanent | Operating policy, scientific boundaries, conservative posture. Always loaded into the system message. |
| **B: Durable Long-Term** | `.physiogazing-autonomy/MEMORY.md` + files | Cross-run | Locally repeated observations promoted from the journal after workflow checks; this is not independent scientific validation. Max 200 entries with LRU eviction. |
| **C: Session Journal** | `.physiogazing-autonomy/runs/*__run.json` | Per-run | Free-form observations, decisions, uncertainties, outcomes recorded during each run. Auto-trimmed at 500 entries. |
| **D: Study-Specific** | `.physiogazing-autonomy/studies/*.json` | Per-study | Knowledge specific to a particular study (signal characteristics, typical burden ranges, effective settings). Max 200 entries. |
| **E: Repository** | `.physiogazing-autonomy/repository_memory.json` | Cross-project | Generalizable lessons that apply across multiple studies. Max 100 entries. |

**Memory Operations:**
- `retrieve_memory` -- Search across layers by keywords, with relevance scoring (keyword match + temporal decay + access frequency + evidence count)
- `store_memory` -- Write to journal or study layers
- `promote_strategy_to_memory` -- Elevate a successful strategy to durable or repository layer
- `demote_failed_strategy` -- Mark a strategy as `known_bad` with `["known_bad", "avoid"]` tags to prevent re-trying failed approaches

### Study-Level Batch Processing

When scope is set to "Entire study", the autonomy system processes each recording sequentially:
1. Loads the first unprocessed recording
2. Runs the full planner/executor/critic loop
3. Records the outcome (success/failure/escalation)
4. Advances to the next recording
5. After all recordings: builds a study summary with per-recording outcomes

### Ingest Mode

When scope is "Ingest from folder":
1. **Scan** -- Recursively scans the target folder, classifying files by format (Finapres CSV bundles, ordinary or continuous EDF/BDF, LabChart .mat, generic text). Discontinuous EDF+D/BDF+D files are detected but fail closed at import because their record gaps cannot be preserved safely by the installed decoder.
2. **Organize** -- Proposes participant/session grouping based on filename patterns and timestamps
3. **Label** -- Assigns participant IDs and session labels (can be customized via user instructions)
4. **Map channels** -- Auto-maps column names to signal categories using 30+ heuristic patterns
5. **Create study** -- Builds the study file with all recordings organized
6. **Validate** -- Checks import configuration for completeness

### Export Mode

When scope is "Export study":
1. **Gate check** -- Validates all recordings are review-ready (current QC evidence, signals reviewed)
2. **Preview** -- Builds export preview showing file counts, row counts, columns
3. **Escalation** -- Shows preview and asks for confirmation before writing files
4. **Write** -- Exports in the requested format (CSV, XLSX, SAV, BIDS)
5. **Inspect** -- Validates exported artifacts for structural integrity

### Evaluation Mode

When scope is "Evaluate Agent":
1. Lists available evaluation scenarios with difficulty tiers
2. Generates synthetic fixtures with known injected distortions (outliers, gaps, specific QC-rule violations)
3. Runs the full autonomy loop against the synthetic data
4. Scores results against the fixture's injected labels and clean-reference values
5. Reports fixture-concordance metrics for detection, QC, and segment computation; these are not estimates of real-world accuracy

---

## 5. Contextual AI Entry Points

The AI appears at natural decision points throughout the application:

| Entry Point | Location | Opens | Context |
|-------------|----------|-------|---------|
| **Ask AI** button | Toolbar | AI Guidance (Layer 1) | Current recording state |
| **Get AI Guidance** | Menu / Ctrl+Shift+G | AI Guidance (Layer 1) | Configurable scope |
| **AI Chat** | Menu / Ctrl+Shift+A | AI Chat (Layer 2) | Current recording, tools enabled |
| **Interpret Signal QC** | Signals table | AI Guidance (Layer 1) | Pre-filled no-beat/range/rhythm QC question |
| **Review with AI** | Export Summary dialog | AI Chat (Layer 2) | Export results + study state |
| **Ask AI...** | Correction Sandbox (F8) | AI Chat (Layer 2) | Sandbox state, tools **disabled** |
| **AI Assist** tab | Right panel | Embedded AI Chat (Layer 2) | Current recording |
| **Autonomous Analysis** | Menu | Autonomy dialog (Layer 3) | Full study |

### Correction Sandbox AI

The Correction Sandbox (F8) has a special AI mode. When you click "Ask AI...", a chat dialog opens with:
- Full study context (same as regular chat)
- Sandbox-specific state (current settings, initial settings, burden stats, multiverse detection + interpolation results)
- Local method documentation and caveats for detection selection, interpolation, and multiverse interpretation
- **Tools are disabled** -- the AI advises but cannot modify settings directly. You make changes in the sandbox and the AI evaluates them.

### Post-Export AI Review

After every export, the summary dialog shows a **"Review with AI..."** button. The AI Chat opens with:
- Your full study state (pre-export snapshot)
- A structured summary of exported artifacts (files, row/column counts, warnings, format outcomes, data hash)
- An **auto-generated opening question** tailored to the export outcome: if export was blocked, it asks about the blockers; if there were warnings, it asks about the warnings; if clean, it asks for a general review
- The AI reviews the export for completeness, consistency, and potential issues

### Auto-Generated Methods Text

Physiogazing automatically generates draft Methods paragraphs describing the processing pipeline. This is **not** AI-generated -- it uses deterministic templates with parameter substitution based on your actual configuration. The methods text still needs researcher review and study-specific validation. The methods text includes:
- Processing pipeline description (detection method, threshold, window, interpolation)
- QC pipeline parameters and layer descriptions
- Frequency-domain analysis parameters (resampling rate, PSD method, band boundaries)
- APA-style citations for the methods used

The methods text is included in the AI's system message (when enabled) so the AI can reference your exact methodology when advising.

---

## 6. Agent Evaluation Framework

Physiogazing includes a built-in evaluation framework for regression testing the autonomous agent against synthetic fixtures with known injected labels. It checks behavior on those fixtures; it does not validate real-sensor artifact detection, physiologic fidelity, or performance in a target population or protocol.

### How to Run an Evaluation

1. Open **Help > Autonomous Analysis**
2. Set scope to **"Evaluate Agent"**
3. Select a scenario from the dropdown
4. Click **Start Autonomy**

The agent will:
1. Generate idealized synthetic signals with labelled distortions injected at specific positions
2. Load the generated data as a study
3. Process it through the full pipeline (detection, QC, review, segments)
4. Score its results against the fixture labels and clean-reference values
5. Report synthetic-fixture sensitivity, specificity, and statistical recovery

### Evaluation Scenarios

Six pre-defined scenarios across three difficulty tiers:

| Scenario | Tier | Duration | Distortions | Pass Threshold | Description |
|----------|------|----------|------------|----------------|-------------|
| **E1_clean** | Easy | 900s | None | 95% | Idealized clean fixture -- tests basic pipeline completion |
| **E2_obvious** | Easy | 900s | S3 + S6 at 2% | 95% | Large injected distortions (out-of-range, noise burst) |
| **M1_standard** | Medium | 900s | All S1-S6 at 5% | 85% | Standard synthetic regression with full distortion catalogue |
| **M2_dense** | Medium | 900s | All S1-S6 at 10% | 85% | Higher artifact density |
| **H1_subtle** | Hard | 900s | S1 (20 mmHg offset) | 70% | Subtle spikes that require threshold tuning |
| **H2_short** | Hard | 300s | All S1-S6 at 5% | 70% | Short recording challenges frequency analysis |

### Distortion Catalogue

Each distortion is an operational regression fixture, not a validated model of a real-world artifact:

| Code | Name | Mechanism | Affected Signal | How It's Detected |
|------|------|-----------|----------------|-------------------|
| **S1** | Isolated Spikes | Single-beat extreme offset (60-90 mmHg) | SBP | Exceeds MAD threshold |
| **S2** | Spike Cluster | 3 consecutive extreme values (200-250 mmHg) | SBP | Within interpolation gap limit |
| **S3** | Out-of-Range | Values outside the configured review range (350-500 mmHg) | SBP | Exceeds retained physiologic-plausibility range |
| **S4** | Rhythm Artifact | IBI halved for 2 beats (ectopic-like) | IBI | Extreme rate change |
| **S5** | Delta Violation | Adjacent SBP differs by 50-70 mmHg | SBP | Exceeds local MAD x4 |
| **S6** | Noise Burst | 10 beats at fixed extreme value (250 or 30 mmHg) | SBP | Unambiguously outside range |

### Scoring Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| **Detection Sensitivity** | TP / (TP + FN) | Fraction of injected artifacts correctly flagged |
| **Detection Specificity** | TN / (TN + FP) | Fraction of clean beats correctly left unflagged |
| **Statistical Recovery** | Per-column tolerance check | Required numeric export values must remain within tolerance of the clean reference (BP: 1.5 mmHg, HR: 2.0 bpm, SD: 20% relative). Structural availability/count metadata is excluded. A nonlinear value is `not_applicable` only when the export includes an explicit minimum-contiguous-length reason. |
| **Pipeline Complete** | Boolean | Export file successfully generated |
| **Passed** | pipeline_complete AND sensitivity >= tier_threshold AND no required statistical-recovery failures | Overall pass/fail; missing, non-numeric, computation-failed, and out-of-tolerance required metrics fail closed |

### Synthetic Data Generation

The evaluation framework generates idealized hemodynamic fixtures with selected physiologic-like components:

- **IBI (Inter-Beat Interval):** AR(1) process + respiratory sinus arrhythmia (0.25 Hz) + Mayer wave (0.10 Hz) + physiological noise
- **HR:** Derived from IBI (60000/IBI)
- **SBP/DBP:** Baroreflex-coupled with IBI (1-beat lag) + oscillatory components
- **MAP:** DBP + (SBP - DBP) / 3
- **SV, CO, SVR:** Derived from hemodynamic relationships

All generation uses fixed RNG seeds for full reproducibility -- same scenario always produces identical data.

### Evaluation Results Display

Results appear in the autonomy dialog's live log:

```
==================================================
EVALUATION RESULT: PASSED
Tier: medium | Threshold: 85.0%
Pipeline complete: Yes
Detection sensitivity: 92.31%
Detection specificity: 99.14%
Statistical recovery: 28 pass / 2 not applicable / 0 fail
==================================================
```

### Using Evaluation for Development

Developers can use the eval framework to:
- Check that detector changes do not regress concordance with the injected fixture labels
- Test retained QC evidence against known artifact patterns
- Benchmark different detection methods and thresholds
- Exercise expected autonomy-planning action sequences on the fixtures
- Check workflow behavior with the desktop regression tests

---

## 7. AI Tools Reference

### Interactive Chat Tools (Layer 2)

These tools are available when the AI proposes actions in the chat. Every tool requires explicit user confirmation via Apply/Skip buttons.

#### Detection and Preprocessing

| Tool | Parameters | Description |
|------|-----------|-------------|
| `set_detection_threshold` | `signal` (str), `value` (0.1--100.0) | Adjust outlier sensitivity for a specific signal |
| `set_detection_method` | `signal` (str), `method` (enum) | Change detector: mad, hampel, zscore, boxplot, nk2_sd, nk2_rr_fix |
| `set_detection_window` | `signal` (str), `value` (3--9999) | Set sliding window size in samples |
| `set_interpolation_method` | `signal` (str), `method` (enum) | Set gap filling: none, linear, pchip, cubic, monotone_cubic, quadratic |
| `run_detection` | -- | Execute outlier detection on all selected signals (equivalent to F5) |

#### Tier 1 Raw Signal Processing

| Tool | Parameters | Description |
|------|-----------|-------------|
| `set_tier1_ecg_method` | `method` (enum) | ECG peak detector: neurokit, pantompkins1985, hamilton2002, engzeemod2012, elgendi2010, kalidas2017 |
| `set_tier1_ecg_bandpass` | `low_hz`, `high_hz` | ECG bandpass filter (0 < low < high <= 100 Hz) |
| `set_tier1_resp_bandpass` | `low_hz`, `high_hz` | Respiratory bandpass (0 < low < high <= 10 Hz) |
| `set_tier1_ppg_bandpass` | `low_hz`, `high_hz` | PPG bandpass (0 < low < high <= 20 Hz) |
| `rerun_tier1` | -- | Re-run all Tier 1 processing with current settings |

#### QC and Review

| Tool | Parameters | Description |
|------|-----------|-------------|
| `set_signal_review` | `signal` (str), `status` (enum) | Set signal to approved, rejected, or pending |
| `set_recording_review` | `status` (enum) | Set recording-level review status |

#### Segments

| Tool | Parameters | Description |
|------|-----------|-------------|
| `add_segment` | `name` (str), `start` (float), `stop` (float) | Create a new segment (minimum 1.0 second duration) |
| `remove_segment` | `name` (str) | Delete a segment by name |
| `compute_segments` | -- | Refresh segment statistics (equivalent to F7; optional before export when preview/export can refresh current inputs) |

#### Pipeline

| Tool | Parameters | Description |
|------|-----------|-------------|
| `run_qc` | -- | Run retained NB/PR/Rh QC evidence checks (equivalent to F6) |

### Autonomy-Only Tools (Layer 3)

These additional tools are available only during autonomous analysis:

#### Observation and Navigation

| Tool | Description |
|------|-------------|
| `observe_state` | Refresh the observation snapshot |
| `load_recording` | Load a specific recording by ID |
| `select_next_recording` | Advance to the next unprocessed recording |
| `escalate` | Ask the human operator a question |

#### Correction (Manual Edit)

| Tool | Parameters | Description |
|------|-----------|-------------|
| `exclude_beats` | `signal`, `indices` (max 50), `reason` | Manually exclude specific beats |
| `include_beats` | `signal`, `indices` (max 50), `reason` | Re-include previously excluded beats |
| `correction_sandbox_compare` | `signal`, `candidate_settings` | Compare settings without modifying state |
| `rollback_last_edit` | -- | Undo the most recent manual edit |

#### Ingest

| Tool | Parameters | Description |
|------|-----------|-------------|
| `scan_folder` | `folder_path` | Scan a folder for data files |
| `create_study` | `study_name`, `study_path` | Create a new study from scanned files |
| `propose_participant_session_structure` | -- | Generate participant/session grouping proposal |
| `assign_labels` | `assignments` (array) | Set participant IDs and session labels |
| `auto_map_channels` | `file_path`, `file_format` | Auto-map columns to signal categories |
| `validate_import_config` | `file_path`, `file_format` | Validate import configuration |
| `classify_file_snippet` | `file_path` | LLM-assisted file format classification; available only after explicit provider data-snippet consent |

#### Export

| Tool | Parameters | Description |
|------|-----------|-------------|
| `validate_export_gate` | -- | Check all recordings are export-ready |
| `build_session_export_preview` | -- | Preview single-recording export |
| `build_study_export_preview` | -- | Preview cross-recording export |
| `export_session` | `output_path`, `formats`, `confirmed` | Export current recording |
| `export_study` | `output_path`, `export_format`, `file_format`, `confirmed` | Export entire study |
| `export_bids` | `output_dir`, `confirmed` | Export in BIDS format |
| `set_bids_metadata` | `dataset_name`, `task_name`, etc. | Set BIDS metadata fields |

#### Memory (YOLO mode)

| Tool | Parameters | Description |
|------|-----------|-------------|
| `retrieve_memory` | `query`, `layers`, `tags` | Search memory across layers |
| `store_memory` | `layer`, `key`, `content`, `tags` | Write to journal or study memory |
| `promote_strategy_to_memory` | `key`, `content`, `target` | Promote to durable or repository layer |
| `demote_failed_strategy` | `key`, `reason` | Mark strategy as known-bad |

#### Post-Export and Re-Iteration

| Tool | Description |
|------|-------------|
| `inspect_written_export_artifacts` | Validate exported file structure and integrity |
| `compare_run_to_previous_run` | Compare current run outcomes to a previous run |
| `reopen_recording_for_retry` | Re-open a recording for another analysis pass |
| `inspect_signal_snippet` | Send at most 200 signal values/flags for inspection; explicit provider data-snippet consent required |
| `inspect_source_file_snippet` | Send at most 200 raw source-file lines; explicit provider data-snippet consent required |

### Tool Safety

**All tools require confirmation.** In Layer 2 (chat), the user clicks Apply or Skip. In Layer 3 (autonomy), the deterministic validator checks every result.

**Destructive tools** are marked with a warning icon in the chat UI:
- `remove_segment`, `set_signal_review`, `run_detection`, `run_qc`, `compute_segments`, `rerun_tier1`

**Invalidation cascades:** Some tools invalidate downstream results:
- Changing detection settings invalidates detection results and everything after
- Changing Tier 1 settings invalidates Tier 1 output and everything after
- Running detection invalidates QC and segments

**Validation pipeline:** Every tool call passes through:
1. Type checking (string, number, integer)
2. Range validation (e.g., threshold 0.1--100.0)
3. Enum validation (e.g., method must be one of the allowed values)
4. Required field enforcement
5. Cross-field constraints (e.g., bandpass low < high)
6. Target validation (signal/recording must exist in current state)

---

## 8. Configuration and Settings

### AI Chat Settings Dialog

**Menu:** Help > AI Chat Settings

| Setting | Options | Default | Description |
|---------|---------|---------|-------------|
| Provider | Anthropic, OpenAI (Codex) | Anthropic | Provider for desktop chat and autonomy |
| Model | Provider-dependent | `claude-sonnet-5` (Anthropic), **Codex default** (OpenAI) | Select or enter a model ID |
| API Key | Text input for Anthropic | -- | Current session only |
| Max Response Tokens | 256–128,000 for Anthropic | 4,096 for new desktop settings | Clamped to the model limit |
| Model Reasoning | On/Off for supported Anthropic models | Off where supported | Request model reasoning |
| Effort | Varies by Anthropic model | Model default | Higher effort can increase latency and token use |

### Desktop Credentials

Anthropic uses the key entered for this session in AI Chat Settings and can fall back to `PHYSIOGAZING_ANTHROPIC_API_KEY`. Physiogazing writes only non-secret AI preferences to `~/.physiogazing/ai_settings.json`.

OpenAI (Codex) uses the local Codex CLI's ChatGPT sign-in. Install the CLI and run `codex login` to sign in or change accounts, then use **Refresh** in AI Chat Settings to read the catalog for that sign-in.

### Headless Configuration

For command-line and automated use, settings can be stored in `~/.physiogazing/ai_settings.json`:

```json
{
  "provider": "anthropic",
  "model": "claude-sonnet-5",
  "max_tokens": 16384,
  "thinking": "enabled",
  "effort": "high"
}
```

The desktop dialog syncs non-secret preferences to this file. When the saved provider is OpenAI (Codex), headless runs also use the ChatGPT sign-in and follow **Codex default** unless a model was selected. Use `--provider codex-cli` to select the CLI explicitly. To use the separate headless OpenAI Platform API path, pass `--provider openai` and supply an OpenAI Platform API key through `PHYSIOGAZING_OPENAI_API_KEY`. The Platform API path requires a compatible model.

---

## 9. Privacy and Security

### What the AI Sees

- **Summary context by default.** The AI sees pseudonymized/path-redacted metadata, summary statistics (mean, SD, burden percentages, gap counts), settings, and flags. Ordinary chat does not expose raw arrays.
- **Source provenance is pseudonymized.** Provider-bound generated provenance replaces source filenames with stable session-local labels such as `source_001`; even basenames are not treated as safe because they can contain participant, site, or date identifiers.
- **Bounded autonomy exception, explicit opt-in only.** The data-inspection and ingest-classification tools are absent unless you check the provider data-snippet consent option (or pass `--allow-raw-ai-inspection` in headless mode). Once enabled, a tool result can include up to 200 signal values, 200 source-file lines, or 50 lines / 5,000 characters for classification. These snippets can contain participant or source data and are sent to the configured provider as untrusted data. Synthetic evaluation may inspect generated fixtures without exposing participant files.
- **Live detail versus persisted metadata.** The autonomy dialog receives detailed callbacks while a run is active. Persisted run/trace artifacts retain only privacy-safe known action names, statuses, counters, token usage, and non-reversible length/hash summaries—not planner rationale, messages, tool parameters/results, validator text, provider errors, or raw opted-in snippets. `latest_llm_prompts.jsonl` likewise stores call metadata rather than full prompts or responses. Inspect or remove artifacts with **Help > Open Local AI Reports Folder** / **Clear Local AI Reports**. Support bundles continue to exclude provider prompt logs and saved chats; review screenshots or copied live text before sharing them manually.
- **No absolute file paths by default.** Provider-bound context redacts paths, and generated provenance substitutes source labels rather than treating basenames as safe.
- **Participant demographics are omitted by default** from provider-bound chat and autonomy context. The locally generated Guidance prompt exposes separate privacy controls because the user decides whether and where to share it.

### What the AI Can Do

- In **Layer 1** (Guidance): Nothing. Text is generated locally.
- In **Layer 2** (Chat): Propose changes that require your explicit confirmation.
- In **Layer 3** (Autonomy): Execute actions within the configured budget, with deterministic contract checks after each action; these checks do not validate scientific correctness.

### API Key Protection

- All exception paths pass through `sanitize_error_text()` which redacts patterns matching `sk-ant-*`, `sk-*`, `sk-proj-*`, `org-*`, `xai-*`, and `key-*`.
- Keep keys out of study notes, chat messages and support reports.
- Environment variable keys are never written to disk by the application.

### Credential Isolation

- Anthropic's API-key input rejects consumer OAuth and `ANTHROPIC_AUTH_TOKEN`.
- The Codex CLI owns and uses the stored ChatGPT credentials for desktop OpenAI. Physiogazing receives the model IDs and the results of its requests.
- The application does not import provider keys or preferences from another desktop app.

### Data Flow

```
Your Study State ──(summary metadata by default)──> Anthropic API or Codex CLI
                                           │
                                           ▼
                                    AI Response (text)
                                           │
                                           ▼
                              Physiogazing displays response
                                    (+ optional tool proposals)
```

Raw signal values and file contents do not cross the application boundary by default. They can cross only through the bounded autonomy tools after explicit provider data-snippet consent. Review the provider's data-handling terms and your study's governance requirements before enabling that option.

---

## 10. Architecture Reference

### File Map

| File | Lines | Role |
|------|-------|------|
| `nova_services/ai_chat_service.py` | ~660 | Provider-agnostic LLM wrapper (Anthropic + OpenAI), streaming, tool-use, retry logic |
| `nova_services/ai_chat_tools.py` | ~2,020 | Tool definitions, validation, execution, safety metadata |
| `nova_services/ai_chat_history.py` | ~200 | JSON conversation persistence with atomic writes |
| `nova_services/ai_settings_headless.py` | | Loads non-secret JSON preferences and app-specific environment settings |
| `nova_services/anthropic_oauth.py` | ~500 | Compatibility boundary that rejects consumer OAuth for API transport and directs users to an Anthropic API key |
| `nova_services/llm_state_snapshot.py` | ~3,250 | State serialization: full study snapshot + compact autonomy observation |
| `nova_services/autonomy_runtime.py` | ~3,170 | Planner/executor/critic loop, validation layers, budget tracking |
| `nova_services/autonomy_memory.py` | ~900 | 5-layer persistent memory system |
| `nova_services/headless_autonomy.py` | ~1,400 | Non-Qt headless autonomy runner for CLI/self-improvement |
| `nova_services/workflow_actions.py` | ~800 | Deterministic action implementations (load, detect, QC, export) |
| `nova_services/diagnostic_recorder.py` | ~1,540 | Flight recorder: 73+ event types, ring buffer, JSONL flush |
| `nova_services/report_writer.py` | ~650 | Persistent reports with history (last 10 runs) |
| `nova_services/self_improve.py` | ~1,210 | Analysis engine + self-improvement orchestration |
| `nova_desktop/llm_prompt_builder.py` | ~2,040 | System message assembly: science reference + snapshot + field guide |
| `nova_desktop/ai_chat_context.py` | ~420 | Context factory: consistent snapshot building for all entry points |
| `nova_desktop/dialogs/ai_chat_dialog.py` | ~1,400 | Chat UI: streaming, tool-use Apply/Skip, auto-trim, persistence |
| `nova_desktop/dialogs/ai_settings_dialog.py` | ~580 | Settings UI: provider, model, API key, thinking, effort |
| `nova_desktop/dialogs/llm_guidance_dialog.py` | ~710 | Guidance UI: question, scope, toggles, preview, copy/save |
| `nova_desktop/dialogs/autonomy_dialog.py` | ~600 | Autonomy UI: briefing, budget, live log, escalation, controls |
| `nova_desktop/autonomy_flow.py` | ~400 | Qt threading bridge for autonomy (signal-based worker dispatch) |

### Data Flow Diagram

```
                    ┌─────────────────────────────────┐
                    │         User Interface           │
                    │                                  │
                    │  ┌──────────┐  ┌──────────────┐  │
                    │  │ Guidance │  │   AI Chat     │  │
                    │  │  Dialog  │──│   Dialog      │  │
                    │  └──────────┘  └──────┬───────┘  │
                    │                       │          │
                    │  ┌────────────────────┐│          │
                    │  │ Autonomy Dialog    ││          │
                    │  └────────┬───────────┘│          │
                    └───────────┼────────────┼──────────┘
                                │            │
                    ┌───────────▼────────────▼──────────┐
                    │       Context Factory              │
                    │  (ai_chat_context.py)              │
                    │                                    │
                    │  build_chat_context()              │
                    │  build_export_review_context()     │
                    │  build_sandbox_context()           │
                    │  build_autonomy_context()          │
                    └───────────┬────────────────────────┘
                                │
                    ┌───────────▼────────────────────────┐
                    │     Prompt Builder                  │
                    │  (llm_prompt_builder.py)            │
                    │                                    │
                    │  Science Reference + Field Guide   │
                    │  + Dynamic Snapshot (YAML)         │
                    │  + Operating Rules (autonomy)      │
                    └───────────┬────────────────────────┘
                                │
              ┌─────────────────▼─────────────────────┐
              │         Snapshot Builder               │
              │  (llm_state_snapshot.py)               │
              │                                       │
              │  snapshot_study_state()     (full)     │
              │  build_autonomy_observation() (compact)│
              └─────────────────┬─────────────────────┘
                                │
              ┌─────────────────▼─────────────────────┐
              │           AI Provider                 │
              │  Anthropic SDK or Codex CLI            │
              │  Response text and tool proposals      │
              └─────────────────┬─────────────────────┘
                                │
              ┌─────────────────▼─────────────────────┐
              │       Tool System                      │
              │  (ai_chat_tools.py)                    │
              │                                       │
              │  Validate → Execute → Result           │
              │  ↕ Diagnostic Events                   │
              └─────────────────┬─────────────────────┘
                                │
              ┌─────────────────▼─────────────────────┐
              │    Autonomy Runtime (Layer 3 only)     │
              │  (autonomy_runtime.py)                 │
              │                                       │
              │  Plan → Execute → Validate → Verdict   │
              │  ↕ Memory System  ↕ Budget Tracker     │
              └───────────────────────────────────────┘
```

### Diagnostic Event Categories (AI-Related)

| Category | Events | Description |
|----------|--------|-------------|
| `ai.chat.message_sent` | Per LLM call | Conversation depth, provider, model, tools enabled |
| `ai.chat.response_received` | Per LLM response | Response length, wall time, tokens, stop reason |
| `ai.chat.error` | On failure | Error type/status plus message and request-ID length/hash metadata |
| `ai.chat.retry` | On retry | Attempt number, wait seconds, error |
| `ai.tool.validation` | On validation failure | Tool name, validation errors |
| `ai.tool.target_resolution` | On target failure | Unresolved signal/recording references |
| `ai.autonomy.started` | Run start | Session-ID length/hash, max steps, profile |
| `ai.autonomy.plan` | Per planning step | Step number, known action names, parameter summaries, reasoning length/hash |
| `ai.autonomy.plan_empty` | Empty plan | Consecutive empty count |
| `ai.autonomy.plan_loop_detected` | Loop found | Repeated action signature |
| `ai.autonomy.action_dispatched` | Per action | Known action name and parameter summary |
| `ai.autonomy.action_result` | Per action | Success/failure plus message/error length/hash metadata |
| `ai.autonomy.verdict` | Per validation | Verdict status, reason length/hash, escalation flag |
| `ai.autonomy.token_usage` | Per turn | Cumulative tokens, budget remaining %, and the applicable versioned standard-API cost estimate or fail-closed availability reason |
| `ai.autonomy.budget_warning` | Near limit | Remaining budget percentage |
| `ai.context.snapshot_built` | Per snapshot | Mode, scope, signal count |
| `ai.memory.search` | Per search | Query, layers, result count |
| `ai.memory.write` | Per write | Layer, key, tags |

---

## 11. Developer Guide: AI-Driven Self-Improvement

This section is for developers who want to use Physiogazing's built-in observability and self-improvement system to accelerate development.

### Concept

Physiogazing is instrumented with a comprehensive telemetry system (73+ event types, ring-buffer flight recorder, JSONL persistence). Every app session -- whether run by a user or by the autonomous agent -- generates structured reports. The self-improvement system reads these reports, identifies issues, and outputs a ranked improvement plan that a developer (or coding agent) can act on.

Accepted underused-tool proposals no longer require editing Python source. Each proposal names one tool and carries the built-in description digest; applying it writes a description-only, versioned overlay to `~/.physiogazing/reports/ai_tool_description_overrides.json`. The runtime applies overlays to copied provider tool definitions while leaving schemas, confirmation metadata, and executors immutable. Stale digests, unknown tools, unsafe prompt phrases, malformed manifests, and out-of-scope fields fail closed and emit diagnostics. Human acceptance is still required.

### Three Modes of Operation

#### Mode 1: Passive Observability (Always Available)

Every session automatically generates reports. Read them before making changes.

**Report locations (stable paths, never change):**

| Report | Path | Content |
|--------|------|---------|
| Autonomy run log | `~/.physiogazing/reports/latest_autonomy_run.txt` | Human-readable action log |
| Autonomy run data | `~/.physiogazing/reports/latest_autonomy_run.json` | Structured: actions, verdicts, errors, tokens |
| Autonomy metadata trace | `~/.physiogazing/reports/latest_autonomy_trace.md` | Privacy-safe known action names, statuses, counters, and length/digest summaries |
| Autonomy metadata trace data | `~/.physiogazing/reports/latest_autonomy_trace.jsonl` | Structured privacy-safe event metadata for replay/audit |
| LLM call metadata | `~/.physiogazing/reports/latest_llm_prompts.jsonl` | Model, token, timing, message-length, and tool-call summaries; full prompt/response text is not stored |
| Diagnostic pointer | `~/.physiogazing/reports/latest_diagnostic.txt` | Path to session JSONL |
| Session summary | `~/.physiogazing/reports/latest_session_summary.json` | Event counts, anomalies, pipeline coverage |
| Improvement plan | `~/.physiogazing/reports/latest_improvement_plan.md` | Ranked issues with suggestions |
| History index | `~/.physiogazing/reports/history/HISTORY_INDEX.md` | Table of last 10 runs with trends |
| Error digest | `~/.physiogazing/reports/error_digest.md` | Top 20 errors by frequency |
| Report index | `~/.physiogazing/reports/REPORT_INDEX.md` | Master guide to all reports |

**Diagnostic JSONL format:**

Each line is a JSON object:
```json
{
  "ts": "2026-04-08T14:23:01.234Z",
  "elapsed_ms": 1234,
  "thread": "MainThread",
  "category": "detection.pass_complete",
  "action": "complete",
  "level": "info",
  "data": {"signal_id": "SBP", "method": "mad", "n_outliers": 42, "pct_removed": 3.2}
}
```

The first entry in every diagnostic file contains an analysis manual with step-by-step instructions for reading the log.

**What to read before modifying code:**

| If you're changing... | Read this first |
|----------------------|-----------------|
| AI behavior (models, tools, planning cadence) | `latest_llm_prompts.jsonl` -- inspect call metadata, token use, message lengths, and tool-call summaries |
| Autonomy behavior (plans and actions) | Inspect the detailed live dialog during the run; use `latest_autonomy_trace.md` afterward for privacy-safe action/status metadata |
| Pipeline code (detection, QC, segments) | Diagnostic JSONL -- trace data flow event by event |
| Export logic | Diagnostic JSONL -- check provenance chain and output hashes |
| Autonomy logic | `latest_autonomy_run.json` -- action sequence, verdicts, errors |
| Any bug fix | `history/HISTORY_INDEX.md` -- is this a regression or persistent? |

#### Mode 2: On-Demand Analysis

Run the analyzer to get a structured improvement plan from existing reports:

```bash
python -m nova_services.self_improve
```

**What it analyzes:**
1. **Cross-run regression** -- Compares two most recent runs for outcome regression, error increases, step count doubling, and token efficiency degradation
2. **Prompt content** -- Detects system message bloat, repeated tool call failures, stuck planning loops, observation bloat, wasted empty plans, unused tools
3. **Pipeline coverage** -- Checks whether expected workflow actions such as detection, QC evidence refresh, and segment-result refresh were visited
4. **Pattern matching** -- Maps known error patterns to specific code locations and suggests fixes

**Output:**
- `~/.physiogazing/reports/latest_improvement_plan.md` -- Human-readable plan with severity ratings
- `~/.physiogazing/reports/latest_improvement_plan.json` -- Structured data for programmatic consumption

**Exit codes:**
- `0` -- No issues found (clean)
- `1` -- Issues found (fix and retry)
- `2` -- Critical issues found (requires attention)

**CLI options:**

```bash
python -m nova_services.self_improve                    # Analyze existing reports
python -m nova_services.self_improve --context          # Output compact context summary (<2000 tokens)
python -m nova_services.self_improve --status           # Check if self-improvement is enabled
python -m nova_services.self_improve --enable           # Enable the autonomous loop
python -m nova_services.self_improve --disable          # Disable the autonomous loop
python -m nova_services.self_improve --maximum-autonomy --acknowledge-risk --run-headless --study /path/to/study.nova-study
```

#### Mode 3: Autonomous Self-Improvement Loop

The coding agent can iterate on the app without user intervention:

```bash
# Step 1: Enable the loop (user does this once)
python -m nova_services.self_improve --enable

# Step 2: Run headless autonomy + analysis
python -m nova_services.self_improve \
    --run-headless \
    --study /path/to/study.nova-study \
    --recording rec_0001 \
    --max-steps 20 \
    --verify \
    --iterations 3

# Optional maximum-autonomy stress test. This raises the default headless
# budget to YOLO-level behavior and requires explicit risk acknowledgement.
python -m nova_services.self_improve \
    --maximum-autonomy \
    --acknowledge-risk \
    --run-headless \
    --study /path/to/study.nova-study \
    --iterations 3

# Step 3: Read the improvement plan
cat ~/.physiogazing/reports/latest_improvement_plan.md

# Step 4: Make code changes based on the plan

# Step 5: Re-run and verify
python -m nova_services.self_improve --run-headless --study /path/to/study.nova-study
```

**Full CLI options:**

| Flag | Description |
|------|-------------|
| `--study PATH` | Path to `.nova-study` file |
| `--recording ID` | Specific recording ID (default: first in study) |
| `--max-steps N` | Autonomy step budget (default: 20) |
| `--iterations N` | Number of analyze cycles (default: 1) |
| `--verify` | Run `pytest` before analysis |
| `--run-headless` | Launch headless autonomy before analyzing |
| `--maximum-autonomy`, `--yolo` | Use YOLO-level headless autonomy for stress-testing. Requires `--acknowledge-risk`. |
| `--acknowledge-risk` | Confirm the maximum-autonomy risk notice. |
| `--feature NAME` | Feature to analyze (default: "autonomy") |

**The iteration loop:**

```
┌─────────────────────────────────────────────┐
│  1. (Optional) Run pytest (--verify)        │
│  2. (Optional) Run headless autonomy        │
│  3. Collect all reports                     │
│  4. Analyze reports                         │
│  5. Write improvement plan                  │
│  6. If exit code 0 → stop (clean)          │
│  7. Agent reads plan → makes code changes   │
│  8. Go to step 1                            │
└─────────────────────────────────────────────┘
```

### Headless Autonomy Runner

**File:** `nova_services/headless_autonomy.py`

A synchronous, non-Qt execution pipeline for running the full autonomy loop from the command line. Designed for:
- Self-improvement iterations (coding agent runs, analyzes, fixes, re-runs)
- CI/CD integration (automated testing of AI behavior)
- Batch processing without GUI

**How it differs from the GUI autonomy:**
- No Qt event loop or threading -- all operations are synchronous
- Minimal app state (SimpleNamespace stubs instead of full DesktopAppState)
- Direct pipeline execution (detection, QC, segments run in-process)
- Memory profiling (tracks RSS via psutil)

**Supported file formats:** Finapres CSV, LabChart .mat, ordinary or continuous EDF/BDF, ADInstruments, generic text. Discontinuous EDF+D/BDF+D files require conversion to a lossless format with explicit timestamps before import.

**Auto-channel mapping:** 30+ heuristic patterns match channel names and units to signal categories:
- "ecg", "ekg" → ECG_RAW
- "hr", "heart_rate" → HEART_RATE
- "ibi", "rr_interval" → IBI
- "sbp", "systolic" → BP_SYSTOLIC
- "dbp", "diastolic" → BP_DIASTOLIC
- "resp", "breathing" → RESPIRATORY
- "accel" → ACCELEROMETRY
- "ppg", "pleth" → PPG_RAW

### Diagnostic Flight Recorder

**File:** `nova_services/diagnostic_recorder.py`

The flight recorder captures structured events across the full pipeline. Key components:

**Ring Buffer + Async Flush:**
- In-memory deque (max 50,000 events)
- Background flush thread (every 2 seconds)
- JSONL output to `~/.physiogazing/diagnostics/YYYY-MM-DD_HH-MM-SS.jsonl`

**Core API:**

```python
from nova_services.diagnostic_recorder import diag

# Simple event
diag.event("detection.started", {"signal_id": "SBP", "method": "mad"})

# Timed operation
with diag.measure("detection.rolling_stats", {"signal_id": "SBP"}):
    result = compute_rolling_mad(values, window=100)

# Data integrity checkpoint
diag.checkpoint("detection.after_filter", {"shape": arr.shape, "nan_count": np.isnan(arr).sum()})

# Data snapshot with array fingerprint
diag.snapshot("detection.output", {"signal_id": "SBP"}, y_cleaned=arr)

# Decision branch
diag.branch("detection.profile_lookup", {"branch": "fallback_to_defaults", "reason": "no explicit profile"})

# Dual-reality tracking (display vs compute)
diag.reality("display", "comparison_png", {"signal_id": "SBP"}, data_array=arr)
```

**Provenance Tracker:**
- `diag.provenance.record_output("detection", sig_id, {"y_cleaned": arr})` -- Save stage output hash
- `diag.provenance.verify_input("qc", sig_id, {"y_cleaned": arr})` -- Compare to previous stage's output
- `diag.provenance.get_chain(sig_id)` -- Trace data lineage across stages

**Anomaly Checker (automatic):**
- Detection burden >50% → warning
- Inf values anywhere → error
- Provenance hash mismatch → error
- Point conservation violation → error
- Display/compute hash divergence → error
- Segment <30 valid beats → warning
- QC masking >30% → warning
- Spectral Parseval violation → error
- Slow operation (>10s) → warning
- High memory (>2GB) → warning

**Invariant Checker (hard invariants -- violations are always bugs):**
- Point conservation: n_valid + n_excluded + n_missing == n_total
- Parseval: band powers <= total power
- No Inf: never allowed at any stage
- Monotonic time: strictly increasing
- Cleaned within range: interpolation +/-5% of original range
- Output length: non-resampling operations preserve length
- Mask shape: mask length == signal length
- Bootstrap CI: finite bounds are ordered when the computation status is `ok`; a percentile interval need not contain the point estimate
- Deep copy: worker inputs have different object IDs

**Golden Baselines:**

```python
# Save current session as golden baseline
diag.mark_golden(data_hash="abc123")

# Compare future runs against the baseline
regressions = diag.compare_to_golden(data_hash="abc123")
# Returns: metric_diffs, new_anomalies
```

**Session Lifecycle:**

```python
diag.start_session()   # Creates JSONL, starts flush thread, logs environment
# ... app runs ...
diag.close_session()   # Flushes, writes coverage report and summary, cleans up old logs (>30 days)
diag.reset_for_new_study()  # Resets provenance and cross-reference state
```

### Report Writer

**File:** `nova_services/report_writer.py`

Manages persistent reports with automatic history:

- **Autonomy reports:** `latest_autonomy_run.txt`, `.json`, and `latest_autonomy_trace.md` / `.jsonl` persist privacy-safe action/status/counter and length/digest metadata, archived to `history/`; the detailed live dialog is ephemeral
- **LLM interaction log:** `latest_llm_prompts.jsonl` with call metadata only (model, token use, message lengths, tool summaries), archived on shutdown
- **Local AI report controls:** **Help > Open Local AI Reports Folder** opens the report directory; **Help > Clear Local AI Reports** removes AI interaction metadata, autonomy traces, linked chat-session copies, linked autonomy journals, and AI report history without deleting studies, exports, diagnostics, settings, credentials, or support bundles
- **Saved chat controls:** **Help > Clear Saved AI Chats** removes saved raw chat conversation JSON files for the current study or no-study chat history folder without deleting the active in-memory chat, studies, exports, diagnostics, reports, settings, or credentials
- **Autonomy memory controls:** **Help > Open Autonomy Memory Folder** opens the current study's `.physiogazing-autonomy/` directory; **Help > Clear Autonomy Memory** removes persisted autonomy memory for the current study without deleting studies, exports, diagnostics, reports, saved chats, settings, or credentials
- **History index:** `HISTORY_INDEX.md` -- table of last 10 runs with trend analysis (step count, error count, outcome changes)
- **Error digest:** `error_digest.md` -- top 20 errors by frequency across all history, with first-seen/last-seen dates
- **Session summary:** Extracted from diagnostic JSONL (event counts, pipeline coverage, stage completion)

All writes use atomic operations (write to temp file, then rename) to prevent corruption.

### Context Summary for Coding Agents

```bash
python -m nova_services.self_improve --context
```

Outputs a compact (<2,000 token) summary designed for coding agent consumption:
- Last autonomy run outcome, steps, and reason
- Top 5 errors from the run
- Top 3 issues from the improvement plan
- Comparison vs previous run (steps, outcome, errors)
- Git diff stats
- Available report paths

### Workflow for Developers

**Empirical debugging (the primary workflow):**

1. User reports issue or developer notices problem
2. Read reports (Mode 1) to understand actual behavior
3. Identify root cause from empirical data
4. Make targeted fix
5. Run tests: `python -m pytest tests/ -x --tb=short -q`
6. Run analysis (Mode 2): `python -m nova_services.self_improve`
7. If issues remain, repeat from step 3

**Autonomous iteration (when enabled):**

1. Run headless + analysis (Mode 3)
2. Read the improvement plan
3. Make code changes
4. Run tests
5. Re-run headless + analysis
6. Repeat until exit code 0 or iteration budget exhausted

### Adding Diagnostic Instrumentation

When creating new pipeline stages or AI features, add diagnostic events:

```python
from nova_services.diagnostic_recorder import diag

def my_new_pipeline_stage(signals, config):
    diag.event("my_stage.started", {
        "n_signals": len(signals),
        "config": config.to_dict(),
    })

    for sig in signals:
        with diag.measure("my_stage.process_signal", {"signal_id": sig.id}):
            result = process(sig)

        # Record output for provenance
        diag.provenance.record_output("my_stage", sig.id, {"output": result.array})

        # Check hard invariant
        diag.invariants.check_no_inf(sig.id, "my_stage", result.array)

    diag.event("my_stage.complete", {
        "n_signals": len(signals),
        "wall_ms": elapsed,
    })
```

### Key Design Principles

1. **Traces are the source of truth.** Don't guess what the code does -- read the diagnostic log. Don't assume the LLM sees the right context -- read the prompt log. Don't assume a fix works -- re-run and check the reports. Don't trust a single run -- check the history for patterns.

2. **Zero intrusion.** Passive observation doesn't change application behavior. The diagnostic system uses a ring buffer and async flush to minimize performance impact.

3. **Atomic reporting.** Every run creates stable-path reports. Paths never change between versions. Agents and scripts can hardcode report locations.

4. **Automatic history.** Last 10 runs are preserved. Trends are visible in a single page (HISTORY_INDEX.md). Regressions are detected automatically.

5. **Privacy-safe fingerprinting.** Arrays are hashed (SHA-256 of bytes), never dumped raw. Fingerprints include shape, dtype, NaN/Inf counts, and summary statistics (min/max/mean/std/percentiles) -- enough to detect changes without exposing data.

6. **Agent-friendly output.** Every report has both a human-readable format (Markdown/text) and a structured format (JSON/JSONL) for programmatic consumption.

### Improvement Plan Format

The improvement plan (`latest_improvement_plan.md`) contains:

```markdown
# Physiogazing Improvement Plan
Generated: 2026-04-08T14:30:00Z

## Session Stats
| Metric           | Value |
|------------------|-------|
| Autonomy outcome | success |
| Steps taken      | 12 |
| LLM calls        | 8 |
| Total tokens     | 45,231 |
| Action success   | 92% |

## Issues (3 found)

### HIGH: Detection burden regression
- Category: pipeline
- Detection burden increased from 3.2% to 8.7% between runs
- Suggestion: Check if threshold was inadvertently lowered
- File: nova_services/detection.py

### MEDIUM: Unused tools
- Category: prompt
- Tools never called: add_segment, remove_segment
- Suggestion: Consider removing from tool set to save tokens

### LOW: Observation bloat
- Category: prompt
- System message exceeded 20,000 characters
- Suggestion: Use compact mode or reduce included sections
```

The JSON version (`latest_improvement_plan.json`) contains the same data in structured form for programmatic consumption by coding agents.

### Local Insights Store

**File:** `nova_services/self_improve_insights.py`

The self-improvement system maintains a persistent insights store with lessons learned from previous improvement cycles. Insights are automatically included in improvement plans to prevent re-discovering the same issues.

**Storage:**
- `~/.physiogazing/reports/INSIGHTS.md` -- Human-readable format
- `~/.physiogazing/reports/insights.json` -- Structured JSON array

**Insight structure:**
```json
{
  "title": "Detection burden regression after threshold change",
  "description": "Lowering threshold without re-running QC causes cascading failures",
  "category": "detection",
  "severity": "IMPORTANT",
  "evidence": {"runs_affected": 3, "avg_burden_increase": "4.2%"},
  "recommendation": "Always re-run QC after changing detection thresholds",
  "tags": ["detection", "qc", "regression"],
  "found_at": "2026-04-08T14:30:00Z",
  "last_observed_at": "2026-04-08T16:45:00Z",
  "observation_count": 3
}
```

**Deduplication:** When `add_insight()` is called with a title that already exists, the existing entry is updated: `last_observed_at` is refreshed, `observation_count` is incremented, and evidence/recommendation are updated. This is a title-matched count of local observations; it does not establish independent replication, causal effectiveness, or scientific verification.

**Severity levels:** `INFO`, `RECOMMENDED`, `IMPORTANT`

**API:**
- `add_insight(title, description, category="general", severity="INFO", evidence={}, recommendation="", tags=[])` -- Add or update
- `get_insights(category=None, min_severity=None)` -- Retrieve with optional filters
- `get_insights_summary()` -- Compact summary for system prompts
- `format_insights_for_report()` -- Formatted for inclusion in improvement plans

### Self-Improvement Without AI (Report-Based Workflow)

The self-improvement system works even without an LLM. Every app session generates structured telemetry that developers can read directly:

**Step 1: Run the app normally.** Use the GUI to load a study, run detection, QC, and segments. Every action generates diagnostic events automatically.

**Step 2: Read the reports.**

```bash
# What happened in the last session?
cat ~/.physiogazing/reports/latest_autonomy_run.txt

# What did the pipeline do step by step?
cat $(cat ~/.physiogazing/reports/latest_diagnostic.txt)

# Are things getting better or worse?
cat ~/.physiogazing/reports/history/HISTORY_INDEX.md

# What errors keep recurring?
cat ~/.physiogazing/reports/error_digest.md

# Full session summary (events, anomalies, pipeline coverage)
cat ~/.physiogazing/reports/latest_session_summary.json
```

**Step 3: Run the analyzer (no LLM needed).**

```bash
python -m nova_services.self_improve
```

This reads the reports and produces a structured improvement plan. No API key required -- it's pure analysis of the telemetry data.

**Step 4: Read the plan and make fixes.**

```bash
cat ~/.physiogazing/reports/latest_improvement_plan.md
```

**Step 5: Verify the fix.**

```bash
python -m pytest tests/ -x --tb=short -q
python -m nova_services.self_improve
# Exit code 0 = clean, 1 = issues remain, 2 = critical
```

### Report Formats in Detail

**HISTORY_INDEX.md** -- Table of last 10 runs with trend analysis:

```markdown
# Autonomy Run History

Last 10 runs (newest first):

| # | Timestamp | Outcome | Steps | Actions | Errors | Cost | File |
|---|-----------|---------|-------|---------|--------|------|------|
| 1 | 2026-04-08 14:23 | success | 5 | 12 | 0 | $0.023 | autonomy_2026-04-08_14-23.json |
| 2 | 2026-04-08 10:15 | failed | 12 | 28 | 3 | $0.045 | autonomy_2026-04-08_10-15.json |

## Trend (latest vs previous)
- Steps: 12 -> 5
- Errors: 3 -> 0
- Outcome: failed -> success
```

**error_digest.md** -- Top 20 errors by frequency across all history:

```markdown
# Error Digest

| # | Count | Action | Error | First Seen | Last Seen | Recordings |
|----|-------|--------|-------|------------|-----------|------------|
| 1 | 5 | run_detection | "No beat-derived signals" | 2026-04-06 | 2026-04-08 | rec_001, rec_003 |
| 2 | 3 | set_detection_method | "No profile mapped" | 2026-04-07 | 2026-04-08 | rec_002 |
```

**latest_session_summary.json** -- Extracted from diagnostic JSONL:

```json
{
  "diagnostic_file": "~/.physiogazing/diagnostics/2026-04-08_14-23-01.jsonl",
  "total_events": 847,
  "category_counts": {"detection": 42, "qc": 18, "segments": 12, "export": 6},
  "error_count": 0,
  "warning_count": 3,
  "errors": [],
  "pipeline_stages_visited": ["ingest", "detection", "qc", "segments"],
  "pipeline_complete": true
}
```

**Session summary from diagnostic recorder** (built by `SummaryCollector.build_summary()`):

Contains comprehensive session data including:
- Event counts by level (debug/info/warn/error/fatal)
- Anomaly details (up to 50 entries)
- Invariant violations (up to 50)
- Cross-reference mismatches (up to 50)
- Provenance chains per signal with `chain_intact` flags
- Pipeline stages visited and any backward regressions
- Detection summary per signal (method, outlier_pct, profile_source)
- QC summary, segment summary, export summary
- Decision log (up to 50 branch decisions)
- Worker summary (runs, avg_ms, errors per worker class)
- User behavior tracking (undo/redo counts, detection reruns, manual edits, pipeline reversals)
- AI summary (chat tokens, autonomy run details)

**Analysis manual** -- The first entry in every diagnostic JSONL file contains a built-in analysis guide with:
- App description and pipeline overview
- 7-phase analysis protocol (Executive Summary, Hard Errors, Silent Failures, Scientific Accuracy, Data Flow Integrity, AI Quality, Performance & UX)
- 10 known bug patterns to check for
- 8 invariants that must never be violated

### Headless Autonomy CLI

**File:** `nova_services/headless_autonomy.py`

Run the full autonomy loop from the command line without a GUI:

```bash
python -m nova_services.headless_autonomy \
    --study /path/to/study.nova-study \
    --recording rec_0001 \
    --max-steps 20

python -m nova_services.headless_autonomy \
    --study /path/to/study.nova-study \
    --all-recordings \
    --provider codex-cli \
    --maximum-autonomy \
    --acknowledge-risk
```

**CLI arguments:**

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--study` | Yes | -- | Path to `.nova-study` file |
| `--recording` | No | First in study | Specific recording ID to process |
| `--all-recordings` | No | False | Process all recordings sequentially |
| `--max-steps` | No | 20 | Maximum autonomy steps per recording |
| `--model` | No | From settings | Override LLM model name |
| `--provider` | No | From settings | Use `anthropic`, `codex-cli` with the local CLI, or `openai` with a Platform API key |
| `--allow-raw-ai-inspection` | No | False | Explicitly allow bounded raw signal/source-file snippets to be sent to the selected provider |
| `--maximum-autonomy`, `--yolo` | No | False | Use YOLO-level budgets and no routine clarification questions. Requires `--acknowledge-risk`. |
| `--acknowledge-risk` | No | False | Confirm the maximum-autonomy risk notice. |
| `--no-thinking` | No | False | Disable extended thinking/reasoning |

**Supported file formats:**
- Finapres CSV bundles (beat-by-beat Basic Nova + Advanced Hemodynamics)
- LabChart .mat exports
- Ordinary EDF and continuous EDF+ (EDF+C) polysomnography files; discontinuous EDF+D/BDF+D files fail closed and require lossless timestamped conversion
- ADInstruments .adicht native files
- Generic delimited text (CSV, TSV, etc.)

**Auto-channel mapping patterns (24 total):**

| Pattern | Unit | Category |
|---------|------|----------|
| ecg, ekg | mV or any | ECG_RAW |
| heart rate, hr, pulse | bpm | HEART_RATE |
| ibi, rr, r-r | ms | IBI |
| systolic, sys, sbp | mmHg | BP_SYSTOLIC |
| diastolic, dia, dbp | mmHg | BP_DIASTOLIC |
| mean, map, mbp | mmHg | BP_MEAN |
| resp, breathing | any | RESPIRATORY |
| accel | any | ACCELEROMETRY |
| gyro | any | GYROSCOPY |
| ppg, spo2, pleth | any | PPG |

Pattern matching is case-insensitive substring matching. First match wins.

**What the headless runner does:**
1. Loads the study file and recording
2. Builds a minimal app state (SimpleNamespace with ~50 fields and method stubs)
3. Starts the diagnostic recorder and report writer
4. Initializes the LLM service with configured provider/model
5. Runs the same planner/executor/critic loop as the GUI autonomy
6. On successful runs, saves a golden baseline for future regression comparison
7. On failed runs, compares against the golden baseline to detect regressions
8. Writes all reports (autonomy log, LLM interactions, diagnostic events, session summary)
9. Cleans up and returns exit status

**Differences from GUI autonomy:**
- No Qt event loop or worker threads -- all operations are synchronous
- No GUI updates -- actions execute directly in-process
- Minimal state object (SimpleNamespace stubs instead of full DesktopAppState)
- Memory profiling via psutil (tracks RSS before/after each pipeline action)
- Raw data-inspection tools are unavailable by default and become available only with `--allow-raw-ai-inspection`; source access remains confined to allowed study roots
- `compare_run_to_previous_run` remains unavailable in headless mode

### Offline regression tests

From the desktop folder, run `python -I -S -B -X utf8 launch.py --test -q` with the [test dependencies](../README.md) installed. These checks use generated inputs and simulated provider responses. The interactive **Evaluate Agent** workflow above is a separate, provider-backed evaluation.

### Analysis Checks Performed by self_improve.py

The analyzer performs 8 categories of checks:

| Check | What It Detects | Severity |
|-------|----------------|----------|
| **Outcome regression** | Previous run succeeded but current run failed | HIGH |
| **Error count increase** | 2+ more errors than previous run | MEDIUM |
| **Step count doubling** | Steps doubled without tuning actions | LOW |
| **Token efficiency loss** | Input tokens doubled without tuning | MEDIUM |
| **System message bloat** | System message grew >2x and >5K chars | MEDIUM |
| **Tool call failures** | Same tool error repeated 3+ times | HIGH |
| **Stuck planning loops** | Same action+params repeated 4+ consecutive times | HIGH |
| **Observation bloat** | System message peaked >20K chars | MEDIUM |
| **Wasted empty plans** | 3+ empty plans or >30% of steps are empty | MEDIUM/HIGH |
| **Unused tools** | >60% of tools never invoked | LOW |
| **Missing pipeline stages** | Detection, QC, or segments stage not visited | MEDIUM |
| **Known error patterns** | Matches known patterns to specific code locations | Varies |

**Tuning suppression:** Step count and token efficiency alerts are suppressed when the LLM log shows detection tuning actions (`set_detection_threshold`, `set_detection_method`, `set_detection_window`, `set_interpolation_method`), since tuning legitimately requires extra steps.

**Fix suggestions:** Known error patterns are mapped to specific files and functions:

| Error Pattern | Suggested Location |
|---------------|-------------------|
| "No beat-derived signals" | `workflow_actions.py` -- Tier 1 must run before detection |
| "No explicit detection profile" | `headless_autonomy.py:_run_detection_sync` -- Auto-assign profiles |
| "No session signals loaded" | `headless_autonomy.py:_load_recording_data` -- Check file paths |
| "No segments defined" | `headless_autonomy.py:_load_segments_from_study` -- Agent should use add_segment |
| "max_tokens" | `ai_chat_service.py` -- Check model limits |
| "rate_limit" | `ai_chat_service.py` -- Add retry/backoff |

### Iteration State Persistence

Between iterations, the self-improvement system saves state to `~/.physiogazing/reports/self_improve_state.json`:

```json
{
  "iteration": 2,
  "exit_code": 1,
  "has_critical": false,
  "issue_count": 3,
  "timestamp": "2026-04-08T14:30:00Z"
}
```

This allows multi-iteration runs (`--iterations 3`) to track progress and stop early when exit code reaches 0 (clean).
