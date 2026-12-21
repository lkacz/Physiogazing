# The work behind Physiogazing

## From a signal to a defensible decision

Suppose a reviewer spots a noisy interval in one channel. Can a colleague reconstruct what the reviewer saw, which measurement they withheld and what changed in the exported table? SuperNova is a desktop research preview designed to make that chain of decisions easier to inspect.

The **Physiogazing** browser preview runs synthetic experiments and makes no model calls. [See the measured effect of a signal-specific exclusion](native.md) on an actual desktop export. The capabilities below describe SuperNova, the separate desktop application, and its companion tools.

## What a research team can inspect

**Import and timing.** The desktop reads Finapres NOVA files, native LabChart recordings and MATLAB exports, continuous EDF recordings and configurable text tables. Each signal keeps its own time axis. A reviewer can use markers or draw intervals to define analysis segments, then compare the boundaries with the traces. When devices use different clocks, the team still needs evidence for the alignment.

**Signal review.** Processing options include ECG peak detection, respiratory cycle detection and accelerometer summaries. Reviewers can inspect individual observations, mark ranges and compare the effects of outlier detection and optional gap filling. The application distinguishes filled samples from retained measurements. A reviewer can withhold one signal within one segment while retaining other channels.

**Reporting.** A team can reuse a protocol across recordings, calculate summaries for whole segments and shorter time bins, and inspect results in long or wide tables. Saved workspaces, quality flags and export records help colleagues trace a result back to its settings and review decisions.

## AI in Every Loop

The first four roles are implemented in the desktop project. Evolve and Federate are under development, with early tools for maintainers. Researchers can use the core desktop workflow with AI disabled.

### Explain

“How does the outlier threshold work?” is a question an assistant could answer from documentation alone. The desktop supplies versioned methodological guidance. Its chat can also include study context, so check the proposed input before sending a question.

### Observe

The desktop can summarize the current analysis, including processing settings, quality checks and export readiness. A refreshed snapshot can show what changed after a correction. Context controls include path redaction. Even a summary can contain sensitive information.

### Act

In guided chat, an assistant can propose a specific change, such as adjusting a detection threshold or adding a segment. The application checks the arguments and target. The reviewer can apply or skip the proposal and inspect the resulting state.

### Iterate

An experimental planner receives the outcome of an action and can choose another step. Configurable budgets and stopping rules constrain runs. Higher autonomy can change decisions and write exports unattended. Sending limited signal or source excerpts to a provider requires a separate opt-in.

### Evolve

Developer tools examine reports across runs and propose revisions. A maintainer can review and accept a change to the instructions describing a tool. Any claim that the revision improves scientific decisions requires a separate comparison against a fixed benchmark.

### Federate

A command-line tool can exchange selected, sanitized lessons and work logs between installations. Receiving teams can check the source against an approved list and verify the bundle’s integrity. They still need to assess the relevance of each observation locally.

## A practical collaboration

Software tests cover specific behaviors, including withholding rejected measurements from exports and discarding obsolete AI proposals. Independent scientific validation remains open. Our [proposed evaluation](protocol.md) includes assisted and unassisted review. A reviewer should be able to trace every numerical claim to a measurement, a decision and an independent check.
