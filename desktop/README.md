# Physiogazing desktop

This Windows application builds on SuperNova. It includes the PySide6 study workspace, signal processing, quality control, export services and optional AI tools. See the [project overview](../README.md) for what works today.

## Open a study

After installing the dependencies, double-click **Physiogazing.cmd** one level above this folder. It prefers a local Python environment in this folder and otherwise uses Python on the Windows path. It starts the checked-out application without running site startup scripts. It installs nothing.

- **Open study workspace** opens the full application for studies and multimodal imports. Supported paths include Finapres NOVA, LabChart, EDF and delimited text. Some file readers require compatible platform libraries.
- **Browse recordings** accepts a prepared catalog selected by the researcher. It reads visit details from the chosen inventory. No study catalog is bundled.
- **Explore synthetic study** opens an editable, six-minute study with four marked phases. Each launch creates an independent copy under `~/.physiogazing/examples`. Earlier changes remain available through **Open study workspace**.
- **Try single-session review** opens the same invented signals in the dedicated beat-by-beat reviewer.

### First investigation

1. Inspect reconstructed systolic pressure (`reSYS`) around 49 seconds and again from 210 to 216 seconds. Compare the second interval with the heart-rate channel. The generator inserts a prolonged pressure disturbance there.
2. Use **Run Detection** and **Run QC** to inspect which samples were flagged. The example starts with the original measurements. A detection label is a suggestion for review.
3. In **Analysis Exclusions**, compare excluding the interval for the pressure signal alone with excluding it across signals. Review the four phase summaries and sample counts before exporting.
4. Press **Ctrl+Shift+G** to inspect an AI guidance prompt built from the current state. Review the context and redaction controls. Generating this prompt locally requires no provider.
5. For optional chat, see **AI → AI Chat Settings** and **Ctrl+Shift+A**. **AI → Autonomous Analysis** opens the experimental planner. Review the scope and budget before starting a run. See [privacy](docs/PRIVACY.md).

This example illustrates review decisions. The values were generated to exercise the software. They provide no evidence about human responses.

## Installation on another Windows computer

Use a dedicated Python 3.12 environment. The desktop preserves the original internal module names for file compatibility. Installing both applications into one environment could replace modules. In this directory, run the following in PowerShell if dependencies are needed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,llm]"
```

Dependency installation uses the configured package index. For a minimal installation use `-e .` instead. The extra AI packages are optional. The Codex provider uses a separately installed and signed-in CLI. No model or provider account is supplied.

## Verification

Run the following from this folder, with the environment's interpreter and test dependencies. The test runner uses the local packages, temporary profiles, offscreen windows and simulated providers. Keep the [synthetic reference table](../docs/native.json) in the parent folder for the export test.

```powershell
.\.venv\Scripts\python.exe -I -S -B -X utf8 launch.py --test -q
.\.venv\Scripts\python.exe -I -S -B -X utf8 launch.py --demo
```

Use the **demo** command to open the interactive example directly. The tests cover the two pressure-exclusion strategies, full and binned exports, synthetic waveform processing, profile separation and AI tool behavior. See the [export regression test](tests/test_native_parity.py) for the numerical checks. Further validation on independent recordings is necessary.

## Application components

| Area | Source and status |
| --- | --- |
| Review and analysis | `nova_desktop`, `nova_research`, `nova_services` and `respbelt`. Import, segmentation, visualization, correction, notes, exclusions, detection, QC, session and study exports. |
| Explain and Observe | Method references, guidance prompts, context selection and state snapshots. |
| Act and Iterate | Action validation, workflow execution, review and retry logic, experimental autonomous analysis. |
| Evolve and Federate | Experimental improvement reports, tool guidance overrides and [reviewed bundle exchange](docs/FEDERATION.md). Adoption and independent replication require human review. |

The original study and workspace extensions, schema identifiers and some export folder names remain compatible with SuperNova. Work on copies when comparing the applications. Each app has a separate lock and cannot prevent the other from saving the same file. The source transfer excludes study-specific scripts, recordings, saved reviews, machine settings, cached API credentials, previous build products, signing material and repository history. The upstream [license](LICENSE) and [notice](NOTICE.md) are retained.

[User guide](docs/USER_GUIDE.html) · [AI workflows](docs/AI_COMPREHENSIVE_GUIDE.md) · [Method cards](docs/METHOD_CARDS.md) · [Support](docs/SUPPORT.md)
