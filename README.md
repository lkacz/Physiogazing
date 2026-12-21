# Physiogazing

**We can record far more than we can make sense of.** What could we learn about the way the body works as a system, or the way people respond to one another, if we could examine the signals together?

Physiogazing is a Windows desktop application for experimental psychophysiology, built from our lab’s SuperNova software. Bring your own recordings, align signals with events, inspect measurements, review processing choices and prepare data for reuse. The study workspace includes AI guidance, chat with tools and an experimental analysis planner.

[Install on Windows](#install-on-windows) · [AI in Every Loop](#ai-in-every-loop) · [Data and privacy](#privacy) · [Source](desktop/) · [Methods](desktop/docs/METHOD_CARDS.md)

![Native study workspace showing a pressure trace, four experiment phases and the signal review controls. The measurements are generated.](docs/workspace.png)

*The study workspace with generated beat-by-beat measurements. No participant recordings are included.*

## From a recording to a reusable dataset

1. **Bring in your data.** The app opens in the study workspace. Choose **New study** or **Open study**, then use **File → Add Data Folder…** or **Add Files…**. Readers include Finapres NOVA, LabChart, EDF and delimited text. Choose **Finapres reviewer** on the welcome page for a single session.
2. **Reconstruct what happened.** Check channel labels and units, review source timing, then mark the task intervals. The [study model](desktop/nova_services/study_model.py) can retain participants, sessions, group membership and channel roles. [Session linking](desktop/nova_services/session_linking.py) helps place recordings on a common timeline.
3. **Inspect before changing anything.** Compare an unusual interval with neighboring signals. Run detection and quality checks where appropriate. Keep the original values and document which channels or intervals to exclude. Ask the assistant to explain how a decision affects the analysis.
4. **Prepare the result.** Use **File → Export…** for analysis tables or **File → Generate Shareable Dataset…** for a structured dataset. Inspect the event times, units, missing values, calculated variables and processing history. The [dataset exporter](desktop/nova_services/dataset_export.py) produces BIDS-oriented files with tabular data, JSON metadata and supporting documentation. Check the result against your intended format and sharing permissions.

## AI in Every Loop

**AI Physiogazing** asks what we might miss when we examine signals one at a time. Open a study and choose **AI → Explore patterns…** to prepare a question about changes within a person or, for time-linked recordings, between people. The prompt asks for evidence from the available summaries and segment results, alternative explanations and a way to test each hypothesis. You can edit it locally before deciding what to share.

On the welcome page, **Study steps** explains how AI can help from import through export. Switch to **Six loops** for the capabilities below. Open **AI** from the study workspace to use them. **Get AI Guidance** builds a request locally from the current analysis. Read the context and change the privacy options before deciding whether to share it. **AI Chat** and **Autonomous Analysis** require a separately configured provider. The application does not include model access.

| Loop | What a researcher can do today |
| --- | --- |
| [Explain](desktop/nova_desktop/llm_prompt_builder.py) | Ask how a method works, what a quality flag means or why a result is missing. Include the relevant method description in the request. |
| [Observe](desktop/nova_services/llm_state_snapshot.py) | Inspect a summary of the study, selected signals, segments, processing settings, quality checks and export readiness. |
| [Act](desktop/nova_services/ai_chat_tools.py) | Ask the assistant to propose supported operations. Inspect their scope and use the application's tools to apply and check changes. |
| [Iterate](desktop/nova_services/autonomy_runtime.py) | Set a task, budget and permissions for the experimental planner. It can inspect results, revise its plan and stop for review. Some modes allow unattended edits and exports. |
| [Evolve](desktop/nova_services/self_improve.py) | Review local reports for repeated failures and test changes to tool guidance. This remains a developer-assisted process. |
| [Federate](desktop/docs/FEDERATION.md) | Experiment with exchanging reviewed lessons between trusted installations. The receiving lab decides what to try on its own data. |

![The Get AI Guidance dialog shows an example question, pseudonymized study context, privacy settings and the locally assembled request.](docs/guidance.png)

*Try it without an account. Open **Explore synthetic study**, press **Ctrl+Shift+G** and inspect the request. Nothing needs to be sent. To use a provider, review [privacy](desktop/docs/PRIVACY.md) and open **AI → AI Chat Settings…**. The [AI guide](desktop/docs/AI_COMPREHENSIVE_GUIDE.md) covers configuration and tools.*

## Where we want to take this

When two people work together, a change in one person's breathing might precede a change in the other's heart rate. Does the order change when they compete? Did both respond to the same event? Could the apparent delay come from the recording equipment?

We want researchers and frontier AI to be able to follow a question like this across recordings, tasks, people and studies, and back to the observations that support or contradict an idea. That requires an open way to represent signals, clocks, events, social roles, conditions and processing decisions together. Each lab should control access to its data.

We also want the software to learn from corrections that researchers approve. If someone identifies a device's unusual channel labels or fixes a clock mismatch, the next import should suggest the mapping, explain when it worked and highlight what has changed. A researcher could then explore unexpected relationships and take a documented dataset into their preferred statistical tools. Learning these conventions across datasets and discovering patterns across studies are goals for further development.

Our lab's experience includes [POPANE](https://www.nature.com/articles/s41597-021-01117-0), a public collection of psychophysiological recordings.

## Install on Windows

[Download the source ZIP](https://github.com/lkacz/Physiogazing/archive/refs/heads/main.zip) and extract it, or clone this repository. Use a dedicated Python 3.12 environment. In PowerShell, start in the folder that contains `Physiogazing.cmd`.

```powershell
py -3.12 -m venv desktop\.venv
.\desktop\.venv\Scripts\python.exe -m pip install -e ".\desktop[dev,llm]"
.\Physiogazing.cmd
```

After setup, double-click **Physiogazing.cmd** to start. For local analysis and guidance without optional provider or test packages, use `-e ".\desktop"` in the install step. The Codex option needs a separate signed-in CLI. Some recording formats require platform-specific readers.

Run the included tests offline with the development dependencies installed.

```powershell
.\desktop\.venv\Scripts\python.exe -I -S -B -X utf8 desktop\launch.py --test -q
```

[Desktop instructions](desktop/README.md) · [User guide](desktop/docs/USER_GUIDE.html) · [Export specification](desktop/EXPORT_AND_SEGMENT_SPECIFICATION.md) · [Tests](desktop/tests/) · [Troubleshooting](desktop/docs/SUPPORT.md)

## Privacy

The source distribution excludes private studies, recordings, saved reviews, provider credentials and the original development history. Physiogazing uses a separate local profile. Keep data and exports outside the repository. Work on copies if you also use SuperNova.

- Local processing and prompt preparation work without a provider. Chat and autonomous runs can transmit study context, your messages and tool results to the configured provider. Inspect permissions and use only data approved for that purpose.
- Original source files require an explicit local export choice. Signals, identifiers, demographics, device details and notes can still make a dataset sensitive. Inspect every file before sharing it.
- Read the [data flow and privacy notes](desktop/docs/PRIVACY.md) before using participant data.

## Evaluation license

This source is available under the [SuperNova Research Preview Evaluation License](LICENSE). See the [original notice](desktop/NOTICE.md) for terms and limitations. Independently validate workflows and outputs before relying on them for research. The software is unsuitable for clinical diagnosis.
