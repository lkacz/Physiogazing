# Desktop data flow

For evaluation, choose **Explore synthetic study**. The signals are generated on your computer. Choose **New study** or **Open study** to work with your own recordings.

## Local files

Physiogazing uses its own Qt application identity and `~/.physiogazing` for local logs, settings, examples, reports and diagnostics. Welcome shows recent study names. Startup without arguments leaves studies closed. The explicit `--study-workspace` option can reopen the previous study. Saved workspaces and studies may refer to local paths. Caches, chat history and autonomy memory can also be stored beside the study. A study folder can contain identifiable notes and source links. Keep it outside source control and check local backup or cloud synchronization settings.

The desktop does not migrate a SuperNova profile. It keeps existing source formats so a researcher can intentionally open a study. Opening the same writable file in two applications can cause conflicts. Work on a copy when testing.

## Dataset exports

The dataset dialog asks you to choose a license if the study has none. Keep the option to include original files off unless you have checked their names, contents and metadata. The autonomous BIDS export cannot enable that option. When original files are omitted, the source list in the dataset provenance uses numbered labels and retains file types and hashes.

Even without the original files, an export can contain detailed signals, participant labels, demographics, device identifiers, event descriptions and dates. Inspect the complete output before sharing. Only select a license appropriate for the study.

## Optional AI and sharing

- Generating guidance locally prepares text for inspection. Copying, saving or sending that text is a separate action. A summary can still contain identifying details.
- In-app chat and autonomous analysis can transmit selected context to a provider. Check the context, redaction choices and signal access first. Pseudonyms and path removal in the study snapshot do not protect everything you type. Your question and recent messages can also be sent. A run can involve several requests, edits and exports.
- The Codex option invokes the locally installed CLI with its own sign-in. Refreshing its model list is an explicit action. Testing credentials, sending messages and running provider-backed analysis can contact external services.
- Manually entered Anthropic keys stay in the current desktop process. The application-specific environment variables are `PHYSIOGAZING_ANTHROPIC_API_KEY` and, for the headless Platform API provider, `PHYSIOGAZING_OPENAI_API_KEY`. Global provider key variables and previously cached API keys are not used as fallbacks. Treat environment variables as secrets.
- Inspect exported tables, notes, prompts, support bundles and federation bundles before transferring them. Redaction and integrity checks alone cannot establish that an output is anonymous or appropriate for sharing.

Use data only within the permissions for the study. For troubleshooting, use a reproducible synthetic case and follow the [support guide](SUPPORT.md).
