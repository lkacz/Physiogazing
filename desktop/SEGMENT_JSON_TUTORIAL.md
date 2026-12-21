# Segment JSON Generation Tutorial

> **Audience**: An LLM that generates `.json` segment definition files for the
> NOVA Outliers Remover application based on user requests.

---

## What This File Does

A segment JSON file tells NOVA which time slices of a physiological recording
to analyse. The user has recorded hemodynamic data (blood pressure, heart rate,
etc.) and wants statistics computed for specific time periods — e.g. "the first
5 minutes is baseline, then 10 minutes of task, then 5 minutes of recovery."

Your job is to translate the user's natural-language description of their
experimental protocol into a valid JSON file that NOVA can import.

---

## The One Rule You Cannot Break

The root of the JSON **must** be an array `[...]`, not an object `{...}`.

```json
[
  { "id": "...", "segments": [...] }
]
```

If you output `{ "id": ... }` without the outer array, the import fails.

---

## Structure

```
[                                    ← root array (one or more session entries)
  {
    "id": <session_identifier>,      ← which recording this applies to
    "segments": [                    ← array of time segments
      {
        "name": <string>,            ← human-readable label
        "start": <time>,             ← when the segment begins (REQUIRED)
        "stop": <time>,              ← when it ends (preferred)
        "duration": <time>,          ← alternative: length in seconds
        "bins": [<numbers>]          ← optional: subdivide into sub-windows
      }
    ]
  }
]
```

---

## Field-by-Field Guide

### `id` (required)

Identifies which recording session the segments apply to. The app resolves
this against its loaded sessions using a priority chain, so you can use
whatever the user provides. Common formats:

| User says | Use as `id` |
|-----------|------------|
| "participant 15" | `15` |
| "participant 15 session from Jan 15 2000" | `"Participant_15_Session_2000-01-15_10.30.00"` |
| "the first session" | `1` |
| "session key 15&#124;2000-01-15" | `"15|2000-01-15"` |
| nothing specific / single file mode | `1` (any value works; the app auto-matches) |

The `id` can be a **number** or **string**. Numbers are auto-converted.

### `name` (required)

A short label for the segment. This becomes the column name prefix in the
exported CSV, so keep it simple: lowercase, no special characters, no
semicolons.

Good: `"baseline"`, `"task"`, `"recovery"`, `"rest"`, `"stress_test"`
Bad: `"Baseline Period (5 min.)"` (works but makes ugly column names)

### `start` (required)

When the segment begins. Accepts multiple formats:

| Format | Example | Means |
|--------|---------|-------|
| Seconds (number) | `120` | 2 minutes into the recording |
| Seconds (float) | `14.899` | Precise start |
| Seconds (string) | `"120"` | Same as number 120 |
| MM:SS | `"5:00"` | 5 minutes = 300 seconds |
| HH:MM:SS | `"1:30:00"` | 1 hour 30 minutes |
| HH:MM:SS.ms | `"0:05:14.899"` | 5 min 14.899 sec |

**Always prefer numbers in seconds when the user gives you seconds.**
Use MM:SS or HH:MM:SS only when the user describes times that way.

### `stop` (preferred way to set the end)

Same formats as `start`. Defines the **exclusive** end of the segment —
the interval is `[start, stop)`. A data point at exactly `stop` is NOT
included in this segment.

### `duration` (alternative to `stop`)

If you use `duration`, the app computes: `stop = start + duration`.

Use `duration` when the user says "5 minutes of baseline starting at 15 seconds"
→ `"start": 15, "duration": 300`.

Use `stop` when the user gives explicit start and end times.

**Do NOT provide both `stop` and `duration`.** If you do, `stop` wins and a
warning is emitted. Pick one.

### `end` (deprecated — do not use)

Old alias for `stop`. Still accepted but normalized to `stop` during import.
Always use `stop` instead.

### `bins` / `bin` (optional — temporal subdivision)

Divides the segment into equal-duration sub-windows for temporal analysis.
The user might say "I want the task period analysed in 60-second bins" or
"break the task into 1-minute and 2-minute windows."

| JSON | Meaning |
|------|---------|
| `"bins": [60]` | 60-second sub-windows |
| `"bins": [60, 120]` | both 60s AND 120s sub-windows |
| `"bin": 60` | same as `"bins": [60]` |
| `"bin": [60, 120]` | same as `"bins": [60, 120]` |

If both `bin` and `bins` are present, they are **merged** into one sorted
unique list:

| JSON | Result |
|------|--------|
| `"bin": 60, "bins": [120, 300]` | bins at 60s, 120s, 300s |
| `"bins": [60, 120, 300]` | same result |

Rules:
- All values must be **positive numbers** (> 0)
- Values are sorted ascending and deduplicated automatically
- If a bin duration is larger than the segment, it produces nothing (no error)
- Remainder time that doesn't fill a complete bin is discarded

What happens in the output: a segment `"task"` with `"bins": [60]` and
duration 300s produces:
- `task` (the full 300s segment, always present)
- `task_60s_bin_1of5` (0–60s within the task)
- `task_60s_bin_2of5` (60–120s)
- `task_60s_bin_3of5` (120–180s)
- `task_60s_bin_4of5` (180–240s)
- `task_60s_bin_5of5` (240–300s)

---

## Common Patterns

### Pattern 1: Simple protocol (baseline → task → recovery)

User says: *"Baseline from 0 to 5 minutes, task from 5 to 15 minutes,
recovery from 15 to 20 minutes. Participant 15."*

```json
[
  {
    "id": 15,
    "segments": [
      { "name": "baseline", "start": 0, "stop": 300 },
      { "name": "task",     "start": 300, "stop": 900 },
      { "name": "recovery", "start": 900, "stop": 1200 }
    ]
  }
]
```

### Pattern 2: Using duration instead of stop

User says: *"5 minutes of rest starting at second 15, then 10 minutes
of stress starting at second 315."*

```json
[
  {
    "id": 1,
    "segments": [
      { "name": "rest",   "start": 15, "duration": 300 },
      { "name": "stress", "start": 315, "duration": 600 }
    ]
  }
]
```

### Pattern 3: Task with temporal bins

User says: *"Baseline 0–5 min, task 5–15 min with 60-second bins,
recovery 15–20 min."*

```json
[
  {
    "id": 1,
    "segments": [
      { "name": "baseline", "start": 0, "stop": 300 },
      { "name": "task",     "start": 300, "stop": 900, "bins": [60] },
      { "name": "recovery", "start": 900, "stop": 1200 }
    ]
  }
]
```

### Pattern 4: Multiple bin durations

User says: *"Analyse the task in both 1-minute and 2-minute windows."*

```json
[
  {
    "id": 1,
    "segments": [
      { "name": "baseline", "start": 0, "stop": 300 },
      { "name": "task",     "start": 300, "stop": 900, "bins": [60, 120] },
      { "name": "recovery", "start": 900, "stop": 1200 }
    ]
  }
]
```

### Pattern 5: Multiple participants, same protocol

User says: *"Same protocol for participants 15, 20, and 73."*

```json
[
  {
    "id": 15,
    "segments": [
      { "name": "baseline", "start": 0, "stop": 300 },
      { "name": "task",     "start": 300, "stop": 900 }
    ]
  },
  {
    "id": 20,
    "segments": [
      { "name": "baseline", "start": 0, "stop": 300 },
      { "name": "task",     "start": 300, "stop": 900 }
    ]
  },
  {
    "id": 73,
    "segments": [
      { "name": "baseline", "start": 0, "stop": 300 },
      { "name": "task",     "start": 300, "stop": 900 }
    ]
  }
]
```

### Pattern 6: Different start times per participant

User says: *"Participant 15 starts baseline at 14.9s, participant 20
starts at 22.5s. Both have 5 min baseline then 10 min task."*

```json
[
  {
    "id": 15,
    "segments": [
      { "name": "baseline", "start": 14.9, "duration": 300 },
      { "name": "task",     "start": 314.9, "duration": 600 }
    ]
  },
  {
    "id": 20,
    "segments": [
      { "name": "baseline", "start": 22.5, "duration": 300 },
      { "name": "task",     "start": 322.5, "duration": 600 }
    ]
  }
]
```

### Pattern 7: Time strings

User says: *"Baseline from 0:15 to 5:15, task from 5:15 to 15:15."*

```json
[
  {
    "id": 1,
    "segments": [
      { "name": "baseline", "start": "0:15", "stop": "5:15" },
      { "name": "task",     "start": "5:15", "stop": "15:15" }
    ]
  }
]
```

### Pattern 8: Composite session ID

User says: *"Participant 1, session recorded on 2000-01-02 at 12:00:00."*

```json
[
  {
    "id": "Participant_1_Session_2000-01-02_12.00.00",
    "segments": [
      { "name": "baseline", "start": 0, "stop": 300 },
      { "name": "task",     "start": 300, "stop": 900 }
    ]
  }
]
```

### Pattern 9: Non-contiguous segments (gap between them)

User says: *"Baseline 0–5 min, skip 5 minutes, then task 10–20 min."*

```json
[
  {
    "id": 1,
    "segments": [
      { "name": "baseline", "start": 0, "stop": 300 },
      { "name": "task",     "start": 600, "stop": 1200 }
    ]
  }
]
```

The gap from 300–600 is simply not analysed. This is valid.

### Pattern 10: Overlapping segments (intentional)

User says: *"I want a 10-minute analysis and also just the first 5 minutes."*

```json
[
  {
    "id": 1,
    "segments": [
      { "name": "full_task", "start": 0, "stop": 600 },
      { "name": "early_task", "start": 0, "stop": 300 }
    ]
  }
]
```

Overlapping is allowed. Each segment is analysed independently.

---

## Key Concepts for Correct Generation

### Contiguous segments

For a typical protocol where phases follow each other immediately, the
**previous segment's `stop` must equal the next segment's `start`**:

```json
{ "name": "baseline", "start": 0,   "stop": 300 },
{ "name": "task",     "start": 300, "stop": 900 },
{ "name": "recovery", "start": 900, "stop": 1200 }
```

If baseline ends at 300 but task starts at 301, there is a 1-second gap
where no data is analysed. This is usually a mistake.

### Non-zero start times

Recordings often start before the experimental protocol. The user might say
"the marker is at 14.9 seconds" or "baseline starts 15 seconds in." In that
case, the first segment does NOT start at 0:

```json
{ "name": "baseline", "start": 14.9, "stop": 314.9 }
```

When using `duration`, compute the next `start` correctly:

```json
{ "name": "baseline", "start": 14.9, "duration": 300 },
{ "name": "task",     "start": 314.9, "duration": 600 }
```

Note: 14.9 + 300 = 314.9 — the numbers must add up precisely.

### Unresolvable session IDs

If the `id` you provide doesn't match any loaded session, that entry is
skipped with a warning. The user will see which sessions could not be
matched. When in doubt, use a simple number like `1` — in single-file
mode the app auto-matches to the only loaded session.

---

## Decision Rules for the LLM

1. **User gives seconds** — use numbers: `"start": 120, "stop": 420`
2. **User gives minutes** — convert to seconds: "7 minutes" = `420`
3. **User gives MM:SS** — use string: `"start": "7:00"`
4. **User gives start + end** — use `stop`
5. **User gives start + length** — use `duration`
6. **User doesn't specify an end** — ask them, or assume they mean duration
7. **User wants temporal bins** — add `"bins": [size_in_seconds]`
8. **User says "1-minute bins"** — `"bins": [60]`
9. **User says "break into 30s, 60s, and 120s windows"** — `"bins": [30, 60, 120]`
10. **User doesn't name a participant** — use `"id": 1`
11. **Same protocol for multiple participants** — repeat the entry with different `id` values
12. **Segment names** — use short lowercase names without spaces or semicolons: `baseline`, `task`, `recovery`, `rest`, `stress`, `tilt`, `stand`, `squat`, `valsalva`
13. **Contiguous segments** — make sure each segment's `start` equals the previous segment's `stop`
14. **Duration arithmetic** — when using `duration`, the next segment's `start` = previous `start` + previous `duration`
15. **Never add JSON comments** — no `//`, no `/* */`, no trailing commas

---

## What NOT to Do

**Root is an object instead of an array** — import fails:
```json
{ "id": 1, "segments": [{"name": "baseline", "start": 0, "stop": 300}] }
```
Fix: wrap in `[...]`.

**Missing `start`** — error, segment skipped:
```json
[{"id": 1, "segments": [{"name": "baseline", "stop": 300}]}]
```

**`stop` before `start`** — error, segment skipped:
```json
[{"id": 1, "segments": [{"name": "task", "start": 600, "stop": 300}]}]
```

**Segment shorter than 1 second** — error, segment skipped:
```json
[{"id": 1, "segments": [{"name": "blink", "start": 100, "stop": 100.5}]}]
```

**Both `stop` and `duration` provided** — works but emits a warning (`stop` wins). Avoid:
```json
[{"id": 1, "segments": [{"name": "task", "start": 0, "stop": 300, "duration": 300}]}]
```

**Negative or zero bin** — error, bin ignored:
```json
[{"id": 1, "segments": [{"name": "task", "start": 0, "stop": 300, "bins": [-60]}]}]
```

**Semicolons in segment name** — the name imports correctly via JSON, but
the text-editor round-trip in the UI will corrupt it. Avoid:
```json
[{"id": 1, "segments": [{"name": "rest;phase1", "start": 0, "stop": 300}]}]
```

**Bin larger than segment duration** — not an error, but produces zero bins (useless):
```json
[{"id": 1, "segments": [{"name": "task", "start": 0, "stop": 60, "bins": [120]}]}]
```

**JSON comments** — JSON does not support comments. Never include `//` or `/* */`:
```json
[{"id": 1, "segments": [{"name": "task", "start": 0, "stop": 300}]}]
```

---

## Validation Checklist

Before outputting the JSON, verify:

- [ ] Root is an array `[...]`
- [ ] Every entry has `"id"` and `"segments"`
- [ ] Every segment has `"name"` and `"start"`
- [ ] Every segment has either `"stop"` or `"duration"` (not both)
- [ ] `stop > start` (or `duration > 0`)
- [ ] Segment duration >= 1 second
- [ ] Segment names are short, lowercase, no semicolons
- [ ] Bin values (if any) are positive numbers
- [ ] Bin durations are smaller than or equal to the segment duration
- [ ] Times are in seconds (numbers) or valid time strings (MM:SS, HH:MM:SS)
