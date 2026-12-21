"""Generate a small, entirely invented NOVA session for the desktop viewer.

Run ``python -B -m nova_desktop.preview_demo PATH`` and open PATH as a folder.
These traces illustrate editing and quality review. They are not measurements
or a model of human physiology.
"""

from __future__ import annotations

import argparse
import csv
import io
from math import exp, sin, tau
from pathlib import Path
from random import Random


_PHASES = ("Baseline", "Paced breathing", "Challenge", "Recovery")
_PHASE_SECONDS = 90
# The folder scanner uses a shared timestamp to group the four CSV members.
_STAMP = "2000-01-01_12.00.00"


def _session_tables():
    basic = [("Time(sec)", "reSYS(mmHg)", "reDIA(mmHg)", "reMAP(mmHg)",
              "IBI(ms)", "HR AP(bpm)", "PhysioCalActive(bool)")]
    advanced = [("Time(sec)", "SV(ml)", "CO(l/min)", "SVR(mmHg*s/ml)")]
    regions = [("Time(sec)", "Label")]
    events = [("Time(sec)", "Label")]
    for i, phase in enumerate(_PHASES):
        regions.append((i * _PHASE_SECONDS, f"{phase} start"))
        regions.append(((i + 1) * _PHASE_SECONDS, f"{phase} end"))

    # Generate a single irregular clock shared by the pressure and timing
    # channels. Keep integer milliseconds so the IBI always matches the clock.
    rng = Random(23)
    elapsed_ms = 0
    interval_ms = 860
    previous = -1.0
    # Include the first beat past the last half-open analysis interval.
    while previous < len(_PHASES) * _PHASE_SECONDS:
        t = elapsed_ms / 1000
        paced = 90 <= t < 180
        effort = (1 - exp(-max(0, t - 180) / 9)) * exp(-max(0, t - 270) / 23)
        breath = sin(tau * t / (10 if paced else 4.5))
        drift = sin(tau * t / 32) + 0.6 * sin(tau * t / 51)
        hr = 60000 / interval_ms
        systolic = (117 + 19 * effort + 3 * drift
                    + (8 if paced else 2) * breath + rng.uniform(-1.9, 1.9))
        diastolic = 73 + 9 * effort + 2 * drift + 1.6 * breath + rng.uniform(-1.2, 1.2)
        mean = (systolic + 2 * diastolic) / 3
        volume = 76 + 8 * effort - 4 * breath + rng.uniform(-2.1, 2.1)
        output = volume * hr / 1000

        # Corrupt only the measured channel so the other traces can be used
        # for comparison during review. A longer run exceeds the default fill.
        if previous < 48 <= t:
            systolic += 51
            events.append((t, "Single pressure spike"))
        if 210 <= t < 216:
            systolic -= 44
            if previous < 210:
                events.append((t, "Pressure artifact"))
        calibration = 238 <= t < 242
        if calibration and previous < 238:
            events.append((t, "Calibration flag"))

        basic.append((t, round(systolic, 2), round(diastolic, 2), round(mean, 2),
                      interval_ms, round(hr, 2), int(calibration)))
        advanced.append((t, round(volume, 2), round(output, 3), round(mean * 0.06 / output, 3)))
        next_rate = 70 + 22 * effort + (8 if paced else 3) * breath + drift + rng.uniform(-1, 1)
        interval_ms = round(60000 / next_rate)
        if previous < 305 <= t:
            interval_ms -= 250
            events.append(((elapsed_ms + interval_ms) / 1000, "Short interval"))
        previous = t
        elapsed_ms += interval_ms

    return {
        "Basic Nova": basic,
        "Advanced Hemodynamics": advanced,
        "RegionMarkers": regions,
        "Markers": events,
    }


def _csv_bytes(rows) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter=";", lineterminator="\n")
    writer.writerow(("Patient", "Measurement", "MeasurementStart"))
    writer.writerow(("SYNTHETIC", "Synthetic demo", "2000-01-01 12:00:00"))
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def create_demo(output_directory: str | Path) -> list[str]:
    """Create a repeatable recording and return paths for FinapresWindow.load_paths."""
    root = Path(output_directory)
    root.mkdir(exist_ok=True, parents=True)
    files = {
        root / f"Synthetic {member} {_STAMP}.csv": _csv_bytes(rows)
        for member, rows in _session_tables().items()
    }
    # Reopening the demo must preserve any existing workspace's source hashes.
    # Check all conflicts before writing and never replace a file or link.
    missing = []
    for path, data in files.items():
        if path.is_symlink():
            raise FileExistsError(f"Choose another demo directory. {path.name} is a link.")
        if not path.exists():
            missing.append(path)
        elif not path.is_file() or path.stat().st_size != len(data) or path.read_bytes() != data:
            raise FileExistsError(f"Choose another demo directory. {path.name} already exists.")
    for path in missing:
        with path.open("xb") as stream:
            stream.write(files[path])
    return [str(path) for path in files]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an offline synthetic session for review.")
    parser.add_argument("directory", type=Path, help="Destination folder for four synthetic CSV files")
    args = parser.parse_args()
    try:
        create_demo(args.directory)
    except OSError as exc:
        parser.error(str(exc))
    print(f"Open the synthetic session folder in the desktop viewer: {args.directory}")


if __name__ == "__main__":
    main()
