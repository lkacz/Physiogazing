"""Format-agnostic intermediate representation for imported recordings."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class MarkerEvent:
    """One timestamped event/annotation."""
    time_sec: float
    duration_sec: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        try:
            self.time_sec = float(self.time_sec)
            self.duration_sec = float(self.duration_sec)
        except (TypeError, ValueError) as exc:
            raise ValueError("Marker times and durations must be numeric") from exc
        if not np.isfinite(self.time_sec):
            raise ValueError("Marker time_sec must be finite")
        if not np.isfinite(self.duration_sec) or self.duration_sec < 0.0:
            raise ValueError("Marker duration_sec must be finite and non-negative")
        self.label = str(self.label)


@dataclass
class ParsedChannel:
    """One signal channel extracted from any file format.

    Exactly one of ``timestamps`` or ``sampling_rate`` must be provided.
    """
    name: str
    unit: str = ""
    samples: np.ndarray = field(default_factory=lambda: np.array([]))
    timestamps: np.ndarray | None = None
    sampling_rate: float | None = None

    def __post_init__(self) -> None:
        self.name = str(self.name).strip()
        self.unit = str(self.unit).strip()
        if not self.name:
            raise ValueError("ParsedChannel name must not be empty")

        raw_samples = np.asarray(self.samples)
        if raw_samples.ndim != 1:
            raise ValueError(
                f"ParsedChannel '{self.name}': samples must be one-dimensional; "
                f"got shape {raw_samples.shape}"
            )
        if raw_samples.dtype.kind not in "biuf":
            raise ValueError(
                f"ParsedChannel '{self.name}': samples must be real numeric values"
            )
        self.samples = raw_samples.astype(np.float64, copy=False)
        if np.isinf(self.samples).any():
            raise ValueError(
                f"ParsedChannel '{self.name}': samples contain infinite values; "
                "represent missing/corrupt samples as NaN"
            )

        has_ts = self.timestamps is not None
        has_sr = self.sampling_rate is not None
        if not has_ts and not has_sr:
            raise ValueError(
                f"ParsedChannel '{self.name}': must provide either "
                f"timestamps or sampling_rate"
            )
        if has_ts and has_sr:
            raise ValueError(
                f"ParsedChannel '{self.name}': provide timestamps OR "
                f"sampling_rate, not both"
            )
        if has_ts:
            raw_timestamps = np.asarray(self.timestamps)
            if raw_timestamps.ndim != 1 or raw_timestamps.dtype.kind not in "biuf":
                raise ValueError(
                    f"ParsedChannel '{self.name}': timestamps must be a "
                    "one-dimensional real numeric array"
                )
            self.timestamps = raw_timestamps.astype(np.float64, copy=False)
            if len(self.timestamps) != len(self.samples):
                raise ValueError(
                    f"ParsedChannel '{self.name}': timestamps length "
                    f"({len(self.timestamps)}) != samples length "
                    f"({len(self.samples)})"
                )
            if not np.isfinite(self.timestamps).all():
                raise ValueError(
                    f"ParsedChannel '{self.name}': timestamps must all be finite"
                )
        else:
            try:
                self.sampling_rate = float(self.sampling_rate)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"ParsedChannel '{self.name}': sampling_rate must be numeric"
                ) from exc
            if not np.isfinite(self.sampling_rate) or self.sampling_rate <= 0.0:
                raise ValueError(
                    f"ParsedChannel '{self.name}': sampling_rate must be finite "
                    "and greater than zero"
                )


@dataclass
class ParsedRecording:
    """Format-agnostic intermediate representation of an imported file."""
    channels: list[ParsedChannel] = field(default_factory=list)
    markers: list[MarkerEvent] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    source_format: str = ""
    file_paths: list[str] = field(default_factory=list)
    import_warnings: list[str] = field(default_factory=list)
    import_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    source_hashes: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the cross-format contract and expose retained missingness.

        NaN samples are deliberately permitted: they represent source rows that
        existed but could not yield a finite measurement.  They must remain in
        the time geometry until a downstream, explicitly documented missing-data
        policy handles them.
        """

        self.file_paths = [str(path) for path in self.file_paths]
        self.import_warnings = [str(message) for message in self.import_warnings]
        for channel in self.channels:
            missing_count = int(np.isnan(channel.samples).sum())
            if missing_count <= 0:
                continue
            message = (
                f"Channel {channel.name!r} preserves {missing_count} source "
                "sample(s) as NaN; downstream missing-data handling is required."
            )
            if message not in self.import_warnings:
                self.import_warnings.append(message)
            if not any(
                diag.get("code") == "source_samples_preserved_as_nan"
                and diag.get("channel") == channel.name
                for diag in self.import_diagnostics
            ):
                self.import_diagnostics.append(
                    {
                        "severity": "warning",
                        "code": "source_samples_preserved_as_nan",
                        "message": message,
                        "channel": channel.name,
                        "count": missing_count,
                    }
                )
