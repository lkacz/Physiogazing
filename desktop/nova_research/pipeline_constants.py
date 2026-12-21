"""
Single source of truth for numeric constants used in both processing
code and the auto-generated methods text.

Every constant here is imported by the processing pipeline (qc_pipeline,
tier1_pipeline, segment_stats) AND by the methods emitter.  Changing a
value here changes it everywhere, making it impossible for the methods
text to diverge from what the code actually does.

If you add a new constant, import it in both the processing module and
the emitter.  The config-field coverage test will catch any omission.
"""

# ── Physiologic bounds (hardcoded, not user-configurable) ───────────

IBI_MIN_MS: float = 300.0
"""Minimum physiologically plausible IBI (ms).  300 ms = 200 bpm."""

IBI_MAX_MS: float = 2000.0
"""Maximum physiologically plausible IBI (ms).  2000 ms = 30 bpm."""

CO_MIN_LPM: float = 1.0
"""Minimum plausible cardiac output (L/min)."""

CO_MAX_LPM: float = 20.0
"""Maximum plausible cardiac output (L/min)."""

SVR_MIN: float = 0.2
"""Minimum plausible SVR (mmHg·s/ml)."""

SVR_MAX: float = 10.0
"""Maximum plausible SVR (mmHg·s/ml)."""

BP_CROSS_CHANNEL_TOLERANCE_MMHG: float = 1.0
"""Tolerance for DBP ≤ MAP ≤ SBP cross-channel consistency check."""

# ── Beat annotation parameters ──────────────────────────────────────

ECTOPIC_ROLLING_WINDOW: int = 11
"""Maximum rolling-median window size for ectopic detection (beats)."""

ECTOPIC_MIN_PERIODS: int = 3
"""Minimum data points required for the rolling median to produce a value."""

RESP_SUSPECT_THRESHOLD: float = 0.30
"""Fractional deviation from local median breath interval to flag
a breath as suspect (S).  0.30 = 30%."""

# ── PPG detection constants ─────────────────────────────────────────

PPG_DICROTIC_NOTCH_SEC: float = 0.200
"""Minimum inter-peak interval (s) below which peaks are considered
dicrotic-notch artifacts and merged."""

PPG_POLARITY_FACTOR: float = 1.5
"""If negative peaks outnumber positive peaks by this factor, the
PPG signal is considered inverted."""


# ── Spectral analysis ───────────────────────────────────────────────

WELCH_NPERSEG: int = 512
"""Welch segment length after resampling.

At 4 Hz this is 128 seconds.  The 1996 ESC/NASPE Task Force recommends
at least 512 (preferably 1024) points for a five-minute non-parametric HRV
spectrum.  Shorter eligible records clamp this value to the available sample
count and preserve the configured overlap fraction.
"""

WELCH_NOVERLAP: int = 256
"""Welch overlap in samples (50% of :data:`WELCH_NPERSEG`)."""

FS_RESAMPLE_HZ: float = 4.0
"""Resampling frequency for spectral analysis (Hz)."""

SPECTRAL_MIN_COVERAGE_PCT: float = 80.0
"""Minimum estimated native-time observation coverage for resampling.

Spectral estimates below this coverage are ineligible rather than being
manufactured primarily by interpolation.
"""

SPECTRAL_MAX_INTERPOLATION_GAP_SEC: float = 5.0
"""Largest native-time outage (s) that spectral interpolation may bridge."""

PRV_ENTROPY_MIN_INTERVALS: int = 250
"""Minimum contiguous retained IBI intervals for ApEn and SampEn.

Yentes et al. (Ann Biomed Eng 2013;41:349-365) found strong parameter- and
length-sensitivity for ApEn/SampEn at N <= 200 and recommended N > 200.  A
250-interval gate is used as a conservative, auditable operational minimum
for the fixed ``m=2`` / SD-scaled tolerance estimators.
"""

PRV_VLF_BAND_HZ: tuple[float, float] = (0.0, 0.04)
"""Short-recording PRV VLF integration band (Hz).

The Task Force short-recording table defines VLF as frequencies below
0.04 Hz; the often-copied 0.003--0.04 Hz range is its *24-hour* definition.
VLF from records of five minutes or less remains explicitly caveated as a
dubious measure and must not be given a physiological interpretation.
"""

BPV_VLF_BAND_HZ: tuple[float, float] = (0.01, 0.04)
"""Default short-term beat-to-beat BPV VLF band (Hz).

This Finometer/Finapres-oriented operational default follows the analysis
band used by Maestri et al. (Physiol Meas 2005;26:1125-1136).  BPV bands are
not universally standardized and remain explicit function parameters.
"""

LF_BAND_HZ: tuple[float, float] = (0.04, 0.15)
"""Default low-frequency band (Hz)."""

HF_BAND_HZ: tuple[float, float] = (0.15, 0.40)
"""Default short-recording PRV high-frequency band (Hz)."""

BPV_HF_BAND_HZ: tuple[float, float] = (0.15, 0.45)
"""Default short-term beat-to-beat BPV high-frequency band (Hz).

Together with :data:`BPV_VLF_BAND_HZ` and :data:`LF_BAND_HZ`, this is the
Finometer/Finapres analysis-band convention evaluated by Maestri et al.
(Physiol Meas 2005;26:1125-1136).  It is deliberately separate from the
0.15--0.40 Hz HRV band convention that Physiogazing adapts for PRV.
"""

FREQ_MIN_DURATION_SEC: float = 120.0
"""Legacy direct-function minimum duration (s) for spectral analysis.

The segment service forwards ``SegmentConfig.min_freq_duration_sec`` instead;
its current default is 300 s. This constant remains for direct API defaults
and backward compatibility, not as a universal scientific threshold.
"""

FREQ_CAUTION_DURATION_SEC: float = 300.0
"""Short-record caution boundary (s).

Eligible records below this duration receive a caution when the configured
minimum permits them. Five-minute stationary recordings align with the 1996
Task Force short-term HRV recommendation; this does not establish a universal
minimum for every BPV/PRV protocol.
"""

# ── DFA scaling exponents ───────────────────────────────────────────

DFA_ALPHA1_MIN: int = 4
"""Short-term DFA scale lower bound (beats)."""

DFA_ALPHA1_MAX: int = 16
"""Short-term DFA scale upper bound (beats)."""

DFA_ALPHA2_MIN: int = 16
"""Long-term DFA scale lower bound (beats)."""

DFA_ALPHA2_MAX: int = 64
"""Long-term DFA scale upper bound (beats)."""
