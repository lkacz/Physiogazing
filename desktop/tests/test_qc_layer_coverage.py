"""Coverage for the retained QC review policy.

The app review surface intentionally keeps only no-beat, physiologic range,
and rhythm evidence. PhysioCal, robust Hampel, and derived-hemodynamic layers
are not exported from ``qc_pipeline`` and must not re-enter the review
contract. The retained ``PHYSIO_CONSISTENCY`` check is a blood-pressure
plausibility check inside the Physio Range bucket, not the removed Hemo layer.
"""

import numpy as np
import pandas as pd
import pytest

from nova_research.config import QCConfig
from nova_research.pipeline_constants import BP_CROSS_CHANNEL_TOLERANCE_MMHG
from nova_research.qc_pipeline import (
    BEAT_COUNT_INSUFFICIENT,
    DEV_NO_BEAT,
    PHYSIO_CONSISTENCY,
    PHYSIO_RANGE,
    PHYSIO_RANGE_HR,
    PHYSIO_RANGE_SBP,
    RHYTHM_DELTA_SBP,
    RHYTHM_DELTA_T,
    RHYTHM_IBI_RANGE,
    physiologic_plausibility_qc,
    rhythm_qc,
    run_qc_pipeline,
)
from nova_services.signal_model import SessionSignals, SignalSeries


def _make_signal(
    name: str,
    values,
    *,
    signal_id: str | None = None,
    source: str = "basic",
    x_time_sec=None,
) -> SignalSeries:
    values = np.asarray(values, dtype=np.float64)
    if x_time_sec is None:
        x_time_sec = np.arange(len(values), dtype=np.float64)
    return SignalSeries(
        signal_id=signal_id or f"basic:{name}",
        name=name,
        source=source,
        x_time_sec=np.asarray(x_time_sec, dtype=np.float64),
        y_original=values,
        metadata={},
    )


def _make_session(*signals: SignalSeries) -> SessionSignals:
    return SessionSignals(
        session_key="qc_policy",
        signals={sig.signal_id: sig for sig in signals},
        session_metadata=[],
        markers_df=pd.DataFrame(),
        segment_regions=[],
    )


def test_removed_qc_layers_are_not_importable():
    import nova_research.qc_pipeline as qc

    removed_names = {
        "DEV_PHYSIOCAL_ACTIVE",
        "ROBUST_HAMPEL_SBP",
        "ROBUST_HAMPEL_HR",
        "HEMO_CO_IMPLAUSIBLE",
        "HEMO_PROPAGATED",
        "layer_a_device_state",
        "layer_c_robust_local",
        "layer_e_hemodynamics",
        "_hampel_flags",
    }
    assert removed_names.isdisjoint(set(dir(qc)))


def test_run_qc_pipeline_emits_only_retained_policy_flags():
    session = _make_session(
        _make_signal("reSYS(mmHg)", np.full(80, 120.0)),
        _make_signal("reDIA(mmHg)", np.full(80, 80.0)),
        _make_signal("reMAP(mmHg)", np.full(80, 93.0)),
        _make_signal("HR AP(bpm)", np.full(80, 70.0)),
        _make_signal("IBI(ms)", np.full(80, 857.0)),
        _make_signal("PhysioCalActive(bool)", np.ones(80)),
    )
    result = run_qc_pipeline(session, QCConfig())

    assert DEV_NO_BEAT in result.flags
    assert PHYSIO_RANGE in result.flags
    assert RHYTHM_IBI_RANGE in result.flags
    assert BEAT_COUNT_INSUFFICIENT in result.flags
    for key in result.flags:
        assert not key.startswith(("ROBUST_HAMPEL", "HEMO_", "DEV_PHYSIOCAL"))


def test_intermittent_arm_cuff_does_not_count_as_an_incomplete_beat_series():
    pressure = _make_signal("reSYS(mmHg)", np.full(40, 120.0))
    cuff = _make_signal("SYS Arm(mmHg)", [120.0, 175.0, 119.0], source="arm_cuff")
    session = _make_session(pressure, cuff)

    result = run_qc_pipeline(session, QCConfig())
    assert not result.flags[BEAT_COUNT_INSUFFICIENT]
    assert not result.flags[RHYTHM_DELTA_SBP]

    pressure.structural_missing_mask = np.arange(40) < 11
    assert run_qc_pipeline(session, QCConfig()).flags[BEAT_COUNT_INSUFFICIENT]


@pytest.mark.parametrize(("name", "values", "check"), [
    ("reSYS(mmHg)", [120., 120., 120., 178., 178., 125.], RHYTHM_DELTA_SBP),
    ("IBI(ms)", [810., 810., 810., 1550., 1550., 820.], RHYTHM_DELTA_T),
])
def test_rhythm_exclusions_only_mark_adjacent_beats_in_one_acquisition_run(name, values, check):
    signal = _make_signal(name, values, x_time_sec=[0., 1., 2., 40., 41., 42.])
    result = run_qc_pipeline(_make_session(signal), QCConfig())

    assert result.flags[check]
    assert result.check_masks[signal.signal_id][check].tolist() == [False, False, False, False, True, True]
    assert result.beat_masks[signal.signal_id].tolist() == [False, False, False, False, True, True]


def test_physio_qc_flags_range_values():
    session = _make_session(
        _make_signal("reSYS(mmHg)", [120.0, 305.0, 118.0]),
        _make_signal("reDIA(mmHg)", [80.0, 82.0, 79.0]),
        _make_signal("reMAP(mmHg)", [93.0, 94.0, 92.0]),
        _make_signal("HR AP(bpm)", [70.0, 71.0, 5.0]),
    )
    flags = physiologic_plausibility_qc(session, QCConfig())

    assert flags[PHYSIO_RANGE_SBP] is True
    assert flags[PHYSIO_RANGE_HR] is True
    assert flags[PHYSIO_RANGE] is True


def test_rhythm_qc_flags_rhythm_values():
    session = _make_session(
        _make_signal("IBI(ms)", [850.0, 2600.0, 850.0]),
        _make_signal("reSYS(mmHg)", [120.0, 121.0, 190.0]),
    )
    flags = rhythm_qc(session, QCConfig())

    assert flags[RHYTHM_IBI_RANGE] is True
    assert flags[RHYTHM_DELTA_SBP] is True


def test_check_masks_are_limited_to_retained_checks():
    session = _make_session(
        _make_signal("reSYS(mmHg)", [120.0, 305.0, 118.0]),
        _make_signal("HR AP(bpm)", [70.0, 71.0, 20.0]),
        _make_signal("IBI(ms)", [850.0, 2600.0, 850.0]),
    )
    result = run_qc_pipeline(session, QCConfig())

    emitted = {
        check_name
        for signal_masks in result.check_masks.values()
        for check_name in signal_masks
    }
    assert emitted
    assert all(
        not check_name.startswith(("ROBUST_HAMPEL", "HEMO_", "DEV_PHYSIOCAL"))
        for check_name in emitted
    )


def test_no_beat_masks_cover_same_axis_beat_derived_advanced_signals():
    session = _make_session(
        _make_signal("noBeatDetected(bool)", [0.0, 1.0, 0.0]),
        _make_signal("CO(l/min)", [5.0, 5.1, 5.2], signal_id="advanced:CO(l/min)"),
        _make_signal(
            "SVR(mmHg*s/ml)",
            [1.1, 1.2, 1.3],
            signal_id="advanced:SVR(mmHg*s/ml)",
        ),
        _make_signal("BRS(ms/mmHg)", [10.0, 11.0, 12.0], signal_id="at:BRS(ms/mmHg)"),
        _make_signal("BSA(m^2)", [1.8, 1.8, 1.8], signal_id="advanced:BSA(m^2)"),
    )

    result = run_qc_pipeline(session, QCConfig())

    for signal_id in [
        "advanced:CO(l/min)",
        "advanced:SVR(mmHg*s/ml)",
        "at:BRS(ms/mmHg)",
    ]:
        assert DEV_NO_BEAT in result.check_masks[signal_id]
        np.testing.assert_array_equal(
            result.check_masks[signal_id][DEV_NO_BEAT],
            np.array([False, True, False]),
        )
        np.testing.assert_array_equal(
            result.beat_masks[signal_id],
            np.array([False, True, False]),
        )
    assert "advanced:BSA(m^2)" not in result.check_masks
    assert "advanced:BSA(m^2)" not in result.beat_masks


def test_no_beat_masks_reach_the_finapres_offset_timing_row():
    """The device row and the IBI/HR row are ~13 ms apart by design.

    Cross-source propagation must survive that offset, so the alignment gate
    may not demand exact time-axis equality.
    """
    t = np.arange(3, dtype=np.float64)
    session = _make_session(
        _make_signal("noBeatDetected(bool)", [0.0, 1.0, 0.0], x_time_sec=t),
        _make_signal(
            "IBI(ms)",
            [850.0, 851.0, 852.0],
            signal_id="advanced:IBI(ms)",
            source="advanced",
            x_time_sec=t + 0.013,
        ),
    )

    result = run_qc_pipeline(session, QCConfig())

    np.testing.assert_array_equal(
        result.check_masks["advanced:IBI(ms)"][DEV_NO_BEAT],
        np.array([False, True, False]),
    )


def test_no_beat_masks_do_not_cross_a_misaligned_beat_index(caplog):
    """Equal length alone must not license element-wise device propagation."""
    t = np.arange(4, dtype=np.float64)
    session = _make_session(
        _make_signal("noBeatDetected(bool)", [0.0, 1.0, 0.0, 0.0], x_time_sec=t),
        _make_signal(
            "IBI_EKG(ms)",
            [850.0, 851.0, 852.0, 853.0],
            signal_id="derived:IBI_EKG(ms)",
            source="derived",
            x_time_sec=t + 2.5,
        ),
    )

    with caplog.at_level("WARNING"):
        result = run_qc_pipeline(session, QCConfig())

    assert DEV_NO_BEAT not in result.check_masks.get("derived:IBI_EKG(ms)", {})
    assert not np.any(
        result.beat_masks.get("derived:IBI_EKG(ms)", np.zeros(4, dtype=bool))
    )
    assert "noBeatDetected mask not propagated" in caplog.text


def test_qc_pipeline_reads_the_bp_tolerance_from_pipeline_constants():
    """The tolerance may not be re-spelled as a literal in qc_pipeline.

    ``BP_CROSS_CHANNEL_TOLERANCE_MMHG`` currently equals 1.0, so a behavioral
    test alone cannot see a hardcoded ``1``. The methods emitter renders the
    constant, so the drift would only surface in published text.
    """
    import inspect
    import re

    import nova_research.qc_pipeline as qc

    source = inspect.getsource(qc)
    assert re.search(r"\bmap_v \+ 1\b", source) is None
    assert re.search(r"\bsbp(_v)? \+ 1\b", source) is None
    # One import plus two comparisons at each of the three check sites.
    assert source.count("BP_CROSS_CHANNEL_TOLERANCE_MMHG") >= 7


@pytest.mark.parametrize(
    "dbp_offset,expected_flagged",
    [(-0.1, False), (0.1, True)],
)
def test_bp_consistency_toggles_at_the_declared_cross_channel_tolerance(
    dbp_offset: float, expected_flagged: bool,
):
    """The DBP <= MAP <= SBP fence must track ``pipeline_constants``.

    The methods emitter renders this number, so a hardcoded literal here would
    let the published QC description diverge from the applied exclusions.
    """
    dbp = 93.0 + BP_CROSS_CHANNEL_TOLERANCE_MMHG + dbp_offset
    session = _make_session(
        _make_signal("reSYS(mmHg)", np.full(3, 140.0)),
        _make_signal("reDIA(mmHg)", np.full(3, dbp)),
        _make_signal("reMAP(mmHg)", np.full(3, 93.0)),
    )

    flags = physiologic_plausibility_qc(session, QCConfig())
    result = run_qc_pipeline(session, QCConfig())

    assert flags[PHYSIO_CONSISTENCY] is expected_flagged
    for signal_id in ("basic:reSYS(mmHg)", "basic:reDIA(mmHg)", "basic:reMAP(mmHg)"):
        has_check = PHYSIO_CONSISTENCY in result.check_masks.get(signal_id, {})
        assert has_check is expected_flagged, signal_id
        assert bool(
            np.any(result.beat_masks.get(signal_id, np.zeros(3, dtype=bool)))
        ) is expected_flagged, signal_id
