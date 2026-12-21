"""Tests for nova_research.signal_registry — categories, descriptors, profiles, lookups."""

from __future__ import annotations

import pytest

from nova_research.signal_registry import (
    SignalCategory,
    SignalDescriptor,
    get_alias_map,
    get_all_file_type_detectors,
    get_all_file_type_keywords,
    get_all_marker_source_tags,
    get_all_profiles,
    get_all_sparse_source_tags,
    get_all_timestamp_patterns,
    get_data_file_type_to_source_tag,
    get_default_detection_settings,
    get_descriptor_by_column,
    get_descriptor_by_column_or_alias,
    get_descriptors_by_category,
    get_file_type_detection_order,
    get_known_signals_by_source,
    get_physio_ranges,
    get_protected_aliases,
    get_qc_checks_for_signal,
    get_category_for_signal,
    get_time_column,
    is_signal_beat_derived,
    find_signals_by_qc_check,
)


class TestSignalCategory:
    def test_has_core_categories(self):
        assert hasattr(SignalCategory, "BP_SYSTOLIC")
        assert hasattr(SignalCategory, "IBI")
        assert hasattr(SignalCategory, "ECG_RAW")
        assert hasattr(SignalCategory, "ACCELEROMETRY")
        assert hasattr(SignalCategory, "GYROSCOPY")
        assert hasattr(SignalCategory, "DEVICE_FLAG")

    def test_categories_are_unique(self):
        values = [c.value for c in SignalCategory]
        assert len(values) == len(set(values))


class TestSignalDescriptor:
    def test_frozen(self):
        d = SignalDescriptor(column_name="X", canonical_alias="x", category=SignalCategory.OTHER)
        with pytest.raises(AttributeError):
            d.column_name = "Y"

    def test_defaults(self):
        d = SignalDescriptor(column_name="X", canonical_alias="x", category=SignalCategory.OTHER)
        assert d.unit == ""
        assert d.physio_range is None
        assert d.detection_defaults is None
        assert d.qc_checks == ()
        assert d.is_beat_derived is True


class TestFinapresRegistration:
    """Verify the Finapres source is registered with correct data."""

    def test_finapres_profile_registered(self):
        profiles = get_all_profiles()
        assert "finapres_nova" in profiles

    def test_alias_map_populated(self):
        m = get_alias_map()
        assert m["reSYS(mmHg)"] == "sbp"
        assert m["IBI(ms)"] == "ibi"
        assert m["CO(l/min)"] == "co"
        assert len(m) >= 30

    def test_protected_aliases(self):
        p = get_protected_aliases()
        assert "sbp" in p
        assert "ibi" in p

    def test_known_signals_by_source(self):
        kss = get_known_signals_by_source()
        assert "basic" in kss
        assert "advanced" in kss
        assert "at" in kss
        assert "SYS Arm(mmHg)" in kss["arm_cuff"]
        assert "IBI(ms)" in kss["basic"]

    def test_default_detection_settings(self):
        dds = get_default_detection_settings()
        assert "IBI(ms)" in dds
        assert dds["IBI(ms)"]["method"] == "hampel"
        assert "reSYS(mmHg)" in dds
        assert dds["reSYS(mmHg)"]["method"] == "mad"
        assert len(dds) == 10

    def test_physio_ranges(self):
        pr = get_physio_ranges()
        assert pr["reSYS(mmHg)"] == (50.0, 300.0)
        assert pr["IBI(ms)"] == (300.0, 2000.0)
        assert len(pr) == 7

    def test_file_type_detectors(self):
        d = get_all_file_type_detectors()
        assert "basic_nova" in d
        assert d["basic_nova"]("Basic Nova.csv") is True
        assert d["basic_nova"]("Advanced.csv") is False

    def test_file_type_detection_order(self):
        order = get_file_type_detection_order()
        # region_markers must come before markers
        assert order.index("region_markers") < order.index("markers")

    def test_data_source_tags(self):
        dt = get_data_file_type_to_source_tag()
        assert dt == {
            "basic_nova": "basic",
            "advanced_hemo": "advanced",
            "at_derived": "at",
            "arm_cuff": "arm_cuff",
            "analog_in": "analog_in",
        }

    def test_marker_source_tags(self):
        mt = get_all_marker_source_tags()
        assert mt == {"markers", "region_markers"}

    def test_sparse_source_tags(self):
        st = get_all_sparse_source_tags()
        assert st == {"at"}

    def test_time_column(self):
        assert get_time_column() == "Time(sec)"
        assert get_time_column("finapres_nova") == "Time(sec)"
        assert get_time_column("nonexistent") == "Time(sec)"  # fallback

    def test_timestamp_patterns(self):
        patterns = get_all_timestamp_patterns()
        assert len(patterns) >= 1

    def test_file_type_keywords(self):
        kw = get_all_file_type_keywords()
        assert kw["Basic Nova"] == "basic"
        assert kw["AT"] == "at"


class TestDescriptorLookups:
    def test_by_column(self):
        d = get_descriptor_by_column("reSYS(mmHg)")
        assert d is not None
        assert d.category == SignalCategory.BP_SYSTOLIC
        assert d.canonical_alias == "sbp"

    def test_by_column_missing(self):
        assert get_descriptor_by_column("nonexistent") is None

    def test_by_column_or_alias(self):
        d = get_descriptor_by_column_or_alias("sbp")
        assert d is not None
        assert d.column_name == "reSYS(mmHg)"

    def test_by_category(self):
        descs = get_descriptors_by_category(SignalCategory.BP_SYSTOLIC)
        names = {d.column_name for d in descs}
        assert "reSYS(mmHg)" in names
        assert "fiSYS(mmHg)" in names

    def test_category_for_signal(self):
        assert get_category_for_signal("IBI(ms)") == SignalCategory.IBI
        assert get_category_for_signal("nonexistent") is None

    def test_beat_derived(self):
        assert is_signal_beat_derived("reSYS(mmHg)") is True
        assert is_signal_beat_derived("BSA(m^2)") is False
        assert is_signal_beat_derived("unknown") is True  # default

    def test_qc_checks_for_signal(self):
        checks = get_qc_checks_for_signal("reSYS(mmHg)")
        assert "PHYSIO_RANGE_SBP" in checks
        assert "RHYTHM_DELTA_SBP" in checks
        assert "ROBUST_HAMPEL_SBP" not in checks
        assert get_qc_checks_for_signal("nonexistent") == ()

    def test_find_signals_by_qc_check(self):
        descs = find_signals_by_qc_check("RHYTHM_IBI_RANGE")
        assert any(d.column_name == "IBI(ms)" for d in descs)
