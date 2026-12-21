"""Exercise the synthetic preview through the native importer and analysis services."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from nova_desktop.finapres_session import load_finapres_session
from nova_desktop.preview_demo import create_demo
from nova_services.finapres_means import finapres_mean_rows
from nova_services.finapres_processing import is_finapres_measurement, process_finapres_signal
from nova_services.io_service import get_ingest_diagnostics
from nova_services.segment_source import SegmentSourceConfig, resolve_source_segments


class PreviewDemoTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "synthetic recording"
        self.paths = create_demo(self.folder)

    def test_native_folder_and_file_import(self):
        for source in (self.folder, self.paths):
            with self.subTest(source=source):
                session = load_finapres_session(source)
                self.assertEqual(session.metadata["participant_id"], "SYNTHETIC")
                self.assertEqual(set(session.metadata["source_files"]),
                                 {"basic", "advanced", "markers", "region_markers"})
                self.assertFalse(session.metadata["skipped_files"])
                self.assertFalse(get_ingest_diagnostics(session.metadata))
                self.assertEqual(len(session.markers_df), 12)
                self.assertEqual(sum(is_finapres_measurement(s) for s in session.signals.values()), 8)
                ibi = session.signals["basic:IBI(ms)"]
                np.testing.assert_allclose(np.diff(ibi.x_time_sec) * 1000, ibi.y_original[1:])
                self.assertGreaterEqual(ibi.x_time_sec[-1], 360)

    def test_default_processing_and_segment_means(self):
        session = load_finapres_session(self.paths)
        segments = resolve_source_segments(SegmentSourceConfig(source_type="nova_region_markers"), session)
        self.assertEqual([(s.name, s.start_sec, s.stop_sec) for s in segments], [
            ("Baseline", 0, 90), ("Paced breathing", 90, 180),
            ("Challenge", 180, 270), ("Recovery", 270, 360),
        ])
        pressure = "basic:reSYS(mmHg)"
        rate = "basic:HR AP(bpm)"
        for key in (pressure, rate):
            session.signals[key] = process_finapres_signal(session.signals[key])
        rows = {(row["block"], row["signal_id"]): row
                for row in finapres_mean_rows(session, [pressure, rate], segments)}
        self.assertEqual(rows["Baseline", pressure]["n_filled"], 1)
        self.assertEqual(rows["Paced breathing", pressure]["n_excluded"], 0)
        self.assertEqual(rows["Challenge", pressure]["n_excluded"], 9)
        self.assertEqual(rows["Challenge", pressure]["n_used_device_flagged"], 6)
        self.assertGreater(rows["Challenge", rate]["mean"], rows["Baseline", rate]["mean"] + 10)
        self.assertEqual(rows["Recovery", rate]["n_filled"], 1)

    def test_reopening_preserves_sources_and_rejects_conflicts(self):
        files = [Path(p) for p in self.paths]
        self.assertEqual(set(files), set(self.folder.iterdir()))
        original = [path.read_bytes() for path in files]
        self.assertEqual(create_demo(self.folder), self.paths)
        self.assertEqual([path.read_bytes() for path in files], original)
        for data in original:
            self.assertNotIn(str(self.folder).encode(), data)
        files[0].unlink()
        files[-1].write_text("local edits", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            create_demo(self.folder)
        self.assertFalse(files[0].exists())
        self.assertEqual(files[-1].read_text(encoding="utf-8"), "local edits")
