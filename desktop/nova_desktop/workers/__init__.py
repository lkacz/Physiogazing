"""
nova_desktop.workers — Background QThread workers for long-running tasks.
"""

from nova_desktop.workers.base_worker import BaseWorker
from nova_desktop.workers.detection_worker import (
    SignalSeriesDetectionWorker,
    NativeSessionDetectionWorker,
)
from nova_desktop.workers.preprocess_worker import PreprocessWorker
from nova_desktop.workers.segment_worker import SegmentWorker
from nova_desktop.workers.study_batch_prefetch_worker import (
    StudyBatchPrefetchPayload,
    StudyBatchPrefetchWorker,
)
from nova_desktop.workers.export_worker import ExportWorker
from nova_desktop.workers.qc_worker import QCWorker
from nova_desktop.workers.tier1_worker import Tier1Worker

__all__ = [
    "BaseWorker",
    "SignalSeriesDetectionWorker",
    "NativeSessionDetectionWorker",
    "PreprocessWorker",
    "SegmentWorker",
    "StudyBatchPrefetchPayload",
    "StudyBatchPrefetchWorker",
    "ExportWorker",
    "QCWorker",
    "Tier1Worker",
]
