from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

import numpy as np
import pytest
import torch
import torch.nn as nn
from torchvision import models

from perception.detectors.base import BaseDetector, ThreadSafeDetector
from perception.reid.cross_camera_matcher import CrossCameraMatcher
from perception.reid.feature_extractor import PersonFeatureExtractor
from perception.schemas.detection import DetectionResult, ViolationEvent, ViolationSeverity, ViolationType
from perception.services.event_publisher import OutboxStore
from perception.storage.event_store import EventStore


def test_thread_safe_detector_serializes_concurrent_inference() -> None:
    lock_check = threading.Lock()
    in_flight = 0
    overlap_detected = False

    class _StrictSingleThreadDetector(BaseDetector):
        def load_model(self, weights_path: str, device: str = "cpu") -> None:
            pass

        def detect(
            self,
            image: np.ndarray,
            conf_threshold: float = 0.4,
            iou_threshold: float = 0.5,
        ) -> DetectionResult:
            nonlocal in_flight, overlap_detected
            with lock_check:
                in_flight += 1
                if in_flight > 1:
                    overlap_detected = True
            time.sleep(0.01)
            with lock_check:
                in_flight -= 1
            return DetectionResult(frame_id=1, timestamp=time.monotonic(), boxes=[], inference_time_ms=10.0)

    safe_detector = ThreadSafeDetector(_StrictSingleThreadDetector())
    frame = np.zeros((64, 64, 3), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(safe_detector.detect, frame) for _ in range(16)]
        results = [f.result() for f in futures]

    assert len(results) == 16
    assert overlap_detected is False


def test_event_store_and_outbox_enable_wal_and_concurrent_writes(tmp_path: Path) -> None:
    event_db = tmp_path / "events.db"
    outbox_db = tmp_path / "outbox.db"

    event_store = EventStore(db_path=event_db, snapshot_dir=tmp_path / "snapshots")
    outbox = OutboxStore(db_path=outbox_db)

    for db_file in (event_db, outbox_db):
        with sqlite3.connect(str(db_file)) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(mode).lower() == "wal"

    def _write_worker(worker_idx: int) -> int:
        for i in range(15):
            uid = str(uuid4())
            event = ViolationEvent(
                event_uuid=uid,
                track_id=worker_idx * 100 + i,
                camera_id=f"cam_{worker_idx}",
                violation_type=ViolationType.NO_HELMET,
                severity=ViolationSeverity.WARNING,
                start_time=float(i),
            )
            event_store.save_event(event)
            outbox.enqueue(uid, {"event_uuid": uid, "camera_id": f"cam_{worker_idx}"})
        return 15

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(_write_worker, range(4)))

    assert sum(counts) == 60
    assert len(event_store.query_events(limit=100)) == 60
    assert len(outbox.get_all_events()) == 60


def test_person_feature_extractor_uses_deterministic_backbone_without_random_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_resnet18 = models.resnet18

    def _deterministic_resnet18(weights=None):
        torch.manual_seed(42)
        return orig_resnet18(weights=None)

    monkeypatch.setattr(models, "resnet18", _deterministic_resnet18)

    ext1 = PersonFeatureExtractor(device="cpu")
    ext2 = PersonFeatureExtractor(device="cpu")

    assert isinstance(ext1._model.fc, nn.Identity)
    assert ext1.embedding_dim == 512

    rng = np.random.default_rng(7)
    crop = rng.integers(0, 255, size=(120, 60, 3), dtype=np.uint8)
    emb1 = ext1.extract(crop)
    emb2 = ext2.extract(crop)

    assert emb1.shape == (512,)
    assert np.isclose(np.linalg.norm(emb1), 1.0, atol=1e-5)
    assert float(np.dot(emb1, emb2)) > 0.9999


def test_sqlite_read_methods_close_connections_deterministically(tmp_path: Path) -> None:
    class _TrackingConnection(sqlite3.Connection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.was_closed = False

        def close(self) -> None:
            self.was_closed = True
            super().close()

    event_db = tmp_path / "events_read.db"
    outbox_db = tmp_path / "outbox_read.db"
    event_store = EventStore(db_path=event_db, snapshot_dir=tmp_path / "snapshots")
    outbox = OutboxStore(db_path=outbox_db)

    uid = str(uuid4())
    event_store.save_event(
        ViolationEvent(
            event_uuid=uid,
            track_id=1,
            camera_id="cam_1",
            violation_type=ViolationType.NO_HELMET,
            severity=ViolationSeverity.WARNING,
            start_time=10.0,
        )
    )
    outbox.enqueue(uid, {"event_uuid": uid})

    event_conns: list[_TrackingConnection] = []
    outbox_conns: list[_TrackingConnection] = []

    def _tracked_connect(db_path: Path, bucket: list[_TrackingConnection]) -> _TrackingConnection:
        conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False, factory=_TrackingConnection)
        conn.row_factory = sqlite3.Row
        bucket.append(conn)
        return conn

    event_store._get_connection = lambda: _tracked_connect(event_db, event_conns)  # type: ignore[method-assign]
    outbox._get_connection = lambda: _tracked_connect(outbox_db, outbox_conns)  # type: ignore[method-assign]

    assert event_store.get_event_by_id(uid) is not None
    assert len(event_store.query_events(limit=10)) == 1
    assert event_store.get_statistics()["total_violations"] == 1
    assert event_store.aggregate_by_date("2026-01-01")["date"] == "2026-01-01"
    assert len(event_conns) == 4
    assert all(c.was_closed for c in event_conns)

    assert len(outbox.get_pending(limit=10)) == 1
    assert outbox.get_event(uid) is not None
    assert len(outbox.get_all_events()) == 1
    assert outbox.get_dead_letter_events() == []
    assert len(outbox_conns) == 4
    assert all(c.was_closed for c in outbox_conns)


def test_reid_matcher_and_extractor_are_thread_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. CrossCameraMatcher thread safety under concurrent multi-camera writes/reads
    matcher = CrossCameraMatcher(match_threshold=0.99, max_gallery_size=200)
    rng = np.random.default_rng(123)
    dim = 64

    def _register_worker(cam_idx: int) -> list[str]:
        assigned: list[str] = []
        for track_idx in range(15):
            vec = rng.normal(size=dim).astype(np.float32)
            vec /= np.linalg.norm(vec)
            gid = matcher.register(track_id=track_idx, camera_id=f"cam_{cam_idx}", embedding=vec, current_time=100.0)
            assert matcher.get_global_id(track_idx, f"cam_{cam_idx}") == gid
            matcher.stats()
            assigned.append(gid)
        return assigned

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_register_worker, range(4)))

    all_gids = [gid for batch in results for gid in batch]
    assert len(all_gids) == 60
    assert len(set(all_gids)) == 60
    assert matcher.stats()["gallery_size"] == 60

    # 2. PersonFeatureExtractor serializes concurrent forward passes
    orig_resnet18 = models.resnet18
    monkeypatch.setattr(models, "resnet18", lambda weights=None: orig_resnet18(weights=None))
    extractor = PersonFeatureExtractor(device="cpu")

    state_lock = threading.Lock()
    in_flight = 0
    overlap_detected = False

    class _SpyModel(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            nonlocal in_flight, overlap_detected
            with state_lock:
                in_flight += 1
                if in_flight > 1:
                    overlap_detected = True
            time.sleep(0.01)
            with state_lock:
                in_flight -= 1
            return torch.ones((x.shape[0], extractor.embedding_dim), dtype=torch.float32)

    extractor._model = _SpyModel()
    crop = np.zeros((100, 50, 3), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=4) as pool:
        embs = list(pool.map(lambda _: extractor.extract(crop), range(12)))

    assert len(embs) == 12
    assert overlap_detected is False


def test_legacy_yolo_adapter_resolves_cuda_without_mutating_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from perception.config import DEFAULT_WEIGHTS_PATH
    from perception.detectors.legacy_yolo_adapter import LegacyYOLOv5Adapter, _resolve_torch_device

    before_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    assert _resolve_torch_device("cpu") == torch.device("cpu")

    if torch.cuda.is_available():
        assert _resolve_torch_device("cuda:0") == torch.device("cuda:0")
        assert _resolve_torch_device("cuda") == torch.device("cuda:0")
        assert _resolve_torch_device("0") == torch.device("cuda:0")

        if Path(DEFAULT_WEIGHTS_PATH).is_file():
            adapter = LegacyYOLOv5Adapter(device="cuda:0")
            adapter.load_model(str(DEFAULT_WEIGHTS_PATH), device="cuda:0")
            assert adapter.device == torch.device("cuda:0")
            assert os.environ.get("CUDA_VISIBLE_DEVICES") == before_env
            assert torch.cuda.device_count() > 0
            # Run one real forward pass on GPU to verify tensor/model device consistency
            frame = np.zeros((320, 320, 3), dtype=np.uint8)
            det = adapter.detect(frame)
            assert det.inference_time_ms >= 0.0
    else:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert _resolve_torch_device("cuda:0") == torch.device("cpu")
        assert _resolve_torch_device("0") == torch.device("cpu")


