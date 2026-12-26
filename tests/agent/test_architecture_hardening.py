from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import inspect
from pathlib import Path
import queue
from typing import Any

from cryptography.fernet import Fernet
import pytest

from agent.api import camera_management as camera_management_api
from agent.bootstrap import build_service_container
from agent.contracts.camera_management import CvNodeCreateRequest, ManagedCameraCreateRequest
from agent.contracts.chat import ChatRequest, ToolDecision, ToolResult
from agent.core.config import Settings
from agent.db.base import Database
from agent.infra import InfraContainer, InMemoryCacheAdapter, KeyBuilder, RedisPubSubBroadcastAdapter
from agent.infra.cache import InMemoryThrottleAdapter
from agent.infra.distributed_lock import InMemoryDistributedLockAdapter
from agent.infra.messaging import DirectEventStreamAdapter, InMemoryBroadcastAdapter
from agent.llm.deepseek_adapter import DeepSeekChatModel
from agent.llm.factory import create_chat_model
from agent.llm.fake_adapter import FakeChatModel
from agent.llm.protocol import StreamingChatModelPort
from agent.services.camera_management import CameraManagementService
from agent.services.chat_service import ChatService
from agent.services.knowledge_service import KnowledgeService
from agent.services.learning_service import LearningService


class _TrackingDatabase(Database):
    """Database wrapper counting concurrently open sessions."""

    def __init__(self, url: str) -> None:
        super().__init__(url)
        self.active_sessions = 0
        self.total_sessions = 0

    @contextmanager
    def session(self):
        self.active_sessions += 1
        self.total_sessions += 1
        try:
            with super().session() as sess:
                yield sess
        finally:
            self.active_sessions -= 1


def test_chat_service_releases_db_session_during_llm_calls() -> None:
    db = _TrackingDatabase("sqlite+pysqlite:///:memory:")
    db.create_schema()

    observed_sessions_in_decide: list[int] = []
    observed_sessions_in_respond: list[int] = []

    class _SessionAssertingModel(FakeChatModel):
        def decide(
            self,
            question: str,
            previous_results: Sequence[ToolResult],
            memory_context: str = "",
            tool_catalog: Sequence[dict[str, str]] = (),
            request_time_context: str = "",
        ) -> ToolDecision | None:
            observed_sessions_in_decide.append(db.active_sessions)
            return super().decide(question, previous_results, memory_context, tool_catalog, request_time_context)

        def respond(
            self,
            question: str,
            results: Sequence[ToolResult],
            memory_context: str = "",
            tool_catalog: Sequence[dict[str, str]] = (),
            capability_status: dict[str, Any] | None = None,
            response_locale: str = "zh-CN",
            request_time_context: str = "",
        ) -> str:
            observed_sessions_in_respond.append(db.active_sessions)
            return super().respond(
                question,
                results,
                memory_context,
                tool_catalog,
                capability_status,
                response_locale,
                request_time_context,
            )

    service = ChatService(database=db, model=_SessionAssertingModel(), memory_enabled=True)
    resp = service.answer(ChatRequest(question="统计违规数量", conversation_id="conv-short-tx"))

    assert not resp.degraded
    assert observed_sessions_in_decide and all(count == 0 for count in observed_sessions_in_decide)
    assert observed_sessions_in_respond == [0]
    assert db.active_sessions == 0
    assert db.total_sessions >= 3  # load memory + tool query + persist memory


def test_redis_pubsub_broadcaster_shares_single_connection_across_async_subscribers() -> None:
    class _FakePubSub:
        def __init__(self, bus: queue.Queue[str]) -> None:
            self._bus = bus
            self.subscribed: list[str] = []
            self.closed = False

        def subscribe(self, channel: str) -> None:
            self.subscribed.append(channel)

        def get_message(self, ignore_subscribe_messages: bool = True, timeout: float = 0.2) -> dict[str, Any] | None:
            try:
                data = self._bus.get(timeout=timeout)
                return {"type": "message", "data": data}
            except queue.Empty:
                return None

        def unsubscribe(self, channel: str) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    class _FakeRedis:
        def __init__(self) -> None:
            self.pubsub_calls = 0
            self._bus: queue.Queue[str] = queue.Queue()

        def pubsub(self) -> _FakePubSub:
            self.pubsub_calls += 1
            return _FakePubSub(self._bus)

        def publish(self, channel: str, data: str) -> int:
            self._bus.put(data)
            return 1

    fake_redis = _FakeRedis()
    broadcaster = RedisPubSubBroadcastAdapter(fake_redis, KeyBuilder("test"), "events")

    async def _run() -> list[dict[str, Any]]:
        iters = [broadcaster.subscribe_async() for _ in range(3)]
        tasks = [asyncio.create_task(anext(it)) for it in iters]
        await asyncio.sleep(0.05)
        broadcaster.publish("violation_event", {"id": "ev-1"})
        received = await asyncio.wait_for(asyncio.gather(*tasks), timeout=2.0)
        for it in iters:
            await it.aclose()
        return list(received)

    try:
        items = asyncio.run(_run())
        assert fake_redis.pubsub_calls == 1
        assert len(items) == 3
        assert all(item["event_type"] == "violation_event" and item["data"]["id"] == "ev-1" for item in items)
    finally:
        broadcaster.shutdown()


def test_camera_management_router_no_private_decrypt_and_async_preview_works() -> None:
    source = inspect.getsource(camera_management_api)
    assert "_decrypt" not in source

    db = Database("sqlite+pysqlite:///:memory:")
    db.create_schema()
    key = Fernet.generate_key().decode()
    service = CameraManagementService(database=db, encryption_key=key)
    service.create_node(
        CvNodeCreateRequest(
            node_id="node-1",
            display_name="Node 1",
            control_url="http://127.0.0.1:8100",
            control_token="secret-node-token-1234567890",
        )
    )
    service.create_camera(
        ManagedCameraCreateRequest(
            camera_id="cam-1",
            display_name="Cam 1",
            node_id="node-1",
            source_type="rtsp",
            source_uri="rtsp://user:pass@127.0.0.1/stream",
        )
    )

    captured_headers: dict[str, str] = {}

    class _FakeStreamResp:
        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self):
            yield b"--frame\r\n"
            yield b"jpeg-bytes"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args) -> None:
            return None

    class _FakeAsyncClient:
        is_closed = False

        def stream(self, method: str, url: str, *, headers: dict[str, str], timeout: Any) -> _FakeStreamResp:
            assert method == "GET"
            assert timeout is None
            captured_headers.update(headers)
            assert url == "http://127.0.0.1:8100/control/v1/sessions/cam-1/preview.mjpeg"
            return _FakeStreamResp()

        async def aclose(self) -> None:
            self.is_closed = True

    service._async_client = _FakeAsyncClient()  # type: ignore[assignment]

    async def _collect_preview() -> list[bytes]:
        stream = await service.open_camera_preview_stream("cam-1")
        return [chunk async for chunk in stream]

    chunks = asyncio.run(_collect_preview())
    assert chunks == [b"--frame\r\n", b"jpeg-bytes"]
    assert captured_headers["Authorization"] == "Bearer secret-node-token-1234567890"
    asyncio.run(service.aclose())
    assert service._async_client is None


def test_streaming_chat_model_emits_deltas_and_guards_unsupported_standards() -> None:
    db = Database("sqlite+pysqlite:///:memory:")
    db.create_schema()

    class _StreamingStub(FakeChatModel, StreamingChatModelPort):
        def __init__(self, chunks: list[str]) -> None:
            self._chunks = chunks

        def decide(self, *args: Any, **kwargs: Any) -> ToolDecision | None:
            return None

        def respond_stream(self, *args: Any, **kwargs: Any) -> Iterator[str]:
            yield from self._chunks

    # 1. Valid streaming answer
    svc_ok = ChatService(database=db, model=_StreamingStub(["现场", "暂无", "异常。"]), memory_enabled=False)

    async def _collect(svc: ChatService, q: str):
        events = []
        async for ev in svc.answer_stream(ChatRequest(question=q)):
            events.append(ev)
        return events

    events_ok = asyncio.run(_collect(svc_ok, "现场情况如何？"))
    deltas = [ev.delta for ev in events_ok if ev.stage == "delta"]
    assert deltas == ["现场", "暂无", "异常。"]
    completed_ok = [ev for ev in events_ok if ev.stage == "completed"][-1]
    assert completed_ok.response is not None
    assert completed_ok.response.answer == "现场暂无异常。"
    assert not completed_ok.response.degraded

    # 2. Hallucinated standard reference still caught by standards_guard
    svc_guarded = ChatService(
        database=db,
        model=_StreamingStub(["依据 ", "GB 50000-2099", " 规定必须整改。"]),
        memory_enabled=False,
    )
    events_guarded = asyncio.run(_collect(svc_guarded, "安全帽规范是什么？"))
    completed_guarded = [ev for ev in events_guarded if ev.stage == "completed"][-1]
    assert completed_guarded.response is not None
    assert completed_guarded.response.degraded is True
    assert completed_guarded.response.error_code == "UNSUPPORTED_STANDARD_REFERENCE"


def test_openai_compatible_provider_and_optional_reasoning_effort() -> None:
    settings = Settings(
        database_url="sqlite+pysqlite:///:memory:",
        internal_perception_token="test",
        llm_provider="openai_compatible",
        llm_model="gpt-next",
        llm_base_url="https://api.example.com/v1",
        llm_api_key="sk-test",
        auto_create_schema=True,
    )
    settings.validate_for_runtime()
    model = create_chat_model(settings)
    assert isinstance(model, DeepSeekChatModel)
    assert isinstance(model, StreamingChatModelPort)
    assert getattr(model._client, "reasoning_effort", None) is None

    settings_with_effort = Settings(
        database_url="sqlite+pysqlite:///:memory:",
        internal_perception_token="test",
        llm_provider="deepseek",
        llm_model="deepseek-chat",
        llm_api_key="sk-test",
        llm_reasoning_effort="low",
        auto_create_schema=True,
    )
    model_effort = create_chat_model(settings_with_effort)
    assert isinstance(model_effort, DeepSeekChatModel)
    assert getattr(model_effort._client, "reasoning_effort", None) == "low"


def test_learning_service_uses_cache_port_without_private_dict(tmp_path: Path) -> None:
    db = Database("sqlite+pysqlite:///:memory:")
    db.create_schema()
    cache = InMemoryCacheAdapter(default_ttl_seconds=60)
    knowledge = KnowledgeService(
        database=db,
        retriever=None,
        document_directory=str(tmp_path / "docs"),
        inbox_directory=str(tmp_path / "inbox"),
        max_upload_bytes=1024 * 1024,
        allowed_extensions=".md",
        chunk_size=500,
        chunk_overlap=50,
        top_k_max=4,
    )
    learning = LearningService(
        database=db,
        knowledge=knowledge,
        model=FakeChatModel(),
        report_directory=str(tmp_path / "reports"),
        public_base_url="http://127.0.0.1:5173",
        cache=cache,
    )
    assert not hasattr(learning, "_insights_cache")
    first = learning.weekly_insights()
    second = learning.weekly_insights()
    assert first["generated_at_utc"] == second["generated_at_utc"]


def test_background_workers_flag_skips_stream_consumer_startup() -> None:
    db = Database("sqlite+pysqlite:///:memory:")
    db.create_schema()
    started: list[bool] = []

    class _SpyEventStream(DirectEventStreamAdapter):
        def start_consumer(self, handler):
            started.append(True)
            super().start_consumer(handler)

    infra = InfraContainer(
        cache=InMemoryCacheAdapter(),
        throttle=InMemoryThrottleAdapter(),
        lock_service=InMemoryDistributedLockAdapter(),
        event_stream=_SpyEventStream(),
        broadcaster=InMemoryBroadcastAdapter(),
    )
    settings = Settings(
        database_url="sqlite+pysqlite:///:memory:",
        internal_perception_token="test",
        llm_provider="fake",
        auto_create_schema=True,
        stream_async_enabled=True,
        enable_background_workers=False,
    )
    build_service_container(settings, db, infra=infra)
    assert started == []


def test_sse_async_stream_survives_keepalive_timeout_and_delivers_events() -> None:
    import threading
    import time
    from fastapi.testclient import TestClient
    from agent.main import create_app

    settings = Settings(
        database_url="sqlite+pysqlite:///:memory:",
        internal_perception_token="test-token",
        llm_provider="fake",
        auto_create_schema=True,
        sse_keepalive_seconds=0.05,
    )
    app = create_app(settings)

    def _delayed_publish() -> None:
        time.sleep(0.14)
        app.state.broadcaster.publish("violation_event", {"event_uuid": "ev-after-keepalive"})

    with TestClient(app) as client:
        pub = threading.Thread(target=_delayed_publish, daemon=True)
        pub.start()
        with client.stream("GET", "/api/v1/safety/events/stream?max_events=2") as response:
            assert response.status_code == 200
            lines = [line for line in response.iter_lines() if line]
        pub.join(timeout=2.0)

    assert any(line.startswith(":") for line in lines), f"Expected keepalive comment, got: {lines}"
    assert any("ev-after-keepalive" in line for line in lines), f"Stream died after keepalive timeout: {lines}"


def test_redis_pubsub_broadcaster_reconnects_after_transient_error() -> None:
    import json

    class _FlakyPubSub:
        def __init__(self, bus: queue.Queue[str], *, fail_on_read: bool) -> None:
            self._bus = bus
            self._fail_on_read = fail_on_read
            self.closed = False

        def subscribe(self, channel: str) -> None:
            pass

        def get_message(self, ignore_subscribe_messages: bool = True, timeout: float = 0.2) -> dict[str, Any] | None:
            if self._fail_on_read:
                self._fail_on_read = False
                raise ConnectionError("simulated redis restart")
            try:
                data = self._bus.get(timeout=min(timeout, 0.05))
                return {"type": "message", "data": data}
            except queue.Empty:
                return None

        def unsubscribe(self, channel: str) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    class _RecoveringRedis:
        def __init__(self) -> None:
            self.pubsub_calls = 0
            self._bus: queue.Queue[str] = queue.Queue()

        def pubsub(self) -> _FlakyPubSub:
            self.pubsub_calls += 1
            return _FlakyPubSub(self._bus, fail_on_read=(self.pubsub_calls == 1))

        def publish(self, channel: str, data: str) -> int:
            self._bus.put(data)
            return 1

    fake_redis = _RecoveringRedis()
    broadcaster = RedisPubSubBroadcastAdapter(
        fake_redis,
        KeyBuilder("test"),
        "events",
        reconnect_base_delay=0.02,
        reconnect_max_delay=0.05,
    )

    async def _run() -> dict[str, Any]:
        it = broadcaster.subscribe_async()
        next_task = asyncio.create_task(anext(it))
        # Wait for initial connection failure and automatic reconnect
        for _ in range(50):
            if fake_redis.pubsub_calls >= 2 and broadcaster._listener_active:
                break
            await asyncio.sleep(0.02)
        assert fake_redis.pubsub_calls >= 2
        assert broadcaster._listener_active is True
        # Simulate cross-worker Redis publish directly into Redis bus (not local fallback)
        fake_redis._bus.put(json.dumps({"event_type": "violation_event", "data": {"id": "ev-after-reconnect"}}))
        received = await asyncio.wait_for(next_task, timeout=2.0)
        await it.aclose()
        return received

    try:
        item = asyncio.run(_run())
        assert item["event_type"] == "violation_event"
        assert item["data"]["id"] == "ev-after-reconnect"
    finally:
        broadcaster.shutdown()


