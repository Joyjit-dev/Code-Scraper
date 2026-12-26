"""Pipeline behaviour without ffmpeg or a real OCR model: reconnects, stopping,
and failure reporting are exercised with fakes."""

from __future__ import annotations

import datetime as _dt

import numpy as np
import pytest

import ytframe_ocr.pipeline as pipeline
from ytframe_ocr.ocr.base import OcrLine
from ytframe_ocr.reader import Frame, StreamStalled
from ytframe_ocr.source import SourceError, StreamSource


class FakeEngine:
    name = "fake"

    def __init__(self, texts):
        self._texts = list(texts)

    def read(self, image):
        text = self._texts.pop(0) if self._texts else ""
        return [OcrLine(text, 0.9)] if text else []


def make_frame(index: int, second: int) -> Frame:
    return Frame(
        index=index,
        media_time=float(index),
        wall_time=_dt.datetime(2026, 1, 1, 12, 0, second),
        image=np.zeros((4, 4, 3), dtype=np.uint8),
    )


def live_source() -> StreamSource:
    return StreamSource(
        media_url="http://example.test/live.m3u8",
        title="live",
        page_url="http://example.test/live",
        is_live=True,
    )


def install_reader(monkeypatch, batches):
    """Fake FrameReader that yields one batch of frames per instance."""
    created = {"count": 0}

    class FakeReader:
        def __init__(self, source, opts):
            self.returncode = 0
            self._frames = batches[min(created["count"], len(batches) - 1)]
            created["count"] += 1

        def __iter__(self):
            return iter(self._frames)

        def stderr_tail(self):
            return ""

        def close(self):
            pass

    monkeypatch.setattr(pipeline, "FrameReader", FakeReader)
    return created


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(pipeline.time, "sleep", lambda seconds: None)


def test_transient_resolve_failure_is_retried_and_dedupe_survives_reconnect(
    tmp_path, monkeypatch
):
    calls = {"resolve": 0, "readers": 0}

    def fake_resolve(target, **kwargs):
        calls["resolve"] += 1
        if calls["resolve"] == 2:
            raise SourceError("HTTP 503")
        return live_source()

    created = install_reader(
        monkeypatch,
        [[make_frame(0, 0), make_frame(1, 2)], [make_frame(2, 4)]],
    )
    monkeypatch.setattr(pipeline, "resolve_source", fake_resolve)
    monkeypatch.setattr(
        pipeline,
        "create_engine",
        lambda name, lang=None: FakeEngine(
            ["BREAKING NEWS", "BREAKING NEWS", "MARKETS CLOSE HIGHER"]
        ),
    )

    cfg = pipeline.PipelineConfig(
        target="http://example.test/live",
        output=tmp_path / "out.txt",
        max_frames=3,
        reconnect_delay=0,
        max_reconnects=5,
    )
    stats = pipeline.run(cfg)

    assert calls["resolve"] == 3  # ok, failed; retried; ok
    assert created["count"] == 2
    assert stats.frames == 3
    assert stats.entries == 2
    assert stats.duplicates == 1
    assert (tmp_path / "out.txt").read_text().splitlines() == [
        "[12:00:00] BREAKING NEWS",
        "[12:00:04] MARKETS CLOSE HIGHER",
    ]


def test_gives_up_after_max_reconnects(tmp_path, monkeypatch):
    calls = {"resolve": 0}

    def fake_resolve(target, **kwargs):
        calls["resolve"] += 1
        if calls["resolve"] == 1:
            return live_source()
        raise SourceError("gone")

    install_reader(monkeypatch, [[make_frame(0, 0)]])
    monkeypatch.setattr(pipeline, "resolve_source", fake_resolve)
    monkeypatch.setattr(pipeline, "create_engine", lambda name, lang=None: FakeEngine(["once"]))

    stats = pipeline.run(
        pipeline.PipelineConfig(
            target="http://example.test/live",
            output=tmp_path / "out.txt",
            max_reconnects=1,
            reconnect_delay=0,
        )
    )
    assert calls["resolve"] == 2
    assert stats.frames == 1


def test_stalled_stream_reconnects_without_an_ffmpeg_error(tmp_path, monkeypatch, caplog):
    class StallingReader:
        def __init__(self, source, opts):
            self.returncode = -15  # killed after the stall

        def __iter__(self):
            raise StreamStalled("no frame for 45s")

        def stderr_tail(self):
            return ""

        def close(self):
            pass

    monkeypatch.setattr(pipeline, "FrameReader", StallingReader)
    monkeypatch.setattr(pipeline, "resolve_source", lambda *a, **k: live_source())
    monkeypatch.setattr(pipeline, "create_engine", lambda name, lang=None: FakeEngine([]))

    caplog.set_level("ERROR", logger="ytframe_ocr")
    stats = pipeline.run(
        pipeline.PipelineConfig(
            target="http://example.test/live",
            output=tmp_path / "out.txt",
            max_reconnects=2,
            reconnect_delay=0,
        )
    )
    assert stats.frames == 0
    assert "ffmpeg stopped" not in caplog.text  # a stall is expected, not an error


def test_video_read_failure_is_reported_and_does_not_reconnect(
    tmp_path, monkeypatch, caplog
):
    calls = {"resolve": 0}

    class FailingReader:
        def __init__(self, source, opts):
            self.returncode = 1

        def __iter__(self):
            return iter(())

        def stderr_tail(self):
            return "HTTP error 403 Forbidden"

        def close(self):
            pass

    def fake_resolve(target, **kwargs):
        calls["resolve"] += 1
        return StreamSource(media_url="/tmp/x.mp4", title="x", local=True)

    monkeypatch.setattr(pipeline, "FrameReader", FailingReader)
    monkeypatch.setattr(pipeline, "resolve_source", fake_resolve)
    monkeypatch.setattr(pipeline, "create_engine", lambda name, lang=None: FakeEngine([]))

    caplog.set_level("ERROR", logger="ytframe_ocr")
    stats = pipeline.run(
        pipeline.PipelineConfig(target="/tmp/x.mp4", output=tmp_path / "out.txt")
    )
    assert calls["resolve"] == 1
    assert stats.frames == 0
    assert "403 Forbidden" in caplog.text
