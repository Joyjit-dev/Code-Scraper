import json

import pytest

from ytframe_ocr.store import DiffTextStore, StoreConfig


def make_store(tmp_path, **kwargs):
    return DiffTextStore(StoreConfig(path=tmp_path / "out.txt", **kwargs))


def test_consecutive_identical_text_is_written_once(tmp_path):
    with make_store(tmp_path) as store:
        assert store.offer("Hello there", timestamp="00:00:01").written
        assert not store.offer("Hello there", timestamp="00:00:03").written
        assert store.offer("Something else", timestamp="00:00:05").written
        result = store.offer("Something else", timestamp="00:00:07")
        assert not result.written
        assert result.reason == "duplicate"
    assert (tmp_path / "out.txt").read_text().splitlines() == [
        "[00:00:01] Hello there",
        "[00:00:05] Something else",
    ]


def test_similarity_one_requires_exact_match(tmp_path):
    with make_store(tmp_path, similarity=1.0) as store:
        assert store.offer("live score 1-0", timestamp="t1").written
        assert store.offer("live score 1-0", timestamp="t2").written is False
        assert store.offer("live score 1-O", timestamp="t3").written


def test_dedupe_window_can_span_more_than_one_entry(tmp_path):
    with make_store(tmp_path, compare_window=2) as store:
        assert store.offer("A text", timestamp="t1").written
        assert store.offer("B text", timestamp="t2").written
        assert store.offer("A text", timestamp="t3").written is False


def test_min_chars(tmp_path):
    with make_store(tmp_path, min_chars=4) as store:
        assert store.offer("hi", timestamp="t1").written is False
        assert store.offer("gold", timestamp="t2").written is True


def test_plain_and_jsonl_formats(tmp_path):
    cfg = StoreConfig(path=tmp_path / "plain.txt", fmt="plain")
    with DiffTextStore(cfg) as store:
        store.offer("first line", timestamp="t1")
        store.offer("second line", timestamp="t2")
    assert (tmp_path / "plain.txt").read_text().splitlines() == ["first line", "second line"]

    cfg = StoreConfig(path=tmp_path / "log.jsonl", fmt="jsonl")
    with DiffTextStore(cfg) as store:
        store.offer("json text", timestamp="00:01:00", confidence=0.77, media_time=60.0)
    entry = json.loads((tmp_path / "log.jsonl").read_text().strip())
    assert entry["text"] == "json text"
    assert entry["time"] == "00:01:00"
    assert entry["confidence"] == 0.77
    assert entry["media_time"] == 60.0


def test_resumes_without_repeating_last_line(tmp_path):
    path = tmp_path / "resume.txt"
    with DiffTextStore(StoreConfig(path=path)) as store:
        store.offer("still on screen", timestamp="00:00:10")
    with DiffTextStore(StoreConfig(path=path)) as store:
        assert store.offer("still on screen", timestamp="00:00:12").written is False
        assert store.offer("new caption", timestamp="00:00:14").written
    assert path.read_text().splitlines() == [
        "[00:00:10] still on screen",
        "[00:00:14] new caption",
    ]


def test_invalid_config_rejected(tmp_path):
    with pytest.raises(ValueError):
        StoreConfig(path=tmp_path / "x.txt", fmt="yaml")
    with pytest.raises(ValueError):
        StoreConfig(path=tmp_path / "x.txt", compare_window=0)
    with pytest.raises(ValueError):
        StoreConfig(path=tmp_path / "x.txt", similarity=0)
    with pytest.raises(ValueError):
        StoreConfig(path=tmp_path / "x.txt", similarity=1.5)
