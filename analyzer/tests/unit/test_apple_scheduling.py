"""Exercise bounded Apple Silicon scheduling without loading any models."""
import concurrent.futures
import threading
from types import SimpleNamespace

import pytest

from kestrel_analyzer import pipeline

pytestmark = pytest.mark.unit


def test_apple_switch(monkeypatch):
    monkeypatch.setattr(pipeline, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(pipeline.platform, "machine", lambda: "arm64")
    monkeypatch.delenv("KESTREL_APPLE_PIPELINE", raising=False)
    assert pipeline._apple_pipeline_enabled()
    monkeypatch.setenv("KESTREL_APPLE_PIPELINE", "0")
    assert not pipeline._apple_pipeline_enabled()
    monkeypatch.setenv("KESTREL_APPLE_PIPELINE", "1")
    monkeypatch.setattr(pipeline.platform, "machine", lambda: "x86_64")
    assert not pipeline._apple_pipeline_enabled()


def test_out_of_order_crops_bound_pending_work():
    second = threading.Event()
    seen = []

    def crop(i):
        if i == 0:
            assert second.wait(2)
        if i == 1:
            second.set()
        return i

    def indices():
        for i in range(15):
            seen.append(i)
            yield i

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = pipeline._ordered_crops(pool, crop, indices())
        assert next(results) == 0
        assert seen == [0, 1, 2]
        assert list(results) == list(range(1, 15))


def test_pressure_shrinks_then_restores_decode_window(monkeypatch, tmp_path):
    pipe = pipeline.AnalysisPipeline(use_gpu=True)
    monkeypatch.setattr(pipeline, "_apple_pipeline_enabled", lambda: True)
    samples = iter([True, True, False, False, True, True, True, False])
    monkeypatch.setattr(pipeline, "_memory_pressure", lambda: next(samples, False))
    reached = [threading.Event() for _ in range(12)]

    def decode(path, name):
        reached[int(name)].set()
        return {"file_name": name}

    monkeypatch.setattr(pipe, "_decode_image", decode)
    names = list(map(str, range(len(reached))))
    frames = pipe._iter_decoded(names, str(tmp_path), max_workers=3)
    try:
        assert next(frames)["file_name"] == "0"
        assert reached[1].wait(2) and not reached[2].is_set()
        assert next(frames)["file_name"] == "1"
        assert reached[2].wait(2) and not reached[3].is_set()
        assert next(frames)["file_name"] == "2"
        assert reached[5].wait(2)
        assert [f["file_name"] for f in frames] == names[3:]
    finally:
        frames.close()
