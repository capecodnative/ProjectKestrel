"""Apple Silicon session policy, tested without loading hardware or model weights."""
from types import SimpleNamespace

import pytest

from kestrel_analyzer.ml import providers as p

pytestmark = pytest.mark.unit
CORE = "CoreMLExecutionProvider"
CPU = "CPUExecutionProvider"
MAC = [CORE, CPU]


@pytest.fixture
def calls(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setattr(p, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(p.platform, "machine", lambda: "arm64")
    for key in ("ORT_PLACEMENT_DIAG", "COREML_CPU_QUALITY", "COREML_CACHE_DIR"):
        monkeypatch.delenv("KESTREL_" + key, raising=False)
    captured = []

    def create(path, sess_options, providers):
        captured.append(providers)
        return SimpleNamespace(get_providers=lambda: [p._ep_name(ep) for ep in providers])

    monkeypatch.setattr(ort, "InferenceSession", create)
    p.clear()
    yield captured
    p.clear()


def test_default_coreml_builds_once_and_records_providers(calls):
    p.build_session("test.onnx", MAC, kind="quality_v5")
    assert calls == [MAC]
    assert p.placement_summary()[0]["actual"] == MAC
    assert p.placement_summary()[0]["nodes"] == {}


def test_explicit_probe_still_records_counts(calls, monkeypatch):
    monkeypatch.setenv("KESTREL_ORT_PLACEMENT_DIAG", "1")
    monkeypatch.setattr(p, "_probe_placement", lambda *a: {CORE: 3})
    p.build_session("test.onnx", MAC, kind="detector")
    assert p.placement_summary()[0]["nodes"] == {CORE: 3}


def test_other_platforms_keep_existing_probes(calls, monkeypatch):
    assert p._needs_probe(["DmlExecutionProvider", CPU])
    monkeypatch.setattr(p.platform, "machine", lambda: "x86_64")
    assert p._needs_probe(MAC)
    monkeypatch.setenv("KESTREL_COREML_CPU_QUALITY", "1")
    monkeypatch.setattr(p, "_probe_placement", lambda *a: {CORE: 1})
    p.build_session("test.onnx", MAC, kind="quality_v5")
    assert calls == [MAC]


def test_quality_override_only_changes_quality(calls, monkeypatch):
    monkeypatch.setenv("KESTREL_COREML_CPU_QUALITY", "1")
    for kind in ("quality_v5", "detector"):
        p.build_session("test.onnx", MAC, kind=kind)
    p.build_session("test.onnx", [CPU], kind="detector")
    assert calls == [[CPU], MAC, [CPU]]


def test_cache_keys_follow_model_and_external_data(calls, monkeypatch, tmp_path):
    model = tmp_path / "mdv5a.onnx"
    model.write_bytes(b"first")
    monkeypatch.setenv("KESTREL_COREML_CACHE_DIR", str(tmp_path / "cache"))

    def folder():
        p.build_session(str(model), MAC, kind="detector")
        return calls[-1][0][1]["ModelCacheDirectory"]

    first = folder()
    assert first == folder()
    weights = tmp_path / "mdv5a.onnx.data"
    weights.write_bytes(b"1")
    second = folder()
    weights.write_bytes(b"2")
    third = folder()
    model.write_bytes(b"other")
    assert len({first, second, third, folder()}) == 4
    assert p.placement_summary()[-1]["requested"] == MAC


def test_retry_uncached_on_cache_failure(calls, monkeypatch, tmp_path):
    model = tmp_path / "test.onnx"
    model.write_bytes(b"test")
    monkeypatch.setenv("KESTREL_COREML_CACHE_DIR", str(tmp_path))
    real = p._build_ort_session

    def fail_cache(ort, path, providers, *args):
        if providers != MAC:
            raise RuntimeError("cache error")
        return real(ort, path, providers, *args)

    monkeypatch.setattr(p, "_build_ort_session", fail_cache)
    p.build_session(str(model), MAC, kind="detector")
    assert calls == [MAC]


def test_default_cache_follows_home_and_can_be_disabled(calls, monkeypatch, tmp_path):
    monkeypatch.setattr(p.Path, "home", lambda: tmp_path)
    model = tmp_path / "test.onnx"
    model.write_bytes(b"test")
    p.build_session(str(model), MAC, kind="detector")
    cache = p.Path(calls[-1][0][1]["ModelCacheDirectory"])
    assert cache.is_dir()
    assert cache.parent == tmp_path / "Library" / "Caches" / "org.ProjectKestrel" / "CoreML"
    monkeypatch.setenv("KESTREL_COREML_CACHE_DIR", "")
    p.build_session(str(model), MAC, kind="detector")
    assert calls[-1] == MAC
