"""Run a single Apple Silicon model experiment, in an isolated CLI process.

Usage: python tools/bench_apple_phase3.py control|sam|bio WORKDIR PHOTO_COPY
Use fresh copies and a separate WORKDIR for each set of generated graphs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyzer"))


def main():
    import argparse
    import platform

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["control", "sam", "bio"])
    parser.add_argument("workdir", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("Requires an Apple Silicon Mac")
    if (args.folder / ".kestrel").exists():
        parser.error("Use a fresh copy without analysis results")
    import cli
    from kestrel_analyzer.ml import providers
    from unittest.mock import patch

    build = providers.build_session
    paths = {"sam": ("sam_enc", "sam-encoder.onnx", "sam_enc-mlgpu-fixed"),
             "bio": ("bird_species", "bio-f32.onnx", "bio-long")}
    target, graph, cache = paths.get(args.mode, ("", "", ""))
    model = (args.workdir / graph).resolve()
    if target and not model.is_file():
        parser.error(f"Missing {model}")
    options = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
               "ModelCacheDirectory": str((args.workdir / "cache" / cache).resolve())}

    def selected(model_path, requested, kind="", config=None, vendor=None):
        if target and kind == target:
            session = build(str(model), [("CoreMLExecutionProvider", options), "CPUExecutionProvider"], kind=kind)
            if "CoreMLExecutionProvider" not in session.get_providers():
                raise RuntimeError(f"No Core ML session for {kind}")
            return session
        return build(model_path, requested, kind=kind, config=config, vendor=vendor)

    cmd = ["cli.py", str(args.folder.resolve()), "--gpu", "--wildlife-model-mode", "accurate",
           "--parallel-prefetch", "3", "--exposure-quality", "balanced"]
    with patch.object(providers, "build_session", selected), patch.object(sys, "argv", cmd):
        cli.main()


if __name__ == "__main__":
    main()
