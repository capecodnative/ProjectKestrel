"""Isolated Apple Silicon BioCLIP benchmarks. Use a new workdir for each model revision."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyzer"))


def prepare(work, mode):
    import onnx
    from onnx import helper, numpy_helper
    from ep_probe import _dce, _to_f16

    model = onnx.load(work / "bio-f32.onnx")
    weights = {w.name: w for w in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type != "Gemm":
            continue
        if any(a.name == "transB" for a in node.attribute):
            raise ValueError("Expected untransposed Gemm weights")
        weight = weights.pop(node.input[1])
        # Core ML can retain these as binary weights instead of inline MIL literals.
        weight.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(weight).T.copy(), weight.name))
        node.attribute.append(helper.make_attribute("transB", 1))
    if mode == "fp16":
        _to_f16(model)
        _dce(model)
    path = work / (mode + ".onnx")
    if path.exists():
        raise FileExistsError(path)
    onnx.save(model, path)
    onnx.checker.check_model(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["control", "cpu8", "trans", "fp16"])
    parser.add_argument("work", type=Path)
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.folder is None:
        if args.mode not in ("trans", "fp16"):
            parser.error("Supply a fresh photo folder")
        return prepare(work, args.mode)
    if (args.folder / ".kestrel").exists():
        parser.error("Use a fresh photo folder")
    import cli
    from kestrel_analyzer.ml import providers

    build = providers.build_session
    options = providers._session_options

    def selected(model_path, requested, kind="", config=None, vendor=None):
        if kind != "bird_species" or args.mode == "control":
            return build(model_path, requested, kind=kind, config=config, vendor=vendor)
        if args.mode == "cpu8":
            def tuned(ort, config):
                so = options(ort, config)
                so.intra_op_num_threads = 8
                return so
            with patch.object(providers, "_session_options", tuned):
                session = build(model_path, requested, kind=kind, config=config, vendor=vendor)
            assert session.get_session_options().intra_op_num_threads == 8
            return session
        opts = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
                "ModelCacheDirectory": str(work / "cache" / args.mode)}
        path = work / (args.mode + ".onnx")
        session = build(str(path), [("CoreMLExecutionProvider", opts), "CPUExecutionProvider"], kind=kind)
        if "CoreMLExecutionProvider" not in session.get_providers():
            raise RuntimeError("Core ML unavailable")
        return session

    cmd = ["cli.py", str(args.folder.resolve()), "--gpu", "--wildlife-model-mode", "accurate",
           "--parallel-prefetch", "3", "--exposure-quality", "balanced"]
    with patch.object(providers, "build_session", selected), patch.object(sys, "argv", cmd):
        cli.main()


if __name__ == "__main__":
    main()
