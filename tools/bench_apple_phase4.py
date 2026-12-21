"""Profile one Phase 4 candidate against the accelerated Phase 3 route on Apple Silicon."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "analyzer"
sys.path.insert(0, str(ROOT))
GRAPHS = {"quality": ("quality_v5", "quality.onnx"),
          "siglip": ("siglip_image", "siglip.onnx"),
          "detector": ("detector", "detector.onnx")}
COMBINATIONS = {"ab": ("parallel", "quality"), "ac": ("parallel", "siglip"),
                "bc": ("quality", "siglip"), "abc": ("parallel", "quality", "siglip")}
CORE = "CoreMLExecutionProvider"
CPU = "CPUExecutionProvider"


def profile(stack, sam, times, masks):
    def measure(obj, key):
        original = getattr(obj, key)

        def timed(*args, **kwargs):
            start = time.perf_counter()
            out = original(*args, **kwargs)
            times[key].append(time.perf_counter() - start)
            if key == "segment":
                start = time.perf_counter()
                masks.append([hashlib.sha256(np.packbits(m)).hexdigest() if m is not None else None
                              for m, _ in out])
                times["hash"].append(time.perf_counter() - start)
            return out

        stack.enter_context(patch.object(obj, key, timed))

    measure(sam.OnnxMDv5Detector, "preprocess")
    measure(sam.OnnxMDv5Detector, "predict")
    measure(sam.OnnxSamPredictor, "encode")
    measure(sam.OnnxSamPredictor, "decode_boxes")
    measure(sam.OnnxSamPredictor, "segment")
    measure(sam, "filter_overlapping_detections")
    measure(sam.DetectorSAMHQWrapper, "_get_prediction_inner")


def parallel_decoder(stack, sam):
    # Share one CPU ORT session. Bound simultaneous full-resolution float masks.
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=4))
    decode = sam.OnnxSamPredictor.decode_boxes

    def parallel(self, x, y, boxes, resized, original):
        if len(boxes) < 2:
            return decode(self, x, y, boxes, resized, original)
        if self._dec_session.get_providers() != [CPU]:
            raise RuntimeError("Parallel prompt trial requires the CPU decoder")
        return list(pool.map(lambda b: self.decode_box(x, y, b, resized, original), boxes))

    stack.enter_context(patch.object(sam.OnnxSamPredictor, "decode_boxes", parallel))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["control", "parallel", *GRAPHS, *COMBINATIONS])
    parser.add_argument("work", type=Path, help="External directory of Phase 3 and 4 graphs")
    parser.add_argument("folder", type=Path, help="Fresh copy of photos")
    args = parser.parse_args()
    folder, work = args.folder.resolve(), args.work.resolve()
    report = folder.with_name(folder.name + ".json")
    if (sys.platform, platform.machine()) != ("darwin", "arm64"):
        parser.error("Requires Apple Silicon")
    if not folder.is_dir() or (folder / ".kestrel").exists() or report.exists():
        parser.error("Use a fresh folder with no prior analysis or adjacent report")
    import cli
    from kestrel_analyzer.ml import providers, speciesnet_sam_hq as sam
    from kestrel_analyzer.ml.resilient_session import ResilientOnnxSession

    paths = {"bird_species": work / "fp16.onnx", "sam_enc": work / "sam-encoder.onnx"}
    modes = COMBINATIONS.get(args.mode, (args.mode,))
    for mode in modes:
        if mode in GRAPHS:
            target, filename = GRAPHS[mode]
            paths[target] = work / filename
    for path in paths.values():
        if not providers._usable(path):
            parser.error(f"Missing graph: {path}")

    build = providers.build_session
    run = ResilientOnnxSession.run
    times, masks, batches = defaultdict(list), [], []
    seen = set()

    def selected(path, requested, kind="", config=None, vendor=None):
        if kind in paths:
            options = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}
            if kind == "siglip_image":
                options["ModelCacheDirectory"] = str(work / "siglip-cache")
            session = build(str(paths[kind]), [(CORE, options), CPU], kind=kind)
            if CORE not in session.get_providers():
                raise RuntimeError(f"{kind} failed Core ML initialization")
            seen.add(kind)
            return session
        if "parallel" in modes and kind == "sam_dec":
            if requested != [CPU]:
                raise RuntimeError("Expected a CPU decoder")
            options = providers._session_options

            def tuned(ort, cfg):
                opts = options(ort, cfg)
                opts.intra_op_num_threads = 3
                return opts

            with patch.object(providers, "_session_options", tuned):
                session = build(path, requested, kind=kind, config=config, vendor=vendor)
            if session.get_session_options().intra_op_num_threads != 3:
                raise RuntimeError("Decoder thread setting failed")
            return session
        return build(path, requested, kind=kind, config=config, vendor=vendor)

    def timed_run(self, output_names, input_feed, run_options=None):
        if self.kind == "sam_dec":
            batches.append(len(input_feed["point_coords"]))
        start = time.perf_counter()
        out = run(self, output_names, input_feed, run_options)
        times[self.kind].append(time.perf_counter() - start)
        return out

    cmd = ["cli.py", str(folder), "--gpu", "--wildlife-model-mode", "accurate",
           "--parallel-prefetch", "3", "--exposure-quality", "balanced"]
    with ExitStack() as stack:
        stack.enter_context(patch.object(providers, "build_session", selected))
        stack.enter_context(patch.object(ResilientOnnxSession, "run", timed_run))
        stack.enter_context(patch.object(sys, "argv", cmd))
        if "parallel" in modes:
            parallel_decoder(stack, sam)
        profile(stack, sam, times, masks)
        cli.main()
    if seen != set(paths) or not batches:
        raise RuntimeError("Analysis did not exercise the selected models")
    report.write_text(json.dumps(dict(times={k: round(sum(v), 4) for k, v in times.items()},
                                      batches=batches, masks=masks)), encoding="utf-8")


if __name__ == "__main__":
    main()
