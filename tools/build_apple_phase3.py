"""Prepare experimental graphs outside the shipped models folder for bench_apple_phase3.py."""
import argparse
from pathlib import Path

import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path, help="New directory, separate from app models and prior caches")
    parser.add_argument("--bio", action="store_true", help="Also convert BioCLIP (requires onnx and several GiB)")
    args = parser.parse_args()
    models = Path(__file__).resolve().parents[1] / "analyzer" / "models"
    if args.workdir.resolve().is_relative_to(models.resolve()):
        parser.error("Keep trial models outside the bundled models directory")
    args.workdir.mkdir(parents=True, exist_ok=False)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.add_free_dimension_override_by_name("batch", 1)
    opts.optimized_model_filepath = str(args.workdir / "sam-encoder.onnx")
    ort.InferenceSession(str(models / "speciesnet/sam_hq_vit_tiny_encoder.onnx"), opts,
                         providers=["CPUExecutionProvider"])
    if args.bio:
        from ep_probe import make_variant
        make_variant(str(models / "bioclip/bioclip2_image_int8.onnx"), str(args.workdir / "bio-f32.onnx"), "sf32")


if __name__ == "__main__":
    main()
