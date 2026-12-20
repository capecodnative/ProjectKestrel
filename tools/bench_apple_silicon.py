"""Profile one all-RAW folder on Apple Silicon, using a fresh process for each mode.

Run with the macOS dependencies from the repo root, e.g.
python tools/bench_apple_silicon.py test_imgs_single /tmp/r6-cpu --mode cpu
python tools/bench_apple_silicon.py test_imgs_single /tmp/r6-coreml --mode coreml

Use new output directories. The "single" mode disables the redundant placement
probe for this process only. Original files are copied and never analyzed in place.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import resource
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import onnxruntime
import rawpy

from bench_subjects import Profile, placement, sam


@contextmanager
def device_samples(path):
    """Device-wide Apple GPU activity, including other applications. No sudo needed."""
    stop = threading.Event()

    def sample():
        with path.open("w") as stream:
            print("time,device_utilization_pct", file=stream)
            while not stop.is_set():
                info = subprocess.run(["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d", "1"],
                                      capture_output=True, text=True, check=False)
                value = re.search(r'"Device Utilization %"=(\d+)', info.stdout)
                if value:
                    print(time.time(), value[1], sep=",", file=stream, flush=True)
                stop.wait(0.5)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("cpu", "coreml", "single"), required=True)
    parser.add_argument("--expect", type=int)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("Use an arm64 Python on macOS")
    files = sorted(p for p in args.folder.iterdir() if p.is_file() and p.suffix.lower() == ".cr3")
    if not files or (args.expect is not None and len(files) != args.expect):
        parser.error(f"Found {len(files)} CR3 files, expected {args.expect or 'at least one'}")
    gpu = args.mode != "cpu"
    os.environ["KESTREL_ORT_PLACEMENT_DIAG"] = "0" if args.mode == "single" else "1"
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="kestrel_raw_") as work:
        manifest = {}
        for f in files:
            target = Path(work) / f.name
            shutil.copyfile(f, target)
            manifest[f.name] = {"filename": f.name, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        start = time.perf_counter()
        p = Profile(use_gpu=gpu, detector_name="mdv5a")
        p.manifest = manifest
        p.rows = []
        p.load_models(max_bird_crops=10)
        p.instrument()
        ready = time.perf_counter()
        overlap = "filter_overlapping_detections"
        with (device_samples(out / "device.csv"),
              patch.object(sam, overlap, p.wrap(sam, overlap)),
              (out / "frames.csv").open("w", newline="") as p.stream):
            p.process_folder(work, callbacks={"on_image": p.record}, parallel_prefetch=3,
                             raw_use_embedded_preview=False, exposure_quality="balanced",
                             max_bird_crops=10, smart_search_enabled=True,
                             species_regions=["NA"], stop_on_gpu_loss=True)
        end = time.perf_counter()
        shutil.copyfile(Path(work) / ".kestrel/kestrel_database.csv", out / "scores.csv")
        sessions = placement(p, False)
        if gpu and "CoreMLExecutionProvider" not in sessions.get("detector", []):
            raise RuntimeError(f"Core ML detector unavailable: {sessions}")
        if (len(p.rows) != len(files) or {r["filename"] for r in p.rows} != set(manifest)
                or any(r["error"] or r["exposure"] != "numpy_linear_v2" or r["gpu"] != gpu for r in p.rows)):
            raise RuntimeError("Incomplete run, preview fallback, analysis error or device change. Check frames.csv.")
        warm = p.rows[1:]
        summary = dict(mode=args.mode, count=len(files), macos=platform.mac_ver()[0],
                       python=platform.python_version(), ort=onnxruntime.__version__, libraw=rawpy.libraw_version,
                       providers=sessions, load_s=ready-start, processing_s=end-ready,
                       peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       first_s=p.rows[0]["elapsed"])
        if warm:
            keys = ("elapsed", "wait", "decode", "preprocess", "predict", "encode", "decode_boxes",
                    "detector_sam", "bioclip", "quality", "siglip_frame", "siglip_crop", "writes")
            summary["warm_mean_s"] = {k: statistics.mean(r[k] for r in warm) for k in keys}
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(summary)


if __name__ == "__main__":
    main()
