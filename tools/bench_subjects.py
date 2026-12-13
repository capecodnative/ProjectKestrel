"""Profile FP5 on balanced, repeated CR3 sets without modifying the input folders.

Run with the Windows build environment, e.g. python tools/bench_subjects.py
test_imgs_single test_imgs_multi --repeat 3. Times are seconds. Decode runs in
parallel. Only wait contributes directly to elapsed time. Detector and SAM
subtimings are included in detector_sam. GPU samples cover the entire device.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import rawpy
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analyzer"))
from kestrel_analyzer.pipeline import AnalysisPipeline
from kestrel_analyzer.ml import speciesnet_sam_hq as sam
from kestrel_analyzer import ml
from kestrel_analyzer.ml import providers


def configure_cuda():
    """Select CUDA in this benchmark process only, before loading any sessions."""
    import onnxruntime as ort

    ep = "CUDAExecutionProvider"
    if ep not in ort.get_available_providers():
        raise SystemExit(f"CUDA provider unavailable in {ort.__file__}. Use the isolated GPU wheel directory.")
    # cuDNN loads additional engines by filename on the first convolution.
    bins = sorted((Path(ort.__file__).resolve().parents[1] / "nvidia").glob("*/bin"))
    os.environ["PATH"] = os.pathsep.join([*(str(d) for d in bins), os.environ["PATH"]])
    ort.preload_dlls(directory="")
    ml.GPU_EP = ep
    providers.GPU_GRAPH_EPS = providers.GPU_GRAPH_EPS | {ep}
    os.environ["KESTREL_TOWER_DEVICE"] = "gpu"


def placement(pipeline, cuda):
    sessions = {s.kind: s.get_providers() for s in pipeline.sn_sam.coord._sessions}
    if cuda:
        for kind in ("detector", "sam_enc", "sam_dec", "quality_v5", "bird_species", "siglip_image"):
            required = "CPUExecutionProvider" if kind == "siglip_image" else "CUDAExecutionProvider"
            if sessions.get(kind, [])[:1] != [required]:
                raise RuntimeError(f"Invalid CUDA benchmark placement for {kind}: {sessions}")
    return sessions


def prepare(folders, repeat, dst, seed):
    sources = {}
    for group, folder in enumerate(folders):
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".cr3")
        if not files:
            raise ValueError(f"No CR3 files in {folder}")
        sources.update({(group, i): p for i, p in enumerate(files)})
    rng = random.Random(seed)
    manifest = {}
    for cycle in range(repeat):
        keys = list(sources)
        rng.shuffle(keys)
        for group, i in keys:
            name = f"{len(manifest):07d}_g{group}_{i:04d}.CR3"
            shutil.copy2(sources[group, i], dst / name)
            manifest[name] = dict(group=group, source=i, cycle=cycle)
    return manifest


@contextmanager
def monitor(path):
    if not shutil.which("nvidia-smi"):
        print("nvidia-smi unavailable, skipping telemetry", file=sys.stderr)
        yield
        return
    fields = "timestamp,index,utilization.gpu,power.draw,clocks.gr,memory.used"
    with path.open("w") as stream:
        proc = subprocess.Popen(["nvidia-smi", "--query-gpu=" + fields,
                                 "--format=csv,nounits", "-lms", "250"], stdout=stream)
        try:
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
            else:
                print(f"GPU sampler stopped early ({proc.returncode})", file=sys.stderr)
            proc.wait()


class Profile(AnalysisPipeline):
    def instrument(self):
        self.sn_sam.ensure_loaded()
        for model in (self.species_clf.session, self.quality_clf.session, self.siglip_img.session):
            print([(x.name, x.shape) for x in model.get_inputs()], flush=True)
        print("SAM prompt batching:", self.sn_sam.predictor._supports_prompt_batching, flush=True)
        for obj, methods in [(self.sn_sam.detector, ("preprocess", "predict")),
                             (self.sn_sam.predictor, ("encode", "decode_boxes")),
                             (self, ("_compute_stops_numpy", "_apply_crop_numpy")),
                             (self.sn_sam, ("get_square_crop_box", "get_square_crop"))]:
            for method in methods:
                setattr(obj, method, self.wrap(obj, method))

    def wrap(self, obj, name):
        original = getattr(obj, name)

        def timed(*args, **kwargs):
            if name == "decode_boxes":
                self.row["boxes"] = len(args[2])
            start = time.perf_counter()
            result = original(*args, **kwargs)
            self.row[name] += time.perf_counter() - start
            return result

        return timed

    def record(self, entry):
        crops = json.loads(entry["crops_json"])
        self.row["kept"] = sum(int(c.get("detection_index", -1)) >= 0 for c in crops)
        self.row["error"] = int(entry["species"] == "Error")

    def _decode_image(self, image_path, raw_file):
        start = time.perf_counter()
        result = super()._decode_image(image_path, raw_file)
        result["worker_s"] = time.perf_counter() - start
        return result

    def _iter_decoded(self, *args, **kwargs):
        items = super()._iter_decoded(*args, **kwargs)
        while True:
            start = time.perf_counter()
            decoded = next(items, None)
            if decoded is None:
                return
            ready = time.perf_counter()
            self.reset_timings()
            self.row = dict(self.manifest[decoded["file_name"]], start=time.time() - (ready - start),
                            wait=ready-start, decode=decoded["worker_s"], boxes=0, kept=0,
                            error=1, preprocess=0., predict=0., encode=0., decode_boxes=0.,
                            filter_overlapping_detections=0., _compute_stops_numpy=0.,
                            _apply_crop_numpy=0., get_square_crop_box=0., get_square_crop=0.,
                            exposure=decoded.get("exposure_pipeline"))
            yield decoded
            if ml.GPU_EP == "CUDAExecutionProvider":
                placement(self, True)
            coord = self.sn_sam.coord
            self.row.update(elapsed=time.perf_counter()-start, gpu=coord.effective_use_gpu and not coord.gpu_lost,
                            candidates=self.stage_counts.get("bioclip", 0))
            for key in ("siglip_frame", "detector_sam", "bioclip", "gate_route",
                        "siglip_crop", "quality", "writes"):
                self.row[key] = self.stage_times.get(key, 0.)
            self.rows.append(self.row)
            if len(self.rows) == 1:
                self.writer = csv.DictWriter(self.stream, fieldnames=list(self.row))
                self.writer.writeheader()
            self.writer.writerow(self.row)
            self.stream.flush()
            if len(self.rows) % 10 == 0:
                print(f"{len(self.rows)}/{len(self.manifest)}", flush=True)


def group_stats(rows):
    """Skip the first frame globally to separate initial decode and GPU warmup."""
    result = {}
    for index in sorted({row["group"] for row in rows}):
        group = [row for row in rows[1:] if row["group"] == index]
        if not group:
            continue
        elapsed = [float(row["elapsed"]) for row in group]
        result[str(index)] = {
            "images": len(group),
            "mean_s": mean(elapsed),
            "median_s": median(elapsed),
            "photos_per_minute": 60 / mean(elapsed),
            "mean_wait_s": mean(float(row["wait"]) for row in group),
            "mean_detector_sam_s": mean(float(row["detector_sam"]) for row in group),
            "subjects": sum(int(row["kept"]) for row in group),
        }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefetch", type=int, default=3)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--cuda", action="store_true", help="Require native CUDA sessions except CPU-pinned SigLIP")
    args = ap.parse_args()
    if min(args.repeat, args.prefetch) < 1:
        ap.error("repeat and prefetch must be positive")
    if args.cuda:
        configure_cuda()
    base = ROOT / "analyzer" / "build"
    base.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="subjects_", dir=base))
    print(out, flush=True)
    with tempfile.TemporaryDirectory(prefix="subjects_") as work:
        p = Profile(use_gpu=True, detector_name="mdv5a")
        p.manifest = prepare(args.folders, args.repeat, Path(work), args.seed)
        p.rows = []
        p.load_models(max_bird_crops=5)
        p.instrument()
        print(placement(p, args.cuda), flush=True)
        overlap = "filter_overlapping_detections"
        with (monitor(out / "gpu.csv"), patch.object(sam, overlap, p.wrap(sam, overlap)),
              (out / "frames.csv").open("w", newline="") as p.stream):
            start = time.perf_counter()
            p.process_folder(work, callbacks={"on_image": p.record}, parallel_prefetch=args.prefetch,
                             raw_use_embedded_preview=args.preview, smart_search_enabled=True,
                             species_regions=["NA"], stop_on_gpu_loss=True)
            elapsed = time.perf_counter() - start
        artifacts = Path(work) / ".kestrel"
        with (artifacts / "kestrel_database.csv").open(encoding="utf-8-sig", newline="") as source:
            scores = {r["filename"]: {"primary": r["primary_crop_index"], "crops": json.loads(r["crops_json"])}
                      for r in csv.DictReader(source)}
        (out / "scores.json").write_text(json.dumps(scores), encoding="utf-8")
        hashes = {file.relative_to(artifacts).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                  for file in artifacts.rglob("*") if file.is_file() and file.suffix in (".csv", ".jpg", ".npy")}
        (out / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        summary = dict(images=len(p.rows), expected=len(p.manifest), seconds=elapsed,
                       libraw=rawpy.libraw_version, providers=placement(p, args.cuda),
                       errors=sum(r["error"] for r in p.rows), prefetch=args.prefetch,
                       preview=args.preview, seed=args.seed, repeat=args.repeat,
                       groups=[f.name for f in args.folders], after_warmup=group_stats(p.rows))
        print(summary)
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if len(p.rows) != len(p.manifest) or summary["errors"] or not all(r["gpu"] for r in p.rows):
            raise SystemExit("Incomplete run, analysis errors or GPU loss. Inspect frames.csv.")


if __name__ == "__main__":
    main()
