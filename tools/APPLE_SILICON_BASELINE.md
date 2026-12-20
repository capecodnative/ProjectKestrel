# Apple Silicon baseline for Project Kestrel

Measured on December 20, 2026 from `a19590a` on `fixR3-and-performance`, before analyzer changes. The MacBook Pro has an M5 Max with 18 CPU cores, 40 GPU cores and 48 GB of unified memory. macOS 26.6, arm64 Python 3.12, ONNX Runtime 1.28.0, rawpy 0.27.0 and LibRaw 0.22.1.

## Packaged app

Each run used a new process and fresh copies of the same 29 EOS R6 Mark III CR3 files from `test_imgs_single`. SHA-256 checks verified identical inputs and unchanged originals. All 87 results used full RAW decoding, including both repaired images. The multi-subject set was downloading separately. Background activity and cache order can affect these single measurements.

| Mode in run order | Analysis time | Photos/min | Process time | Peak RSS |
|---|---:|---:|---:|---:|
| CPU | 37.5 s | 46.4 | 37.85 s | 7.38 GiB |
| Stock Core ML | 38.3 s | 45.4 | 38.70 s | 7.05 GiB |
| Core ML with placement diagnostics off | 32.0 s | 54.4 | 32.38 s | 6.62 GiB |

Analysis time includes model setup. Process time includes executable startup and shutdown. The app used the accurate mdv5a detector, three RAW prefetch workers, balanced exposure and the default limit of ten crops per class. The third run set `KESTREL_ORT_PLACEMENT_DIAG=0` for that process only. Both Core ML runs produced byte-identical database CSVs. Diagnostic session creation is a candidate for Phase 1. Confirm the 6.3 s difference with repeated runs in alternating order before changing defaults.

CPU and Core ML agreed on primary species, crop ratings, primary crop selection and grouping into 16 scenes. The largest absolute differences were 0.00754 in quality, 0.05108 in species confidence and 0.0053 in exposure correction, rounded up. One crop (_S5A4529.CR3) expanded six pixels on each edge in Core ML. Treat the CPU scores as a regression reference. Matching classifications do not establish identification accuracy.

## Reproducing the measurements

Run the following command on each fresh scratch copy, replacing the mode with `--no-gpu` or `--gpu`. Leave the placement variable unset for stock runs.

```sh
/usr/bin/time -l "Project Kestrel.app/Contents/MacOS/ProjectKestrel" \
  --cli "$SCRATCH" --gpu --wildlife-model-mode accurate \
  --parallel-prefetch 3 --exposure-quality balanced
```

For per-frame timings use the arm64 macOS environment from the repository root. Output directories must be new. Each command copies the CR3s to temporary storage and preserves scores, input hashes, per-frame timings and device-wide GPU samples in the output directory.

```sh
python tools/bench_apple_silicon.py test_imgs_single results-coreml --mode coreml --expect 29
python tools/bench_apple_silicon.py test_imgs_single results-cpu --mode cpu --expect 29
```

## Warm processing on the 29 singles

The standalone profiler ran stock Core ML first and CPU second. Both source runs produced byte-identical scores CSVs to their respective packaged runs. The profiler loads models eagerly and samples system GPU activity. Its timings are separate from the app benchmark.

| Stage | CPU | Core ML enabled |
|---|---:|---:|
| Eager model setup, once | 0.61 s | 14.61 s |
| First frame including initial decode wait | 2.85 s | 2.23 s |
| Mean per frame after first | 1.406 s | 0.894 s |
| Detector preprocessing | 56 ms | 55 ms |
| MegaDetector prediction | 670 ms | 116 ms |
| SAM-HQ encoder | 164 ms | 169 ms |
| SAM-HQ decoder | 96 ms | 99 ms |
| BioCLIP | 122 ms | 129 ms |
| SigLIP frame and crop | 66 ms | 72 ms |
| Quality | 54 ms | 77 ms |
| Writes | 6 ms | 5 ms |

Stage averages cover frames 2–29. Parallel RAW decode and metering averaged 1.47 s per CPU frame and 1.46 s per Core ML frame. The main thread waited under 0.1 ms on average after the first frame. These overlapping times cannot be added together. More RAW workers look unlikely to help this workload.

The detector and quality model used Core ML with CPU fallback. SAM-HQ, BioCLIP and SigLIP stayed on CPU. Device-wide GPU utilization sampled about twice per second averaged 1.34% for CPU and 0.41% for Core ML. Those short samples cannot distinguish GPU bursts, Neural Engine work or other applications. Provider placement alone cannot establish hardware utilization.

Prioritize measuring the cost of duplicate session creation, then compare Core ML detection with CPU quality scoring against the current combination. The first comparison should retain the same detector, input hashes, order and analysis options. Check per-crop scores and scene membership alongside throughput. No production settings have changed.

## Separate multi-subject workload

The 25 additional R6 Mark III files in `test_imgs_multi` use identical app options and fresh folders. Keep their results separate from the 29 singles. Multiple candidates and crops per frame change the distribution of work.

| Stage across 25 photos | CPU | Stock Core ML | Core ML without placement probe |
|---|---:|---:|---:|
| Analysis | 87.4 s | 89.1 s | 81.5 s |
| Detection and segmentation | 39.0 s | 36.8 s | 30.1 s |
| BioCLIP | 23.8 s | 23.9 s | 23.8 s |
| Quality scoring | 7.4 s | 10.0 s | 10.1 s |
| SigLIP crops | 5.6 s | 5.5 s | 5.5 s |

Both produced 175 crops and the same scene assignments. BioCLIP evaluated 229 candidates on CPU and 230 with Core ML. Four crops changed order, so the comparison paired boxes within each frame by highest intersection over union first, without reuse. All 175 paired, with minimum overlap 0.8957. The maximum absolute quality difference was 0.02723 rounded up.

| File | CPU | Stock Core ML |
|---|---|---|
| `_S5A0072.CR3` (primary) | Red-necked Grebe | Ruddy Duck |
| `_S5A6191.CR3` | Pink-footed Goose | Greater White-fronted Goose |
| `_S5A6733.CR3` | Ruddy Duck | Hooded Merganser |
| `_S5A6929.CR3` | Bufflehead | Ruddy Duck |
| `_S5A1017.CR3` | 2 stars | 3 stars |
| `_S5A1025.CR3` | 1 star | 2 stars |

Only the first label difference affected the primary species. Both star changes crossed thresholds by small amounts. Future changes should compare against the baseline for the same provider first, then check whether the cross-provider differences grew. These results do not identify which prediction is correct.

The third run with placement diagnostics off took 81.5 s for 25 images, 7.6 s less than stock Core ML. The two Core ML database CSVs were byte-identical. Across all three modes the primary star ratings agreed for every image. All 75 multi-subject results used full RAW. Input checksums matched across modes and the originals remained unchanged.
