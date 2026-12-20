# Phase 1 on the M5 Max

The comparison uses the [Phase 0 Core ML baseline](APPLE_SILICON_BASELINE.md) on the same Mac, with all 29 single-subject and 25 multi-subject Canon EOS R6 Mark III files. Each run starts a fresh process, with fresh copies of the same photos in the same order. Keep ten crops per class, accurate detection, full RAW, balanced exposure and three prefetch workers. Times measure application analysis, including model initialization. Separate process times include launch and exit.

## Results

| Variant | 29 singles | 25 multis | Output vs Phase 0 Core ML |
|---|---:|---:|---|
| Phase 0 | 38.3 s | 89.1 s | Reference |
| Stock rerun | 38.2 s | 88.2 s | Identical |
| Skip placement probe | 31.2 s | 82.1 s | Identical |
| Create cache | 31.8 s | 84.3 s | Identical |
| Reuse cache | 25.7 s | 77.4 s | Identical |
| CPU quality only | 35.7 s | 84.7 s | Scores changed on all 204 crops, one star rating changed |

These are one-pass observations per mode and set. The stock rerun used the original app. All other variants used the same rebuilt app. Use the stock rerun to judge the time saved. Timing includes model setup and excludes executable launch and exit. For example, the first Phase 1 run on singles took 34.68 s including startup. Background activity can affect small differences.

- **Default** — Skipping the throwaway session saved 7.0 s on singles and 6.1 s on multis while retaining actual provider records. No tracked changes appeared in either set.
- **Opt-in cache** — Warm runs took 32.7% less time on singles and 12.2% less on multis than the stock rerun. Each independent cache contained 306 files totaling 1.07 GiB. File sizes and modification times stayed unchanged during reuse. For this exact test, enable diagnostics and set the cache directory as shown below. Combining caching with the new default was outside these independent tests.
- **Experimental CPU quality** — Keep this disabled by default. The quality stage on multis fell from 10.0 to 7.2 s, but the eighth crop of `_S5A1025.CR3` went from 0.150790 to 0.147102, changing its rating from two stars to one. The primary crop was unaffected.

CPU quality scoring changed all 204 crop scores. Maximum absolute changes were 0.002570 for singles and 0.005215 for multis, rounded up. No species label, primary selection, scene grouping, crop image, export image or embedding changed in any experiment. All 270 image analyses used full RAW and every input hash matched Phase 0.

## Experiment controls

The original settings at commit, `d32bf0d`, are the reference for each individual change. The existing queue already reuses loaded sessions while model settings stay compatible. Each benchmark deliberately starts a new process to measure initialization.

| Configuration | KESTREL_ORT_PLACEMENT_DIAG | KESTREL_COREML_CACHE_DIR | KESTREL_COREML_CPU_QUALITY |
|---|---|---|---|
| Original app rerun | unset | unset | unset |
| Phase 1 default | unset | unset | unset |
| Cache creation | 1 | new empty directory | unset |
| Cache reuse | 1 | same directory | unset |
| CPU quality | 1 | unset | 1 |

The Phase 1 default skips the throwaway verbose ONNX Runtime session only on Apple Silicon with Core ML. The analysis log still records requested and active providers. Explicitly enable placement diagnostics for per-provider node counts. Setting the variable to 0 also disables ordinary placement records.

Each cache experiment has a separate directory for each workload. During cache creation the diagnostic session can populate the cache before the real session loads. A second process then reuses those files. Treat the measurements as alternatives. The savings overlap. The opt-in [ONNX Runtime Core ML cache](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) keys its directory on the model contents, external weights, runtime version, macOS version and provider options. Use a dedicated, writable local directory. Obsolete versions may remain until the directory is cleared with the app closed.

## Reproducing the comparison

Use an empty scratch folder for each run with only the intended CR3 files. Set the three environment variables according to the table, clearing any inherited settings first. Run from the repository root with an absolute path to the app in APP. Use the original Phase 0 output folder for BASELINE.

```sh
/usr/bin/time -l "$APP/Contents/MacOS/ProjectKestrel" --cli "$SCRATCH" \
  --gpu --wildlife-model-mode accurate --parallel-prefetch 3 --exposure-quality balanced
python tools/compare_apple_runs.py "$BASELINE" "$SCRATCH" > "$SCRATCH/changes.json"
```

The comparison rejects mismatched photo hashes, missing rows, analysis errors and preview fallback. It checks database bytes, individual row and crop fields, JPEG exports, crop images, embedding data and index mappings, bird links, scene data and metadata. It ignores metadata timestamps and generated embedding filenames. It compares crop positions in order, so reordering also counts as a change. The reference here is stock Core ML. Phase 0 differences between CPU and Core ML remain a separate question.
