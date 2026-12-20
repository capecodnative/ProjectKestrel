# Apple Silicon phases 1.5 and 2

All results use the M5 Max with 48 GB of unified memory from [Phase 0](APPLE_SILICON_BASELINE.md), the same 29 single-subject and 25 multi-subject EOS R6 Mark III files, and full RAW processing. The two sets have 29 and 175 output crops respectively. CPU quality scoring remains off because [Phase 1](APPLE_SILICON_PHASE1.md) found a changed star rating.

## Results on the M5 Max

| Configuration | 29 singles | 25 multis |
|---|---:|---:|
| Phase 0 stock Core ML | 38.3 s | 89.1 s |
| Phase 1 default, no placement probe | 31.2 s | 82.1 s |
| Phase 1.5, creating cache | 30.3 s | 82.9 s |
| Phase 1.5, reusing cache | 24.5 s | 76.5 s |
| Phase 2 scheduling, cache disabled | 28.7 s | 72.9 s |
| Both phases, creating cache | 28.5 s | 74.7 s |
| Both phases, reusing cache | 22.6 s | 67.6 s |

One run per configuration on each set, in fresh processes. Phase 0 and Phase 1 are prior measurements. The other rows are ten new runs on the same input hashes. Timings cover analysis including model setup and exclude process launch and exit. Cold means an empty Kestrel model cache, with the operating system's existing caches left alone.

All ten runs used full RAW. Each result database was byte-identical to the Phase 0 Core ML reference for its set. No differences appeared in the other tracked outputs. The [CPU vs Core ML differences](APPLE_SILICON_BASELINE.md) from Phase 0 are outside this comparison.

The cache used about 1.07 GiB per isolated test home. Its 306 files retained the same sizes and modification times on the warm pass. Normal sessions share a single cache across folders. Warm performance is most representative of repeated launches using the same models. First use can take longer than the uncached configuration.

The benchmark saw no memory pressure warnings. The queue reduction and recovery paths were exercised in a simulated pressure test.

## Scheduling and resource limits

- Phase 1.5 combines the Core ML cache and the existing default that skips the verbose placement session. A new cache starts empty. A warm run starts a separate process against the same cache.
- Phase 2 overlaps detection and segmentation with preview generation and scene grouping. Two worker threads persist through the folder. After detection joins, they prepare crops ahead of BioCLIP in detector order, then prepare quality inputs while SigLIP runs. The model sessions have a single inference owner at a time. Writes and UI-facing image results stay ordered.
- The scheduler keeps a maximum of two pending crop preparations. The RAW decoder normally keeps the configured prefetch count plus the current image. At macOS warning or critical memory pressure, the producer gradually reduces this window to two total frames. It restores the configured window when pressure clears. An unavailable pressure signal preserves the configured limit.
- The pressure test simulates a transition under load. The benchmark reports how many frames encountered pressure on this Mac. Timers for overlapping stages cannot be added to estimate wall time.

## Reproduction

Run a fresh process per trial on copies of the photos, one workload at a time. Use separate cache directories for each workload and configuration. Clear inherited `KESTREL_ORT_PLACEMENT_DIAG` and `KESTREL_COREML_CPU_QUALITY` values. To reproduce Phase 1.5 exactly, use the [Phase 1 app](APPLE_SILICON_PHASE1.md) with the cache variable set to a dedicated directory. With the new app use the following settings.

| Trial | KESTREL_APPLE_PIPELINE | KESTREL_COREML_CACHE_DIR |
|---|---|---|
| Phase 1 equivalent | 0 | empty string |
| Phase 1.5 | 0 | dedicated path |
| Phase 2 only | 1 | empty string |
| Combined defaults | unset | unset |

The default cache lives in `~/Library/Caches/org.ProjectKestrel/CoreML`. Set the cache variable to an empty string to disable it. Compiled versions can be discarded with Kestrel closed and regenerated on demand. The default applies to Apple Silicon Core ML detector and quality sessions. Windows and Intel Mac GPU settings are unchanged.

Use the original Phase 0 Core ML folder as BASELINE and a new copy of its CR3 files as SCRATCH. Run from the repository root.

```sh
/usr/bin/time -l "$APP/Contents/MacOS/ProjectKestrel" --cli "$SCRATCH" \
  --gpu --wildlife-model-mode accurate --parallel-prefetch 3 --exposure-quality balanced
python tools/compare_apple_runs.py "$BASELINE" "$SCRATCH" > "$SCRATCH/results.json"
```

The comparison verifies the input hashes and full RAW mode. It checks the database byte-for-byte, image and crop fields, crop and preview images, embeddings, scene grouping, bird links and metadata, excluding timestamps and random embedding filenames.
