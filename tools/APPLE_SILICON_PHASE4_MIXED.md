# Phase 4ABC-M mixed R6 baseline

**44.27 s for 54 images** across six warm launches (73.2 images/min). Mean cold time was 52.30 s. Whole-process means including launch and shutdown were 44.63 s warm and 52.66 s cold. These are repeated measurements of the same images. Two warm trials per order cannot establish an order advantage.

| Order | Cold (s) | Warm 1 (s) | Warm 2 (s) | Warm mean (s) | Scenes | Same-scene pairs | Linked crop pairs | Changed context fields vs split |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chronological | 50.4 | 44.8 | 43.9 | 44.35 | 28 | 28 | 120 | 72 |
| Random | 53.2 | 44.3 | 42.3 | 43.30 | 52 | 2 | 5 | 203 |
| Alternating | 53.3 | 45.6 | 44.7 | 45.15 | 52 | 2 | 2 | 217 |

All six warm repeats reproduced the same-order database byte for byte and matched all tracked assets. Every run matched the separate Phase 4ABC results for all non-context fields, including subject selection, boxes, species, quality, rating and exposure. All 271 JPEG and 488 embedding payloads matched per run. There were no threshold exceptions.

Only scene numbering, similarity flags, similarity values and confidence fields changed against the split references. Chronological processing retained all 28 same-scene image pairs and 120 linked crop pairs. Random and alternating each lost 26 scene pairs. They lost 115 and 118 linked crop pairs respectively. Neither added any. Preserve the original order when computing neighbor relationships and committing results.

## Work per frame

All runs had 771 detector proposals, 321 boxes passed to SAM-HQ, 305 after mask overlap filtering and 217 accepted crops. Two singles yielded multiple crops and one multi yielded one. Seven images reached 20 prompts. Use observed prompt counts for scheduling.

| SAM boxes | Images | Median interval (s) | Share of measured intervals |
|---|---:|---:|---:|
| 1 | 26 | 0.429 | 27.5% |
| 2–4 | 5 | 0.515 | 5.8% |
| 5–10 | 11 | 0.742 | 22.3% |
| 11–20 | 12 | 1.535 | 44.4% |

Intervals cover 318 warm observations after excluding each launch's first frame. The first interval averaged 4.06 s warm and 14.93 s cold.

## Warm packaged profile

| Stage | Mean seconds | Wall share |
|---|---:|---:|
| Detection + SAM-HQ | 29.10 | 65.7% |
| BioCLIP | 4.07 | 9.2% |
| Quality | 3.27 | 7.4% |
| SigLIP crops | 1.50 | 3.4% |
| SigLIP frames | 0.70 | 1.6% |
| Writes | 0.53 | 1.2% |
| Routing | 0.10 | 0.2% |
| Other | 4.95 | 11.2% |

Mean CPU use was equivalent to 5.01 cores. Warm peak RSS ranged from 8.70 to 9.29 GiB. Mean device-wide GPU utilization was 33.1%. The RAW queue reported 0 pressure frames across all runs. Mean warm RAW wait was 1.44 s, with 1.27 s on the first frame. Queue waits overlap other timers.

## Separate chronological diagnostic

After a two-image prime, a source CLI pass with Python 3.12 monitoring hooks took 41.9 s. It reproduced the packaged chronological database and tracked assets. It is excluded from the nine packaged trials. The 27.05 s detection and segmentation stage included the following times.

| Component | Seconds |
|---|---:|
| Detector preparation | 2.77 |
| Detector prediction | 5.08 |
| SAM-HQ encoding | 2.57 |
| CPU box decoding, elapsed across 54 frames | 13.66 |
| Mask overlap filter | 0.90 |
| Remaining work including initialization | 2.07 |

The 12 busiest frames consumed 7.44 s of decoder time. Across 321 overlapping box calls, summed worker time was 40.86 s, including 38.75 s in decoder inference. Do not add worker time to elapsed time.

For each adjacent pair, take the smaller of current decoder time and next-frame detector preparation, prediction and encoding time. These windows sum to 7.72 s in this trace. That is an optimistic ceiling for this specific overlap with unchanged stage durations. Contention, synchronization and existing overlap with scene work will affect realized gains.

## Recommended independent trials

1. **Overlap adjacent frames.** Start with one frame of lookahead. Run detection and encoding for the next frame while the CPU decodes the current masks. Keep embeddings and dimensions frame-local, serialize access to shared sessions, and preserve prompt order, scene processing and output order. Check peak RSS and competition with downstream Core ML work.
2. **Tune CPU mask decoding by actual box count.** Sweep worker count and intra-op threads on sparse and dense frames. Retain memory-pressure fallback. Compare intermediate masks and IoUs in the source harness before promoting a candidate. Avoid guessing the workload from a filename or folder.
3. **Test small crop batches independently.** Start with BioCLIP, then quality. Keep all accepted-subject decisions and crop mappings intact. Test only where enough crops are ready. Track species margins, quality deltas and star crossings.

For short jobs, separately measure model initialization and cache reuse. For sustained throughput, further RAW prefetch and JPEG work have limited measured headroom. The earlier reduced-precision detector altered species and boxes, and prompt batching was slower. Neither is a first choice.

Screen candidates separately with matched controls and rotate run order. Validate finalists against all three mixed orders and both original cohorts. Record every change and check memory before combining improvements. These are proposals with no measured speedup yet.

## Benchmark design

Use the ad hoc signed Phase 4ABC Mac app at revision `41c6ebb808f7b0fdd123c78ca1f6c76e17598699` on the M5 Max MacBook Pro (18 CPU cores, 40 GPU cores, 48 GB). Networking was denied. The original corrected-RAW benchmarks remain separate with 29 singles and 25 multis. Each mixed job processed all 54 CR3 files in a fresh folder, with no labels supplied to the analyzer. All photos produced full RAW analysis with `numpy_linear_v2` exposure.

Run the packaged executable with `--cli FOLDER --gpu --wildlife-model-mode accurate --parallel-prefetch 3 --exposure-quality balanced` and debug logging. Placement checks covered Core ML for MDv5a detection, SAM-HQ encoding, FP16 BioCLIP, quality and SigLIP. The ordered CPU decoder uses up to four workers with three intra-op threads. Model placement does not imply every operation ran on the GPU.

1. Sort by capture time with original filename as tie breaker. Prefix fresh APFS clones with a three-digit position and underscore so the CLI reads them in that order. Verify actual processing order from detector logs and database rows.
2. For the random workload, shuffle the sorted list using Python 3.12 `random.Random(41054).shuffle`. For alternating, interleave each cohort in capture order starting with singles, then append the four remaining singles.
3. Start a new process per test. Give each order a separate HOME and empty KESTREL_COREML_CACHE_DIR on the first run. Reuse those caches for two repeats. Cold here means an empty app compilation cache. System caches and filesystem pages were left alone. Run cold in chronological, random, alternating order. Rotate the starting order by one for each warm round.
4. Use CLI wall time as the primary metric. Record process lifetime, peak RSS and CPU seconds via wait4. Sample device-wide GPU use via IOAccelerator about twice per second. The GPU samples include other applications. Progress intervals include overlapping work and exclude teardown. Stage timers include lazy initialization.

## Comparison rules

Compare each repeat to the cold reference for that exact order. Require identical CR3 hashes and database bytes. Compare JPEGs, embedding payloads and indices, scene data, links and metadata with the project comparator, ignoring timestamps and generated vector filenames. For comparisons with the split benchmarks, strip test prefixes, match vectors by image, crop and tower, and compare scene and linked-crop pairs independently of generated IDs. Track every database field, including similarity and scene fields. Intermediate mask pixels were not exported by the packaged CLI.

Use the chronological run as the primary future reference and the other orders as stress tests. Keep both split benchmarks for regressions. These 54 images all prompted SAM-HQ. Empty frames and genuinely unseen shoots still need coverage.

## Reference database SHA-256

- Chronological `1aeaac662dc81610a868fc008f58dc38706d76ffb9198ca13b3a1f7953b66965`
- Random `fe235d7e4241de024ebdf804ac61531284664a6da621bf064b840bdd69ce12e0`
- Alternating `47fee9b1e0a978bf8ef274640c07d75c300d294ec4b1e3cdea72acae810d9538`
