# Phase 5A and 5B on Apple Silicon

**The combined prototype was the strongest candidate.** Preparing one frame ahead and using six intra-op threads on the shared CPU mask decoder brought the 54-image workload to **36.83 s** on average (88.0 images/min). This used 16.8% less time than the saved Phase 4ABC-M app and 17.4% less than fresh source controls. Both changes helped independently. Lookahead alone reduced mixed time by 9.9% and the decoder change alone by 6.9% against those controls.

The combined prototype finished multis in 24.4 s, 15.9% below the saved 29.0 s. Singles matched the saved 16.5 s. The combined path processes the incoming stream without single or multi labels.

## Output checks and costs

Every workload reproduced its own reference database byte for byte and matched all tracked assets. No rating, quality, exposure, subject, species, crop, scene or link differences were observed. Every mixed run yielded 771 proposals, 321 prompts and 217 crops. The original splits produced 33 and 184 crops. No intermediate mask hashes, prompt coordinates or predicted mask IoUs changed. These comparisons cover the tested files, including their order-dependent grouping.

Across the primary mixed matrix, peak RSS reached 9.424 GiB for the combination, 0.192 GiB above the highest fresh control and 0.130 GiB above the highest warm packaged reference. Aggregate CPU time rose 5.8% against fresh controls. Mean RAW queue wait increased from 1.42 to 3.72 s as the pipeline consumed frames faster. The existing queue reported no pressure events.

## Choosing candidates

The broader lookahead policy was slightly faster than dense-only scheduling in the small screen. The more general policy covers sparse runs without a new prompt threshold. Four workers with six intra-op threads gave the lowest isolated decoder time. Four threads gave the shortest individual 5B screening wall time, by 0.2 s, inside the 1.3 s range of repeated controls. The six-thread candidate advanced on its decoder measurement. The sweep did not establish a universal thread-count optimum.

## Integration boundary

These are benchmark-only source experiments on the [Phase 4ABC-M baseline](APPLE_SILICON_PHASE4_MIXED.md). The packaged app and product pipeline remain unchanged. A production version should give the ordered queue an explicit one-frame handoff, discard speculative work on cancellation or error and drain workers before provider recovery. Test empty detections, corrupt RAW files, GPU fallback and memory pressure, then repeat the comparison on the packaged build. Retain the existing single-image path and rollback option. The measured set contained no empty detections.

## Reverse-order check

A separate chronological pair ran the combination first, then the control. It took 36.4 s versus 43.1 s, a 15.5% reduction. Peak RSS was 9.478 versus 9.360 GiB. Both matched their references, including masks and predicted IoUs. These runs are excluded from the main matrix to keep each input order equally weighted.

## Elapsed seconds

Mixed means and split totals use the unrounded aggregate of reported times. The split total covers two fresh launches.

| Workload | Saved app | Control | 5A | 5B | 5A+B |
|:---|---:|---:|---:|---:|---:|
| Chronological | 44.35 | 45.30 | 41.00 | 42.00 | 36.00 |
| Random | 43.30 | 43.80 | 40.40 | 40.80 | 37.50 |
| Alternating | 45.15 | 44.60 | 39.00 | 41.70 | 37.00 |
| Singles | 16.50 | 16.80 | 16.80 | 16.60 | 16.50 |
| Multis | 29.00 | 29.90 | 25.80 | 27.90 | 24.40 |
| Mixed mean | 44.27 | 44.57 | 40.13 | 41.50 | 36.83 |
| Split total | 45.50 | 46.70 | 42.60 | 44.50 | 40.90 |

## Peak resident memory in GiB

| Workload | Control | 5A | 5B | 5A+B |
|:---|---:|---:|---:|---:|
| Chronological | 9.23 | 9.24 | 8.96 | 9.42 |
| Random | 9.10 | 8.60 | 8.52 | 8.78 |
| Alternating | 8.97 | 9.26 | 8.91 | 8.94 |
| Singles | 7.16 | 7.10 | 7.20 | 7.21 |
| Multis | 8.37 | 8.18 | 8.14 | 8.41 |

## Mixed work across three input orders

Average seconds per 54 images. CPU time sums across threads. CPU decoder elapsed time is nested in the detection timer. Lookahead shifts work away from the foreground detection timer. These columns overlap.

| Configuration | CPU seconds | Detector + SAM foreground | CPU decoder | Mask verification | RAW queue wait |
|:---|---:|---:|---:|---:|---:|
| Control | 222.21 | 29.43 | 14.79 | 0.69 | 1.42 |
| 5A | 230.20 | 22.33 | 16.08 | 0.71 | 3.44 |
| 5B | 233.32 | 26.27 | 11.86 | 0.70 | 1.54 |
| 5A+B | 235.04 | 18.37 | 11.86 | 0.71 | 3.72 |

## Independent warm screening

Each row reports the mean wall and CPU box decoding times in seconds, plus the largest peak RSS in GiB. The cap is workers × intra-op threads on one shared session.

| Trial | Runs | Wall | Decoder | Peak GiB |
|:---|---:|---:|---:|---:|
| Control 4 × 3 | 4 | 14.35 | 4.34 | 8.28 |
| 5A every frame | 2 | 13.30 | 4.60 | 8.32 |
| 5A dense only | 1 | 13.50 | 4.69 | 8.09 |
| 5B 4 × 1 | 1 | 16.00 | 6.10 | 8.11 |
| 5B 4 × 2 | 1 | 15.20 | 5.44 | 8.05 |
| 5B 3 × 2 | 1 | 16.10 | 6.32 | 8.28 |
| 5B 3 × 3 | 1 | 15.00 | 5.09 | 7.94 |
| 5B 4 × 4 | 1 | 13.70 | 3.86 | 8.19 |
| 5B 4 × 5 | 1 | 14.00 | 3.80 | 8.19 |
| 5B 4 × 6 | 1 | 13.90 | 3.68 | 8.40 |
| 5B adaptive 4 × 3 | 1 | 14.80 | 4.68 | 8.10 |

## Test design

The test machine was an M5 Max MacBook Pro with 18 CPU cores, 40 GPU cores and 48 GB unified memory. The corrected R6 files and Apple graphs came from Phase 4ABC. The original split and mixed references passed verification. The test harness ran isolated source copies of the Phase 4ABC pipeline, under a network-denied sandbox. No application defaults changed.

The CLI used GPU acceleration, accurate MDv5a, balanced exposure and three RAW prefetch workers. Each trial started a new process with fresh APFS photo clones. The Core ML caches were primed separately for the two source paths. A cold first lookahead screen took 24.0 s and is retained in the raw measurements but excluded from warm comparisons. No files were reordered for efficiency.

- **5A** allows one additional frame of detector and SAM encoder work once the current image reaches CPU mask decoding. The next RAW future stays in the ordered queue. Only one producer runs ahead, with a frame identity assertion at consumption. The analysis thread still owns scene calculations, crop processing, linking and writes. The dense variant requires at least five current-frame prompts.
- **5B** varies the cap on simultaneous CPU box calls and the ONNX Runtime intra-op thread count on the shared session. Each frame uses at most one worker per box, within the existing full-resolution mask budget and memory pressure limits. Single boxes stay serial. The adaptive variant picks the smallest worker count with the same number of rounds as the default cap. For example, five boxes use three workers instead of four. The six-thread finalist still caps workers at four.
- **Controls** use the standard limit of four workers and three intra-op threads. All source runs include the same instrumentation. CLI wall time includes hash checks. Peak resident memory comes from the child process via wait4 and excludes system-wide GPU allocations. RAW queue pressure counts are sampled by the existing pipeline.

The 12-frame screen uses chronological positions 1, 2, 8, 11, 17, 22, 24, 30, 32, 41, 44 and 49. This deliberately dense subset has 100 prompts and 64 accepted crops. It covers the observed range of one to 20 prompts. The screen compares outputs with the first control for that subset.

Full validation reuses the Phase 4ABC-M chronological, seeded random and alternating orders plus the 29 singles and 25 multis as separate workloads. These are repeated views of the same 54 files. Each full run is checked against its matching saved reference, including input hashes and order, database bytes and fields, JPEGs, embeddings, scene data and links. The comparator normalizes timestamps and generated embedding filenames. Ordered intermediate mask hashes are checked against the Phase 4ABC source runs by original filename. Box coordinates and predicted mask IoUs are compared with fresh controls. Every retained analysis must be full RAW and error free.

The saved times are from the packaged CLI. The fresh source controls give the closer timing comparison because both sides include identical mask checks. Each finalist has one full pass per workload. The order of 5A and control alternates between workloads. 5B runs the workloads in reverse order after the paired trials. Thermal state, cache effects and run-to-run variation can affect small differences.
