# Phase 3 model screening on the M5 Max

## Short screen

The short screen used real feeds captured during analysis of two R6 Mark III files, one single and one multi. The encoder ran on two images, the decoder on four prompts and BioCLIP on four crops. Successful candidates were warmed up before four timed calls. The two encoder inputs were repeated. Some slower or invalid trials ended early. Each model was tested separately. The first scan used short timeouts and overlapped some compilations, so the numbers select candidates rather than establish production throughput.

| Model | CPU reference | Candidate | Median inference |
|---|---:|---|---:|
| SAM-HQ encoder | 131.65 ms | Fixed batch of one, Core ML MLProgram CPUAndGPU | 42.75 ms |
| SAM-HQ encoder | 131.65 ms | Fixed batch of one, Core ML MLProgram ALL | 46.55 ms |
| SAM-HQ decoder | 59.47 ms | Fixed prompts, CPU | 59.21 ms |
| BioCLIP | 97.05 ms | Shipped INT8, CPU with eight threads | 88.65 ms |
| BioCLIP | 97.05 ms | Shipped INT8, Core ML MLProgram CPUAndGPU | 160.21 ms |
| BioCLIP | 97.05 ms | Static FP32 graph, Core ML MLProgram CPUAndGPU | 18.41 ms |

The shipped SAM graphs failed MLProgram initialization on this machine. The fixed encoder succeeded while the fixed decoder still failed. The older Core ML neural network format was slower than the CPU for SAM. Keep the decoder on CPU. The selected BioCLIP graph took 213.71 s to initialize on the first successful run and used roughly 5.4 GiB of model cache. Its lowest embedding cosine similarity to the CPU reference in the sample was 0.999824. Similarity alone does not establish classification parity.

## Full trials

The reference is the [Phase 2 combined app](APPLE_SILICON_PHASE2.md) with a warm model cache, before the R6 black-level correction. The new trials ran the same revision from source through the CLI, warming up on two photos first and starting a new process per workload. Both source controls reproduced the saved app databases and tracked assets exactly. The test harness changed one model at a time. Each full run used the original measured inputs, balanced exposure, full RAW and three prefetch workers. The phase 3 harness does not ship in the app.

| Mode | 29 singles | 25 multis | Multis, detection + SAM | Multis, BioCLIP | Multis, peak RSS |
|---|---:|---:|---:|---:|---:|
| Saved Phase 2 build | 22.6 s | 67.6 s | 25.3 s | 24.7 s | 8.59 GiB |
| Fresh Phase 2 control | 21.9 s | 68.0 s | 25.2 s | 25.4 s | 8.67 GiB |
| SAM encoder only | 20.3 s | 66.7 s | 25.0 s | 24.6 s | 8.08 GiB |
| BioCLIP only | 69.9 s | 99.5 s | 25.7 s | 5.5 s | 18.58 GiB |

**SAM-HQ.** The single-subject database and assets matched. On multis the same 175 boxes retained their labels, ratings, primary detections and scene membership. Nine photos had numerical changes. The largest absolute quality difference was 0.000083 or less. One crop JPEG changed, along with embedding payloads and bird links. The 1.3 s difference in multi-subject elapsed time includes just 0.2 s in the detector and SAM stage. Repeat before concluding there is a consistent multi-subject gain.

**BioCLIP.** Warm model initialization still took about 51 s per new process. Classification alone saved 19.9 s on the 25 multis. Singles retained their species labels and ratings but changed confidences. Pairing by file and detection index on the multis revealed six changed labels on existing detections, plus a newly accepted crop on `_S5A6573.CR3`. The primary subject of `_S5A6588.CR3` stayed detection 4 but changed from Pigeon Guillemot to Phocidae Family. Reordering changed two primary crop indices but no primary detection. No matched rating changed.

**Decision.** Retain Phase 2 model placement in the local app. Keep the candidates isolated in the benchmark harness. A follow-up should repeat SAM timing, investigate the cost of loading the BioCLIP graph, and validate classification differences on corrected RAW images before any default switch.

## Reproduction

Use the revision containing this benchmark before any RAW rendering changes. Use the macOS environment with ONNX Runtime 1.28.0. Building the BioCLIP graph also needs the development-only onnx package. The separate test environment used onnx 1.24.0. Reserve several GiB for weights and caches. Keep WORK outside the model directory. Use an unused work directory when changing model files.

```sh
python tools/build_apple_phase3.py "$WORK" --bio
python tools/bench_apple_phase3.py control "$WORK" "$CONTROL_COPY"
python tools/bench_apple_phase3.py sam "$WORK" "$SAM_COPY"
python tools/bench_apple_phase3.py bio "$WORK" "$BIO_COPY"
python tools/compare_apple_runs.py "$CONTROL_COPY" "$SAM_COPY" > sam-changes.json
python tools/compare_apple_runs.py "$CONTROL_COPY" "$BIO_COPY" > bio-changes.json
```

Run each mode on fresh two-photo copies first to populate the caches. Then repeat the three modes on clean copies of each full set. Keep model paths fixed. In the final analysis log, check that the candidate is the requested graph and actually includes CoreMLExecutionProvider. A provider fallback invalidates the timing comparison. The full-run measurements are one pass per combination and include initialization. The early model-load interval excludes lazy detector and SAM setup.
## Corrected EOS R6 Mark III baseline and SAM-HQ retest

Use revision `43a3e02` and the [corrected RAW rendering](R6_MARK_III.md) for subsequent comparisons. The earlier Phase 3 tables above use the old rendering. All CR3 hashes matched the original sample manifests. The corrected app database and tracked assets were reproduced by the source controls for 29 singles (33 crops) and 25 multis (184 crops). Metadata timestamps and generated embedding filenames were normalized.

The retest used the commands above without BioCLIP conversion, a fresh process and clean photo copies for every run, and the same settings and model caches throughout. Only the SAM-HQ encoder changed from the standard CPU graph to the fixed batch-one MLProgram graph with CPUAndGPU. ONNX Runtime reported Core ML support for 700 of 761 encoder nodes. The decoder and BioCLIP stayed on CPU. The new fixed encoder matched the original experiment graph byte for byte.

### Output differences

- One single (`_S5A0842.CR3`) changed quality by about −0.000035. Its JPEG and embeddings matched.
- Seven multi photos had database changes affecting eight crops. The largest absolute quality change was 0.000131 or less. The largest species confidence change was on crop 4 of `_S5A1135.CR3`, from 90.99% to 91.95%.
- Three 1024 × 1024 crop JPEGs changed, along with their BioCLIP and SigLIP crop embeddings. These were crop 4 of `_S5A1135`, crop 3 of `_S5A6673` and crop 7 of `_S5A6894`. Comparing decoded pixels gave a maximum channel difference of 7 out of 255 and a mean absolute channel difference below 0.018 for each JPEG. Five link margins changed across three scenes, including a margin on `_S5A6929` with no database changes.
- All 217 crops retained their detection indices, ordering, boxes, species, families and ratings. Primary selections, scene membership, bird IDs, frame embeddings and export JPEGs matched. These checks measure agreement with the corrected reference. They do not establish accuracy against ground truth.

### Timing

The first singles pass per mode is reported separately to show startup effects. The first control created new Core ML cache entries and took 28.9 s. The first SAM run reused the existing encoder cache and took 24.0 s. These passes had different cache conditions. Comparing that first SAM run with the already warmed control (23.1 s) shows a 0.9 s slowdown. The table uses the next two singles runs per mode and both multis runs per mode, with no concurrent analysis. The control ran first on one pass and last on another. Times are pipeline wall seconds including initialization.

| Set | Control runs | SAM runs | Mean control | Mean SAM | Time saved | Mean detection + SAM, control → SAM |
|---|---|---|---:|---:|---:|---:|
| Singles | 23.1, 23.3 | 21.9, 21.1 | 23.20 | 21.50 | 7.3% | 11.90 → 10.05 |
| Multis | 75.5, 76.0 | 75.7, 73.6 | 75.75 | 74.65 | 1.5% | 28.75 → 27.10 |

The two sets together averaged 98.95 s for the control and 96.15 s with acceleration (2.8% saved). Mean peak RSS fell from roughly 7.03 to 6.56 GiB on singles and 8.34 to 7.80 GiB on multis. All repeats within each mode reproduced the same database and tracked assets. The multi timing ranges overlap. The encoder is promising for repeated singles batches, with a small overall benefit and reproducible numerical differences. Keep the CPU encoder as the reference and leave acceleration experimental.

## BioCLIP startup, precision and thread screening on corrected R6 files

### 3A • Model startup

The original static FP32 Core ML cache contained a 4.2 GiB text MIL program. Large transposed linear weights were inline numeric literals. Pretransposing the 96 Gemm weight matrices offline and setting ONNX transB to 1 preserves the multiplication and lets the compiler store weights in binary files. The resulting MIL text was about 2 MiB. Total cache usage fell from 5.4 GiB to 2.3 GiB for FP32 or 1.1 GiB for mixed FP16. These are local benchmark caches.

### 3B and 3C • Independent screen

The screen used twelve BioCLIP inputs captured from corrected R6 analysis, one untimed warm-up per process and twelve timed calls. The CPU sweep tested automatic thread selection and 4, 6, 7, 8, 9, 10, 12, 14 and 16 intra-op threads on the shipped INT8 graph. All CPU trials returned identical embeddings. Eight threads had a median of 90.05 ms across three run medians, ranging from 87.64 to 98.84 ms. Seven threads was close at 92.90 and 89.17 ms. Automatic selection had a median of 98.08 ms. The overlap warrants full-pipeline testing.

| Core ML graph | Fresh session¹ | Cached session | Cached first call | Median call | Minimum embedding cosine vs INT8 |
|---|---:|---:|---:|---:|---:|
| Transposed FP32 | 2.387 s | 0.349 s | 81 ms | 18.45 ms | 0.999491 |
| Transposed mixed FP16 | 1.651 s | 0.218 s | 68 ms | 6.31 ms | 0.999488 |

¹ First creation in an empty model-specific ORT cache. Other system caches may already be warm. Times exclude offline graph generation. The FP16 graph retains FP32 input, output and selected operations. CPUAndGPU and ALL returned similar latencies, so CPUAndGPU was retained. Graph precision describes ONNX tensors. Core ML chooses how to execute supported operations.

### Full corrected R6 runs

Each candidate ran once in a fresh process per set with warm model caches. Only BioCLIP changed. The control is the two-run mean above. The pipeline wall time includes model startup. The tests used the same three prefetch workers, accurate wildlife mode and balanced exposure. Outputs were compared against the verified app reference by source hash, filename, detection index and box.

| Mode | 29 singles | 25 multis | Total | Multi BioCLIP stage | Multi peak RSS |
|---|---:|---:|---:|---:|---:|
| Automatic CPU INT8 | 23.20 s | 75.75 s | 98.95 s | 28.95 s | 8.34 GiB |
| Eight CPU threads | 24.5 s | 74.5 s | 99.0 s | 26.3 s | 8.38 GiB |
| Core ML FP32 | 22.2 s | 55.5 s | 77.7 s | 6.6 s | 9.33 GiB |
| Core ML mixed FP16 | 20.0 s | 51.0 s | 71.0 s | 3.3 s | 8.60 GiB |

Eight CPU threads reproduced both databases and tracked assets exactly after standard normalization. There was no overall time saving. Both Core ML variants preserved all 217 crop boxes, ordering, families, quality scores, ratings, primary selections, primary species, scene assignments, bird IDs and all crop and export JPEGs. Both changed confidence scores, BioCLIP embeddings, link margins and the same two secondary one-star labels.

| File and detection | INT8 | Core ML FP32 | Core ML mixed FP16 |
|---|---|---|---|
| _S5A6511.CR3, 6 | Red-throated Loon 28.45% | Double-crested Cormorant 29.05% | Double-crested Cormorant 28.87% |
| _S5A6518.CR3, 9 | Great Cormorant 50.82% | Double-crested Cormorant 44.28% | Double-crested Cormorant 44.15% |

On the first crop the family prediction remained Loon sp. even when the species prediction changed. These are disagreements with the reference, with no ground truth to determine accuracy. Both GPU graphs use dequantized weights and remove dynamic activation quantization. The common changes cannot be attributed solely to the FP16 conversion.

Mixed FP16 saved 28.2% overall in this trial. It is the strongest candidate for repeat testing with SAM-HQ. Retain automatic INT8 as the reference. Neither model placement nor shipped weights changed.

### Reproduction

Use an empty external work directory with the Phase 3 environment described above. Keep each graph at its original path for cache reuse. With a changed model use a new work directory. Run each candidate on a small fresh copy to populate its cache, then repeat the last four commands for each set using separate clean photo copies. Verify the selected model and actual providers in the final placement event.

```sh
python tools/build_apple_phase3.py "$WORK" --bio
python tools/bench_apple_bioclip.py trans "$WORK"
python tools/bench_apple_bioclip.py fp16 "$WORK"
python tools/bench_apple_bioclip.py control "$WORK" "$CONTROL_COPY"
python tools/bench_apple_bioclip.py cpu8 "$WORK" "$CPU_COPY"
python tools/bench_apple_bioclip.py trans "$WORK" "$FP32_COPY"
python tools/bench_apple_bioclip.py fp16 "$WORK" "$FP16_COPY"
```

Use `tools/compare_apple_runs.py` on each candidate against the control. This is an offline benchmark harness. Generated weights, caches and the Python ONNX build dependency are outside the app.

## 3E and 3F • Combined acceleration and direct Mac build

The local Apple Silicon build pairs the batch-one SAM-HQ encoder with mixed FP16 BioCLIP. It uses MLProgram with CPUAndGPU for both sessions and retains the CPU SAM-HQ decoder and SigLIP embedding model. The detector, quality model, RAW processing and scheduling remain as in the corrected baseline. Placement logs verify Core ML session availability. Individual operations can still run on CPU.

### Build and recovery

Use the direct macOS spec with the pinned Apple Silicon environment. Generating graphs needs the development-only ONNX dependency. Set WORK to a new absolute directory outside the repository. The build consumes the fixed encoder and mixed FP16 graphs from this directory. Rebuild both from the current stock weights when changing models.

```sh
python tools/build_apple_phase3.py "$WORK" --bio
python tools/bench_apple_bioclip.py fp16 "$WORK"
KESTREL_APPLE_MODELS_DIR="$WORK" bash packaging/build_app_headless.sh
```

Omitting the build variable keeps the standard packaging. The two extra files add about 607 MiB. No model binaries, weights, photos or caches are committed. Local signing and verification are separate from distribution signing and notarization.

In the accelerated build, enable GPU analysis and leave the tower device on auto. The CPU tower preference keeps BioCLIP on CPU. With GPU analysis off, both models use their original graphs. To reproduce the corrected reference with the detector and quality model still accelerated, quit the app and launch its executable with `KESTREL_APPLE_MODELS=0` and the default tower policy. A missing or unusable optional graph leaves the stock route in place. If initialization fails or a Core ML session cannot be established, that component switches to the original CPU graph. A run error on an optional graph triggers a single retry on the original CPU graph for that session. Cache directories are keyed by graph content, provider options, OS and ONNX Runtime.

### Validation

The two combined source passes ran on clean photo copies in opposite workload order. Each process used accurate wildlife analysis, balanced exposure, three prefetch workers and the original corrected R6 input hashes. The first singles pass included startup with new cache entries. Both passes reproduced identical databases and tracked assets after normalizing timestamps and embedding filenames. The packaged app was primed on two separate copies (22.4 s with an empty app cache) before measuring the full sets.

| Run | 29 singles | 25 multis | Combined |
|---|---:|---:|---:|
| Corrected reference mean | 23.20 s | 75.75 s | 98.95 s |
| Combined source, first | 23.8 s | 48.2 s | 72.0 s |
| Combined source, repeat | 19.0 s | 49.9 s | 68.9 s |
| Combined packaged app, warm | 18.1 s | 50.5 s | 68.6 s |

The packaged CLI reproduced both combined source runs across all 54 images. Its warm pipeline wall time was 30.7% lower than the corrected baseline. Peak RSS was 6.83 GiB for singles and 7.93 GiB for multis. The single packaged trial and the earlier isolated BioCLIP pass (71.0 s) are too close to establish the precise incremental benefit of SAM-HQ.

All 217 crops retained their boxes, order, ratings and families. All primary selections and species, scene assignments, bird IDs and export JPEGs matched the corrected reference. The two secondary species disagreements were the same detections and labels as in the isolated BioCLIP test. Nine crops had quality changes of at most 0.000131. The same three crop JPEGs differed as in the SAM-HQ-only experiment. The output differences also include confidence scores, embeddings and link margins. No ground truth was available for the changed identifications.

With KESTREL_APPLE_MODELS=0 the same packaged CLI ran the singles in 24.3 s and the multis in 76.9 s. Both original corrected databases and all tracked assets matched after normalization. The focused test suite passed 308 tests with one skip, including simulated initialization failure, missing provider and inference retry cases.

## Phase 3 baseline for future Apple Silicon comparisons

The reference is the warm direct Mac app at revision `f612b89` on the M5 Max with the corrected R6 Mark III renderer and both optional graphs enabled. The frozen local copies matched both combined source runs and the packaged run. Keep the earlier corrected reference for checking cumulative drift. The two known secondary label differences and the numerical differences above are part of Phase 3.

| Full RAW workload | Photos | Crops | Wall | Seconds per photo | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Singles | 29 | 33 | 18.1 s | 0.624 | 6.83 GiB |
| Multis | 25 | 184 | 50.5 s | 2.020 | 7.93 GiB |
| Both | 54 | 217 | 68.6 s | 1.270 | |

The timings come from one warm packaged pass per set in separate processes. The combined source passes took 72.0 and 68.9 s. Repeat the control alongside candidates for small differences. Keep cold model preparation separate.

| Database | SHA-256 |
|---|---|
| Singles | `8a51a8627e77ca612d38adf15e4665e7416c87dfa6d50c126925c73a023eb008` |
| Multis | `aba2c9b33b06f21c88c0e800f7e50880ecc4a1e703978749d71e2d7b9ab3ab5a` |

For each group use fresh copies of the original CR3s. Keep the reference folders out of the app's analysis queue. Use isolated settings, GPU enabled, default tower policy and warm caches. Run the commands below once per group with its corresponding reference and scratch folder.

```sh
"$APP/Contents/MacOS/ProjectKestrel" --cli "$SCRATCH" --gpu --wildlife-model-mode accurate --parallel-prefetch 3 --exposure-quality balanced
python tools/compare_apple_runs.py "$REFERENCE" "$SCRATCH" > "$REPORT"
```

Review every field and asset difference, matching crops by filename, detection index and box if order changes. Track primary selections, species, quality, ratings, exposure, scene membership and links. For segmentation changes capture intermediate masks separately since the database comparison does not measure raw masks.

### Remaining scope

Phase 4 evaluates native Core ML against ONNX Runtime, persistent compilation, Metal Performance Shaders for resizing, normalization and exposure, batching across subjects or frames, and fewer intermediate buffers and copies. Keep the ONNX path available. The original 0.40 s per image stretch goal needs workload-specific reporting.

Phase 5 covers measured per-model provider choices, memory-aware concurrency, sustained thermal tests, recovery after GPU errors and output verification against both the Phase 3 and CPU references.

Start by splitting the combined 38.3 s detector and SAM-HQ stage into detector preprocessing and inference, encoding, prompt decoding and mask processing. Verify whether multi-prompt batching actually executes. Next investigate quality scoring (10.0 s) and SigLIP crop and frame inference (8.8 s). Total time waiting on RAW prefetch was about 2.56 s with no pressure frames. Wait times overlap other accounting and should not be added to wall time.
