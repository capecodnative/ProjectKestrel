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
