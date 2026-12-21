# Phase 4 screening on the M5 Max

Reference: [Phase 3 direct Mac build](APPLE_SILICON_PHASE3.md), revision f612b89, corrected EOS R6 Mark III RAW development, 29 singles and 25 multis. The saved warm app times were 18.1 and 50.5 seconds. The instrumented source control reproduced its databases byte for byte and its tracked assets after the usual metadata normalization. Only the source runs captured mask hashes. The original app reference does not contain intermediate masks.

## 4A • Detection and segmentation

The control processed 36 prompts on singles and 285 on multis. All 321 decoder calls had batch size one. Times are seconds spent in the named step. The mask conversion row is the difference between decode_boxes and session time and includes prompt preparation. Other overhead includes lazy setup, image conversion, filtering and instrumentation. The nested times in the JSON must not be added to their parents.

| Step | Singles | Multis |
|---|---:|---:|
| Detector preprocessing | 1.49 | 1.32 |
| Detector inference | 2.66 | 2.38 |
| SAM-HQ encoding including input prep | 1.40 | 1.21 |
| CPU decoder inference | 2.36 | 18.28 |
| Prompt prep and mask conversion | 0.20 | 1.67 |
| Overlap filter | 0.03 | 0.88 |
| Mask hashing for verification | 0.07 | 0.56 |

The decoder already reuses one encoding per image. Eight prompts from one multi image were replayed twice after warm-up with a shared CPU session. Batch sizes two and four took about 88 and 74 ms per prompt versus 64 ms individually. Four concurrent single-box calls with three intra-op threads per session took about 38 ms per prompt including thresholding and packing. The eight binary masks and predicted IoUs matched. The full trial uses a persistent pool, preserves prompt order and keeps one call for single boxes. In parallel mode use decode_boxes elapsed time or segment less encode for latency. The sum of overlapping session calls is CPU session work.

## 4B and 4C • Independent short tests

Two images supplied nine quality inputs and nine SigLIP inputs, with one warm-up per model. The detector used two inputs repeated four times. Medians exclude compilation. GPU candidates used Core ML MLProgram with CPUAndGPU. Allowing ALL compute units produced similar medians for quality and SigLIP (9.09 and 2.47 ms). The unmodified quality graph failed MLProgram initialization.

| Model | Phase 3 | Mixed FP16 | Other finding |
|---|---:|---:|---|
| MegaDetector v5a | 87.31 ms | 22.06 ms | Static FP32 took 50.76 ms and changed raw detector outputs too |
| Quality | 42.52 ms | 9.41 ms | Largest absolute logit difference 0.02177 |
| SigLIP image | 25.57 ms | 2.49 ms | Minimum embedding cosine similarity 0.998886 |

The detector and quality graphs use fixed inputs. SigLIP uses dequantized weights and transposed Gemm constants as in Phase 3 BioCLIP. All mixed graphs keep selected operations in FP32. High embedding similarity cannot guarantee the same star rating.

## Full runs

All candidates ran independently in fresh processes on clean copies using accurate wildlife mode, GPU enabled, three prefetch workers and balanced exposure. Full timings include startup and mask hashing. Use the contemporaneous instrumented control for speed comparisons and the saved Phase 3 databases and assets for agreement. Match retained crops within each filename by highest box intersection over union without reuse, requiring at least 0.5. All 217 crops matched in each trial. Mask comparisons use SHA-256 on packed binary masks before overlap filtering.

| Independent change | Singles (s) | Multis (s) | Total (s) | Peak RSS multis (GiB) |
|---|---:|---:|---:|---:|
| Phase 3 instrumented control | 17.9 | 49.8 | 67.7 | 7.93 |
| Parallel CPU SAM-HQ decoder | 18.1 | 40.6 | 58.7 | 8.77 |
| Parallel CPU decoder, reverse-order repeat | 19.8 | 39.9 | 59.7 | 8.68 |
| Mixed FP16 quality | 17.8 | 42.9 | 60.7 | 7.47 |
| Mixed FP16 SigLIP | 18.0 | 46.4 | 64.4 | 8.37 |
| Mixed FP16 detector | 17.9 | 48.9 | 66.8 | 7.68 |

- **Parallel decoder** preserved all 321 masks in order, both databases and all tracked assets. The repeat also matched. Mean multi time was 40.25 s, a 19.2% reduction from 49.8 s. Singles averaged 18.95 s against 17.9 s. Higher peak memory and little benefit on singles favor enabling parallelism selectively for larger groups. Full-image float masks can be large. Bound concurrency by memory before production use.
- **Quality** preserved all masks, boxes, labels, ratings, primary choices, scenes and assets. All 217 quality scores changed. The largest absolute change was below 0.003679. Check near-threshold ratings on a broader sample before considering deployment.
- **SigLIP** preserved masks and species but changed 205 crop scores and promoted the primary Bald Eagle in `_S5A0271.CR3` from 3 to 4 stars (0.598231 to 0.600680). Keep INT8 for score consistency.
- **Detector** changed 38 crop boxes. Of 321 prompt masks, 296 baseline hashes were absent in candidate output. Minimum retained box IoU was 0.9235. Two secondary one-star labels changed, Common Loon to Yellow-billed Loon in `_S5A6518.CR3` and Blue-winged Teal to Eared Grebe in `_S5A6573.CR3`. Neither primary species nor ratings changed. The small elapsed time difference does not justify this drift.

## Reproduction

Use a new external WORK directory, the Phase 3 development environment and the same model paths across runs. Generate the two Phase 3 graphs first. Each MODE run needs a fresh scratch folder. Prime each mode on a separate pair of images first. Preserve the original reference folders.

```sh
python tools/build_apple_phase3.py "$WORK" --bio
python tools/bench_apple_bioclip.py fp16 "$WORK"
for kind in detector quality siglip; do
  python tools/build_apple_phase4.py "$WORK" "$kind"
done
# MODE is control, parallel, detector, quality or siglip.
python tools/bench_apple_phase4.py "$MODE" "$WORK" "$SCRATCH"
python tools/compare_apple_runs.py "$REFERENCE" "$SCRATCH" > "$REPORT"
```

The benchmark creates a JSON profile next to the scratch folder. Compare the masks list against the instrumented control. Check the final placement record for the intended models and the analysis log for errors. The benchmarks do not change the packaged application or default providers.

## Phase 4ABC • Combined R6 trials

All four combinations used fresh copies of the Phase 3 reference inputs. The detector remained unchanged. A uses four ordered single-prompt CPU decoder calls with three intra-op threads. B uses mixed FP16 quality. C uses the mixed FP16 SigLIP image tower. Both B and C use Core ML MLProgram with CPUAndGPU. Use the existing benchmark commands with MODE set to ab, ac, bc or abc and WORK containing the Phase 3 graphs plus quality.onnx and siglip.onnx.

| Configuration | 29 singles | 25 multis | Total | Peak RSS multis | Maximum absolute quality change | Changed stars |
|---|---:|---:|---:|---:|---:|---:|
| Phase 3 packaged baseline | 18.1 s | 50.5 s | 68.6 s | 7.93 GiB | 0 | 0 |
| A+B | 17.5 s | 33.4 s | 50.9 s | 8.54 GiB | 0.003678 | 0 |
| A+C | 17.9 s | 37.4 s | 55.3 s | 8.84 GiB | 0.002834 | 1 |
| B+C | 17.4 s | 39.9 s | 57.3 s | 7.59 GiB | 0.003139 | 1 |
| A+B+C | 17.3 s | 29.7 s | 47.0 s | 8.64 GiB | 0.003139 | 1 |

All four passed the 0.01 absolute quality tolerance and preserved all 321 instrumented mask hashes in sequence, 217 crop boxes, primary choices, species and families, exposure, rendered JPEGs, scene membership and bird IDs. Each C trial changed frame and crop embeddings, link margins and some head visibility and occlusion estimates. One primary Bald Eagle in `_S5A0271.CR3` crossed 0.60 from three to four stars. Its score went from 0.598231 to 0.600680 with A+C and to 0.600235 with B+C or A+B+C. All 217 quality scores changed with A+B+C. No ground truth was available to measure accuracy.

The first screen used the original individual experiment wrappers together, after warming on two images. The reverse-order repeat uses the combined benchmark tool. The wall times include model startup in a fresh process and mask hashing for source runs. Avoid generalizing small differences from one pass.

### Direct build

Start with a new external WORK directory. Generate the Phase 3 encoder and BioCLIP graphs with the Phase 3 commands. Run the following in the direct Mac build environment.

```sh
python tools/build_apple_phase4.py "$WORK" quality
python tools/build_apple_phase4.py "$WORK" siglip
touch "$WORK/parallel-sam.enabled"
KESTREL_APPLE_MODELS_DIR="$WORK" bash packaging/build_app_headless.sh
```

The optional files determine which components ship. Builds without these additions retain Phase 3 behavior. The new paths require an Apple Silicon GPU run. The decoder stays on CPU and uses an ordered pool for multiple boxes. It limits workers by the original image size to roughly 128 million simultaneous float output pixels, caps workers at four and runs serially under macOS memory pressure. Worker calls finish before any error propagates for recovery.

Use the default tower policy. Setting KESTREL_APPLE_PHASE4=0 before starting the executable restores Phase 3 routing. KESTREL_APPLE_MODELS=0 turns off both Phase 3 and Phase 4 optional models. The CPU tower preference also keeps SigLIP on CPU. Preserve the reference folders and test on clean photo copies.

### Phase 4ABC reference for subsequent trials

The reverse-order A+B+C repeat finished in 17.2 s for singles and 28.4 s for multis. The packaged CLI, after an empty-cache two-image warm-up of 22.7 s, finished in **16.5 s and 29.0 s** (45.5 s combined, 33.7% less time than the saved 68.6 s Phase 3 app). Peak RSS was 7.20 and 8.50 GiB. The packaged tests ran with network access denied. The separate source and app passes reproduced the same databases and tracked assets with the usual normalization. Only source passes captured intermediate mask hashes. The app changed 102 link margins against Phase 3 and preserved all assignments. The performance comparison uses one warm packaged run per workload and version.

| Reference database | SHA-256 |
|---|---|
| Singles | `a4c624716cac6d5bb3a35bbac9eb21db7bd041efb6211a0c50f0e81bff8a4fba` |
| Multis | `cc24f8fe65890c13f385b3aafa44815a328226d71acfff41276ce7835b4990f3` |

The packaged Phase 3 rollback reproduced the original reference databases and all tracked assets (19.7 s singles, 50.3 s multis). Focused tests passed 795 cases with one skip. The new app was ad hoc signed and locally verified. No distribution signing or notarization was performed.
