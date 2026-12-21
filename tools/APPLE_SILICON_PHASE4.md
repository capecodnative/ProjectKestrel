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
