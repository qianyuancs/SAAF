# Reproduction settings

## Supervision-matched detector settings

| Setting | `pseudo --teacher` | `train --variant` | `train --sem-weight` |
|---|---|---|---:|
| SAAF full | agreement | conditioned | 0.5 |
| Semantic only + conditioned | semantic | conditioned | 0.5 |
| Agreement + plain | agreement | plain | 0.0 |
| D_TCL pseudo-mask + plain | semantic | plain | 0.0 |
| Agreement + conditioned, no auxiliary semantics | agreement | conditioned | 0.0 |

Generate training and validation scores separately for each teacher root. Keep the same manifest, image size, TCL-DA checkpoint and optimization settings across matched rows. `configs/experiments.json` records these factor settings. Plain removes sample-specific caption tokens and auxiliary semantic supervision jointly; it retains all conditioning/refinement modules, including their caption-independent biases.

For direct TCL-DA, generate semantic teacher scores on the test split and evaluate the cached scores, without detector training:

```bash
python -m saaf pseudo --manifest data/flair/manifest.json --class-map configs/class_maps/flair.json --tcl-checkpoint checkpoints/tcl_da.pth --teacher semantic --split test --score-smooth 5 --out-root outputs/pseudo/flair_semantic
python -m saaf evaluate --manifest data/flair/manifest.json --class-map configs/class_maps/flair.json --score-root outputs/pseudo/flair_semantic --threshold 0.25 --expected-count 8889 --out-root outputs/eval/flair_direct
```

The historical WHU semantic-only supplement explicitly sets smoothing to 5. Its component-selection area arguments affect diagnostic component masks, not `change_score.png` or detector training.

## Internal teacher variants

`pseudo --teacher rgb` and `pseudo --teacher arithmetic` dispatch to the supplied RGB-only and arithmetic-ablation generators. They preserve their original formulas. Use the exact experiment settings when comparing with a published ablation row; do not treat arbitrary new runs as the recorded result.

## Loss details

The balanced BCE averages foreground and background pixels per sample before applying weights 0.35 and 0.65. If only one group is present, its loss receives weight 1. Dice is evaluated only on samples with a nonempty teacher foreground. Each semantic head is supervised on teacher-foreground pixels, and the two heads are averaged. The full objective uses Dice weight 0.5 and semantic weight 0.5.

The reorganized runner keeps the same FP32 epoch computation as the final experiment trainer. It removes unused seed-label calculations and legacy loss arguments. Missing teacher files cause an error instead of silently shortening the training split. Validation uses pseudo scores, not reference masks.

## Provenance notes

- The saved student `config.json` in the old implementation omitted some effective fields because a wrapper changed the objective after argument parsing. The release stores the effective threshold and loss weights explicitly.
- The saved TCL adaptation file was named `config.json` but contained YAML. It is preserved as `docs/provenance/tcl_da_effective_config.yaml`.
- That configuration declares 14,664 single-image/text records. This field alone does not establish a count of unique generated bi-temporal pairs. The release requires the actual WebDataset count from `metadata.json` and does not silently equate it with the paper's approximate 5.8K auxiliary sample description.
- The generator's source-class prompt is `aerial remote sensing image of {class}`; the student's frozen class-name table uses `aerial image of {class}`. This difference is preserved.
