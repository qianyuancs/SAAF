# SAAF

**From Change Captions to Change Detection: Semantic-Appearance Agreement Framework for Remote Sensing Change Detection**

SAAF learns dense change maps from bi-temporal images and ordered source/target concepts parsed from change captions. A frozen TCL-DA teacher combines caption grounding with RGB differences to generate offline supervision. A text-conditioned detector predicts change maps from the same image pair and caption concepts.

**Release candidate.** The reorganized detector passes source comparisons for forward outputs, loss gradients and metric definitions. On the experiment server, the original Full SAAF and D_TCL + plain checkpoints each completed all 8,889 Flair-RSGen test samples with zero failures, reproducing the recorded IoU/F1 values (73.22/80.83 and 66.14/74.07). On six selected training samples, teacher scores match both the original implementation and historical caches pixel for pixel. Exported class text features also match the detector checkpoint exactly. The consolidated server checks also passed short real-data training for three student settings, prediction without GT, three additional teacher variants, WebDataset construction and three TCL adaptation updates on synthetic fixtures. Dependency conflicts and missing materials remain documented in the validation report. See [validation](docs/VALIDATION.md).

## Layout

```text
saaf/                    Detector, losses, data, training and inference
configs/                 Student settings, experiment variants and Flair class map
third_party/tcl/         TCL backend, tokenizer, adaptation and teacher routines
tools/                   Source-equivalence checks and checkpoint metadata export
tests/                   Behavioral and end-to-end CPU checks
docs/                    Data format, reproduction protocol and provenance
data_generation/legacy/ Previously published generation project, archived separately
```

## Installation

Run commands from this repository's root. Use a separate environment for the historical generation project.

The supplied Flair experiment environment uses Python 3.10, PyTorch 1.13.1+cu117, torchvision 0.14.1+cu117 and mmcv-full 1.7.0. The full recorded environment is in `docs/provenance/server_environment.json`.

```bash
conda create -n saaf python=3.10 -y
conda activate saaf
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
```

Detector training from an exported text table, evaluation and prediction use this environment without MMCV. To generate teacher scores, export TCL text features or adapt TCL, also install:

```bash
python -m pip install -r requirements/tcl.txt
python -m pip install mmcv-full==1.7.0 -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html
```

The wheel source above is for this PyTorch/CUDA combination. Keep an existing working `tdbi` environment when verifying original results. This release does not require MMSegmentation benchmark datasets: TCL adaptation runs with `evaluate.task=[]`.

## Data and checkpoints

Prepare the original split manifest and class map as described in [DATA.md](docs/DATA.md). The Flair class map is supplied. Recover the exact WHU class map from its checkpoint instead of guessing class order:

```bash
python tools/export_class_map.py --checkpoint checkpoints/whu_full.pth --output configs/class_maps/whu.json
```

Use the original TCL-DA checkpoint and detector checkpoints. They are not bundled in this source release. The original pretrained TCL initialization is available from the [upstream release](https://github.com/kakaobrain/tcl/releases/download/v1.0.0/tcl.pth); it is different from the domain-adapted TCL-DA checkpoint.

## Generate teacher supervision

```bash
python -m saaf pseudo --manifest data/flair/manifest.json --class-map configs/class_maps/flair.json --tcl-checkpoint checkpoints/tcl_da.pth --teacher agreement --split train --score-smooth 5 --out-root outputs/pseudo/flair_agreement
python -m saaf pseudo --manifest data/flair/manifest.json --class-map configs/class_maps/flair.json --tcl-checkpoint checkpoints/tcl_da.pth --teacher agreement --split val --score-smooth 5 --out-root outputs/pseudo/flair_agreement
```

The preserved teacher computes `sqrt(D_TCL * D_RGB)` with no final min-max normalization, followed by the requested smoothing. The final Flair pseudo-label metadata confirms a smoothing kernel of 5. Caption-declared no-change samples receive zero scores. Teacher scripts never use reference change masks to compute scores.

Training reads the quantized `change_score.png` and thresholds it at 0.25. `pseudo_mask.png` visualizes this target. `diagnostic_components.png` contains the legacy component-selection visualization; it does not define the training mask. See [REPRODUCTION.md](docs/REPRODUCTION.md) for the other teacher variants.

## Train the detector

```bash
python -m saaf text-table --class-map configs/class_maps/flair.json --tcl-checkpoint checkpoints/tcl_da.pth --output checkpoints/flair_text_table.pth
python -m saaf train --config configs/student.json --manifest data/flair/manifest.json --class-map configs/class_maps/flair.json --pseudo-root outputs/pseudo/flair_agreement --text-table checkpoints/flair_text_table.pth --output outputs/flair_full
```

The default objective is `0.35 * foreground BCE + 0.65 * background BCE + 0.5 * Dice + 0.5 * semantic CE`, with the original single-class and empty-foreground handling. Optimization uses FP32, AdamW, 30 epochs, batch size 8, learning rate 5e-5 and no learning-rate scheduler. Checkpoint selection uses pseudo-label validation loss. Ground-truth masks are never opened by the training dataset.

The reorganized runner records all effective loss settings. Its seed defaults to 0 for future repeatability; a fixed original student-training seed was not present in the supplied trainer. It does not claim bitwise reproduction of an old training trajectory.

## Evaluate or predict

```bash
python -m saaf evaluate --manifest data/flair/manifest.json --class-map configs/class_maps/flair.json --checkpoint outputs/flair_full/best.pth --variant conditioned --dataset Flair-RSGen --expected-count 8889 --out-root outputs/eval/flair_full
python -m saaf predict --manifest data/flair/inference_manifest.json --class-map configs/class_maps/flair.json --checkpoint outputs/flair_full/best.pth --variant conditioned --out-root outputs/predictions
```

Prediction requires image paths and source/target classes, but no ground-truth mask. The detector checkpoint contains the frozen text feature table, so TCL-DA is not loaded during prediction. The default detector threshold is 0.5.

For a legacy caption-blind checkpoint, explicitly use `--variant plain`. A plain checkpoint and a conditioned checkpoint can have identical parameter shapes; architecture alone cannot distinguish them.

## Paper results (%)

These are the recorded paper results. Full SAAF and D_TCL + plain on Flair-RSGen have also been re-evaluated with the reorganized code and original checkpoints; the other rows have not been re-evaluated in this release validation.

| Supervision-matched setting | Flair IoU | Flair F1 | WHU IoU | WHU F1 |
|---|---:|---:|---:|---:|
| TCL-DA direct | 61.08 | 68.21 | 79.78 | 82.22 |
| D_TCL pseudo-mask + plain | 66.14 | 74.07 | 43.65 | 46.61 |
| Semantic only + conditioned | 66.77 | 74.52 | 80.58 | 83.14 |
| Agreement + plain | 61.83 | 69.40 | 17.27 | 20.22 |
| Agreement + conditioned, semantic loss off | 72.84 | 80.48 | 81.59 | 84.31 |
| SAAF full | **73.22** | **80.83** | 81.55 | 84.28 |

Metrics are averaged per image. For an empty reference mask, IoU, precision, recall and F1 each equal 1 only when the prediction is also empty; otherwise they equal 0. Direct TCL-DA uses threshold 0.25. Detector results use threshold 0.5. Incomplete evaluations exit with an error.

## TCL domain adaptation

The adaptation samples are separate from detector training, validation and test data. Use the dedicated auxiliary data root, not the detector dataset directory.

```bash
python -m saaf build-webdataset --data-roots /path/to/auxiliary_generated_pairs --out-dir data/tcl_adaptation --image-size 512 --prompt-mode templates
```

Read `written_samples` in `data/tcl_adaptation/metadata.json`, then pass that count to adaptation:

```bash
python -m saaf adapt --webdataset data/tcl_adaptation --num-image-text-pairs COUNT_FROM_METADATA --initial-checkpoint checkpoints/tcl.pth --output outputs/tcl_da
```

The count is the number of **single-image/text records**, not the number of bi-temporal pairs. The preserved configuration uses 8,000 optimization steps, an 800-step warmup and batch size 16 on one GPU. The backend may download CLIP initialization weights on first use.

## Tests

```bash
python -m unittest discover -s tests -v
python tools/verify_against_original.py --original-root /path/to/original/tcl
```

Actual-checkpoint verification and full-test commands are documented in [VALIDATION.md](docs/VALIDATION.md). Source attribution and licenses are listed in [NOTICE.md](NOTICE.md).
