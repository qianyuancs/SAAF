# Validation of the reorganized code

## Completed locally

- CPU forward comparison with the supplied original source: conditioned and plain detector outputs (`binary`, `coarse_binary`, `sem1`, `sem2`) match exactly under the same synthetic weights and inputs.
- BCE, Dice and semantic objective values and gradients match exactly for empty, full and mixed teacher foregrounds, with semantic weights 0 and 0.5.
- All 256 combinations of 2x2 binary prediction/reference masks match the original metric function.
- Tests verify class-map/variant mismatch rejection, refusal to silently drop missing pseudo scores, and a one-epoch synthetic training → checkpoint → evaluation → mask-free prediction flow.

The local comparison used PyTorch 2.6 CPU and synthetic inputs. The server checks below additionally use the original trained checkpoints and real Flair-RSGen data.

## Completed on the experiment server (2026-09-15)

Both original detector checkpoints loaded strictly, with zero missing or unexpected keys.

- CPU parity in the original environment (PyTorch 1.13.1+cu117, NumPy 1.26.4): all four output heads match the supplied original model exactly on the same eight real samples for each checkpoint. This is eight distinct samples, or sixteen checkpoint/sample combinations. Both implementations use the same input preprocessing function in this check.
- Full CUDA evaluation with the reorganized evaluator: each checkpoint completed 8,889 test samples, with zero failures and a binary threshold of 0.5.

| Checkpoint | IoU (%) | Precision (%) | Recall (%) | F1 (%) |
|---|---:|---:|---:|---:|
| Full SAAF | 73.22 | 75.98 | 92.90 | 80.83 |
| D_TCL pseudo-mask + plain | 66.14 | 66.48 | 95.98 | 74.07 |

The plain checkpoint SHA-256 and all ten saved metric/area fields match the earlier result exactly. Full SAAF agrees with the recorded paper IoU/F1 at the reported precision; full-precision equality to an earlier full-model JSON is not established here. These checks evaluate existing weights, rather than retraining the models.

Evidence: [complete test reports](validation/flair_server_full_test_20260915.json) and [selected-sample parity](validation/flair_server_checkpoint_parity_20260915.json). The evidence was supplied as terminal output by the experiment owner.

## Verify a real checkpoint on the experiment server

No training is needed. With this repository in `/root/autodl-tmp/SAAF_release_candidate`:

```bash
cd /root/autodl-tmp/SAAF_release_candidate
python tools/verify_against_original.py --original-root /root/autodl-tmp/tcl --checkpoint /root/autodl-tmp/tcl/output/tdbi_pseudo_student/student_textname_spat_asymdice035065_real3w_plus_nochange6k_v1/best.pth --manifest /root/autodl-tmp/tcl/output/tdbi_nochange_hardneg/tdbi_real3w_plus_nochange6k_manifest_v2_nochange_other.json --class-map /root/autodl-tmp/tcl/output/tdbi_dg_class_map_flair.json --variant conditioned --samples 8 --output outputs/verification/flair_checkpoint.json
```

Use `--variant plain` with the matching plain checkpoint. This checks strict key compatibility and all output heads for selected actual test images. It is not a full split evaluation.

## Complete test split

```bash
python -m saaf evaluate --manifest /root/autodl-tmp/tcl/output/tdbi_nochange_hardneg/tdbi_real3w_plus_nochange6k_manifest_v2_nochange_other.json --class-map /root/autodl-tmp/tcl/output/tdbi_dg_class_map_flair.json --checkpoint /root/autodl-tmp/tcl/output/tdbi_pseudo_student/student_textname_spat_asymdice035065_real3w_plus_nochange6k_v1/best.pth --variant conditioned --dataset Flair-RSGen --expected-count 8889 --out-root outputs/verification/flair_full_test
```

The expected recorded full-model macro IoU/F1 are 73.22/80.83 percent. Compare full-precision saved metrics and per-sample results where available. For WHU, use its own manifest, class map, checkpoint and `--expected-count 654`; the recorded full-model values are 81.55/84.28 percent.

The supplied review ZIP did not include trained weights or image data; real-data checks were executed by the experiment owner on the server. WHU checkpoint evaluation, full TCL adaptation training, full teacher regeneration and a fresh environment installation have not been validated by these checks. Short real-data student and TCL training checks are reported below. The archived generation project still requires its external dependencies. See data_generation/README.md.


## Teacher and frozen text-feature verification

The experiment owner generated four change samples and two no-change samples with the original and reorganized agreement teachers. All six completed successfully. After the text-export fix below, the resumed comparison passed:

- Saved 8-bit teacher scores match the original implementation exactly: zero differing pixels on every selected sample.
- Saved teacher scores also match the historical cache exactly on all six samples.
- Training-mask thresholding at 0.25 is correct; no-change scores are zero.
- The exported 20-by-512 text table exactly matches both source and target feature buffers in the Full SAAF checkpoint. Maximum absolute error is 0.0, not merely within the stated numerical tolerance.

The server used PyTorch 1.13.1+cu117 and NumPy 1.26.4 with CUDA available. This is a selected-sample teacher check and a complete class text-table check, not full teacher regeneration or TCL adaptation training. Historical cache metadata did not record a TCL checkpoint hash; score equality is established for these samples. Evidence: [server comparison](validation/flair_teacher_verified_20260915.json).

### Text-export compatibility fix

TCL overrides train() without returning self, so inherited eval() returns None. Text export now calls to(device) and eval() separately, retaining the model reference. The targeted test in tests/test_text_table.py covers this behavior, class ordering and feature normalization. Server export and comparison passed after the fix; existing teacher outputs were reused.


## Consolidated verification runner

A separate validation bundle schedules 42 checks in the original experiment environment. It reuses verified full Flair results when checkpoint hashes and relevant source files still match, then tests real-data student training, evaluation and mask-free prediction; other teacher variants; WebDataset construction; and TCL adaptation. Each stage has its own log and bounded runtime. Missing WHU or historical generation materials are reported separately. The owner's server subsequently passed the functional checks summarized below.

`saaf adapt --smoke-test` explicitly overrides the preserved training schedule to three updates (steps 0, 1 and 2), batch size 2 and zero loader workers. A model-only initialization is required to prevent restoring an old training step. Without the flag, the original command is unchanged. The runner creates independent synthetic image-text fixtures for this software check and marks the resulting checkpoint as non-experimental.

For `evaluate.task=[]`, the TCL training loop now omits average mIoU instead of computing a mean over an empty list. No fabricated validation metric is emitted; the training objective is unchanged. A regression test covers this case.


## Consolidated server outcome

The experiment owner supplied the terminal summary for `check.syrbbx6m`: 38 PASS, two REVIEW, one MISSING, one BLOCKED, and zero FAILED stages. The full log archive has now been received and checked; all 85 report/configuration files were read. TCL_SMOKE_ONLY/config.json contains YAML, matching the upstream naming convention. [Recorded status](validation/consolidated_server_status_20260915.json).

The three student variants each passed one epoch of real-data training (eight training and four validation samples, four optimizer updates), checkpoint validation, evaluation of four test samples, and prediction without GT. Semantic-only, RGB-only and arithmetic teachers each matched their original implementation on six samples. The score-root evaluation entry point and construction of eight synthetic WebDataset records passed. TCL completed three adaptation updates on those separate synthetic fixtures and saved a finite checkpoint with nonzero optimizer moments. These are software checks, not new paper experiments.

The overall status is INCOMPLETE because pip check reported OpenCV/NumPy and Hugging Face dependency conflicts, this server lacks the WHU manifest/class map/checkpoint, and the external HySCDG generation checkout still needs source and runtime review. All listed module-import probes succeeded. Existing-environment functionality does not establish that the dependency set is consistent or that a fresh installation works. No packages were changed during validation.


The received HySCDG source resolves the location of the previously missing src/utils.py. A subsequent collection found the current frontend in /root/autodl-tmp/TDBi-RSGen-code. All eight supplied files match the release archive after newline normalization, including try_text_to_img3.py and auto_genetae_text.py. The six Python files also parse and match structurally. No frontend replacement is required. [Comparison evidence](validation/generation_frontend_parity_20260915.json). This resolves source discovery; generation dependency/runtime validation and historical dataset provenance remain distinct checks. See data_generation/README.md.
