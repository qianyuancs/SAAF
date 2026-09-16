# TDBi TCL Domain Adaptation

This package fine-tunes the original TCL teacher on TDBi-RSGen remote-sensing
image-text pairs without using any mask.

Training uses only:

```text
I1.tif
I2.tif
source / target / instruction text from all_instructions.json
```

Training does not read:

```text
change_mask.png
M1.tif
M2.tif
```

The generated webdataset contains single-image text pairs:

```text
I1 -> source-class prompt
I2 -> target-class prompt
```

After fine-tuning TCL, use the resulting checkpoint as the teacher checkpoint
for the no-map weak pseudo change pipeline.

## 1. Install Into TCL Repo

```bash
cd /root/autodl-tmp/tcl
unzip -o tdbi_tcl_domain_adapt_impl.zip
```

The config file is inside this package and can be used directly:

```text
tdbi_tcl_domain_adapt_impl/configs/tcl_tdbi.yml
```

## 2. Build TCL WebDataset From All TDBi Data

```bash
python tdbi_tcl_domain_adapt_impl/tools/make_tdbi_tcl_webdataset.py \
  --data-roots /root/autodl-tmp/TDBi-RSGen-data \
  --out-dir /root/autodl-tmp/tcl/data/tdbi_tcl_wds \
  --shard-size 1000 \
  --image-size 512 \
  --prompt-mode templates
```

This scans all legal `Z*` folders under `/root/autodl-tmp/TDBi-RSGen-data`.
It skips samples whose `I1.tif` or `I2.tif` is missing or still a Git-LFS
pointer.

Check the sample count:

```bash
python - <<'PY'
import json
meta = json.load(open("/root/autodl-tmp/tcl/data/tdbi_tcl_wds/metadata.json"))
print(meta)
PY
```

## 3. Fine-Tune TCL Teacher

Read the number of image-text pairs:

```bash
TDBI_LEN=$(python - <<'PY'
import json
meta = json.load(open("/root/autodl-tmp/tcl/data/tdbi_tcl_wds/metadata.json"))
print(meta["num_samples"])
PY
)
echo $TDBI_LEN
```

Smoke run:

```bash
torchrun --standalone --nproc_per_node=1 main.py \
  --cfg tdbi_tcl_domain_adapt_impl/configs/tcl_tdbi.yml \
  --resume checkpoints/tcl.pth \
  --output output/tdbi_tcl_da \
  --tag smoke \
  --batch-size 16 \
  --opts \
    data.dataset.meta.tdbi.length=$TDBI_LEN \
    train.total_steps=1000 \
    train.warmup_steps=100 \
    train.ust_steps=1000 \
    evaluate.eval_freq=500
```

Formal run:

```bash
torchrun --standalone --nproc_per_node=1 main.py \
  --cfg tdbi_tcl_domain_adapt_impl/configs/tcl_tdbi.yml \
  --resume checkpoints/tcl.pth \
  --output output/tdbi_tcl_da \
  --tag full \
  --batch-size 16 \
  --opts \
    data.dataset.meta.tdbi.length=$TDBI_LEN \
    train.total_steps=8000 \
    train.warmup_steps=800 \
    train.ust_steps=8000 \
    evaluate.eval_freq=1000
```

`train.ust_steps=total_steps` means TCL adapts only the masker decoder and
sim2mask layers while keeping the masker backbone frozen. This is the safest
first domain-adaptation setting.

The resulting checkpoint is:

```text
/root/autodl-tmp/tcl/output/tdbi_tcl_da/full/checkpoint.pth
```

Use this to confirm the exact path:

```bash
find output/tdbi_tcl_da -name checkpoint.pth
```

## 4. Use Adapted TCL In Weak Change Pipeline

Replace the teacher checkpoint:

```bash
--tcl-checkpoint /root/autodl-tmp/tcl/output/tdbi_tcl_da/full/checkpoint.pth
```

For example:

```bash
python tdbi_tcl_weak_pseudo_impl/tools/train_tdbi_weak_pseudo.py \
  --manifest output/tdbi_weak_manifest_all_no_map.json \
  --class-map output/tdbi_weak_class_map.json \
  --tcl-checkpoint /root/autodl-tmp/tcl/output/tdbi_tcl_da/full/checkpoint.pth \
  --output output/tdbi_weak_pseudo/spatial_strict_da_tcl_256 \
  --image-size 256 \
  --batch-size 4 \
  --epochs 20 \
  --lr 1e-4 \
  --num-workers 2 \
  --pseudo-topk 0.05 \
  --pseudo-smooth-kernel 15 \
  --pseudo-min-score 0.12 \
  --source-power 1.5 \
  --target-power 1.5 \
  --change-power 1.2 \
  --outside-weight 0.3 \
  --spatial-weight 0.08 \
  --outside-dilate-kernel 17 \
  --spatial-loss-kernel 9 \
  --hidden 256 \
  --cost-dim 64 \
  --spatial-kernel 9 \
  --class-heads 4 \
  --amp
```
