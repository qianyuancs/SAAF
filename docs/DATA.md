# Data contract

## Manifest

A JSON list contains one row per bi-temporal sample. This example is a schema illustration, not a real training sample:

```json
[
  {
    "zone": "example",
    "image_id": "000001",
    "split": "train",
    "i1": "images/000001_A.png",
    "i2": "images/000001_B.png",
    "source": "herbaceous vegetation",
    "target": "bare soil",
    "instruction": "Replace the herbaceous vegetation with bare soil.",
    "change_mask": "labels/000001.png"
  }
]
```

`zone` is optional. With a zone, the output ID is `zone_image_id`; otherwise it is `image_id`. IDs must be unique and must not contain path separators. Existing manifests with absolute paths work directly. Relative image/mask paths resolve against the manifest directory, or against an explicit `--data-root`.

`source` and `target` must match the original class-map strings. The detector consumes these parsed classes; it does not perform arbitrary natural-language parsing online. `instruction` is used by the teacher's no-change and diagnostic parsing. Caption-declared no-change rows follow the original `is_nochange` / `other -> other` convention. Do not infer a no-change training label by reading a GT mask.

`change_mask` is opened only by evaluation. Prediction does not need it. Training and validation use only image pairs, source/target IDs and cached teacher scores.

## Class map

`class_to_id` must assign foreground names contiguous IDs 1..N. ID 0 is reserved for background. The exact ordering matters for historical checkpoints. The checkpoint also stores source and target frozen text-feature buffers.

The included Flair map is copied from the experiment server. The WHU map should be exported from the matching checkpoint with `tools/export_class_map.py` or copied from the original WHU experiment. It is not inferred from alphabetic order.

## Original split counts

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| Flair-RSGen | 31,482 | 5,390 | 8,889 |
| WHU-CDC clean | 5,230 | 650 | 654 |

Preserve the original manifest. Counts alone do not prove dataset identity. Historical LEVIR-MCI runs whose directory names contained `whu` must not be substituted for WHU-CDC experiments.

## Image and score preprocessing

- PNG/JPEG RGB inputs are decoded directly. TIFF RGB inputs retain the original per-channel 2nd/98th percentile stretch.
- Images are resized with bicubic interpolation and normalized using ImageNet mean/std.
- The detector receives `[normalize(I1), normalize(I2), abs(normalize(I2)-normalize(I1))]`.
- The teacher uses RGB differences before ImageNet normalization.
- Cached scores are 8-bit grayscale PNGs decoded as `value/255`, with the original bilinear resize. The training foreground is `score >= 0.25`.
- GT masks are resized with nearest-neighbor interpolation and binarized as `value > 0`.

Image data, full manifests and trained weights are not included in this code snapshot. Prepare these assets from the experiment release; the legacy generation archive is not a replacement for the fixed evaluation manifests.
