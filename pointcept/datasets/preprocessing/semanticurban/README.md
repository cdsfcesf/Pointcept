# SemanticUrban → Pointcept

The local `data/semanticurban/raw` contains the released **5 cm voxelized**
`npy_05` package, rather than the original dense TXT scans. The official lists
contain 105 training, 15 validation, and 30 test scenes. Each scene has XYZ, RGB,
intensity, semantic labels, and a dense-to-voxel inverse index. The local label
arrays are float32, but contain integer-valued raw IDs.
The inspected package contains 264,952,825 voxelized points and 3,783,972,741
dense inverse-index entries across the 150 scenes.

Dataset and label reference:
[official SemanticUrban repository](https://github.com/YuanFangFF/SemanticUrban#semantic-classes).

## Convert

Run from the repository root with NumPy installed:

```bash
python pointcept/datasets/preprocessing/semanticurban/preprocess_semanticurban.py
```

Defaults: `--raw-root data/semanticurban/raw --output-root data/semanticurban`.
The script validates split disjointness, required input files, array alignment,
finite values, RGB range, and integer-valued labels. It saves:

```text
data/semanticurban/
├── raw/                          # original arrays and split lists, retained
├── train/<scene>/
│   ├── coord.npy                 # float32 [N, 3], metres
│   ├── color.npy                 # float32 [N, 3], RGB in [0, 255]
│   ├── normal.npy                # float32 [N, 3], all zeros
│   ├── strength.npy              # float32 [N, 1], original intensity
│   ├── segment.npy               # int32 [N], 0..22; -1 ignored
│   └── metadata.json             # source signatures, counts, bounds, options
├── val/<scene>/...
├── test/<scene>/...
└── preprocess_summary.json       # split membership and label histograms
```

Use `DefaultDataset` directly; no dataset registration is needed. Coordinates,
RGB, point order and point count are preserved. There is no second voxelization
or coordinate rescaling during conversion. Raw `0` maps to `-1`; raw `1..23`
map to `0..22`. Intensity values are preserved without extra normalization.

Normals are zero placeholders, matching CBIMS and the existing SemanticKITTI
loader. No normal estimation or Open3D dependency is needed. To replace a
previous conversion with estimated normals, rerun with `--overwrite`.

`*_reidx.npy` indexes the **dense** cropped cloud, so its length differs from N.
It stays in `raw/npy_05` and is not fed to Pointcept as a per-point feature or
training inverse. Since conversion preserves point order, it remains usable to
back-project predictions: `dense_prediction = prediction[reidx.reshape(-1)]`.

Completed scenes with matching source signatures and options are skipped on
reruns. Use `--overwrite` to replace changed or incomplete converted scenes.
To run a small check without processing everything:

```bash
python pointcept/datasets/preprocessing/semanticurban/preprocess_semanticurban.py \
  --output-root /tmp/semanticurban-smoke \
  --scenes Job_010_002 Job_010_022 Job_010_024
```

## Visualize

With Matplotlib and Plotly installed:

```bash
python tools/visualize_semanticurban.py
```

This selects one scene per split with many person/vehicle points and writes to
`outputs/semanticurban/`:

- PNG: matching oblique views of RGB, semantic classes, and rejection positives.
- HTML: self-contained interactive 3D view with RGB/semantic/rejection buttons.
- PLY: XYZ, RGB, `label` (0..22 or -1), and `rejection` (17 or -1), for CloudCompare.
- `selection.json`: full-scene class counts, sample counts, palette, and seed.

PNG/PLY exports contain at most 200,000 uniformly sampled points per scene;
HTML contains at most 50,000. Use `--max-points`, `--html-max-points`, `--seed`,
or `--scenes <scene> ...` to change these choices. Sampling affects previews only.

## CBIMS rejection fine-tuning

`configs/utonia/semseg-utonia-v1m1-7g-cbims-semanticurban-rejection-ft.py` is a
copy of `semseg-utonia-v1m1-7f-cbims-skitti-rejection-ft.py` with only the outdoor
dataset, label mapping, and corresponding comments/command changed.

| SemanticUrban classes | Raw IDs | Converted IDs | CBIMS target |
| --- | --- | --- | --- |
| Shrub, tree, grass | 10, 11, 12 | 9, 10, 11 | 17 (`other`) |
| Person | 14 | 13 | 17 |
| Car, truck, other vehicle | 15, 16, 17 | 14, 15, 16 | 17 |
| Motorcycle, bicycle | 19, 20 | 18, 19 | 17 |
| Everything else, including distortion/reflections | remaining | remaining | -1 (ignored) |

The CBIMS checkpoint, model, frozen backbone, optimizer, augmentations,
validation/test datasets, 9:1 CBIMS/outdoor batch ratio, and 0.2 outdoor scale
are retained. The existing squared crop distance of 25 corresponds to a 25 m
raw radius at scale 0.2, before random scaling. SemanticUrban contributes only
its official training split. The conversion supplies real RGB and zero normal
placeholders to the nine-channel input.

```bash
bash scripts/train.sh -m 1 -g 8 -d utonia \
  -c semseg-utonia-v1m1-7g-cbims-semanticurban-rejection-ft \
  -n semseg-utonia-v1m1-7g-cbims-semanticurban-rejection-ft
```
