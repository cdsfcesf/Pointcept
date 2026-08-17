_base_ = ["./semseg-utonia-v1m1-7c-cbims-ft.py"]

# CBIMS + SemanticKITTI nuisance-class experiment.
# MultiDatasetTrainer samples batches according to each sub-dataset's `loop`:
# CBIMS loop=4 and SemanticKITTI loop=1 gives an 80% / 20% batch ratio.
train = dict(type="MultiDatasetTrainer")

num_classes = 21
ignore_index = -1
cbims_scale_factor = 0.5
skitti_scale_factor = 0.2

class_names = [
    "nan",
    "floor",
    "roof",
    "beam",
    "door",
    "wall",
    "wallopening",
    "window",
    "curtainwall",
    "column",
    "stair",
    "railing",
    "furniture",
    "lightingfixture",
    "pipe",
    "equipment",
    "site",
    "other",
    "vegetation",
    "person",
    "vehicle",
]

# Native SemanticKITTI learning labels:
# 0-4 vehicle types, 5-7 person/rider types, 14 vegetation, 15 trunk.
# Only the three nuisance categories are supervised; all other labels are ignored.
skitti_to_cbims = [
    20,  # car -> vehicle
    20,  # bicycle -> vehicle
    20,  # motorcycle -> vehicle
    20,  # truck -> vehicle
    20,  # other-vehicle -> vehicle
    19,  # person -> person
    19,  # bicyclist -> person
    19,  # motorcyclist -> person
    ignore_index,  # road
    ignore_index,  # parking
    ignore_index,  # sidewalk
    ignore_index,  # other-ground
    ignore_index,  # building
    ignore_index,  # fence
    18,  # vegetation
    18,  # trunk -> vegetation
    ignore_index,  # terrain
    ignore_index,  # pole
    ignore_index,  # traffic-sign
]

model = dict(num_classes=num_classes)

cbims_train_transform = [
    dict(type="RandomScale", scale=[cbims_scale_factor, cbims_scale_factor]),
    dict(type="CenterShift", apply_z=True),
    dict(type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=1.0),
    dict(
        type="RandomRotate",
        angle=[-1, 1],
        axis="z",
        center=[0, 0, 0],
        p=0.5,
    ),
    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
    dict(type="RandomScale", scale=[0.9, 1.1]),
    dict(type="RandomFlip", p=0.5),
    dict(type="RandomJitter", sigma=0.0025, clip=0.01),
    dict(type="ElasticDistortion", distortion_params=[[0.1, 0.2], [0.4, 0.8]]),
    dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
    dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
    dict(type="ChromaticJitter", p=0.95, std=0.05),
    dict(
        type="GridSample",
        grid_size=0.01,
        hash_type="fnv",
        mode="train",
        return_grid_coord=True,
    ),
    dict(type="SphereCrop", sample_rate=0.6, mode="random"),
    dict(type="SphereCrop", point_max=102400, mode="random"),
    dict(type="CenterShift", apply_z=False),
    dict(type="NormalizeColor"),
    dict(type="ToTensor"),
    dict(
        type="Collect",
        keys=("coord", "grid_coord", "segment"),
        feat_keys=("coord", "color", "normal"),
    ),
]

skitti_train_transform = [
    dict(type="SegmentRemap", mapping=skitti_to_cbims),
    dict(type="RandomScale", scale=[skitti_scale_factor, skitti_scale_factor]),
    dict(
        type="RandomRotate",
        angle=[-1, 1],
        axis="z",
        center=[0, 0, 0],
        p=0.5,
    ),
    dict(type="RandomScale", scale=[0.9, 1.1]),
    dict(type="RandomFlip", p=0.5),
    dict(type="RandomJitter", sigma=0.001, clip=0.004),
    dict(type="SphereCrop", point_max=102400, mode="random"),
    dict(
        type="GridSample",
        grid_size=0.01,
        hash_type="fnv",
        mode="train",
        return_grid_coord=True,
    ),
    dict(type="NormalizeColor"),
    dict(type="ToTensor"),
    dict(
        type="Collect",
        keys=("coord", "grid_coord", "segment"),
        feat_keys=("coord", "color", "normal"),
    ),
]

skitti_val_transform = [
    dict(type="SegmentRemap", mapping=skitti_to_cbims),
    dict(type="RandomScale", scale=[skitti_scale_factor, skitti_scale_factor]),
    dict(type="Copy", keys_dict={"segment": "origin_segment"}),
    dict(
        type="GridSample",
        grid_size=0.01,
        hash_type="fnv",
        mode="train",
        return_grid_coord=True,
        return_inverse=True,
    ),
    dict(type="NormalizeColor"),
    dict(type="ToTensor"),
    dict(
        type="Collect",
        keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
        feat_keys=("coord", "color", "normal"),
    ),
]

data = dict(
    num_classes=num_classes,
    ignore_index=ignore_index,
    names=class_names,
    train=dict(
        _delete_=True,
        type="ConcatDataset",
        datasets=[
            dict(
                type="S3DISDataset",
                split=(
                    "Part_1",
                    "moredata_border3/BIMIT_Sample",
                    "moredata_border3/MP_Sample_Point_Cloud",
                    "moredata_border3/A-040_lower",
                    "moredata_border3/A-040_upper",
                ),
                data_root="data/cbims",
                transform=cbims_train_transform,
                test_mode=False,
                loop=9,
            ),
            dict(
                type="SemanticKITTIColorNormalDataset",
                split="train",
                data_root="data/semantic_kitti",
                transform=skitti_train_transform,
                test_mode=False,
                ignore_index=ignore_index,
                loop=1,
            ),
        ],
    ),
    extra_val=[
        dict(
            type="S3DISDataset",
            split="Part_2",
            data_root="data/bimnet",
            transform=[
                dict(type="RandomScale", scale=[0.5, 0.5]),
                dict(type="CenterShift", apply_z=True),
                dict(type="Copy", keys_dict={"segment": "origin_segment"}),
                dict(
                    type="GridSample",
                    grid_size=0.01,
                    hash_type="fnv",
                    mode="train",
                    return_grid_coord=True,
                    return_inverse=True,
                ),
                dict(type="CenterShift", apply_z=False),
                dict(type="NormalizeColor"),
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=(
                        "coord",
                        "grid_coord",
                        "segment",
                        "origin_segment",
                        "inverse",
                    ),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            test_mode=False,
        ),
        dict(
            type="S3DISDataset",
            split="val_moredata/parking_Navvis",
            data_root="data/cbims",
            transform=[
                dict(type="RandomScale", scale=[0.5, 0.5]),
                dict(type="CenterShift", apply_z=True),
                dict(type="Copy", keys_dict={"segment": "origin_segment"}),
                dict(
                    type="GridSample",
                    grid_size=0.01,
                    hash_type="fnv",
                    mode="train",
                    return_grid_coord=True,
                    return_inverse=True,
                ),
                dict(type="CenterShift", apply_z=False),
                dict(type="NormalizeColor"),
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=(
                        "coord",
                        "grid_coord",
                        "segment",
                        "origin_segment",
                        "inverse",
                    ),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            test_mode=False,
        ),
        # dict(
        #     type="SemanticKITTIColorNormalDataset",
        #     split="val",
        #     data_root="data/semantic_kitti",
        #     transform=skitti_val_transform,
        #     test_mode=False,
        #     ignore_index=ignore_index,
        # ),
    ],
    extra_val_cfg=[
        dict(
            num_classes=14,
            class_mapping=[
                12,
                1,
                1,
                2,
                4,
                0,
                12,
                5,
                12,
                3,
                12,
                12,
                12,
                12,
                12,
                12,
                12,
                12,
                12,
                12,
                12,
            ],
            label_set=[0, 1, 2, 3, 4, 5],
            label_names=["wall", "slab", "beam", "column", "door", "window"],
        ),
        dict(
            num_classes=18,
            class_mapping=list(range(18)) + [17, 17, 17],
            label_set=list(range(18)),
            label_names=class_names[:18],
        ),
        dict(
            num_classes=num_classes,
            label_set=[18, 19, 20],
            label_names=["vegetation", "person", "vehicle"],
        ),
    ],
)

# scripts/train.sh -m 1 -g 8 -d utonia \
#   -c semseg-utonia-v1m1-7e-cbims-skitti-ft \
#   -n semseg-utonia-v1m1-7e-cbims-skitti-ft \
#   -r true \
#   -w /home/liyunfei/Pointcept/exp/utonia/pretrain-utonia-v1m1-0-base_stagev2.pth
