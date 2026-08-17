_base_ = ["./semseg-utonia-v1m1-7c-cbims-ft.py"]

# CBIMS + nuScenes nuisance-class experiment.
# MultiDatasetTrainer samples batches according to each sub-dataset's `loop`:
# CBIMS loop=4 and nuScenes loop=1 gives an 80% / 20% batch ratio.
train = dict(type="MultiDatasetTrainer")

num_classes = 21
ignore_index = -1
cbims_scale_factor = 0.5
nuscenes_scale_factor = 0.2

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

# Native nuScenes labels:
#  1 bicycle, 2 bus, 3 car, 4 construction_vehicle, 5 motorcycle,
#  6 pedestrian, 8 trailer, 9 truck, 15 vegetation.
# Only the three nuisance categories are supervised; all other labels are ignored.
nuscenes_to_cbims = [
    ignore_index,  # barrier
    20,  # bicycle -> vehicle
    20,  # bus -> vehicle
    20,  # car -> vehicle
    20,  # construction_vehicle -> vehicle
    20,  # motorcycle -> vehicle
    19,  # pedestrian -> person
    ignore_index,  # traffic_cone
    20,  # trailer -> vehicle
    20,  # truck -> vehicle
    ignore_index,  # driveable_surface
    ignore_index,  # other_flat
    ignore_index,  # sidewalk
    ignore_index,  # terrain
    ignore_index,  # manmade
    18,  # vegetation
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
    dict(type="SphereCrop", point_max=153600, mode="random"),
    dict(type="CenterShift", apply_z=False),
    dict(type="NormalizeColor"),
    dict(type="ToTensor"),
    dict(
        type="Collect",
        keys=("coord", "grid_coord", "segment"),
        feat_keys=("coord", "color", "normal"),
    ),
]

nuscenes_train_transform = [
    dict(type="SegmentRemap", mapping=nuscenes_to_cbims),
    dict(type="RandomScale", scale=[nuscenes_scale_factor, nuscenes_scale_factor]),
    dict(
        type="RandomRotate",
        angle=[-1, 1],
        axis="z",
        center=[0, 0, 0],
        p=0.5,
    ),
    dict(type="RandomScale", scale=[0.9, 1.1]),
    dict(type="RandomFlip", p=0.5),
    dict(type="RandomJitter", sigma=0.0025, clip=0.01),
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

nuscenes_val_transform = [
    dict(type="SegmentRemap", mapping=nuscenes_to_cbims),
    dict(type="RandomScale", scale=[nuscenes_scale_factor, nuscenes_scale_factor]),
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
                loop=4,
            ),
            dict(
                type="NuScenesImagePointDataset",
                split="train",
                data_root="data/nuscenes",
                if_sweep=False,
                if_img=False,
                crop_h=518,
                crop_w=518,
                patch_size=14,
                transform=nuscenes_train_transform,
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
        dict(
            type="NuScenesImagePointDataset",
            split="val",
            data_root="data/nuscenes",
            if_sweep=False,
            if_img=False,
            crop_h=518,
            crop_w=518,
            patch_size=14,
            transform=nuscenes_val_transform,
            test_mode=False,
            ignore_index=ignore_index,
        ),
    ],
    extra_val_cfg=[
        dict(
            num_classes=14,
            class_mapping=[12, 1, 1, 2, 4, 0, 12, 5, 12, 3, 12, 12, 12,
                           12, 12, 12, 12, 12, 12, 12, 12],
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
#   -c semseg-utonia-v1m1-7d-cbims-nuscenes-ft \
#   -n semseg-utonia-v1m1-7d-cbims-nuscenes-ft \
#   -r true \
#   -w /home/liyunfei/Pointcept/exp/utonia/pretrain-utonia-v1m1-0-base_stagev2.pth
