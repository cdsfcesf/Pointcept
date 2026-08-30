_base_ = ["../_base_/default_runtime.py"]

# Standalone CBIMS + nuScenes nuisance-class experiment.
# MultiDatasetTrainer samples batches according to each sub-dataset's `loop`:
# CBIMS loop=4 and nuScenes loop=1 gives an 80% / 20% batch ratio.
train = dict(type="MultiDatasetTrainer")

# Runtime settings
batch_size = 8
num_worker = 16
mix_prob = 0.8
clip_grad = 3.0
empty_cache = False
enable_amp = True
enable_wandb = False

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

model = dict(
    type="DefaultSegmentorV2",
    num_classes=num_classes,
    backbone_out_channels=54,
    backbone=dict(
        type="PT-v3m3",
        in_channels=9,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(54, 108, 216, 432, 576),
        enc_num_head=(3, 6, 12, 24, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(54, 108, 216, 432),
        dec_num_head=(3, 6, 12, 24),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        traceable=False,
        mask_token=False,
        enc_mode=False,
        freeze_encoder=False,
        rope_base=10,
        shift_coords=None,
        jitter_coords=1.1,
        rescale_coords=1.2,
    ),
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=ignore_index),
        dict(
            type="LovaszLoss",
            mode="multiclass",
            loss_weight=1.0,
            ignore_index=ignore_index,
        ),
    ],
    freeze_backbone=False,
)

# Optimizer and scheduler settings
epoch = 200
eval_epoch = 100
optimizer = dict(type="AdamW", lr=0.0001, weight_decay=0.01)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.0001, 0.00001],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
param_dicts = [dict(keyword="block", lr=0.0001)]

# Dataset settings
dataset_type = "S3DISDataset"
data_root = "data/cbims"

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

cbims_val_transform = [
    dict(type="RandomScale", scale=[cbims_scale_factor, cbims_scale_factor]),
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
        keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
        feat_keys=("coord", "color", "normal"),
    ),
]

cbims_test_transform = [
    dict(type="RandomScale", scale=[cbims_scale_factor, cbims_scale_factor]),
    dict(type="CenterShift", apply_z=True),
    dict(type="NormalizeColor"),
    dict(type="Copy", keys_dict={"segment": "origin_segment"}),
    dict(
        type="GridSample",
        grid_size=0.01,
        hash_type="fnv",
        mode="train",
        return_inverse=True,
    ),
]

cbims_test_aug_transform = [
    [
        dict(
            type="RandomRotateTargetAngle",
            angle=[angle],
            axis="z",
            center=[0, 0, 0],
            p=1,
        )
    ]
    for angle in (0, 1 / 2, 1, 3 / 2)
] + [
    [
        dict(
            type="RandomRotateTargetAngle",
            angle=[angle],
            axis="z",
            center=[0, 0, 0],
            p=1,
        ),
        dict(type="RandomScale", scale=[scale, scale]),
    ]
    for scale in (0.95, 1.05)
    for angle in (0, 1 / 2, 1, 3 / 2)
] + [[dict(type="RandomFlip", p=1)]]

cbims_test_cfg = dict(
    voxelize=dict(
        type="GridSample",
        grid_size=0.01,
        hash_type="fnv",
        mode="test",
        return_grid_coord=True,
    ),
    crop=None,
    post_transform=[
        dict(type="CenterShift", apply_z=False),
        dict(type="ToTensor"),
        dict(
            type="Collect",
            keys=("coord", "grid_coord", "index"),
            feat_keys=("coord", "color", "normal"),
        ),
    ],
    aug_transform=cbims_test_aug_transform,
)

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
    val=dict(
        type=dataset_type,
        split="Part_2",
        data_root=data_root,
        transform=cbims_val_transform,
        test_mode=False,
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
    test=dict(
        type=dataset_type,
        split="Part_2",
        data_root=data_root,
        transform=cbims_test_transform,
        test_mode=True,
        test_cfg=cbims_test_cfg,
    ),
)

hooks = [
    dict(
        type="CheckpointLoader",
        keywords="module.student.backbone",
        replacement="module.backbone",
    ),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", write_cls_iou=True),
    dict(type="CheckpointSaver", save_freq=1),
    dict(type="PreciseEvaluator", test_last=False),
]

# scripts/train.sh -m 1 -g 8 -d utonia \
#   -c semseg-utonia-v1m1-7d-cbims-nuscenes-ft \
#   -n semseg-utonia-v1m1-7d-cbims-nuscenes-ft \
#   -r true \
#   -w /home/liyunfei/Pointcept/exp/utonia/pretrain-utonia-v1m1-0-base_stagev2.pth
