_base_ = ["../_base_/default_runtime.py"]

# Binary lighting-fixture specialist. Class 0 is every non-fixture CBIMS class;
# class 1 is the original CBIMS class 13 (lightingfixture).
batch_size = 18  # total batch size across all GPUs
num_worker = 36
mix_prob = 0.8
empty_cache = False
enable_amp = True
clip_grad = 1.0

enable_wandb = False

num_classes = 2
ignore_index = -1
grid_size = 0.005
scale_factor = 0.5
lightingfixture_label = 13
binary_mapping = [0] * 18
binary_mapping[lightingfixture_label] = 1

# LitePT v1m2 is the decoder-enabled LitePT-v1 configuration.
model = dict(
    type="DefaultSegmentorV2",
    num_classes=num_classes,
    backbone_out_channels=72,
    backbone=dict(
        type="LitePT-v1",
        in_channels=6,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_conv=(True, True, True, False, False),
        enc_attn=(False, False, False, True, True),
        enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
        dec_patch_size=(1024, 1024, 1024, 1024),
        dec_conv=(True, True, True, False),
        dec_attn=(False, False, False, True),
        dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enc_mode=False,
    ),
    criteria=[
        # Keep the positive weight modest: the deployment fusion should favor
        # high precision instead of allowing the specialist to overwrite walls.
        dict(
            type="CrossEntropyLoss",
            weight=[1.0, 4.0],
            loss_weight=1.0,
            ignore_index=ignore_index,
        ),
        dict(
            type="LovaszLoss",
            mode="multiclass",
            loss_weight=1.0,
            ignore_index=ignore_index,
        ),
    ],
)

# 200 effective dataset passes, grouped into 50 evaluation/checkpoint epochs.
epoch = 400
eval_epoch = 50
optimizer = dict(type="AdamW", lr=0.006, weight_decay=0.05)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.006, 0.0006],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
param_dicts = [dict(keyword="block", lr=0.0006)]

dataset_type = "S3DISDataset"
data_root = "data/cbims"
train_split = (
    "Part_1",
    "moredata_border3/BIMIT_Sample",
    "moredata_border3/MP_Sample_Point_Cloud",
    # Repeat fixture-rich sources once. DefaultDataset preserves duplicate split
    # entries, increasing fixture-bearing scenes without dropping hard negatives.
    "moredata_border3/BIMIT_Sample",
    "moredata_border3/MP_Sample_Point_Cloud",
    "moredata_border3/A-040_lower",
    "moredata_border3/A-040_upper",
)

data = dict(
    num_classes=num_classes,
    ignore_index=ignore_index,
    names=["background", "lightingfixture"],
    train=dict(
        type=dataset_type,
        split=train_split,
        data_root=data_root,
        transform=[
            dict(type="SegmentRemap", mapping=binary_mapping),
            dict(type="RandomScale", scale=[scale_factor, scale_factor]),
            dict(type="CenterShift", apply_z=True),
            dict(
                type="RandomDropout",
                dropout_ratio=0.2,
                dropout_application_ratio=0.2,
            ),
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
            dict(
                type="ElasticDistortion",
                distortion_params=[[0.1, 0.2], [0.4, 0.8]],
            ),
            dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
            dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
            dict(type="ChromaticJitter", p=0.95, std=0.05),
            dict(
                type="GridSample",
                grid_size=grid_size,
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
            ),
            dict(
                type="ClassAwareSphereCrop",
                target_class=1,
                sample_rate=0.6,
                point_max=153600,
                target_probability=0.75,
            ),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(type="Update", keys_dict={"grid_size": grid_size}),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment", "grid_size"),
                feat_keys=("color", "normal"),
            ),
        ],
        test_mode=False,
    ),
    val=dict(
        type=dataset_type,
        split="Part_2",
        data_root=data_root,
        transform=[
            dict(type="SegmentRemap", mapping=binary_mapping),
            dict(type="RandomScale", scale=[scale_factor, scale_factor]),
            dict(type="CenterShift", apply_z=True),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(
                type="GridSample",
                grid_size=grid_size,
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
                feat_keys=("color", "normal"),
            ),
        ],
        test_mode=False,
    ),
    test=dict(
        type=dataset_type,
        split="Part_2",
        data_root=data_root,
        transform=[
            dict(type="SegmentRemap", mapping=binary_mapping),
            dict(type="RandomScale", scale=[scale_factor, scale_factor]),
            dict(type="CenterShift", apply_z=True),
            dict(type="NormalizeColor"),
        ],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(
                type="GridSample",
                grid_size=grid_size,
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
                    feat_keys=("color", "normal"),
                ),
            ],
            aug_transform=[
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[0],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[3 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    )
                ],
            ],
        ),
    ),
)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", write_cls_iou=True),
    dict(type="CheckpointSaver", save_freq=5),
    dict(type="PreciseEvaluator", test_last=False),
]

# Example:
# scripts/train.sh -m 1 -g 8 -d utonia \
#   -c semseg-litept-v1m2-7d-cbims-lightingfixture \
#   -n semseg-litept-v1m2-7d-cbims-lightingfixture
