_base_ = ["../_base_/default_runtime.py"]

# Full trained CBIMS checkpoint: preserve both the backbone and 18-class head.
weight = "exp/utonia/semseg-utonia-v1m1-7c-cbims-ft-200-1e-4-bimit-mp-a40-bordertest3/model/epoch_9.pth"
# Train rejection from segment=17 (other); segment=-1 stays ignored.
# SemanticUrban supplies outdoor positives; CBIMS supplies structural negatives.
train = dict(type="MultiDatasetTrainer")

# misc custom setting
# batch_size = 16  # bs: total bs in all gpus
# num_worker = 32
batch_size = 12
num_worker = 24
mix_prob = 0.8
clip_grad = 3.0
empty_cache = False
enable_amp = True

enable_wandb = False

# model settings
model = dict(
    type="RejectionSegmentorV2",
    other_index=17,
    rejection_threshold=0.9,  # Uncalibrated starting point; tune on real scans.
    num_classes=18,
    backbone_out_channels=54,
    backbone=dict(
        type="PT-v3m3",
        in_channels=9,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(54, 108, 216, 432, 576),
        # enc_channels=(48, 96, 192, 384, 512),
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
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
    freeze_backbone=True,
)

# scheduler settings
epoch = 200
eval_epoch = 100
optimizer = dict(type="AdamW", lr=0.0001, weight_decay=0.01)
scheduler = dict(
    type="OneCycleLR",
    max_lr=0.0001,
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
param_dicts = [dict(keyword="rejection_head", lr=0.0001)]

# dataset settings
dataset_type = "S3DISDataset"
data_root = "data/cbims"

scale_factor = 0.5

# Preprocessing maps raw 1..23 -> 0..22 and raw 0 -> -1.
# Shrub/tree/grass, person, car/truck/other vehicle, motorcycle/bicycle -> other.
# All remaining classes (including distortion/reflections) stay ignored.
semanticurban_to_cbims = [-1] * 9 + [17] * 3 + [-1] + [17] * 4 + [-1] + [17] * 2 + [-1] * 3

data = dict(
    num_classes=18,
    ignore_index=-1,
    names=[
        'nan', 'floor', 'roof', 'beam', 'door', 'wall', 'wallopening',
        'window', 'curtainwall', 'column', 'stair', 'railing', 'furniture',
        'lightingfixture', 'pipe', 'equipment', 'site', 'other'
    ],
    train=dict(
        type="ConcatDataset",
        # Interleave 9 CBIMS batches with 1 SemanticUrban batch.
        datasets=[
            # CBIMS
            dict(
                type=dataset_type,
                # split='Part_1',
                # split=('Part_1', 'moredata_border/BIMIT_Sample', 'moredata_border/MP_Sample_Point_Cloud'),
                # split=('Part_1', 'moredata_border2/BIMIT_Sample', 'moredata_border2/MP_Sample_Point_Cloud', 'moredata_border2/A-040_lower', 'moredata_border2/A-040_upper'),
                split=('Part_1', 'moredata_border3/BIMIT_Sample', 'moredata_border3/MP_Sample_Point_Cloud', 'moredata_border3/A-040_lower', 'moredata_border3/A-040_upper'),
                # split=('Part_1', 'moredata_border3/BIMIT_Sample', 'moredata_border3/MP_Sample_Point_Cloud', 'moredata_border3/A-040_lower', 'moredata_border3/A-040_upper', 'moredata_border3/NavVis_sy_0.01'),
                data_root=data_root,
                loop=4,
                transform=[
                    dict(type="RandomScale", scale=[scale_factor, scale_factor]),
                    dict(type="CenterShift", apply_z=True),
                    dict(
                        type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=1.0
                    ),
                    # dict(type="RandomRotateTargetAngle", angle=(1/2, 1, 3/2), center=[0, 0, 0], axis="z", p=0.75),
                    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
                    dict(type="RandomScale", scale=[0.9, 1.1]),
                    # dict(type="RandomShift", shift=[0.2, 0.2, 0.2]),
                    dict(type="RandomFlip", p=0.5),
                    dict(type="RandomJitter", sigma=0.0025, clip=0.01),
                    dict(type="ElasticDistortion", distortion_params=[[0.1, 0.2], [0.4, 0.8]]),
                    dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
                    dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
                    dict(type="ChromaticJitter", p=0.95, std=0.05),
                    # dict(type="HueSaturationTranslation", hue_max=0.2, saturation_max=0.2),
                    # dict(type="RandomColorDrop", p=0.2, color_augment=0.0),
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
                    # dict(type="ShufflePoint"),
                    dict(type="ToTensor"),
                    dict(
                        type="Collect",
                        keys=("coord", "grid_coord", "segment"),
                        feat_keys=("coord", "color", "normal"),
                    ),
                ],
                test_mode=False,
            ),
            # SemanticUrban rejection positives
            dict(
                type="DefaultDataset",
                split="train",
                data_root="data/semanticurban",
                ignore_index=-1,
                loop=1,
                test_mode=False,
                transform=[
                    dict(type="SegmentRemap", mapping=semanticurban_to_cbims),
                    # Keep the SemanticKITTI rejection feature scale for metre coordinates.
                    dict(type="RandomScale", scale=[0.2, 0.2]),
                    dict(type="CenterShift", apply_z=True),
                    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
                    dict(type="RandomScale", scale=[0.9, 1.1]),
                    dict(type="RandomFlip", p=0.5),
                    # Same physical jitter as 7e's sigma=0.001 at scale=0.2.
                    dict(type="RandomJitter", sigma=0.0025, clip=0.01),
                    dict(
                        type="GridSample",
                        grid_size=0.01,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                    dict(
                        type="ClassAwareSphereCrop",
                        target_class=17,
                        target_probability=1.0,
                        point_max=153600,
                        # Squared distance: 25 gives a 25m raw radius at scale 0.2.
                        distance_max=25,
                    ),
                    dict(type="CenterShift", apply_z=False),
                    dict(type="NormalizeColor"),
                    dict(type="ToTensor"),
                    dict(
                        type="Collect",
                        keys=("coord", "grid_coord", "segment"),
                        feat_keys=("coord", "color", "normal"),
                    ),
                ],
            ),
        ],
    ),
    val=dict(
        type=dataset_type,
        split="Part_2",
        data_root=data_root,
        transform=[
            dict(type="RandomScale", scale=[scale_factor, scale_factor]),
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
        ],
        test_mode=False,
    ),
    extra_val=[
        # # s3dis dataset
        # dict(
        #     type='S3DISDataset',
        #     split="Area_5_nonormal",
        #     data_root='data/s3dis',
        #     transform=[
        #         dict(type="RandomScale", scale=[0.5, 0.5]),
        #         dict(type="CenterShift", apply_z=True),
        #         dict(type="Copy", keys_dict={"segment": "origin_segment"}),
        #         dict(
        #             type="GridSample",
        #             grid_size=0.01,
        #             hash_type="fnv",
        #             mode="train",
        #             return_grid_coord=True,
        #             return_inverse=True,
        #         ),
        #         dict(type="CenterShift", apply_z=False),
        #         dict(type="NormalizeColor"),
        #         dict(type="ToTensor"),
        #         dict(
        #             type="Collect",
        #             keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
        #             feat_keys=("coord", "color", "normal"),
        #         ),
        #     ],
        #     test_mode=False,
        # ),
        # bimnet dataset
        dict(
            type='S3DISDataset',
            split="Part_2",
            data_root='data/bimnet',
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
                    keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            test_mode=False,
        ),
        # custom point clouds
        # dict(
        #     type='S3DISDataset',
        #     # split=("val_moredata/parking_Navvis", "val_moredata/gu"),
        #     split=("val_moredata/parking_Navvis"),
        #     data_root='data/cbims',
        #     transform=[
        #         dict(type="RandomScale", scale=[0.5, 0.5]),
        #         dict(type="CenterShift", apply_z=True),
        #         dict(type="Copy", keys_dict={"segment": "origin_segment"}),
        #         dict(
        #             type="GridSample",
        #             grid_size=0.01,
        #             hash_type="fnv",
        #             mode="train",
        #             return_grid_coord=True,
        #             return_inverse=True,
        #         ),
        #         dict(type="CenterShift", apply_z=False),
        #         dict(type="NormalizeColor"),
        #         dict(type="ToTensor"),
        #         dict(
        #             type="Collect",
        #             keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
        #             feat_keys=("coord", "color", "normal"),
        #         ),
        #     ],
        #     test_mode=False,
        # ),
        # scannet dataset
        # dict(
        #     type='ScanNetDataset',
        #     split="val_nonormal",
        #     data_root='data/scannet',
        #     transform=[
        #         dict(type="RandomScale", scale=[0.5, 0.5]),
        #         dict(type="CenterShift", apply_z=True),
        #         dict(type="Copy", keys_dict={"segment": "origin_segment"}),
        #         dict(
        #             type="GridSample",
        #             grid_size=0.01,
        #             hash_type="fnv",
        #             mode="train",
        #             return_grid_coord=True,
        #             return_inverse=True,
        #         ),
        #         dict(type="CenterShift", apply_z=False),
        #         dict(type="NormalizeColor"),
        #         dict(type="ToTensor"),
        #         dict(
        #             type="Collect",
        #             keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
        #             feat_keys=("coord", "color", "normal"),
        #         ),
        #     ],
        #     test_mode=False,
        # ),
    ],
    extra_val_cfg=[
        # cbims to s3dis
        # dict(
        #     num_classes=13,
        #     class_mapping=[12, 1, 0, 3, 6, 2, 12, 5, 12, 4, 12, 12, 12, 12, 12, 12, 12, 12],
        #     label_set=[0, 1, 2, 3, 4, 5, 6],
        #     label_names=['ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door'],
        # ),
        # cbims to bimnet
        dict(
            num_classes=14,
            class_mapping=[12, 1, 1, 2, 4, 0, 12, 5, 12, 3, 12, 12, 12, 12, 12, 12, 12, 12],
            label_set=[0, 1, 2, 3, 4, 5],
            label_names=['wall', 'slab', 'beam', 'column', 'door', 'window'],
        ),
        # cbims
        # dict(
        #     num_classes=18,
        #     class_mapping=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        #     label_set=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        #     label_names=['nan', 'floor', 'roof', 'beam', 'door', 'wall', 'wallopening',
        #                  'window', 'curtainwall', 'column', 'stair', 'railing', 'furniture',
        #                  'lightingfixture', 'pipe', 'equipment', 'site', 'other'],
        # ),
        # cbims to scannet
        # dict(
        #     num_classes=20,
        #     class_mapping=[19, 1, 19, 19, 7, 0, 0, 8, 0, 19, 19, 19, 19, 19, 19, 19, 19, 19],
        #     label_set=[0, 1, 7, 8],
        #     label_names=['wall', 'floor', 'door', 'window'],
        # ),
    ],
    test=dict(
        type=dataset_type,
        split="Part_2",
        data_root=data_root,
        transform=[
            dict(type="RandomScale", scale=[scale_factor, scale_factor]),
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
        ],
        test_mode=True,
        test_cfg=dict(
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
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[0],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[3 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[0],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[1.05, 1.05]),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[1.05, 1.05]),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[1.05, 1.05]),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[3 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(type="RandomScale", scale=[1.05, 1.05]),
                ],
                [dict(type="RandomFlip", p=1)],
            ],
        ),
    ),
)


# hook
hooks = [
    dict(type="CheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", write_cls_iou=True),
    dict(type="CheckpointSaver", save_freq=1),
    dict(type="PreciseEvaluator", test_last=False),
]

# scripts/train.sh -m 1 -g 8 -d utonia -c semseg-utonia-v1m1-7g-cbims-semanticurban-rejection-ft -n semseg-utonia-v1m1-7g-cbims-semanticurban-rejection-ft
# Keep a fresh experiment name (no -r true) when starting from the CBIMS weight.
