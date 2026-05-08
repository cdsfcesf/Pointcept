_base_ = ["../_base_/default_runtime.py"]

# misc custom setting
batch_size = 16  # bs: total bs in all gpus
num_worker = 32
# batch_size = 2
# num_worker = 4
mix_prob = 0.8
clip_grad = 3.0
empty_cache = False
enable_amp = True

enable_wandb = False

# trainer
train = dict(
    type="MultiDatasetTrainer",
)

# model settings
model = dict(
    type="PPT-v1m3",
    backbone=dict(
        type="PT-v3m2",
        in_channels=9,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        # stride=(2, 2, 2, 2),
        # enc_depths=(3, 3, 3, 12, 3),
        # enc_channels=(64, 128, 256, 512, 768),
        # enc_num_head=(4, 8, 16, 32, 48),
        # enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        # dec_depths=(2, 2, 2, 2),
        # dec_channels=(64, 96, 192, 384),
        # dec_num_head=(4, 6, 12, 24),
        # dec_patch_size=(1024, 1024, 1024, 1024),
        stride=(2, 2, 2, 2),
        enc_depths=(3, 3, 3, 12, 3),
        enc_channels=(48, 96, 192, 384, 512),
        enc_num_head=(3, 6, 12, 24, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 96, 192, 384),
        dec_num_head=(4, 6, 12, 24),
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
        traceable=True,
        mask_token=False,
        enc_mode=False,
        freeze_encoder=False,
    ),
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
    freeze_backbone=False,
    backbone_out_channels=64,
    conditions=("CBIMS", "ScanNet", "S3DIS"),
    template="[x]",
    clip_model="ViT-B/16",
    class_names=[
        [
            'nan', 'floor', 'roof', 'beam', 'door', 'wall', 'wallopening',
            'window', 'curtainwall', 'column', 'stair', 'railing', 'furniture',
            'lightingfixture', 'pipe', 'equipment', 'site', 'other'
        ],
        [
            "wall",
            "floor",
            "cabinet",
            "bed",
            "chair",
            "sofa",
            "table",
            "door",
            "window",
            "bookshelf",
            "picture",
            "counter",
            "desk",
            "curtain",
            "refridgerator",
            "shower curtain",
            "toilet",
            "sink",
            "bathtub",
            "otherfurniture",
        ],
        [
            "ceiling",
            "floor",
            "wall",
            "beam",
            "column",
            "window",
            "door",
            "table",
            "chair",
            "sofa",
            "bookcase",
            "board",
            "clutter",
        ],
    ],
    backbone_mode=False,
)

# scheduler settings
epoch = 100
eval_epoch = 100
optimizer = dict(type="AdamW", lr=0.0001, weight_decay=0.02)
scheduler = dict(
    type="OneCycleLR",
    # max_lr=[0.002, 0.0002],
    # pct_start=0.05,
    max_lr=[0.0001, 0.00001],
    pct_start=0.3,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
param_dicts = [dict(keyword="block", lr=0.0001)]


'''
CBIMS                  S3DIS
 0: 'nan',             "ceiling",  2
 1: 'floor',           "floor",    1
 2: 'roof',            "wall",     5
 3: 'beam',            "beam",     3
 4: 'door',            "column",   9
 5: 'wall',            "window",   7
 6: 'wallopening',     "door",     4
 7: 'window',          "table",    12
 8: 'curtainwall',     "chair",    12
 9: 'column',          "sofa",     12
10: 'stair',           "bookcase", 12
11: 'railing',         "board",    12
12: 'furniture',       "clutter",  17
13: 'lightingfixture',
14: 'pipe',
15: 'equipment',
16: 'site',
17: 'other'
'''
s3dis_to_cbims = [2, 1, 5, 3, 9, 7, 4, 12, 12, 12, 12, 12, 17]
# s3dis_to_cbims = [2, 1, 5, 3, 9, 7, 4, -1, -1, -1, -1, -1, -1]

'''
CBIMS                  BIMNet
 0: 'nan',             'wall',      5
 1: 'floor',           'slab',      2 xxx
 2: 'roof',            'beam',      3
 3: 'beam',            'column',    9
 4: 'door',            'door',      4
 5: 'wall',            'window',    7
 6: 'wallopening',     'stair',     10
 7: 'window',          'railing',   11
 8: 'curtainwall',     'lighting',  13
 9: 'column',          'furniture', 12
10: 'stair',           'sanitary',  12
11: 'railing',         'equipment', 15
12: 'furniture',       'objects',   17
13: 'lightingfixture', 'others',    17
14: 'pipe',
15: 'equipment',
16: 'site',
17: 'other'
'''
bimnet_to_cbims = [5, 2, 3, 9, 4, 7, 10, 11, 13, 12, 12, 15, 17, 17]

'''
CBIMS                  ScanNet
 0: 'nan',             "wall",           5
 1: 'floor',           "floor",          1
 2: 'roof',            "cabinet",        12
 3: 'beam',            "bed",            12
 4: 'door',            "chair",          12
 5: 'wall',            "sofa",           12
 6: 'wallopening',     "table",          12
 7: 'window',          "door",           4
 8: 'curtainwall',     "window",         7
 9: 'column',          "bookshelf",      12
10: 'stair',           "picture",        5
11: 'railing',         "counter",        12
12: 'furniture',       "desk",           12
13: 'lightingfixture', "curtain",        12
14: 'pipe',            "refridgerator",  12
15: 'equipment',       "shower curtain", 12
16: 'site',            "toilet",         12
17: 'other'            "sink",           12
                       "bathtub",        12
                       "otherfurniture", 12
'''
scannet_to_cbims = [5, 1, 12, 12, 12, 12, 12, 4, 7, 12, 5, 12, 12, 12, 12, 12, 12, 12, 12, 12]
# scannet_to_cbims = [5, 1, -1, -1, -1, -1, -1, 4, 7, -1, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1]

'''
CBIMS                  MatterPort3D
 0: 'nan',             "wall",           5
 1: 'floor',           "floor",          1
 2: 'roof',            "cabinet",        12
 3: 'beam',            "bed",            12
 4: 'door',            "chair",          12
 5: 'wall',            "sofa",           12
 6: 'wallopening',     "table",          12
 7: 'window',          "door",           4
 8: 'curtainwall',     "window",         7
 9: 'column',          "bookshelf",      12
10: 'stair',           "picture",        5
11: 'railing',         "counter",        12
12: 'furniture',       "desk",           12
13: 'lightingfixture', "curtain",        12
14: 'pipe',            "refrigerator",   12
15: 'equipment',       "shower curtain", 12
16: 'site',            "toilet",         12
17: 'other'            "sink",           12
                       "bathtub",        12
                       "other",          17
                       "ceiling",        2
'''
mp3d_to_cbims = [5, 1, 12, 12, 12, 12, 12, 4, 7, 12, 5, 12, 12, 12, 12, 12, 12, 12, 12, 12, 2]
# mp3d_to_cbims = [5, 1, -1, -1, -1, -1, -1, 4, 7, -1, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2]

'''
CBIMS                  Structured3D
 0: 'nan',             "wall",           5
 1: 'floor',           "floor",          1
 2: 'roof',            "cabinet",        12
 3: 'beam',            "bed",            12
 4: 'door',            "chair",          12
 5: 'wall',            "sofa",           12
 6: 'wallopening',     "table",          12
 7: 'window',          "door",           4
 8: 'curtainwall',     "window",         7
 9: 'column',          "picture",        5
10: 'stair',           "desk",           12
11: 'railing',         "shelves",        12
12: 'furniture',       "curtain",        12
13: 'lightingfixture', "dresser",        12
14: 'pipe',            "pillow",         12
15: 'equipment',       "mirror",         5
16: 'site',            "ceiling",        2
17: 'other'            "refrigerator",   12
                       "television",     12
                       "nightstand",     12
                       "sink",           12
                       "lamp",           12
                       "otherstructure", 17
                       "otherfurniture", 12
                       "otherprop",      17
'''
structured3d_to_cbims = [5, 1, 12, 12, 12, 12, 12, 4, 7, 5, 12, 12, 12, 12, 12, 5, 2, 12, 12, 12, 12, 12, 17, 12, 17]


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
        datasets=[
            # cbims
            dict(
                type="S3DISDataset",
                split="Part_1",
                data_root="data/cbims",
                transform=[
                    dict(type="CenterShift", apply_z=True),
                    dict(
                        type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.2
                    ),
                    # dict(type="RandomRotateTargetAngle", angle=(1/2, 1, 3/2), center=[0, 0, 0], axis="z", p=0.75),
                    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
                    dict(type="RandomScale", scale=[0.9, 1.1]),
                    # dict(type="RandomShift", shift=[0.2, 0.2, 0.2]),
                    dict(type="RandomFlip", p=0.5),
                    dict(type="RandomJitter", sigma=0.005, clip=0.02),
                    dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
                    dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
                    dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
                    dict(type="ChromaticJitter", p=0.95, std=0.05),
                    # dict(type="HueSaturationTranslation", hue_max=0.2, saturation_max=0.2),
                    # dict(type="RandomColorDrop", p=0.2, color_augment=0.0),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                    dict(type="SphereCrop", sample_rate=0.5, mode="random"),
                    dict(type="SphereCrop", point_max=204800, mode="random"),
                    # dict(type="SphereCrop", point_max=179200, mode="random"),
                    dict(type="CenterShift", apply_z=False),
                    dict(type="NormalizeColor"),
                    # dict(type="ShufflePoint"),
                    dict(type="Update", keys_dict={"condition": "CBIMS"}),
                    dict(type="ToTensor"),
                    dict(
                        type="Collect",
                        keys=("coord", "grid_coord", "segment", "condition"),
                        feat_keys=("coord", "color", "normal"),
                    ),
                ],
                test_mode=False,
                loop=1,
            ),
            # scannet
            dict(
                type="ScanNetDataset",
                split="train_200_nonormal",
                data_root="data/scannet",
                transform=[
                    dict(type="CenterShift", apply_z=True),
                    dict(
                        type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.2
                    ),
                    # dict(type="RandomRotateTargetAngle", angle=(1/2, 1, 3/2), center=[0, 0, 0], axis="z", p=0.75),
                    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
                    dict(type="RandomScale", scale=[0.9, 1.1]),
                    # dict(type="RandomShift", shift=[0.2, 0.2, 0.2]),
                    dict(type="RandomFlip", p=0.5),
                    dict(type="RandomJitter", sigma=0.005, clip=0.02),
                    dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
                    dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
                    dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
                    dict(type="ChromaticJitter", p=0.95, std=0.05),
                    # dict(type="HueSaturationTranslation", hue_max=0.2, saturation_max=0.2),
                    # dict(type="RandomColorDrop", p=0.2, color_augment=0.0),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                    dict(type="SphereCrop", sample_rate=0.5, mode="random"),
                    dict(type="SphereCrop", point_max=204800, mode="random"),
                    # dict(type="SphereCrop", point_max=179200, mode="random"),
                    dict(type="CenterShift", apply_z=False),
                    dict(type="NormalizeColor"),
                    # dict(type="ShufflePoint"),
                    dict(type="Update", keys_dict={"condition": "ScanNet"}),
                    dict(type="ToTensor"),
                    dict(
                        type="Collect",
                        keys=("coord", "grid_coord", "segment", "condition"),
                        feat_keys=("coord", "color", "normal"),
                    ),
                ],
                test_mode=False,
                loop=1,
            ),
            # s3dis
            dict(
                type="S3DISDataset",
            #     split=("Area_1", "Area_2", "Area_3", "Area_4", "Area_6"),
                split=("Area_1_nonormal", "Area_2_nonormal", "Area_3_nonormal", "Area_4_nonormal", "Area_6_nonormal"),
                data_root="data/s3dis",
                transform=[
                    dict(type="CenterShift", apply_z=True),
                    dict(
                        type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.2
                    ),
                    # dict(type="RandomRotateTargetAngle", angle=(1/2, 1, 3/2), center=[0, 0, 0], axis="z", p=0.75),
                    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
                    dict(type="RandomScale", scale=[0.9, 1.1]),
                    # dict(type="RandomShift", shift=[0.2, 0.2, 0.2]),
                    dict(type="RandomFlip", p=0.5),
                    dict(type="RandomJitter", sigma=0.005, clip=0.02),
                    dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
                    dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
                    dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
                    dict(type="ChromaticJitter", p=0.95, std=0.05),
                    # dict(type="HueSaturationTranslation", hue_max=0.2, saturation_max=0.2),
                    # dict(type="RandomColorDrop", p=0.2, color_augment=0.0),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                    dict(type="SphereCrop", sample_rate=0.5, mode="random"),
                    dict(type="SphereCrop", point_max=204800, mode="random"),
                    dict(type="CenterShift", apply_z=False),
                    dict(type="NormalizeColor"),
                    dict(type="ShufflePoint"),
                    dict(type="Update", keys_dict={"condition": "S3DIS"}),
                    dict(type="ToTensor"),
                    dict(
                        type="Collect",
                        keys=("coord", "grid_coord", "segment", "condition"),
                        feat_keys=("coord", "color", "normal"),
                    ),
                ],
                test_mode=False,
                loop=1,
            ),
            # bimnet
            # dict(
            #     type="S3DISDataset",
            #     split="Part_1",
            #     data_root="data/bimnet",
            #     transform=transform_cbims + [
            #         dict(type="SegmentRemap", mapping=bimnet_to_cbims),
            #     ],
            #     test_mode=False,
            #     loop=1,
            # ),
            # matterport3d
            # dict(
            #     type="DefaultDataset",
            #     # split="train_200",
            #     split="train_200_nonormal",
            #     data_root="data/matterport3d",
            #     transform=transform_cbims + [
            #         dict(type="SegmentRemap", mapping=mp3d_to_cbims),
            #     ],
            #     test_mode=False,
            #     loop=1,
            # ),
            # structured3d
            # dict(
            #     type="Structured3DDataset",
            #     split="train",
            #     data_root="data/structured3d",
            #     transform=transform_cbims + [
            #         dict(type="SegmentRemap", mapping=structured3d_to_cbims),
            #     ],
            #     test_mode=False,
            #     loop=1,
            # ),
        ]
    ),
    val=dict(
        type="S3DISDataset",
        split="Part_2",
        data_root="data/cbims",
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(
                type="GridSample",
                grid_size=0.02,
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
                return_inverse=True,
            ),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="Update", keys_dict={"condition": "CBIMS"}),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment", "origin_segment", "condition", "inverse"),
                feat_keys=("coord", "color", "normal"),
            ),
        ],
        test_mode=False,
    ),
    extra_val=[
        # s3dis dataset
        dict(
            type='S3DISDataset',
            # split="Area_5",
            split="Area_5_nonormal",
            data_root='data/s3dis',
            transform=[
                dict(type="CenterShift", apply_z=True),
                dict(type="Copy", keys_dict={"segment": "origin_segment"}),
                dict(
                    type="GridSample",
                    grid_size=0.02,
                    hash_type="fnv",
                    mode="train",
                    return_grid_coord=True,
                    return_inverse=True,
                ),
                dict(type="CenterShift", apply_z=False),
                dict(type="NormalizeColor"),
                dict(type="ToTensor"),
                dict(type="Update", keys_dict={"condition": "CBIMS"}),
                dict(
                    type="Collect",
                    keys=("coord", "grid_coord", "segment", "origin_segment", "condition", "inverse"),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            test_mode=False,
        ),
        # bimnet dataset
        dict(
            type='S3DISDataset',
            split="Part_2",
            data_root='data/bimnet',
            transform=[
                dict(type="CenterShift", apply_z=True),
                dict(type="Copy", keys_dict={"segment": "origin_segment"}),
                dict(
                    type="GridSample",
                    grid_size=0.02,
                    hash_type="fnv",
                    mode="train",
                    return_grid_coord=True,
                    return_inverse=True,
                ),
                dict(type="CenterShift", apply_z=False),
                dict(type="NormalizeColor"),
                dict(type="ToTensor"),
                dict(type="Update", keys_dict={"condition": "CBIMS"}),
                dict(
                    type="Collect",
                    keys=("coord", "grid_coord", "segment", "origin_segment", "condition", "inverse"),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            test_mode=False,
        ),
        # scannet dataset
        dict(
            type='ScanNetDataset',
            # split="val",
            split="val_nonormal",
            data_root='data/scannet',
            transform=[
                dict(type="CenterShift", apply_z=True),
                dict(type="Copy", keys_dict={"segment": "origin_segment"}),
                dict(
                    type="GridSample",
                    grid_size=0.02,
                    hash_type="fnv",
                    mode="train",
                    return_grid_coord=True,
                    return_inverse=True,
                ),
                dict(type="CenterShift", apply_z=False),
                dict(type="NormalizeColor"),
                dict(type="ToTensor"),
                dict(type="Update", keys_dict={"condition": "CBIMS"}),
                dict(
                    type="Collect",
                    keys=("coord", "grid_coord", "segment", "origin_segment", "condition", "inverse"),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            test_mode=False,
        ),
        # matterport3d dataset
        dict(
            type='DefaultDataset',
            # split="val",
            split="val_nonormal",
            data_root='data/matterport3d',
            transform=[
                dict(type="CenterShift", apply_z=True),
                dict(type="Copy", keys_dict={"segment": "origin_segment"}),
                dict(
                    type="GridSample",
                    grid_size=0.02,
                    hash_type="fnv",
                    mode="train",
                    return_grid_coord=True,
                    return_inverse=True,
                ),
                dict(type="CenterShift", apply_z=False),
                dict(type="NormalizeColor"),
                dict(type="ToTensor"),
                dict(type="Update", keys_dict={"condition": "CBIMS"}),
                dict(
                    type="Collect",
                    keys=("coord", "grid_coord", "segment", "origin_segment", "condition", "inverse"),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            test_mode=False,
        ),
        # structered3d dataset
        # dict(
        #     type='Structured3DDataset',
        #     split="val",
        #     data_root='data/structured3d',
        #     transform=transform_val,
        #     test_mode=False,
        # ),
    ],
    extra_val_cfg=[
        # cbims to s3dis
        dict(
            num_classes=13,
            class_mapping=[12, 1, 0, 3, 6, 2, 12, 5, 12, 4, 12, 12, 12, 12, 12, 12, 12, 12],
            label_set=[0, 1, 2, 3, 4, 5, 6],
            label_names=['ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door'],
        ),
        # cbims to bimnet
        dict(
            num_classes=14,
            # class_mapping=[12, 1, 1, 2, 4, 0, 12, 5, 12, 3, 12, 12, 12, 12, 12, 12, 12, 12],
            class_mapping=[13, 1, 1, 2, 4, 0, 13, 5, 13, 3, 6, 7, 9, 8, 13, 11, 13, 13],
            label_set=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11],
            label_names=['wall', 'slab', 'beam', 'column', 'door', 'window', 'stair', 'railing', 'lighting', 'furniture', 'equipment'],
        ),
        # cbims to scannet
        dict(
            num_classes=20,
            class_mapping=[19, 1, 19, 19, 7, 0, 0, 8, 0, 19, 19, 19, 19, 19, 19, 19, 19, 19],
            label_set=[0, 1, 7, 8],
            label_names=['wall', 'floor', 'door', 'window'],
        ),
        # cbims to matterport3d
        dict(
            num_classes=21,
            class_mapping=[19, 1, 20, 19, 7, 0, 0, 8, 0, 19, 19, 19, 19, 19, 19, 19, 19, 19],
            label_set=[0, 1, 7, 8, 20],
            label_names=['wall', 'floor', 'door', 'window', 'ceiling'],
        ),
        # cbims to structured3d
        # dict(
        #     num_classes=25,
        #     class_mapping=[24, 1, 16, 24, 7, 0, 0, 8, 0, 24, 24, 24, 24, 24, 24, 24, 24, 24, 24],
        #     label_set=[0, 1, 7, 8, 16],
        #     label_names=['wall', 'floor', 'door', 'window', 'ceiling'],
        # ),
    ],
    # test_cfg=dict(
    #     # for visualization
    #     visualize_web=True,
    #     port=9990,
    #     class_mapping=None,
    #     class_names=[
    #         'nan', 'floor', 'roof', 'beam', 'door', 'wall', 'wallopening',
    #         'window', 'curtainwall', 'column', 'stair', 'railing', 'furniture',
    #         'lightingfixture', 'pipe', 'equipment', 'site', 'other'
    #     ],
    # ),
    test=dict(
        type="S3DISDataset",
        split="Part_2",
        data_root="data/cbims",
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="NormalizeColor"),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            dict(type="Copy", keys_dict={"coord": "origin_coord"}),
            dict(type="Copy", keys_dict={"color": "origin_color"}),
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
                grid_size=0.02,
                hash_type="fnv",
                mode="test",
                return_grid_coord=True,
            ),
            crop=None,
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="Update", keys_dict={"condition": "CBIMSs"}),
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=("coord", "grid_coord", "index", "condition"),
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
    dict(
        type="CheckpointLoader",
        # keywords="module.student.backbone",
        keywords="module",
        replacement="module.backbone",
    ),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", write_cls_iou=True),
    dict(type="CheckpointSaver", save_freq=1),
    dict(type="PreciseEvaluator", test_last=False),
]
# scripts/train.sh -m 1 -g 8 -d concerto -c semseg-ptv3-large-v1m1-6b-ppt-ft -n semseg-ptv3-large-v1m1-6b-ppt-ft-100-1e-4-0.3 -r true -w /home/liyunfei/Pointcept/exp/concerto/concerto_large_origin.pth