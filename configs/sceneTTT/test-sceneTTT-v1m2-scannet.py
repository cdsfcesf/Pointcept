_base_ = ["../_base_/default_runtime.py"]

enable_wandb = False

# misc custom setting
batch_size = 2  # 24 works well on 4090*4
seed = 21820031

# default on 4090*8
batch_size = 24
num_worker = 48
# batch_size = 16
# num_worker = 32

### for single GPU debug
# batch_size = 2
# num_worker = 4

Naive_test_mode = False  # 是否使用Naive的测试的ptv3模型（简单说就是去掉所有head）

TTT_mode = 'standard'
TTT_step = 5

scene_log_interval = -1
# log the average loss curve across all scenes
log_iou_per_step = False
log_iou_fragments = False
# visualize the features
feature_visualization_2d = 0
feature_visualization_3d = 0
# log the gradient
log_gradient = False
use_oracle_loss = False

clip_grad = 3.0
empty_cache = False
enable_amp = True
amp_dtype = "bfloat16"
find_unused_parameters = False

# model settings
model = dict(
    type="sceneTTT-v1m2",
    backbone=dict(
        type="PT-v3m2",
        in_channels=9,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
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
        traceable=False,
        mask_token=False,
        enc_mode=False,
        # finetune时候的选项
        freeze_encoder=False,
    ),
    backbone_in_channels=9,
    backbone_out_channels=64,

    Naive_test_mode=Naive_test_mode,

    use_entropy=False,
    entropy_weight=1,
    use_contrastive_loss=True,
    contrastive_loss_weight=0.5,
    match_max_r=0.08,
    contrastive_temperature=0.2,
    contrastive_target_temperature=0.1,
    contrastive_num_prototypes=64,
    contrastive_mask_size=0.4,
    contrastive_mask_ratio=0.7,
    contrastive_mask_prob=1.01,
    contrastive_mask_jitter=0.01,
    contrastive_mask_disables_segloss=False,

    num_classes=20,
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
    freeze_backbone=False,
)

test = dict(type='SemSegTrainingTesterV2', verbose=True)
# test = dict(type='SemSegTester', verbose=True)

# scheduler settings
epoch = 800
############################# 需要根据实际修改####################################
# optimizer = dict(type="AdamW", lr=0, weight_decay=0.02)
optimizer = dict(type="AdamW", lr=1e-5, weight_decay=0.02)
scheduler = dict(
    type="OneCycleLR",

    max_lr=[0.00001, 0.000001],
    pct_start=0.05,
    
    # scratch training
    # max_lr=[0.006, 0.0006],
    # pct_start=0.05,

    # max_lr=[0.0002, 0.00002],
    # pct_start=0.1,
    
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
### 非常重要，要改
param_dicts = [dict(keyword="block", lr=1e-5)]

# dataset settings
dataset_type = "ScanNetDataset"
data_root = "data/scannet"

data = dict(
    num_classes=20,
    num_pred_classes=20,
    ignore_index=-1,
    names=[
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
    train=dict(
        type=dataset_type,
        split="train",
        data_root=data_root,
        # transform=[
        #     dict(type="CenterShift", apply_z=True),
        #     dict(type="Copy", keys_dict={"coord": "origin_coord"}),
        #     dict(
        #         type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=1.0
        #     ),
        #     # dict(type="RandomRotateTargetAngle", angle=(1/2, 1, 3/2), center=[0, 0, 0], axis="z", p=0.75),
        #     dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
        #     dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
        #     dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
        #     dict(type="RandomScale", scale=[0.9, 1.1]),
        #     # dict(type="RandomShift", shift=[0.2, 0.2, 0.2]),
        #     dict(type="RandomFlip", p=0.5),
        #     dict(type="RandomJitter", sigma=0.005, clip=0.02),
        #     dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
        #     dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
        #     dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
        #     dict(type="ChromaticJitter", p=0.95, std=0.05),
        #     # dict(type="HueSaturationTranslation", hue_max=0.2, saturation_max=0.2),
        #     # dict(type="RandomColorDrop", p=0.2, color_augment=0.0),
        #     dict(
        #         type="GridSample",
        #         grid_size=0.02,
        #         hash_type="fnv",
        #         mode="train",
        #         return_grid_coord=True,
        #     ),
        #     dict(type="SphereCrop", point_max=102400, mode="random"),
        #     dict(type="CenterShift", apply_z=False),
        #     dict(type="NormalizeColor"),
        #     # dict(type="ShufflePoint"),
        #     dict(type="ToTensor"),
        #     dict(
        #         type="Collect",
        #         keys=("coord", "origin_coord", "grid_coord", "segment", "color", "normal", "difference"),
        #         offset_keys_dict=dict(
        #             offset="coord", 
        #         ),
        #         feat_keys=("coord", "color", "normal"),
        #     ),
        # ],
        # multiview_transform=[
        transform=[
            dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="train"),
            dict(type="Copy", keys_dict={"coord": "origin_coord"}),
            dict(
                type="MultiViewGenerator",
                view_keys=("coord", "origin_coord", "color", "normal", "segment"),
                global_view_num=2,
                global_view_scale=(0.4, 1.0),
                local_view_num=2,
                local_view_scale=(0.1, 0.4),
                global_shared_transform=[
                    dict(
                        type="RandomColorJitter",
                        brightness=0.4,
                        contrast=0.4,
                        saturation=0.2,
                        hue=0.02,
                        p=0.8,
                    ),
                    dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
                    # dict(type="ChromaticJitter", p=0.95, std=0.05),
                    dict(type="NormalizeColor"),
                ],
                global_transform=[
                    dict(type="CenterShift", apply_z=True),
                    dict(type="RandomScale", scale=[0.9, 1.1]),
                    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.8),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.8),
                    dict(type="RandomFlip", p=0.5),
                    dict(type="RandomJitter", sigma=0.005, clip=0.02),
                    dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
                ],
                local_transform=[
                    dict(type="CenterShift", apply_z=True),
                    dict(type="RandomScale", scale=[0.9, 1.1]),
                    dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.8),
                    dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.8),
                    dict(type="RandomFlip", p=0.5),
                    dict(type="RandomJitter", sigma=0.005, clip=0.02),
                    dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
                    # dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
                    dict(
                        type="RandomColorJitter",
                        brightness=0.4,
                        contrast=0.4,
                        saturation=0.2,
                        hue=0.02,
                        p=0.8,
                    ),
                    dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
                    # dict(type="ChromaticJitter", p=0.95, std=0.05),
                    dict(type="NormalizeColor"),
                ],
                max_size=65536,
            ),
            dict(type="ToTensor"),
            dict(type="Update", keys_dict={"grid_size": 0.02}),
            dict(
                type="Collect",
                keys=(
                    "global_origin_coord",
                    "global_coord",
                    "global_color",
                    "global_offset",
                    "global_segment",
                    # "local_origin_coord",
                    # "local_coord",
                    # "local_color",
                    # "local_offset",
                    "grid_size",
                    "name",
                ),
                offset_keys_dict=dict(),
                global_feat_keys=("global_coord", "global_color", "global_normal"),
                # local_feat_keys=("local_coord", "local_color", "local_normal"),
            ),
        ],
        test_mode=False,
    ),
    
    val=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="Copy", keys_dict={"coord": "origin_coord", "segment": "origin_segment"}),
            dict(
                type="GridSample",
                grid_size=0.02,
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
            ),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=("coord", "origin_coord", "grid_coord", "segment", "color", "normal", "difference"),
                offset_keys_dict=dict(
                    offset="coord", 
                    origin_offset="origin_coord",
                ),
                feat_keys=("coord", "color", "normal"),
            ),
        ],
        test_mode=False,
    ),
    test=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="NormalizeColor"),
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
            scene_transform=[
                dict(type="GridSample", grid_size=0.02, hash_type="fnv", mode="train"),
                dict(type="Copy", keys_dict={"coord": "origin_coord"}),
                dict(
                    type="MultiViewGenerator",
                    view_keys=("coord", "origin_coord", "color", "normal"),
                    global_view_num=2,
                    global_view_scale=(0.4, 1.0),
                    local_view_num=2,
                    local_view_scale=(0.1, 0.4),
                    global_shared_transform=[
                        dict(
                            type="RandomColorJitter",
                            brightness=0.4,
                            contrast=0.4,
                            saturation=0.2,
                            hue=0.02,
                            p=0.8,
                        ),
                        dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
                        # dict(type="ChromaticJitter", p=0.95, std=0.05),
                        dict(type="NormalizeColor"),
                    ],
                    global_transform=[
                        dict(type="CenterShift", apply_z=True),
                        dict(type="RandomScale", scale=[0.9, 1.1]),
                        dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
                        dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.8),
                        dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.8),
                        dict(type="RandomFlip", p=0.5),
                        dict(type="RandomJitter", sigma=0.005, clip=0.02),
                        dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
                    ],
                    local_transform=[
                        dict(type="CenterShift", apply_z=True),
                        dict(type="RandomScale", scale=[0.9, 1.1]),
                        dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.8),
                        dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.8),
                        dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.8),
                        dict(type="RandomFlip", p=0.5),
                        dict(type="RandomJitter", sigma=0.005, clip=0.02),
                        dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
                        # dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
                        dict(
                            type="RandomColorJitter",
                            brightness=0.4,
                            contrast=0.4,
                            saturation=0.2,
                            hue=0.02,
                            p=0.8,
                        ),
                        dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
                        # dict(type="ChromaticJitter", p=0.95, std=0.05),
                        dict(type="NormalizeColor"),
                    ],
                    max_size=50000,
                ),
                dict(type="ToTensor"),
                dict(type="Update", keys_dict={"grid_size": 0.02}),
                dict(
                    type="Collect",
                    keys=(
                        "global_origin_coord",
                        "global_coord",
                        "global_color",
                        "global_offset",
                        # "global_segment",
                        # "local_origin_coord",
                        # "local_coord",
                        # "local_color",
                        # "local_offset",
                        "grid_size",
                        # "name",
                    ),
                    offset_keys_dict=dict(),
                    global_feat_keys=("global_coord", "global_color", "global_normal"),
                    # local_feat_keys=("local_coord", "local_color", "local_normal"),
                ),
            ],
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="Copy", keys_dict={"coord": "origin_coord", "segment": "origin_segment"}),
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=("coord", "origin_coord", "grid_coord", "index", "color", "normal", "difference"),
                    offset_keys_dict=dict(
                        offset="coord", 
                        origin_offset="origin_coord",
                    ),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            aug_transform=[[{
                'type': 'RandomRotateTargetAngle',
                'angle': [0],
                'axis': 'z',
                'center': [0, 0, 0],
                'p': 1
            }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [0.5],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [1],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [1.5],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [0],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }, {
                               'type': 'RandomScale',
                               'scale': [0.95, 0.95]
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [0.5],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }, {
                               'type': 'RandomScale',
                               'scale': [0.95, 0.95]
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [1],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }, {
                               'type': 'RandomScale',
                               'scale': [0.95, 0.95]
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [1.5],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }, {
                               'type': 'RandomScale',
                               'scale': [0.95, 0.95]
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [0],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }, {
                               'type': 'RandomScale',
                               'scale': [1.05, 1.05]
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [0.5],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }, {
                               'type': 'RandomScale',
                               'scale': [1.05, 1.05]
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [1],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }, {
                               'type': 'RandomScale',
                               'scale': [1.05, 1.05]
                           }],
                           [{
                               'type': 'RandomRotateTargetAngle',
                               'angle': [1.5],
                               'axis': 'z',
                               'center': [0, 0, 0],
                               'p': 1
                           }, {
                               'type': 'RandomScale',
                               'scale': [1.05, 1.05]
                           }], [{
                               'type': 'RandomFlip',
                               'p': 1
                           }]]
        ),
    ),
)

# hook
hooks = [
    dict(
        type="CheckpointLoader",
        keywords="module.student.backbone",
        replacement="module.backbone",

        # # for student model
        # keywords="",
        # replacement="module.backbone.",
    ),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator"),
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="PreciseEvaluator", test_last=False),
]
