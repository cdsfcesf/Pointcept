"""Evaluate the ScanNet ptv3-nomask-0.4 checkpoint on S3DIS Area 5."""
_base_ = ["../_base_/default_runtime.py"]

seed = 2025

enable_wandb = False

TTT_mode = 'standard'
# TTT_mode = 'online'
Naive_test_mode = False
points_num = 102400
TTT_step = 1
scene_log_interval = -1
use_oracle_loss = False

num_worker = 48
batch_size = 24
epoch = 800
eval_epoch = 100
clip_grad = 3.0
sync_bn = False
enable_amp = True

amp_dtype = 'float16'
empty_cache = False
empty_cache_per_epoch = False
find_unused_parameters = False
mix_prob = 0
param_dicts = [dict(keyword='block', lr=5e-5, weight_decay=1e-8)]
hooks = [
    dict(
        type='CheckpointLoader',
        keywords='module.student.backbone',
        replacement='module.backbone'),
    dict(type='IterationTimer', warmup_iter=2),
    dict(type='InformationWriter'),
    dict(type='SemSegEvaluator'),

    dict(type='CheckpointSaver', save_freq=None),
    dict(type='PreciseEvaluator', test_last=False)
]
train = dict(type='DefaultTrainer')
test = dict(type='SemSegTrainingTester', verbose=True)
# test = dict(type='SemSegTester', verbose=True)


model = dict(
    type='sceneTTT-v1m1',
    backbone=dict(
        type='PT-v3m2',
        in_channels=9,
        order=('z', 'z-trans', 'hilbert', 'hilbert-trans'),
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
        freeze_encoder=False),
    backbone_in_channels=9,
    backbone_out_channels=64,
    
    # mask_type='grid',
    mask_type='bone',
    mask_grid_size=0.1,
    # Local fraction masked: 1 - the checkpoint's 0.4 fraction of visible hints.
    mask_rate=0.6,
    view1_mix_prob=0.8,
    mask_coord=False,  # Preserve XYZ; mask only color/normal with a 6-channel token.
    
    Naive_test_mode=Naive_test_mode,
    reconstruct_weight=1,
    reconstruct_color=True,
    reconstruct_normal=True,
    reconstruct_coord=False,
    entropy_weight=1,
    use_entropy=False,
    
    num_classes=20,
    criteria=[
        dict(type='CrossEntropyLoss', loss_weight=1.0, ignore_index=-1),
        dict(
            type='LovaszLoss',
            mode='multiclass',
            loss_weight=1.0,
            ignore_index=-1)
    ],
    freeze_backbone=False)
optimizer = dict(type='AdamW', lr=5e-5, weight_decay=1e-8)

dataset_type = 'ScanNetDataset'
data_root = 'data/scannet'
data = dict(
    num_classes=20,
    num_pred_classes=20,
    prediction_mapping={
        0: 2,   # wall
        1: 1,   # floor
        4: 8,   # chair
        5: 9,   # sofa
        6: 7,   # table
        7: 6,   # door
        8: 5,   # window
        9: 10,  # bookshelf/bookcase
    },
    ignore_index=-1,
    names=[
        'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
        'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
        'refridgerator', 'shower curtain', 'toilet', 'sink', 'bathtub',
        'otherfurniture'
    ],
    train=dict(
        type='ScanNetDataset',
        split='train',
        data_root='data/scannet',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='RandomDropout',
                dropout_ratio=0.2,
                dropout_application_ratio=1.0),
            dict(
                type='RandomRotate',
                angle=[-1, 1],
                axis='z',
                center=[0, 0, 0],
                p=0.5),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='x',
                p=0.5),
            dict(
                type='RandomRotate',
                angle=[-0.015625, 0.015625],
                axis='y',
                p=0.5),
            dict(type='RandomScale', scale=[0.9, 1.1]),
            dict(type='RandomFlip', p=0.5),
            dict(type='RandomJitter', sigma=0.005, clip=0.02),
            dict(
                type='ElasticDistortion',
                distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
            dict(type='ChromaticAutoContrast', p=0.2, blend_factor=None),
            dict(type='ChromaticTranslation', p=0.95, ratio=0.05),
            dict(type='ChromaticJitter', p=0.95, std=0.05),
            dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='SphereCrop', point_max=102400, mode='random'),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'color', 'normal',
                      'difference'),
                offset_keys_dict=dict(offset='coord'),
                feat_keys=('coord', 'color', 'normal'))
        ],
        test_mode=False,
        loop=8),
    val=dict(
        type='ScanNetDataset',
        mode='standard',
        split='val',
        data_root='data/scannet',
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(
                type='GridSample',
                grid_size=0.02,
                hash_type='fnv',
                mode='train',
                return_grid_coord=True),
            dict(type='CenterShift', apply_z=False),
            dict(type='NormalizeColor'),
            dict(type='ToTensor'),
            dict(
                type='Collect',
                keys=('coord', 'grid_coord', 'segment', 'color', 'normal',
                      'difference'),
                feat_keys=('coord', 'color', 'normal'))
        ],
        test_mode=False),
    test=dict(
            type='S3DISDataset',
            split='Area_5',
            # split='aa',
            data_root='data/s3dis',
            transform=[
                dict(type='CenterShift', apply_z=True),
                dict(type='NormalizeColor')
            ],
            test_mode=True,
            test_cfg=dict(
                voxelize=dict(
                    type='GridSample',
                    grid_size=0.02,
                    hash_type='fnv',
                    mode='test',
                    return_grid_coord=True),
                crop=None,
                scene_transform=[
                    dict(
                        type='GridSample',
                        grid_size=0.02,
                        hash_type='fnv',
                        mode='train',
                        return_grid_coord=True),
                    dict(type='CenterShift', apply_z=False),
                    dict(type="Copy", keys_dict={"coord": "origin_coord"}),
                    dict(type='ToTensor'),
                    dict(
                        type='Collect',
                        keys=('coord', "origin_coord", 'grid_coord', 'color', 'normal',
                            'difference', 'segment'),
                        feat_keys=('coord', 'color', 'normal'))
                ],
                post_transform=[
                    dict(type='CenterShift', apply_z=False),
                    dict(type="Copy", keys_dict={"coord": "origin_coord"}),
                    dict(type='ToTensor'),
                    dict(
                        type='Collect',
                        keys=('coord', "origin_coord", 'grid_coord', 'index', 'color', 'normal',
                            'difference', 'segment'),
                        feat_keys=('coord', 'color', 'normal'))
                ],
                aug_transform=[
                    [{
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
                    }]
                ],
            )
    )
)


weight = '/home/lyd/Pointcept/exp/sceneTTT-revision/1-joint-train-sc2s3/ptv3-nomask-0.4/model/model_best.pth'
save_path = 'exp/sceneTTT/reproduce-sc2s3-ptv3-nomask-0.4'
