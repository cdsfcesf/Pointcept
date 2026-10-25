_base_ = ["../_base_/default_runtime.py"]

# Initialize joint training from the pretrained backbone only. For TTT,
# override weight with the complete LoRA joint-training checkpoint.
weight = "exp/TTTKD/baseline-pt-v3m2-scannet-6e-3-2e-3-batch2/model/model_best.pth"
save_path = "exp/TTTKD/joint-train-TTTKD-v1m1-scannet-lora"

enable_wandb = False
seed = 2025

# batch_size = 24
# num_worker = 48
batch_size = 16
num_worker = 32
# batch_size = 2
# num_worker = 4
epoch = 800
eval_epoch = 100
clip_grad = None
sync_bn = False
enable_amp = True
amp_dtype = "float16"
empty_cache = False
find_unused_parameters = False
mix_prob = 0.8
naive_test_mode = False

TTT_step = 500
# TTT_points_num = 204800
TTT_points_num = 10000000
TTT_crop_num = 1
TTT_kmeans_sample_size = 3000
ttt_reliability_enable = False
ttt_reliability_diagnostics = True
ttt_reliability_sample_points = 16384
ttt_reliability_hist_bins = 10
ttt_reliability_multi_view_only = True
ttt_heldout_scenes = 2
test = dict(type="SemSegTTTKDLoRATester", verbose=True)
# TTT-only controls; joint training always trains LoRA and both heads.
freeze_seghead = True
freeze_kdhead = True
ttt_reset_per_scene = True
# test = dict(type="SemSegTester", verbose=True)
train = dict(type="DefaultTrainer")

crop_h = 518
crop_w = 518
patch_size = 14
patch_h = crop_h // patch_size
patch_w = crop_w // patch_size

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)

model = dict(
    type="TTTKD-v1m1-LoRA",
    lora_r=16,
    lora_alpha=64.0,
    lora_dropout=0.0,
    lora_target_modules=("attn.qkv", "mlp.0.fc1", "mlp.0.fc2"),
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
        # traceable=True,
        traceable=False,
        mask_token=False,
        # enc_mode=True,
        enc_mode=False,
        freeze_encoder=False,
    ),
    backbone_out_channels=64,
    # backbone_out_channels=1232,
    num_classes=20,
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1),
    ],
    image_weight_name="dinov2_vitl14",
    image_weight_path="facebook/dinov2-large",
    image_feature_dim=1024,
    kd_hidden_channels=128,
    kd_loss_weight=1.0,
    warmup_en=True,
    warmup_epoch=80,  # Dataset epochs, using the same units as epoch=800.
    seg_loss_weight=1.0,
    # kd_pair_budget=4096,
    kd_pair_budget=16384,
    patch_h=patch_h,
    patch_w=patch_w,
    enc2d_cos_shift=False,
    use_preprocessed_feature2d=True,
    naive_test_mode=naive_test_mode,
)

# Joint training optimizer. Only LoRA and both heads are trainable.
optimizer = dict(type="AdamW", lr=0.002, weight_decay=0.05)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.006, 0.0006],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
param_dicts = [dict(keyword="block", lr=0.0002)]

# TTT optimizer. The tester selects LoRA and any explicitly unfrozen heads.
# ttt_optimizer = dict(type="AdamW", lr=0.0002, weight_decay=0.02)
# ttt_param_dicts = [dict(keyword="backbone", lr=0.0002)]
ttt_optimizer = dict(type="SGD", lr=0.2, momentum=0.0, weight_decay=0.0)
ttt_param_dicts = [dict(keyword="backbone", lr=0.2, weight_decay=0.0)]

dataset_type = "ScanNetPreprocessedImagePointDataset"
data_root = "data/concerto_scannet"
preprocessed_root = "data/concerto_scannet/images_preprocessed"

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
        preprocessed_root=preprocessed_root,
        if_img=True,
        image_feature_dim=1024,
        crop_h=crop_h,
        crop_w=crop_w,
        patch_size=patch_size,
        transform=[
            dict(
                type="Update",
                keys_dict={
                    "index_valid_keys": (
                        "coord",
                        "color",
                        "normal",
                        "segment",
                        "instance",
                        "correspondence",
                    )
                },
            ),
            dict(type="CenterShift", apply_z=True),
            dict(
                type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=1.0
            ),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
            dict(type="RandomScale", scale=[0.9, 1.1]),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),
            dict(type="ElasticDistortion", distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
            dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
            dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
            dict(type="ChromaticJitter", p=0.95, std=0.05),
            dict(
                type="GridSample",
                grid_size=0.02,
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
            ),
            dict(type="SphereCrop", point_max=102400, mode="random"),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=(
                    "coord",
                    "grid_coord",
                    "segment",
                    "feature2d",
                    "img_num",
                    "correspondence",
                ),
                offset_keys_dict=dict(offset="coord"),
                feat_keys=("coord", "color", "normal"),
            ),
        ],
        test_mode=False,
    ),
    val=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        preprocessed_root=preprocessed_root,
        if_img=False,
        image_feature_dim=1024,
        crop_h=crop_h,
        crop_w=crop_w,
        patch_size=patch_size,
        transform=[
            dict(
                type="Update",
                keys_dict={
                    "index_valid_keys": (
                        "coord",
                        "color",
                        "normal",
                        "segment",
                        "instance",
                    )
                },
            ),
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
            dict(
                type="Collect",
                keys=(
                    "coord",
                    "grid_coord",
                    "segment",
                    "origin_segment",
                    "inverse",
                ),
                offset_keys_dict=dict(offset="coord"),
                feat_keys=("coord", "color", "normal"),
            ),
        ],
        test_mode=False,
    ),
    test=dict(
        type=dataset_type,
        split="val",
        data_root=data_root,
        preprocessed_root=preprocessed_root,
        if_img=True,
        image_feature_dim=1024,
        crop_h=crop_h,
        crop_w=crop_w,
        patch_size=patch_size,
        transform=[
            dict(
                type="Update",
                keys_dict={
                    "index_valid_keys": (
                        "coord",
                        "color",
                        "normal",
                        "segment",
                        "instance",
                        "correspondence",
                    )
                },
            ),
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
            scene_pre_transform=[
                dict(
                    type="GridSample",
                    grid_size=0.02,
                    hash_type="fnv",
                    mode="train",
                    return_grid_coord=True,
                ),
            ],
            scene_crop=dict(
                type="KMeansSphereCrop",
                point_max=TTT_points_num,
                num_crops=TTT_crop_num,
                sample_size=TTT_kmeans_sample_size,
            ),
            scene_aug_transform=[
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[0],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[3 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[0],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(
                        type="RandomScale",scale=[0.95, 0.95]
                    ),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(
                        type="RandomScale",scale=[0.95, 0.95]
                    ),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[1],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(
                        type="RandomScale",scale=[1.05, 1.05]
                    ),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[3 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(
                        type="RandomScale",scale=[1.05, 1.05]
                    ),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
                [
                    dict(type="RandomFlip", p=1),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
                [
                    dict(
                        type="RandomRotateTargetAngle",
                        angle=[3 / 2],
                        axis="z",
                        center=[0, 0, 0],
                        p=1,
                    ),
                    dict(
                        type="RandomScale",scale=[0.95, 0.95]
                    ),
                    dict(
                        type="GridSample",
                        grid_size=0.02,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                    ),
                ],
            ],
            scene_post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=(
                        "coord",
                        "grid_coord",
                        "segment",
                        "feature2d",
                        "img_num",
                        "correspondence",
                    ),
                    offset_keys_dict=dict(offset="coord"),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=("coord", "grid_coord", "index"),
                    offset_keys_dict=dict(offset="coord"),
                    feat_keys=("coord", "color", "normal"),
                ),
            ],
            aug_transform=[
                [dict(type="RandomRotateTargetAngle", angle=[0], axis="z", center=[0, 0, 0], p=1)],
                [dict(type="RandomRotateTargetAngle", angle=[1 / 2], axis="z", center=[0, 0, 0], p=1)],
                [dict(type="RandomRotateTargetAngle", angle=[1], axis="z", center=[0, 0, 0], p=1)],
                [dict(type="RandomRotateTargetAngle", angle=[3 / 2], axis="z", center=[0, 0, 0], p=1)],
                [
                    dict(type="RandomRotateTargetAngle", angle=[0], axis="z", center=[0, 0, 0], p=1),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ],
                [
                    dict(type="RandomRotateTargetAngle", angle=[1 / 2], axis="z", center=[0, 0, 0], p=1),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ],
                [
                    dict(type="RandomRotateTargetAngle", angle=[1], axis="z", center=[0, 0, 0], p=1),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ],
                [
                    dict(type="RandomRotateTargetAngle", angle=[3 / 2], axis="z", center=[0, 0, 0], p=1),
                    dict(type="RandomScale", scale=[0.95, 0.95]),
                ],
                [
                    dict(type="RandomRotateTargetAngle", angle=[0], axis="z", center=[0, 0, 0], p=1),
                    dict(type="RandomScale", scale=[1.05, 1.05]),
                ],
                [
                    dict(type="RandomRotateTargetAngle", angle=[1 / 2], axis="z", center=[0, 0, 0], p=1),
                    dict(type="RandomScale", scale=[1.05, 1.05]),
                ],
                [
                    dict(type="RandomRotateTargetAngle", angle=[1], axis="z", center=[0, 0, 0], p=1),
                    dict(type="RandomScale", scale=[1.05, 1.05]),
                ],
                [
                    dict(type="RandomRotateTargetAngle", angle=[3 / 2], axis="z", center=[0, 0, 0], p=1),
                    dict(type="RandomScale", scale=[1.05, 1.05]),
                ],
                [dict(type="RandomFlip", p=1)],
            ],
        ),
    ),
)

hooks = [
    dict(type="TTTKDLoRACheckpointLoader", backbone_only=True),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator"),
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="PreciseEvaluator", test_last=False),
]

# scripts/train.sh -m 1 -g 1 -d TTTKD -c joint-train-TTTKD-v1m1-scannet-lora -n joint-train-TTTKD-v1m1-scannet-lora
# python tools/test.py --config-file configs/TTTKD/joint-train-TTTKD-v1m1-scannet-lora.py --num-gpus 1 --options save_path="exp/TTTKD/joint-train-TTTKD-v1m1-scannet-lora-ttt" weight="exp/TTTKD/joint-train-TTTKD-v1m1-scannet-lora/model/model_best.pth"
