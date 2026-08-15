_base_ = ["./joint-train-TTTKD-v1m1-scannet.py"]

# Optimistic offline setting: reset and adapt a separate model copy for every
# test-time voxel fragment, then accumulate the fragment logits.
TTT_step = 100
ttt_fragment_accumulate_logits = True
test = dict(type="SemSegTTTKDFragmentTester", verbose=True)

ttt_optimizer = dict(type="SGD", lr=1.0, momentum=0.0, weight_decay=0.0)
ttt_param_dicts = [dict(keyword="backbone", lr=1.0, weight_decay=0.0)]

data = dict(
    test=dict(
        test_cfg=dict(
            _delete_=True,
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
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=(
                        "coord",
                        "grid_coord",
                        "index",
                        "segment",
                        "feature2d",
                        "img_num",
                        "correspondence",
                    ),
                    offset_keys_dict=dict(offset="coord"),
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
                [dict(type="RandomRotateTargetAngle", angle=[1], axis="z", center=[0, 0, 0], p=1)],
            ],
        )
    )
)
