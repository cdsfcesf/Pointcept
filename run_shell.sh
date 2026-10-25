#!/bin/bash

while true; do
    # 获取第一张显卡的内存使用情况
    gpu_memory=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | awk '{print $1}')

    # 检查显卡内存是否小于2G
    if [ "$gpu_memory" -lt 2048 ]; then
        echo "GPU memory usage on GPU 0 is less than 2G. Running the command..."
        # scripts/train.sh -m 1 -g 1 -d sceneTTT -c joint_train_sceneTTT_s3dis -n base-s3dis-ptv3 -r true
        # scripts/train.sh -m 1 -g 8 -d sonata -c semseg-sonata-v1m1-0-base-3c-s3dis-ft-8-1e4-0.1 -n semseg-sonata-v1m1-0-base-3c-s3dis-ft-8-1e4-0.1-500 -r true -w /home/liyunfei/SceneTTT/exp/sonata/pretrain-sonata-v1m1-0-base.pth
        # scripts/train.sh -m 1 -g 8 -d cbims -c semseg-sonata-v1m1-3c-cbims-ft -n semseg-sonata-v1m1-3c-cbims-ft-1000 -r true -w /home/liyunfei/SceneTTT/exp/sonata/pretrain-sonata-v1m1-0-base.pth
        # scripts/train.sh -m 1 -g 8 -d concerto -c semseg-ptv3-large-v1m1-3c-s3dis-ft -n semseg-ptv3-large-v1m1-3c-s3dis-ft-1000 -r true -w /home/liyunfei/SceneTTT/exp/concerto/concerto_large.pth
        # scripts/train.sh -m 1 -g 6 -d sonata -c semseg-sonata-v1m1-0c-scannet-ft -n semseg-sonata-v1m1-0c-scannet-ft-800-4e-4 -r true
        # scripts/train.sh -m 1 -g 8 -d semantic_kitti -c semseg-pt-v3m1-0-base -n semseg-pt-v3m1-0-base-100-2e-3 -r true
        # scripts/train.sh -m 1 -g 4 -d s3dis -c semseg-pt-v3m1-0-base -n semseg-pt-v3m1-0-base-3000-6e-3-0.04 -r true
        # scripts/train.sh -m 1 -g 8 -d concerto -c semseg-ptv3-large-v1m1-5c-cbims-ft -n semseg-ptv3-large-v1m1-5c-cbims-ft-origin-200-1e-4-0.2-moredata -r true
        # scripts/train.sh -m 1 -g 8 -d concerto -c semseg-ptv3-large-v1m1-6a-multi-ft -n semseg-ptv3-large-v1m1-6a-cbims1600-s3dis200-ft-partialloss-50-1e-4-0.3 -r true -w /home/liyunfei/Pointcept/exp/concerto/concerto_large_origin.pth
        # scripts/train.sh -m 1 -g 8 -d concerto -c semseg-ptv3-large-v1m1-6b-ppt-ft -n semseg-ptv3-large-v1m1-6b-ppt-ft-100-1e-4-0.3 -r true -w /home/liyunfei/Pointcept/exp/concerto/concerto_large_origin.pth
        # scripts/train.sh -m 1 -g 8 -d concerto -c semseg-ptv3-large-v1m1-6b-ppt-sonata-ft -n semseg-ptv3-large-v1m1-6b-ppt-sonata-ft-100-1e-4-0.3 -r true -w /home/liyunfei/SceneTTT/exp/sonata/pretrain-sonata-v1m1-0-base.pth
        # scripts/train.sh -m 1 -g 7 -d sceneTTT -c joint-train-sceneTTT-v1m2-scannet -n joint-train-sceneTTT-v1m2-scannet-0.5 -r true
        # scripts/train.sh -m 1 -g 8 -d utonia -c semseg-utonia-v1m1-7c-cbims-ft -n semseg-utonia-v1m1-7c-cbims-ft-200-1e-4-sh-a40 -r true -w /home/liyunfei/Pointcept/exp/utonia/pretrain-utonia-v1m1-0-base_stagev2.pth
        # scripts/train.sh -m 1 -g 6 -d TTTKD -c baseline-TTTKD-v1m1-scannet -n baseline-TTTKD-v1m1-scannet-correct-order-bfloat16 -r true
        # scripts/train.sh -m 1 -g 6 -d TTTKD -c joint-train-TTTKD-v1m1-scannet -n joint-train-TTTKD-v1m1-scannet-correct-order -r true
        # scripts/train.sh -m 1 -g 6 -d utonia -c semseg-utonia-v1m1-7d-cbims-nuscenes-ft -n semseg-utonia-v1m1-7d-cbims-nuscenes-ft -r true -w /home/liyunfei/Pointcept/exp/utonia/pretrain-utonia-v1m1-0-base_stagev2.pth
        scripts/train.sh -m 1 -g 4 -d utonia -c semseg-utonia-v1m1-7c-cbims-ft -n semseg-utonia-v1m1-7c-cbims-ft-200-1e-3-bimit-mp-a40-astra -r true -w /home/liyunfei/Pointcept/exp/utonia/pretrain-utonia-v1m1-0-base_stagev2.pth
        sleep 360000
    else
        echo "GPU memory usage on GPU 0 is greater than or equal to 2G. Waiting..."
    fi

    # 等待10分钟
    sleep 3600
done

# Done: joint-train-sceneTTT-v2-large-0.2_1_0.5-colorquant512
# Stopped (not enough memory): joint-train-sceneTTT-v2-large-1_1_1-colorquant512
# Done: joint-train-sceneTTT-v2-large-1_1_1-colorquant256
# Running: joint-train-sceneTTT-v2-large-1_1_1-random-colorquant256
# Stopped on 3090 (not enough memory): joint-train-sceneTTT-v2-large-1_1_1-colorquant64
# Done on 3090: joint-train-sceneTTT-v2-large-1_1_1-colorquant64

# python tools/test.py --config-file /home/liyunfei/SceneTTT/configs/sceneTTT/scanNet-to-s3dis_TTT.py --num-gpus 1 --options save_path="/home/liyunfei/SceneTTT/exp/sceneTTT/debug" weight="/home/lyd/Pointcept/exp/sceneTTT/joint_train/sonata/sceneTTT-24-10240/model/model_best.pth"
# *7iXLs62Uu7Bn2d