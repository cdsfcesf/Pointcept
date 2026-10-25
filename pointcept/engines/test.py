"""
Tester

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com), Yujia Zhang (yujia.zhang.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import json
from uuid import uuid4
import os
import time
import numpy as np
from collections import OrderedDict
from collections.abc import Mapping
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.data

from .defaults import create_ddp_model
import pointcept.utils.comm as comm
from pointcept.datasets import build_dataset, collate_fn
from pointcept.models import build_model
from pointcept.utils.visualization import save_point_cloud
from pointcept.utils.logger import get_root_logger
from pointcept.utils.registry import Registry
from pointcept.utils.misc import (
    AverageMeter,
    intersection_and_union,
    intersection_and_union_gpu,
    intersection_and_union_topk,
    make_dirs,
)
from tqdm import tqdm
from pointcept.utils.web_visualizer import visualize_and_interact

try:
    import pointops
except:
    pointops = None


from tensorboardX import SummaryWriter
from pointcept.utils.optimizer import build_optimizer
from packaging import version
from functools import partial
AMP_DTYPE = dict(
    float16=torch.float16,
    bfloat16=torch.bfloat16,
)
import copy
import shutil
import pandas as pd


TESTERS = Registry("testers")


def map_labels(labels, mapping=None, default_label=-1):
    """Map a NumPy array or tensor, preserving its shape, dtype and device.

    ``mapping`` is a source-to-target dictionary or a lookup sequence indexed
    by source ID. None leaves labels unchanged. Unlisted IDs use default_label.
    """
    if mapping is None:
        return labels
    result = (
        torch.full_like(labels, default_label)
        if isinstance(labels, torch.Tensor)
        else np.full_like(labels, default_label)
    )
    pairs = mapping.items() if isinstance(mapping, Mapping) else enumerate(mapping)
    for source, target in pairs:
        result[labels == int(source)] = int(target)
    return result


class TesterBase:
    @property
    def n_target_classes(self):
        return self.cfg.data.get("n_target_classes", self.cfg.data.num_classes)

    @property
    def prediction_mapping(self):
        mapping = self.cfg.data.get("prediction_mapping", None)
        # Compatibility with existing data.test_cfg.class_mapping configs.
        if mapping is None:
            mapping = self.cfg.data.get("test_cfg", {}).get("class_mapping", None)
        if mapping is None:
            return None
        pairs = mapping.items() if isinstance(mapping, Mapping) else enumerate(mapping)
        mapping = {int(source): int(target) for source, target in pairs}
        if any(target != self.cfg.data.ignore_index and
               not 0 <= target < self.n_target_classes for target in mapping.values()):
            raise ValueError("Prediction mapping contains an invalid target class ID")
        return mapping

    @property
    def eval_class_ids(self):
        mapping = self.prediction_mapping
        if mapping is None:
            return list(range(self.n_target_classes))
        classes = sorted({target for target in mapping.values() if target >= 0})
        if not classes:
            raise ValueError("Prediction mapping must contain at least one target class")
        return classes

    def mean_over_classes(self, values):
        # Select classes only after IoU has been computed against raw labels.
        return values[self.eval_class_ids].mean()

    def convert_model_prediction(self, pred):
        return map_labels(pred, self.prediction_mapping, self.cfg.data.ignore_index)

    def convert_segment(self, segment):
        """Derive target-to-model labels for diagnostic segmentation loss."""
        mapping = self.prediction_mapping
        if mapping is None:
            return segment
        inverse = {}
        for source, target in mapping.items():
            if target >= 0:
                # Many-to-one predictions have no unique diagnostic target.
                inverse[target] = source if target not in inverse else self.cfg.data.ignore_index
        return map_labels(segment, inverse, self.cfg.data.ignore_index)

    def __init__(self, cfg, model=None, test_loader=None, verbose=False) -> None:
        torch.multiprocessing.set_sharing_strategy("file_system")
        self.logger = get_root_logger(
            log_file=os.path.join(cfg.save_path, "test.log"),
            file_mode="a" if cfg.resume else "w",
        )
        self.logger.info("=> Loading config ...")
        self.cfg = cfg
        self.verbose = verbose
        if self.verbose and model is None:
            # if model is not none, trigger tester with trainer, no need to print config
            self.logger.info(f"Save path: {cfg.save_path}")
            self.logger.info(f"Config:\n{cfg.pretty_text}")
        if model is None:
            self.logger.info("=> Building model ...")
            self.model = self.build_model()
        else:
            self.model = model
        if test_loader is None:
            self.logger.info("=> Building test dataset & dataloader ...")
            self.test_loader = self.build_test_loader()
        else:
            self.test_loader = test_loader

    def build_model(self):
        model = build_model(self.cfg.model)
        n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.logger.info(f"Num params: {n_parameters}")
        model = create_ddp_model(
            model.cuda(),
            broadcast_buffers=False,
            find_unused_parameters=self.cfg.find_unused_parameters,
        )
        if os.path.isfile(self.cfg.weight):
            self.logger.info(f"Loading weight at: {self.cfg.weight}")
            checkpoint = torch.load(self.cfg.weight, weights_only=False)
            weight = OrderedDict()
            for key, value in checkpoint["state_dict"].items():
                if key.startswith("module."):
                    if comm.get_world_size() == 1:
                        key = key[7:]  # module.xxx.xxx -> xxx.xxx
                else:
                    if comm.get_world_size() > 1:
                        key = "module." + key  # xxx.xxx -> module.xxx.xxx
                weight[key] = value
            model.load_state_dict(weight, strict=True)
            self.logger.info(
                "=> Loaded weight '{}' (epoch {})".format(
                    self.cfg.weight, checkpoint["epoch"]
                )
            )
        else:
            raise RuntimeError("=> No checkpoint found at '{}'".format(self.cfg.weight))
        return model

    def build_test_loader(self):
        test_dataset = build_dataset(self.cfg.data.test)
        if comm.get_world_size() > 1:
            test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset)
        else:
            test_sampler = None
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=self.cfg.batch_size_test_per_gpu,
            shuffle=False,
            num_workers=self.cfg.batch_size_test_per_gpu,
            pin_memory=True,
            sampler=test_sampler,
            collate_fn=self.__class__.collate_fn,
        )
        return test_loader

    def test(self):
        raise NotImplementedError

    @staticmethod
    def collate_fn(batch):
        raise collate_fn(batch)


@TESTERS.register_module()
class SemSegTester(TesterBase):
    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        # create submit folder only on main process
        if (
            self.cfg.data.test.type == "ScanNetDataset"
            or self.cfg.data.test.type == "ScanNet200Dataset"
            or self.cfg.data.test.type == "ScanNetPPDataset"
        ) and comm.is_main_process():
            make_dirs(os.path.join(save_path, "submit"))
        elif (
            self.cfg.data.test.type == "SemanticKITTIDataset" and comm.is_main_process()
        ):
            make_dirs(os.path.join(save_path, "submit"))
        elif self.cfg.data.test.type == "NuScenesDataset" and comm.is_main_process():
            import json

            make_dirs(os.path.join(save_path, "submit", "lidarseg", "test"))
            make_dirs(os.path.join(save_path, "submit", "test"))
            submission = dict(
                meta=dict(
                    use_camera=False,
                    use_lidar=True,
                    use_radar=False,
                    use_map=False,
                    use_external=False,
                )
            )
            with open(
                os.path.join(save_path, "submit", "test", "submission.json"), "w"
            ) as f:
                json.dump(submission, f, indent=4)
        
        #### ADD
        if self.cfg.data.test.type == "S3DISDataset" and False:
            # cls_filter = [0, 1, 2, 4, 5, 6, 9, 13]
            cls_filter = [1,2,5,6,7,8,9,10]
        else:
            cls_filter = None

        comm.synchronize()
        record = {}
        # fragment inference
        for idx, data_dict in enumerate(self.test_loader):
            start = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))
            if os.path.isfile(pred_save_path):
                logger.info(
                    "{}/{}: {}, loaded pred and label.".format(
                        idx + 1, len(self.test_loader), data_name
                    )
                )
                pred = np.load(pred_save_path)
                if "origin_segment" in data_dict.keys():
                    segment = data_dict["origin_segment"]
            else:
                if len(fragment_list) == 1 and self.cfg.data.test.test_cfg.voxelize_train_mode:
                    # TRAIN_MODE
                    segment = fragment_list[0]['segment'].cpu().numpy()
                pred = torch.zeros((segment.size, self.cfg.data.num_pred_classes if "num_pred_classes" in self.cfg.data else self.cfg.data.num_classes)).cuda()
                # print("segment: ", segment.shape, segment)
                for i in tqdm(range(len(fragment_list))):
                    fragment_batch_size = 1
                    s_i, e_i = i * fragment_batch_size, min(
                        (i + 1) * fragment_batch_size, len(fragment_list)
                    )
                    input_dict = collate_fn(fragment_list[s_i:e_i])
                    # print(f'{i}-th input_dict: ', input_dict['coord'].shape)
                    for key in input_dict.keys():
                        if isinstance(input_dict[key], torch.Tensor):
                            input_dict[key] = input_dict[key].cuda(non_blocking=True)
                    idx_part = input_dict["index"]
                    with torch.no_grad():
                        pred_part = self.model(input_dict)["seg_logits"]  # (n, k)
                        pred_part = F.softmax(pred_part, -1)
                        if self.cfg.empty_cache:
                            torch.cuda.empty_cache()
                        bs = 0
                        for be in input_dict["offset"]:
                            pred[idx_part[bs:be], :] += pred_part[bs:be]
                            bs = be
                    # print('idx_part', idx_part)
                    # logger.info(
                    #     "Test: {}/{}-{data_name}, Batch: {batch_idx}/{batch_num}".format(
                    #         idx + 1,
                    #         len(self.test_loader),
                    #         data_name=data_name,
                    #         batch_idx=i,
                    #         batch_num=len(fragment_list),
                    #     )
                    # )
                # exit(0)
                if self.cfg.data.test.type == "ScanNetPPDataset":
                    pred = pred.topk(3, dim=1)[1].data.cpu().numpy()
                else:
                    # topk_pred = pred.topk(3, dim=1)[1].data.cpu().numpy()
                    pred = pred.max(1)[1].data.cpu().numpy()
                if "origin_segment" in data_dict.keys():
                    assert "inverse" in data_dict.keys()
                    pred = pred[data_dict["inverse"]]
                    # topk_pred = topk_pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                np.save(pred_save_path, pred)
            if (
                self.cfg.data.test.type == "ScanNetDataset"
                or self.cfg.data.test.type == "ScanNet200Dataset"
            ):
                np.savetxt(
                    os.path.join(save_path, "submit", "{}.txt".format(data_name)),
                    self.test_loader.dataset.class2id[pred].reshape([-1, 1]),
                    fmt="%d",
                )
            elif self.cfg.data.test.type == "ScanNetPPDataset":
                np.savetxt(
                    os.path.join(save_path, "submit", "{}.txt".format(data_name)),
                    pred.astype(np.int32),
                    delimiter=",",
                    fmt="%d",
                )
                pred = pred[:, 0]  # for mIoU, TODO: support top3 mIoU
            elif self.cfg.data.test.type == "SemanticKITTIDataset":
                # 00_000000 -> 00, 000000
                sequence_name, frame_name = data_name.split("_")
                os.makedirs(
                    os.path.join(
                        save_path, "submit", "sequences", sequence_name, "predictions"
                    ),
                    exist_ok=True,
                )
                submit = pred.astype(np.uint32)
                submit = np.vectorize(
                    self.test_loader.dataset.learning_map_inv.__getitem__
                )(submit).astype(np.uint32)
                submit.tofile(
                    os.path.join(
                        save_path,
                        "submit",
                        "sequences",
                        sequence_name,
                        "predictions",
                        f"{frame_name}.label",
                    )
                )
            elif self.cfg.data.test.type == "NuScenesDataset":
                np.array(pred + 1).astype(np.uint8).tofile(
                    os.path.join(
                        save_path,
                        "submit",
                        "lidarseg",
                        "test",
                        "{}_lidarseg.bin".format(data_name),
                    )
                )
            
            pred_origin = pred.copy()
            pred = self.convert_model_prediction(pred)

            intersection, union, target = intersection_and_union(
                pred, segment, self.n_target_classes, self.cfg.data.ignore_index
            )
            # intersection, union, target = intersection_and_union_topk(
            #     pred, topk_pred, segment, self.cfg.data.num_classes, self.cfg.data.ignore_index
            # )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)
            record[data_name] = dict(
                intersection=intersection, union=union, target=target
            )

            # coord = np.load(f'./data/scannet/val/{data_name}/coord.npy')
            # results = np.concatenate([coord, np.expand_dims(pred, axis=1)], axis=1)
            # print(results.shape)
            # np.savetxt(f'./results/{data_name}.txt', results)

            mask = union != 0
            iou_class = intersection / (union + 1e-10)
            iou = (
                self.mean_over_classes(iou_class)
                if self.prediction_mapping is not None
                else np.mean(iou_class[mask])
            )
            acc = sum(intersection) / (sum(target) + 1e-10)

            if self.cfg.data.test.type == "S3DISDataset" and False:
                # only test on s3dis
                categories = self.eval_class_ids if self.prediction_mapping is not None else [1,2,5,6,7,8,9,10]
                selected_classes = [
                    i for i in categories if union[i] != 0
                ]
                iou_class = intersection / (union + 1e-10)
                iou = (
                    self.mean_over_classes(iou_class)
                    if self.prediction_mapping is not None
                    else np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
                )
                acc = sum(intersection) / (sum(target) + 1e-10)
                m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))
                m_acc = np.mean(intersection_meter.sum[categories] / (target_meter.sum[categories] + 1e-10))

            # elif cls_filter is not None:
            #     m_iou = np.mean((intersection_meter.sum / (union_meter.sum + 1e-10))[cls_filter])
            #     m_acc = np.mean((intersection_meter.sum / (target_meter.sum + 1e-10))[cls_filter])

            else:
                m_iou = self.mean_over_classes(intersection_meter.sum / (union_meter.sum + 1e-10))
                m_acc = self.mean_over_classes(intersection_meter.sum / (target_meter.sum + 1e-10))

            batch_time.update(time.time() - start)
            logger.info(
                "Test: {} [{}/{}]-{} "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {acc:.4f} ({m_acc:.4f}) "
                "mIoU {iou:.4f} ({m_iou:.4f})".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    segment.size,
                    batch_time=batch_time,
                    acc=acc,
                    m_acc=m_acc,
                    iou=iou,
                    m_iou=m_iou,
                )
            )

            if hasattr(self.cfg.data, 'test_cfg') and hasattr(self.cfg.data.test_cfg, 'visualize_web') and self.cfg.data.test_cfg.visualize_web:
                # print(data_dict['coord'].shape, segment.shape, pred.shape, segment, pred)
                # np.savetxt('pc.txt', np.concatenate((data_dict['coord'], segment.reshape(-1, 1)), axis=1))
                visualize_and_interact(data_dict['coord'],
                                       data_dict['color'],
                                       segment,
                                       pred_origin,
                                       pred,
                                       self.cfg.data.test_cfg.class_names,
                                       self.cfg.data.test_cfg.port)
            # break

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            union = np.sum([meters["union"] for _, meters in record.items()], axis=0)
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)

            if self.cfg.data.test.type == "S3DISDataset":
                torch.save(
                    dict(intersection=intersection, union=union, target=target),
                    os.path.join(save_path, f"{self.test_loader.dataset.split}.pth"),
                )

            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)

            if cls_filter is not None:
                mIoU = np.mean(iou_class[cls_filter])
                mAcc = np.mean(accuracy_class[cls_filter])
                allAcc = sum(intersection[cls_filter]) / (sum(target[cls_filter]) + 1e-10)
            else:
                mIoU = self.mean_over_classes(iou_class)
                mAcc = self.mean_over_classes(accuracy_class)
                allAcc = sum(intersection) / (sum(target) + 1e-10)

            logger.info(
                "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                    mIoU, mAcc, allAcc
                )
            )
            for i in self.eval_class_ids:
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        iou=iou_class[i],
                        accuracy=accuracy_class[i],
                    )
                )
            if cls_filter is not None:
                for i, cls in enumerate(cls_filter):
                    logger.info(
                        "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                            idx=i,
                            name=self.cfg.data.names[cls],
                            iou=iou_class[cls],
                            accuracy=accuracy_class[cls],
                        )
                    )
            logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return batch


@TESTERS.register_module()
class DINOSemSegTester(TesterBase):
    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        # create submit folder only on main process
        if (
            self.cfg.data.test.type == "ScanNetDataset"
            or self.cfg.data.test.type == "ScanNet200Dataset"
            or self.cfg.data.test.type == "ScanNetPPDataset"
        ) and comm.is_main_process():
            make_dirs(os.path.join(save_path, "submit"))
        elif (
            self.cfg.data.test.type == "SemanticKITTIDataset" and comm.is_main_process()
        ):
            make_dirs(os.path.join(save_path, "submit"))
        elif self.cfg.data.test.type == "NuScenesDataset" and comm.is_main_process():
            import json

            make_dirs(os.path.join(save_path, "submit", "lidarseg", "test"))
            make_dirs(os.path.join(save_path, "submit", "test"))
            submission = dict(
                meta=dict(
                    use_camera=False,
                    use_lidar=True,
                    use_radar=False,
                    use_map=False,
                    use_external=False,
                )
            )
            with open(
                os.path.join(save_path, "submit", "test", "submission.json"), "w"
            ) as f:
                json.dump(submission, f, indent=4)
        comm.synchronize()
        record = {}
        # fragment inference
        for idx, data_dict in enumerate(self.test_loader):
            end = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            dino_coord = data_dict.pop("dino_coord").cuda(non_blocking=True)
            dino_feat = data_dict.pop("dino_feat").cuda(non_blocking=True)
            dino_offset = data_dict.pop("dino_offset").cuda(non_blocking=True)
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))
            if os.path.isfile(pred_save_path):
                logger.info(
                    "{}/{}: {}, loaded pred and label.".format(
                        idx + 1, len(self.test_loader), data_name
                    )
                )
                pred = np.load(pred_save_path)
                if "origin_segment" in data_dict.keys():
                    segment = data_dict["origin_segment"]
            else:
                pred = torch.zeros((segment.size, self.cfg.data.num_classes)).cuda()
                for i in range(len(fragment_list)):
                    fragment_batch_size = 1
                    s_i, e_i = i * fragment_batch_size, min(
                        (i + 1) * fragment_batch_size, len(fragment_list)
                    )
                    input_dict = collate_fn(fragment_list[s_i:e_i])
                    for key in input_dict.keys():
                        if isinstance(input_dict[key], torch.Tensor):
                            input_dict[key] = input_dict[key].cuda(non_blocking=True)
                    input_dict["dino_coord"] = dino_coord
                    input_dict["dino_feat"] = dino_feat
                    input_dict["dino_offset"] = dino_offset
                    idx_part = input_dict["index"]
                    with torch.no_grad():
                        pred_part = self.model(input_dict)["seg_logits"]  # (n, k)
                        pred_part = F.softmax(pred_part, -1)
                        if self.cfg.empty_cache:
                            torch.cuda.empty_cache()
                        bs = 0
                        for be in input_dict["offset"]:
                            pred[idx_part[bs:be], :] += pred_part[bs:be]
                            bs = be

                    logger.info(
                        "Test: {}/{}-{data_name}, Batch: {batch_idx}/{batch_num}".format(
                            idx + 1,
                            len(self.test_loader),
                            data_name=data_name,
                            batch_idx=i,
                            batch_num=len(fragment_list),
                        )
                    )
                if self.cfg.data.test.type == "ScanNetPPDataset":
                    pred = pred.topk(3, dim=1)[1].data.cpu().numpy()
                else:
                    pred = pred.max(1)[1].data.cpu().numpy()
                if "origin_segment" in data_dict.keys():
                    assert "inverse" in data_dict.keys()
                    pred = pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                np.save(pred_save_path, pred)
            if (
                self.cfg.data.test.type == "ScanNetDataset"
                or self.cfg.data.test.type == "ScanNet200Dataset"
            ):
                np.savetxt(
                    os.path.join(save_path, "submit", "{}.txt".format(data_name)),
                    self.test_loader.dataset.class2id[pred].reshape([-1, 1]),
                    fmt="%d",
                )
            elif self.cfg.data.test.type == "ScanNetPPDataset":
                np.savetxt(
                    os.path.join(save_path, "submit", "{}.txt".format(data_name)),
                    pred.astype(np.int32),
                    delimiter=",",
                    fmt="%d",
                )
                pred = pred[:, 0]  # for mIoU, TODO: support top3 mIoU
            elif self.cfg.data.test.type == "SemanticKITTIDataset":
                # 00_000000 -> 00, 000000
                sequence_name, frame_name = data_name.split("_")
                os.makedirs(
                    os.path.join(
                        save_path, "submit", "sequences", sequence_name, "predictions"
                    ),
                    exist_ok=True,
                )
                submit = pred.astype(np.uint32)
                submit = np.vectorize(
                    self.test_loader.dataset.learning_map_inv.__getitem__
                )(submit).astype(np.uint32)
                submit.tofile(
                    os.path.join(
                        save_path,
                        "submit",
                        "sequences",
                        sequence_name,
                        "predictions",
                        f"{frame_name}.label",
                    )
                )
            elif self.cfg.data.test.type == "NuScenesDataset":
                np.array(pred + 1).astype(np.uint8).tofile(
                    os.path.join(
                        save_path,
                        "submit",
                        "lidarseg",
                        "test",
                        "{}_lidarseg.bin".format(data_name),
                    )
                )

            intersection, union, target = intersection_and_union(
                pred, segment, self.cfg.data.num_classes, self.cfg.data.ignore_index
            )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)
            record[data_name] = dict(
                intersection=intersection, union=union, target=target
            )

            mask = union != 0
            iou_class = intersection / (union + 1e-10)
            iou = np.mean(iou_class[mask])
            acc = sum(intersection) / (sum(target) + 1e-10)

            m_iou = np.mean(intersection_meter.sum / (union_meter.sum + 1e-10))
            m_acc = np.mean(intersection_meter.sum / (target_meter.sum + 1e-10))

            batch_time.update(time.time() - end)
            logger.info(
                "Test: {} [{}/{}]-{} "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {acc:.4f} ({m_acc:.4f}) "
                "mIoU {iou:.4f} ({m_iou:.4f})".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    segment.size,
                    batch_time=batch_time,
                    acc=acc,
                    m_acc=m_acc,
                    iou=iou,
                    m_iou=m_iou,
                )
            )

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            union = np.sum([meters["union"] for _, meters in record.items()], axis=0)
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)

            if self.cfg.data.test.type == "S3DISDataset":
                torch.save(
                    dict(intersection=intersection, union=union, target=target),
                    os.path.join(save_path, f"{self.test_loader.dataset.split}.pth"),
                )

            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)
            mIoU = np.mean(iou_class)
            mAcc = np.mean(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)

            logger.info(
                "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                    mIoU, mAcc, allAcc
                )
            )
            for i in range(self.cfg.data.num_classes):
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        iou=iou_class[i],
                        accuracy=accuracy_class[i],
                    )
                )
            logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return batch


@TESTERS.register_module()
class ClsTester(TesterBase):
    def test(self):
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        record = {}
        self.model.eval()

        for i, input_dict in enumerate(self.test_loader):
            data_name = input_dict.get("name", None)
            if data_name is None:
                raise RuntimeError(
                    "ClsTester requires sample `name` for deduplicated evaluation."
                )
            if isinstance(data_name, str):
                data_name = [data_name]
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            end = time.time()
            with torch.no_grad():
                output_dict = self.model(input_dict)
            output = output_dict["cls_logits"]
            pred = output.max(1)[1]
            label = input_dict["category"]
            if len(data_name) != pred.shape[0]:
                raise RuntimeError(
                    "Number of sample names does not match batch size in ClsTester."
                )
            for b, name in enumerate(data_name):
                sample_pred = pred[b : b + 1].reshape(-1)
                sample_label = label[b : b + 1].reshape(-1)
                sample_intersection, sample_union, sample_target = (
                    intersection_and_union_gpu(
                        sample_pred,
                        sample_label,
                        self.cfg.data.num_classes,
                        self.cfg.data.ignore_index,
                    )
                )
                record[name] = dict(
                    intersection=sample_intersection.cpu().numpy(),
                    union=sample_union.cpu().numpy(),
                    target=sample_target.cpu().numpy(),
                )
            intersection, union, target = intersection_and_union_gpu(
                pred, label, self.cfg.data.num_classes, self.cfg.data.ignore_index
            )
            intersection, union, target = (
                intersection.cpu().numpy(),
                union.cpu().numpy(),
                target.cpu().numpy(),
            )
            intersection_meter.update(intersection), union_meter.update(
                union
            ), target_meter.update(target)

            accuracy = sum(intersection_meter.val) / (sum(target_meter.val) + 1e-10)
            batch_time.update(time.time() - end)

            logger.info(
                "Test: [{}/{}] "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {accuracy:.4f} ".format(
                    i + 1,
                    len(self.test_loader),
                    batch_time=batch_time,
                    accuracy=accuracy,
                )
            )

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            union = np.sum([meters["union"] for _, meters in record.items()], axis=0)
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)

            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)
            mIoU = np.mean(iou_class)
            mAcc = np.mean(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)
            logger.info(
                "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}.".format(
                    mIoU, mAcc, allAcc
                )
            )

            for i in range(self.cfg.data.num_classes):
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        iou=iou_class[i],
                        accuracy=accuracy_class[i],
                    )
                )
        logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return collate_fn(batch)


@TESTERS.register_module()
class ClsVotingTester(TesterBase):
    def __init__(
        self,
        num_repeat=100,
        metric="allAcc",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_repeat = num_repeat
        self.metric = metric
        self.best_idx = 0
        self.best_record = None
        self.best_metric = 0

    def test(self):
        for i in range(self.num_repeat):
            logger = get_root_logger()
            logger.info(f">>>>>>>>>>>>>>>> Start Evaluation {i + 1} >>>>>>>>>>>>>>>>")
            record = self.test_once()
            if comm.is_main_process():
                if record[self.metric] > self.best_metric:
                    self.best_record = record
                    self.best_idx = i
                    self.best_metric = record[self.metric]
                info = f"Current best record is Evaluation {i + 1}: "
                for m in self.best_record.keys():
                    info += f"{m}: {self.best_record[m]:.4f} "
                logger.info(info)

    def test_once(self):
        logger = get_root_logger()
        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        target_meter = AverageMeter()
        record = {}
        self.model.eval()

        for idx, data_dict in enumerate(self.test_loader):
            end = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            voting_list = data_dict.pop("voting_list")
            category = data_dict.pop("category")
            data_name = data_dict.pop("name")
            # pred = torch.zeros([1, self.cfg.data.num_classes]).cuda()
            # for i in range(len(voting_list)):
            #     input_dict = voting_list[i]
            #     for key in input_dict.keys():
            #         if isinstance(input_dict[key], torch.Tensor):
            #             input_dict[key] = input_dict[key].cuda(non_blocking=True)
            #     with torch.no_grad():
            #         pred += F.softmax(self.model(input_dict)["cls_logits"], -1)
            input_dict = collate_fn(voting_list)
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            with torch.no_grad():
                pred = F.softmax(self.model(input_dict)["cls_logits"], -1).sum(
                    0, keepdim=True
                )
            pred = pred.max(1)[1].cpu().numpy()
            intersection, union, target = intersection_and_union(
                pred, category, self.cfg.data.num_classes, self.cfg.data.ignore_index
            )
            intersection_meter.update(intersection)
            target_meter.update(target)
            record[data_name] = dict(intersection=intersection, target=target)
            acc = sum(intersection) / (sum(target) + 1e-10)
            m_acc = np.mean(intersection_meter.sum / (target_meter.sum + 1e-10))
            batch_time.update(time.time() - end)
            logger.info(
                "Test: {} [{}/{}] "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {acc:.4f} ({m_acc:.4f}) ".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    batch_time=batch_time,
                    acc=acc,
                    m_acc=m_acc,
                )
            )

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)
            accuracy_class = intersection / (target + 1e-10)
            mAcc = np.mean(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)

            logger.info("Val result: mAcc/allAcc {:.4f}/{:.4f}".format(mAcc, allAcc))
            for i in range(self.cfg.data.num_classes):
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        accuracy=accuracy_class[i],
                    )
                )
            return dict(mAcc=mAcc, allAcc=allAcc)

    @staticmethod
    def collate_fn(batch):
        return batch


@TESTERS.register_module()
class ShapeNetPartSegTester(TesterBase):
    def test(self):
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()

        num_categories = len(self.test_loader.dataset.categories)
        record = {}
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)

        comm.synchronize()
        for idx, data_dict in enumerate(self.test_loader):
            start = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))
            if os.path.isfile(pred_save_path):
                logger.info(
                    "{}/{}: {}, loaded pred and label.".format(
                        idx + 1, len(self.test_loader), data_name
                    )
                )
                pred = np.load(pred_save_path)
                pred = torch.from_numpy(pred).cuda()
                if "origin_segment" in data_dict.keys():
                    segment = data_dict["origin_segment"]
            else:
                pred = torch.zeros((segment.size, self.cfg.data.num_classes)).cuda()
                for i in range(len(fragment_list)):
                    fragment_batch_size = 1
                    s_i, e_i = i * fragment_batch_size, min(
                        (i + 1) * fragment_batch_size, len(fragment_list)
                    )
                    input_dict = collate_fn(fragment_list[s_i:e_i])
                    for key in input_dict.keys():
                        if isinstance(input_dict[key], torch.Tensor):
                            input_dict[key] = input_dict[key].cuda(non_blocking=True)
                    idx_part = input_dict["index"]
                    with torch.no_grad():
                        pred_part = self.model(input_dict)["seg_logits"]  # (n, k)
                        pred_part = F.softmax(pred_part, -1)
                        if self.cfg.empty_cache:
                            torch.cuda.empty_cache()
                        bs = 0
                        for be in input_dict["offset"]:
                            pred[idx_part[bs:be], :] += pred_part[bs:be]
                            bs = be
                    logger.info(
                        "Test: {}/{}-{data_name}, Batch: {batch_idx}/{batch_num}".format(
                            idx + 1,
                            len(self.test_loader),
                            data_name=data_name,
                            batch_idx=i + 1,
                            batch_num=len(fragment_list),
                        )
                    )
                pred = pred.max(1)[1].data
                pred_np = pred.cpu().numpy()
                if "origin_segment" in data_dict.keys():
                    assert "inverse" in data_dict.keys()
                    pred = pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                np.save(pred_save_path, pred_np)

            category_index = fragment_list[0]["cls_token"]
            category = self.test_loader.dataset.categories[category_index]
            parts_idx = self.test_loader.dataset.category2part[category]
            parts_iou = torch.zeros(len(parts_idx), device="cuda")

            segment = torch.from_numpy(segment).cuda()
            for j, part in enumerate(parts_idx):
                if (torch.sum(segment == part) == 0) and (torch.sum(pred == part) == 0):
                    parts_iou[j] = 1.0
                else:
                    i = (segment == part) & (pred == part)
                    u = (segment == part) | (pred == part)
                    parts_iou[j] = torch.sum(i) / (torch.sum(u) + 1e-10)
            parts_iou_mean = parts_iou.mean().item()
            record[data_name] = dict(
                category_index=int(category_index),
                parts_iou_mean=parts_iou_mean,
            )

            batch_time.update(time.time() - start)
            logger.info(
                "Test: {} [{}/{}] "
                "Batch {batch_time.val:.3f} "
                "({batch_time.avg:.3f}) "
                "Mean IoU {iou:.3f}".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    batch_time=batch_time,
                    iou=parts_iou_mean,
                )
            )
        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r

            iou_category = np.zeros(num_categories, dtype=np.float64)
            iou_count = np.zeros(num_categories, dtype=np.float64)
            for _, meters in record.items():
                category_index = meters["category_index"]
                iou_category[category_index] += meters["parts_iou_mean"]
                iou_count[category_index] += 1

            ins_mIoU = iou_category.sum() / (iou_count.sum() + 1e-10)
            iou_per_cat = iou_category / (iou_count + 1e-10)
            cat_mIoU = (
                np.mean(iou_per_cat[iou_count > 0])
                if np.any(iou_count > 0)
                else float("nan")
            )
            logger.info(
                "Val result: ins.mIoU/cat.mIoU {:.4f}/{:.4f}.".format(
                    ins_mIoU, cat_mIoU
                )
            )
            for i in range(num_categories):
                if iou_count[i] == 0:
                    continue
                logger.info(
                    "Class_{idx}-{name} Result: iou_cat/num_sample {iou_cat:.4f}/{iou_count:.4f}".format(
                        idx=i,
                        name=self.test_loader.dataset.categories[i],
                        iou_cat=iou_category[i] / (iou_count[i] + 1e-10),
                        iou_count=int(iou_count[i]),
                    )
                )
        logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return batch


@TESTERS.register_module()
class PartNetEPartSegTester(TesterBase):
    def test(self):
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()

        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)

        record = {}
        num_parts_total = sum(self.test_loader.dataset.num_parts)
        local_total_iou_parts = np.zeros(num_parts_total, dtype=np.float64)
        local_total_iou_count = np.zeros(num_parts_total, dtype=np.float64)

        comm.synchronize()
        for idx, data_dict in enumerate(self.test_loader):
            start = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))
            cls_token = fragment_list[0]["cls_token"]
            category = self.test_loader.dataset.categories[cls_token]
            parts_idx = self.test_loader.dataset.category2part[category]
            if os.path.isfile(pred_save_path):
                logger.info(
                    "{}/{}: {}, loaded pred and label.".format(
                        idx + 1, len(self.test_loader), data_name
                    )
                )
                pred = np.load(pred_save_path)
                pred = torch.from_numpy(pred).cuda()
                if "origin_segment" in data_dict.keys():
                    segment = data_dict["origin_segment"]
            else:
                pred = torch.zeros((segment.size, self.cfg.data.num_classes)).cuda()
                for i in range(len(fragment_list)):
                    fragment_batch_size = 1
                    s_i, e_i = i * fragment_batch_size, min(
                        (i + 1) * fragment_batch_size, len(fragment_list)
                    )
                    input_dict = collate_fn(fragment_list[s_i:e_i])
                    for key in input_dict.keys():
                        if isinstance(input_dict[key], torch.Tensor):
                            input_dict[key] = input_dict[key].cuda(non_blocking=True)
                    idx_part = input_dict["index"]
                    with torch.no_grad():
                        pred_part = self.model(input_dict)["seg_logits"]  # (n, k)
                        pred_part = F.softmax(pred_part, -1)
                        if self.cfg.empty_cache:
                            torch.cuda.empty_cache()
                        bs = 0
                        for be in input_dict["offset"]:
                            pred[idx_part[bs:be], :] += pred_part[bs:be]
                            bs = be
                    logger.info(
                        "Test: {}/{}-{data_name}, Batch: {batch_idx}/{batch_num}".format(
                            idx + 1,
                            len(self.test_loader),
                            data_name=data_name,
                            batch_idx=i + 1,
                            batch_num=len(fragment_list),
                        )
                    )
                pred = pred.max(1)[1].data
                pred_np = pred.cpu().numpy()
                if "origin_segment" in data_dict.keys():
                    assert "inverse" in data_dict.keys()
                    pred = pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                np.save(pred_save_path, pred_np)

            segment = torch.from_numpy(segment).cuda()
            sample_part_record = {}
            for k, part_id in enumerate(parts_idx):
                if k == 0:
                    continue
                if (segment == part_id).sum() == 0:
                    continue
                if (torch.sum(segment == part_id) == 0) and (
                    torch.sum(pred == part_id) == 0
                ):
                    continue
                else:
                    intersection = torch.sum((segment == part_id) & (pred == part_id))
                    union = torch.sum((segment == part_id) | (pred == part_id))
                    part_idx = int(
                        k + self.test_loader.dataset.num_part_offset[cls_token]
                    )
                    sample_part_record[part_idx] = float(
                        (intersection / (union + 1e-10)).item()
                    )
            record[data_name] = dict(part_iou=sample_part_record)
            for part_idx, part_iou in sample_part_record.items():
                local_total_iou_parts[int(part_idx)] += part_iou
                local_total_iou_count[int(part_idx)] += 1

            current_iou_count = local_total_iou_count[local_total_iou_count > 0]
            current_iou_parts = local_total_iou_parts[local_total_iou_count > 0]
            current_iou = current_iou_parts / current_iou_count
            current_iou_mean = (
                current_iou.mean() if current_iou.shape[0] > 0 else float("nan")
            )
            batch_time.update(time.time() - start)
            logger.info(
                "Test: {} [{}/{}] "
                "Batch {batch_time.val:.3f} "
                "({batch_time.avg:.3f}) "
                "Mean IoU {iou:.3f}".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    batch_time=batch_time,
                    iou=current_iou_mean,
                )
            )
        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r

            total_iou_parts = np.zeros(num_parts_total, dtype=np.float64)
            total_iou_count = np.zeros(num_parts_total, dtype=np.float64)
            for _, meters in record.items():
                for part_idx, part_iou in meters["part_iou"].items():
                    total_iou_parts[int(part_idx)] += part_iou
                    total_iou_count[int(part_idx)] += 1

            current_iou_count = total_iou_count[total_iou_count > 0]
            current_iou_parts = total_iou_parts[total_iou_count > 0]
            # part-wise mIoU: average of all sample mIoUs
            part_mIoU = (
                (current_iou_parts / (current_iou_count + 1e-10)).mean()
                if current_iou_count.shape[0] > 0
                else float("nan")
            )
            logger.info("Val result: part mIoU {:.4f}.".format(part_mIoU))
            for i in range(sum(self.test_loader.dataset.num_parts)):
                part_name = self.test_loader.dataset.parts[i]
                if total_iou_count[i] == 0:
                    continue
                logger.info(
                    "Class_{idx}-{name} Result: iou_part/num_sample {iou_part:.4f}/{iou_count:.4f}".format(
                        idx=i,
                        name=part_name,
                        iou_part=total_iou_parts[i] / (total_iou_count[i] + 1e-10),
                        iou_count=int(total_iou_count[i]),
                    )
                )
        logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    @staticmethod
    def collate_fn(batch):
        return batch


@TESTERS.register_module()
class InsSegTester(TesterBase):
    def __init__(
        self,
        segment_ignore_index,
        instance_ignore_index,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.segment_ignore_index = segment_ignore_index
        self.instance_ignore_index = instance_ignore_index
        self.valid_class_names = [
            self.cfg.data.names[i]
            for i in range(self.cfg.data.num_classes)
            if i not in self.segment_ignore_index
        ]
        self.overlaps = np.append(np.arange(0.5, 0.95, 0.05), 0.25)
        self.min_region_sizes = 100
        self.distance_threshes = float("inf")
        self.distance_confs = -float("inf")

    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()

        self.model.eval()
        scenes = {}

        for idx, data_dict in enumerate(self.test_loader):
            start = time.time()
            data_name = data_dict.pop("name")
            for key in data_dict.keys():
                if isinstance(data_dict[key], torch.Tensor):
                    data_dict[key] = data_dict[key].cuda(non_blocking=True)
            with torch.no_grad():
                output_dict = self.model(data_dict)
                segment = data_dict["segment"]
                instance = data_dict["instance"]

                if "origin_coord" in data_dict.keys():
                    reverse, _ = pointops.knn_query(
                        1,
                        data_dict["coord"].float(),
                        data_dict["offset"].int(),
                        data_dict["origin_coord"].float(),
                        data_dict["origin_offset"].int(),
                    )
                    reverse = reverse.cpu().flatten().long()
                    output_dict["pred_masks"] = output_dict["pred_masks"][:, reverse]
                    segment = data_dict["origin_segment"]
                    instance = data_dict["origin_instance"]

                gt_instances, pred_instance = self.associate_instances(
                    output_dict, segment, instance
                )

            scenes[data_name] = dict(gt=gt_instances, pred=pred_instance)
            batch_time.update(time.time() - start)
            logger.info(
                "Test: {} [{}/{}] "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) ".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    batch_time=batch_time,
                )
            )
            if self.cfg.data.test.type == "ScanNetPPDataset":
                self.write_scannetpp_results(
                    output_dict["pred_scores"],
                    output_dict["pred_masks"],
                    output_dict["pred_classes"],
                    data_name,
                )

        comm.synchronize()
        scenes_sync = comm.gather(scenes, dst=0)

        if comm.is_main_process():
            scenes = {}
            for _ in range(len(scenes_sync)):
                r = scenes_sync.pop()
                scenes.update(r)
                del r
            scenes = list(scenes.values())
            ap_scores = self.evaluate_matches(scenes)
            all_ap = ap_scores["all_ap"]
            all_ap_50 = ap_scores["all_ap_50%"]
            all_ap_25 = ap_scores["all_ap_25%"]
            logger.info(
                "Val result: mAP/AP50/AP25 {:.4f}/{:.4f}/{:.4f}.".format(
                    all_ap, all_ap_50, all_ap_25
                )
            )
            for i, label_name in enumerate(self.valid_class_names):
                ap = ap_scores["classes"][label_name]["ap"]
                ap_50 = ap_scores["classes"][label_name]["ap50%"]
                ap_25 = ap_scores["classes"][label_name]["ap25%"]
                logger.info(
                    "Class_{idx}-{name} Result: AP/AP50/AP25 {AP:.4f}/{AP50:.4f}/{AP25:.4f}".format(
                        idx=i, name=label_name, AP=ap, AP50=ap_50, AP25=ap_25
                    )
                )
            logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    def write_scannetpp_results(
        self,
        pred_scores,
        pred_masks,
        pred_classes,
        data_name,
    ):
        pred_scores[pred_scores < 0] = 0
        pred_scores[pred_scores >= 0] = 1

        save_dir = os.path.join(self.cfg.save_path, "result", "submit")
        mask_dir = os.path.join(save_dir, "predicted_masks")
        make_dirs(mask_dir)

        result_path = os.path.join(save_dir, f"{data_name}.txt")
        result_file = open(result_path, "w")
        for i, (score, mask, cls) in enumerate(
            zip(
                pred_scores.cpu().numpy(),
                pred_masks.cpu().numpy(),
                pred_classes.cpu().numpy(),
            )
        ):
            mask = mask.astype(np.uint8)
            length = mask.shape[0]
            mask = np.concatenate([[0], mask, [0]])
            runs = np.where(mask[1:] != mask[:-1])[0] + 1
            runs[1::2] -= runs[::2]
            counts = " ".join(str(x) for x in runs)
            rle = dict(length=length, counts=counts)

            mask_path = os.path.join(mask_dir, f"{data_name}_{i:03d}.json")
            relative_path = os.path.join("predicted_masks", f"{data_name}_{i:03d}.json")
            with open(mask_path, "w") as mask_file:
                json.dump(rle, mask_file, indent=2)
            result_file.write(f"{relative_path} {cls} {score:.3f}\n")
        result_file.close()

    def associate_instances(self, pred, segment, instance):
        segment = segment.cpu().numpy()
        instance = instance.cpu().numpy()
        void_mask = np.in1d(segment, self.segment_ignore_index)

        assert (
            pred["pred_classes"].shape[0]
            == pred["pred_scores"].shape[0]
            == pred["pred_masks"].shape[0]
        )
        assert pred["pred_masks"].shape[1] == segment.shape[0] == instance.shape[0]
        # get gt instances
        gt_instances = dict()
        for i in range(self.cfg.data.num_classes):
            if i not in self.segment_ignore_index:
                gt_instances[self.cfg.data.names[i]] = []
        instance_ids, idx, counts = np.unique(
            instance, return_index=True, return_counts=True
        )
        segment_ids = segment[idx]
        for i in range(len(instance_ids)):
            if instance_ids[i] == self.instance_ignore_index:
                continue
            if segment_ids[i] in self.segment_ignore_index:
                continue
            gt_inst = dict()
            gt_inst["instance_id"] = instance_ids[i]
            gt_inst["segment_id"] = segment_ids[i]
            gt_inst["dist_conf"] = 0.0
            gt_inst["med_dist"] = -1.0
            gt_inst["vert_count"] = counts[i]
            gt_inst["matched_pred"] = []
            gt_instances[self.cfg.data.names[segment_ids[i]]].append(gt_inst)

        # get pred instances and associate with gt
        pred_instances = dict()
        for i in range(self.cfg.data.num_classes):
            if i not in self.segment_ignore_index:
                pred_instances[self.cfg.data.names[i]] = []
        instance_id = 0
        for i in range(len(pred["pred_classes"])):
            if pred["pred_classes"][i] in self.segment_ignore_index:
                continue
            pred_inst = dict()
            pred_inst["uuid"] = uuid4()
            pred_inst["instance_id"] = instance_id
            pred_inst["segment_id"] = pred["pred_classes"][i]
            pred_inst["confidence"] = pred["pred_scores"][i]
            pred_inst["mask"] = np.not_equal(pred["pred_masks"][i], 0)
            pred_inst["vert_count"] = np.count_nonzero(pred_inst["mask"])
            pred_inst["void_intersection"] = np.count_nonzero(
                np.logical_and(void_mask, pred_inst["mask"])
            )
            if pred_inst["vert_count"] < self.min_region_sizes:
                continue  # skip if empty
            segment_name = self.cfg.data.names[pred_inst["segment_id"]]
            matched_gt = []
            for gt_idx, gt_inst in enumerate(gt_instances[segment_name]):
                intersection = np.count_nonzero(
                    np.logical_and(
                        instance == gt_inst["instance_id"], pred_inst["mask"]
                    )
                )
                if intersection > 0:
                    gt_inst_ = gt_inst.copy()
                    pred_inst_ = pred_inst.copy()
                    gt_inst_["intersection"] = intersection
                    pred_inst_["intersection"] = intersection
                    matched_gt.append(gt_inst_)
                    gt_inst["matched_pred"].append(pred_inst_)
            pred_inst["matched_gt"] = matched_gt
            pred_instances[segment_name].append(pred_inst)
            instance_id += 1
        return gt_instances, pred_instances

    def evaluate_matches(self, scenes):
        overlaps = self.overlaps
        min_region_sizes = [self.min_region_sizes]
        dist_threshes = [self.distance_threshes]
        dist_confs = [self.distance_confs]

        # results: class x overlap
        ap_table = np.zeros(
            (len(dist_threshes), len(self.valid_class_names), len(overlaps)), float
        )
        for di, (min_region_size, distance_thresh, distance_conf) in enumerate(
            zip(min_region_sizes, dist_threshes, dist_confs)
        ):
            for oi, overlap_th in enumerate(overlaps):
                pred_visited = {}
                for scene in scenes:
                    for _ in scene["pred"]:
                        for label_name in self.valid_class_names:
                            for p in scene["pred"][label_name]:
                                if "uuid" in p:
                                    pred_visited[p["uuid"]] = False
                for li, label_name in enumerate(self.valid_class_names):
                    y_true = np.empty(0)
                    y_score = np.empty(0)
                    hard_false_negatives = 0
                    has_gt = False
                    has_pred = False
                    for scene in scenes:
                        pred_instances = scene["pred"][label_name]
                        gt_instances = scene["gt"][label_name]
                        # filter groups in ground truth
                        gt_instances = [
                            gt
                            for gt in gt_instances
                            if gt["vert_count"] >= min_region_size
                            and gt["med_dist"] <= distance_thresh
                            and gt["dist_conf"] >= distance_conf
                        ]
                        if gt_instances:
                            has_gt = True
                        if pred_instances:
                            has_pred = True

                        cur_true = np.ones(len(gt_instances))
                        cur_score = np.ones(len(gt_instances)) * (-float("inf"))
                        cur_match = np.zeros(len(gt_instances), dtype=bool)
                        # collect matches
                        for gti, gt in enumerate(gt_instances):
                            found_match = False
                            for pred in gt["matched_pred"]:
                                # greedy assignments
                                if pred_visited[pred["uuid"]]:
                                    continue
                                overlap = float(pred["intersection"]) / (
                                    gt["vert_count"]
                                    + pred["vert_count"]
                                    - pred["intersection"]
                                )
                                if overlap > overlap_th:
                                    confidence = pred["confidence"]
                                    # if already have a prediction for this gt,
                                    # the prediction with the lower score is automatically a false positive
                                    if cur_match[gti]:
                                        max_score = max(cur_score[gti], confidence)
                                        min_score = min(cur_score[gti], confidence)
                                        cur_score[gti] = max_score
                                        # append false positive
                                        cur_true = np.append(cur_true, 0)
                                        cur_score = np.append(cur_score, min_score)
                                        cur_match = np.append(cur_match, True)
                                    # otherwise set score
                                    else:
                                        found_match = True
                                        cur_match[gti] = True
                                        cur_score[gti] = confidence
                                        pred_visited[pred["uuid"]] = True
                            if not found_match:
                                hard_false_negatives += 1
                        # remove non-matched ground truth instances
                        cur_true = cur_true[cur_match]
                        cur_score = cur_score[cur_match]

                        # collect non-matched predictions as false positive
                        for pred in pred_instances:
                            found_gt = False
                            for gt in pred["matched_gt"]:
                                overlap = float(gt["intersection"]) / (
                                    gt["vert_count"]
                                    + pred["vert_count"]
                                    - gt["intersection"]
                                )
                                if overlap > overlap_th:
                                    found_gt = True
                                    break
                            if not found_gt:
                                num_ignore = pred["void_intersection"]
                                for gt in pred["matched_gt"]:
                                    if gt["segment_id"] in self.segment_ignore_index:
                                        num_ignore += gt["intersection"]
                                    # small ground truth instances
                                    if (
                                        gt["vert_count"] < min_region_size
                                        or gt["med_dist"] > distance_thresh
                                        or gt["dist_conf"] < distance_conf
                                    ):
                                        num_ignore += gt["intersection"]
                                proportion_ignore = (
                                    float(num_ignore) / pred["vert_count"]
                                )
                                # if not ignored append false positive
                                if proportion_ignore <= overlap_th:
                                    cur_true = np.append(cur_true, 0)
                                    confidence = pred["confidence"]
                                    cur_score = np.append(cur_score, confidence)

                        # append to overall results
                        y_true = np.append(y_true, cur_true)
                        y_score = np.append(y_score, cur_score)

                    # compute average precision
                    if has_gt and has_pred:
                        # compute precision recall curve first

                        # sorting and cumsum
                        score_arg_sort = np.argsort(y_score)
                        y_score_sorted = y_score[score_arg_sort]
                        y_true_sorted = y_true[score_arg_sort]
                        y_true_sorted_cumsum = np.cumsum(y_true_sorted)

                        # unique thresholds
                        thresholds, unique_indices = np.unique(
                            y_score_sorted, return_index=True
                        )
                        num_prec_recall = len(unique_indices) + 1

                        # prepare precision recall
                        num_examples = len(y_score_sorted)
                        # https://github.com/ScanNet/ScanNet/pull/26
                        # all predictions are non-matched but also all of them are ignored and not counted as FP
                        # y_true_sorted_cumsum is empty
                        # num_true_examples = y_true_sorted_cumsum[-1]
                        num_true_examples = (
                            y_true_sorted_cumsum[-1]
                            if len(y_true_sorted_cumsum) > 0
                            else 0
                        )
                        precision = np.zeros(num_prec_recall)
                        recall = np.zeros(num_prec_recall)

                        # deal with the first point
                        y_true_sorted_cumsum = np.append(y_true_sorted_cumsum, 0)
                        # deal with remaining
                        for idx_res, idx_scores in enumerate(unique_indices):
                            cumsum = y_true_sorted_cumsum[idx_scores - 1]
                            tp = num_true_examples - cumsum
                            fp = num_examples - idx_scores - tp
                            fn = cumsum + hard_false_negatives
                            p = float(tp) / (tp + fp)
                            r = float(tp) / (tp + fn)
                            precision[idx_res] = p
                            recall[idx_res] = r

                        # first point in curve is artificial
                        precision[-1] = 1.0
                        recall[-1] = 0.0

                        # compute average of precision-recall curve
                        recall_for_conv = np.copy(recall)
                        recall_for_conv = np.append(recall_for_conv[0], recall_for_conv)
                        recall_for_conv = np.append(recall_for_conv, 0.0)

                        stepWidths = np.convolve(
                            recall_for_conv, [-0.5, 0, 0.5], "valid"
                        )
                        # integrate is now simply a dot product
                        ap_current = np.dot(precision, stepWidths)

                    elif has_gt:
                        ap_current = 0.0
                    else:
                        ap_current = float("nan")
                    ap_table[di, li, oi] = ap_current
        d_inf = 0
        o50 = np.where(np.isclose(self.overlaps, 0.5))
        o25 = np.where(np.isclose(self.overlaps, 0.25))
        oAllBut25 = np.where(np.logical_not(np.isclose(self.overlaps, 0.25)))
        ap_scores = dict()
        ap_scores["all_ap"] = np.nanmean(ap_table[d_inf, :, oAllBut25])
        ap_scores["all_ap_50%"] = np.nanmean(ap_table[d_inf, :, o50])
        ap_scores["all_ap_25%"] = np.nanmean(ap_table[d_inf, :, o25])
        ap_scores["classes"] = {}
        for li, label_name in enumerate(self.valid_class_names):
            ap_scores["classes"][label_name] = {}
            ap_scores["classes"][label_name]["ap"] = np.average(
                ap_table[d_inf, li, oAllBut25]
            )
            ap_scores["classes"][label_name]["ap50%"] = np.average(
                ap_table[d_inf, li, o50]
            )
            ap_scores["classes"][label_name]["ap25%"] = np.average(
                ap_table[d_inf, li, o25]
            )
        return ap_scores

    @staticmethod
    def collate_fn(batch):
        # Restrict to bs 1
        return batch[0]


@TESTERS.register_module()
class SemSegTTTKDTester(TesterBase):
    def _build_scaler(self):
        if version.parse(torch.__version__) >= version.parse("2.4"):
            grad_scaler = partial(torch.amp.GradScaler, device="cuda")
        else:
            grad_scaler = torch.cuda.amp.GradScaler
        return grad_scaler() if self.cfg.enable_amp else None

    def _set_ttt_trainable(self):
        requires_grad = {}
        for name, param in self.model.named_parameters():
            requires_grad[name] = param.requires_grad
            param.requires_grad = ".backbone." in name or name.startswith("backbone.")
        return requires_grad

    def _restore_trainable(self, requires_grad):
        for name, param in self.model.named_parameters():
            if name in requires_grad:
                param.requires_grad = requires_grad[name]

    @staticmethod
    def _freeze_bn_stats(module):
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()

    def _to_cuda(self, data_dict):
        for key in data_dict.keys():
            if isinstance(data_dict[key], torch.Tensor):
                data_dict[key] = data_dict[key].cuda(non_blocking=True)
        return data_dict

    def _report_reliability(self, scene_dict, data_name, logger):
        model = self.model.module if hasattr(self.model, "module") else self.model
        if not hasattr(model, "measure_2d_reliability"):
            logger.warning(
                "TTT reliability diagnostics are unavailable for model %s.",
                type(model).__name__,
            )
            return

        sample_points = getattr(self.cfg, "ttt_reliability_sample_points", 16384)
        hist_bins = getattr(self.cfg, "ttt_reliability_hist_bins", 10)
        stats = model.measure_2d_reliability(
            scene_dict,
            sample_points=sample_points,
            hist_bins=hist_bins,
        )
        if stats is None:
            logger.warning(
                "TTT reliability [%s]: no valid image features/correspondences.",
                data_name,
            )
            return

        logger.info(
            "TTT reliability [%s]: sampled=%d, n_visible_img "
            "mean/min/max=%.3f/%d/%d, n_visible=0/1/2+=%d/%d/%d",
            data_name,
            stats["sampled_points"],
            stats["visible_mean"],
            stats["visible_min"],
            stats["visible_max"],
            stats["zero_visible"],
            stats["single_visible"],
            stats["multi_visible"],
        )
        logger.info(
            "TTT reliability [%s, n_visible_img>=2]: mean/min/max=%.4f/%.4f/%.4f",
            data_name,
            stats["reliability_mean"],
            stats["reliability_min"],
            stats["reliability_max"],
        )
        bin_width = 1.0 / stats["hist_bins"]
        histogram = " ".join(
            "[{:.1f},{:.1f}{}:{}".format(
                i * bin_width,
                (i + 1) * bin_width,
                "]" if i == stats["hist_bins"] - 1 else ")",
                count,
            )
            for i, count in enumerate(stats["histogram"])
        )
        logger.info("TTT reliability histogram [%s]: %s", data_name, histogram)

    def _inference_fragment(self, fragment_list, n_points):
        pred = torch.zeros((n_points, self.cfg.data.num_pred_classes)).cuda()
        self.model.eval()
        for i in tqdm(range(len(fragment_list))):
            input_dict = collate_fn(fragment_list[i : i + 1])
            input_dict = self._to_cuda(input_dict)
            idx_part = input_dict["index"]
            with torch.no_grad():
                output_dict = self.model(input_dict)
                pred_part = F.softmax(output_dict["seg_logits"], -1)
                if self.cfg.empty_cache:
                    torch.cuda.empty_cache()
                bs = 0
                for be in input_dict["offset"]:
                    pred[idx_part[bs:be], :] += pred_part[bs:be]
                    bs = be
        return pred

    @staticmethod
    def collate_fn(batch):
        return batch

    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start TTT-KD Evaluation >>>>>>>>>>>>>>>>")

        if not hasattr(self.cfg.data, "num_pred_classes"):
            self.cfg.data.num_pred_classes = self.cfg.data.num_classes

        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        record = {}

        requires_grad = self._set_ttt_trainable()
        ttt_model = self.model.module if hasattr(self.model, "module") else self.model
        ttt_model.ttt_reliability_enable = getattr(
            self.cfg, "ttt_reliability_enable", False
        )
        ttt_model.ttt_reliability_diagnostics = getattr(
            self.cfg, "ttt_reliability_diagnostics", False
        )
        ttt_model.ttt_reliability_sample_points = getattr(
            self.cfg, "ttt_reliability_sample_points", 16384
        )
        ttt_model.ttt_reliability_multi_view_only = getattr(
            self.cfg, "ttt_reliability_multi_view_only", False
        )
        ttt_heldout_scenes = getattr(self.cfg, "ttt_heldout_scenes", 0)
        optimizer_cfg = (
            self.cfg.ttt_optimizer if hasattr(self.cfg, "ttt_optimizer") else self.cfg.optimizer
        )
        param_dicts = (
            self.cfg.ttt_param_dicts
            if hasattr(self.cfg, "ttt_param_dicts")
            else self.cfg.param_dicts
        )
        self.optimizer = build_optimizer(optimizer_cfg, self.model, param_dicts)
        self.scaler = self._build_scaler()
        model_initial_state = copy.deepcopy(self.model.state_dict())
        optimizer_initial_state = copy.deepcopy(self.optimizer.state_dict())
        scaler_initial_state = (
            copy.deepcopy(self.scaler.state_dict()) if self.scaler is not None else None
        )

        if version.parse(torch.__version__) >= version.parse("2.4"):
            auto_cast = partial(torch.amp.autocast, device_type="cuda")
        else:
            auto_cast = torch.cuda.amp.autocast

        for idx, data_dict in enumerate(self.test_loader):
            end = time.time()
            data_dict = data_dict[0]
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))

            if os.path.isfile(pred_save_path):
                logger.info(
                    "{}/{}: {}, loaded pred and label.".format(
                        idx + 1, len(self.test_loader), data_name
                    )
                )
                pred = np.load(pred_save_path)
                if "origin_segment" in data_dict.keys():
                    segment = data_dict["origin_segment"]
            else:
                assert "scene_dict_list" in data_dict or "scene_dict" in data_dict, (
                    "SemSegTTTKDTester requires scene_dict_list or scene_dict"
                )
                if "scene_dict_list" in data_dict:
                    scene_dicts = data_dict.pop("scene_dict_list")
                else:
                    scene_dicts = [data_dict.pop("scene_dict")]

                # The 2D features are identical across crops. Upload them once
                # and share the CUDA tensor to avoid multiplying GPU memory by
                # the number of K-means crops.
                shared_feature2d = None
                for scene_idx, scene_dict in enumerate(scene_dicts):
                    if scene_idx == 0:
                        scene_dicts[scene_idx] = self._to_cuda(scene_dict)
                        shared_feature2d = scene_dicts[scene_idx].get(
                            "feature2d", None
                        )
                    else:
                        scene_dict.pop("feature2d", None)
                        scene_dicts[scene_idx] = self._to_cuda(scene_dict)
                        if shared_feature2d is not None:
                            scene_dicts[scene_idx]["feature2d"] = shared_feature2d

                logger.info(
                    "TTT-KD [%s]: adapting on %d scene view(s) with %d total steps.",
                    data_name,
                    len(scene_dicts),
                    self.cfg.TTT_step,
                )

                if (
                    getattr(self.cfg, "ttt_reliability_enable", False)
                    and getattr(self.cfg, "ttt_reliability_diagnostics", False)
                ):
                    for scene_idx, scene_dict in enumerate(scene_dicts):
                        self._report_reliability(
                            scene_dict, f"{data_name}/view-{scene_idx}", logger
                        )

                self.model.eval()
                self.model.apply(self._freeze_bn_stats)
                ttt_model.last_reliability_kd_stats = None
                heldout_scenes = min(ttt_heldout_scenes, max(len(scene_dicts) - 1, 0))
                i = n_updates = 0
                while n_updates < self.cfg.TTT_step:
                    scene_idx = i % len(scene_dicts)
                    i += 1
                    scene_dict = scene_dicts[scene_idx]
                    is_heldout = scene_idx >= len(scene_dicts) - heldout_scenes
                    with auto_cast(
                        enabled=self.cfg.enable_amp, dtype=AMP_DTYPE[self.cfg.amp_dtype]
                    ), torch.set_grad_enabled(not is_heldout):
                        output_dict = self.model(
                            scene_dict,
                            mode="ttt",
                            alternate_segment=self.convert_segment(scene_dict["segment"]),
                        )
                        loss = output_dict["kd_loss"]
                    step_pred = self.convert_model_prediction(
                        output_dict["seg_logits"].argmax(dim=-1)
                    )
                    intersection, union, _ = intersection_and_union_gpu(
                        step_pred,
                        scene_dict["segment"],
                        self.n_target_classes,
                        self.cfg.data.ignore_index,
                    )
                    valid = union > 0
                    step_miou = (
                        self.mean_over_classes(intersection / (union + 1e-10))
                        if self.prediction_mapping is not None
                        else (intersection[valid] / union[valid]).mean()
                    )
                    if is_heldout:
                        logger.info(
                            f"TTT step {n_updates}: heldout_kd_loss = {loss.item():.4f}, "
                            f"heldout_seg_loss = {output_dict['seg_loss'].item():.4f}, "
                            f"heldout_mIoU = {step_miou.item():.4f}"
                        )
                        continue

                    if (
                        n_updates == 0
                        and getattr(self.cfg, "ttt_reliability_enable", False)
                        and ttt_model.last_reliability_kd_stats is not None
                    ):
                        stats = ttt_model.last_reliability_kd_stats
                        logger.info(
                            "TTT KD sampling [%s]: points=%d, pairs=%d, "
                            "n_visible_img mean/min/max=%.3f/%d/%d, "
                            "reliability_mean=%.4f",
                            data_name,
                            stats["selected_points"],
                            stats["selected_pairs"],
                            stats["visible_mean"].item(),
                            int(stats["visible_min"].item()),
                            int(stats["visible_max"].item()),
                            stats["reliability_mean"].item(),
                        )
                    
                    logger.info(
                        f"TTT step {n_updates + 1}: kd_loss = {loss.item():.4f}, "
                        f"seg_loss = {output_dict['seg_loss'].item():.4f}, "
                        f"mIoU = {step_miou.item():.4f}"
                    )

                    self.optimizer.zero_grad()
                    if self.cfg.enable_amp:
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        if self.cfg.clip_grad is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.cfg.clip_grad
                            )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        loss.backward()
                        if self.cfg.clip_grad is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.cfg.clip_grad
                            )
                        self.optimizer.step()
                    n_updates += 1

                    if self.cfg.empty_cache:
                        torch.cuda.empty_cache()

                pred_tensor = self._inference_fragment(fragment_list, segment.size)
                pred = pred_tensor.max(1)[1].data.cpu().numpy()
                if "origin_segment" in data_dict.keys():
                    assert "inverse" in data_dict.keys()
                    pred = pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                np.save(pred_save_path, pred)

                self.optimizer.load_state_dict(optimizer_initial_state)
                if self.scaler is not None and scaler_initial_state is not None:
                    self.scaler.load_state_dict(scaler_initial_state)
                self.model.load_state_dict(model_initial_state)

            intersection, union, target = intersection_and_union(
                self.convert_model_prediction(pred),
                segment,
                self.n_target_classes,
                self.cfg.data.ignore_index,
            )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)
            record[data_name] = dict(
                intersection=intersection, union=union, target=target
            )

            mask = union != 0
            iou_class = intersection / (union + 1e-10)
            iou = (
                self.mean_over_classes(iou_class)
                if self.prediction_mapping is not None
                else np.mean(iou_class[mask])
            )
            acc = sum(intersection) / (sum(target) + 1e-10)
            m_iou = self.mean_over_classes(intersection_meter.sum / (union_meter.sum + 1e-10))
            m_acc = self.mean_over_classes(intersection_meter.sum / (target_meter.sum + 1e-10))

            batch_time.update(time.time() - end)
            logger.info(
                "TTT-KD: {} [{}/{}]-{} "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {acc:.4f} ({m_acc:.4f}) "
                "mIoU {iou:.4f} ({m_iou:.4f})".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    segment.size,
                    batch_time=batch_time,
                    acc=acc,
                    m_acc=m_acc,
                    iou=iou,
                    m_iou=m_iou,
                )
            )

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)
        self._restore_trainable(requires_grad)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            union = np.sum([meters["union"] for _, meters in record.items()], axis=0)
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)
            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)
            mIoU = self.mean_over_classes(iou_class)
            mAcc = self.mean_over_classes(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)
            logger.info(
                "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                    mIoU, mAcc, allAcc
                )
            )
            for i in self.eval_class_ids:
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        iou=iou_class[i],
                        accuracy=accuracy_class[i],
                    )
                )
            logger.info("<<<<<<<<<<<<<<<<< End TTT-KD Evaluation <<<<<<<<<<<<<<<<<")
    """Optimistic TTT-KD that independently adapts to every test fragment."""

    def _adapt_fragment(
        self,
        input_dict,
        model_initial_state,
        optimizer_initial_state,
        scaler_initial_state,
        auto_cast,
    ):
        self.model.load_state_dict(model_initial_state)
        self.optimizer.load_state_dict(optimizer_initial_state)
        if self.scaler is not None and scaler_initial_state is not None:
            self.scaler.load_state_dict(scaler_initial_state)

        self.model.eval()
        self.model.apply(self._freeze_bn_stats)
        alternate_segment = (
            self.convert_segment(input_dict["segment"])
            if "segment" in input_dict else None
        )
        last_loss = None
        for _ in range(self.cfg.TTT_step):
            with auto_cast(
                enabled=self.cfg.enable_amp, dtype=AMP_DTYPE[self.cfg.amp_dtype]
            ):
                output_dict = self.model(
                    input_dict, mode="ttt", alternate_segment=alternate_segment
                )
                loss = output_dict["kd_loss"]

            self.optimizer.zero_grad()
            if self.cfg.enable_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                if self.cfg.clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.clip_grad
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.cfg.clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.clip_grad
                    )
                self.optimizer.step()
            last_loss = loss.detach()

        with torch.no_grad():
            output_dict = self.model(input_dict, alternate_segment=alternate_segment)
            pred_part = output_dict["seg_logits"]
            if not getattr(self.cfg, "ttt_fragment_accumulate_logits", True):
                pred_part = F.softmax(pred_part, -1)
        return pred_part, last_loss

    @torch.no_grad()
    def _reset_fragment_state(
        self,
        model_initial_state,
        optimizer_initial_state,
        scaler_initial_state,
    ):
        self.model.load_state_dict(model_initial_state)
        self.optimizer.load_state_dict(optimizer_initial_state)
        if self.scaler is not None and scaler_initial_state is not None:
            self.scaler.load_state_dict(scaler_initial_state)

    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(
            ">>>>>>>>>>>>>>>> Start Per-Fragment TTT-KD Evaluation >>>>>>>>>>>>>>>>"
        )

        if not hasattr(self.cfg.data, "num_pred_classes"):
            self.cfg.data.num_pred_classes = self.cfg.data.num_classes

        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        record = {}

        requires_grad = self._set_ttt_trainable()
        optimizer_cfg = (
            self.cfg.ttt_optimizer
            if hasattr(self.cfg, "ttt_optimizer")
            else self.cfg.optimizer
        )
        param_dicts = (
            self.cfg.ttt_param_dicts
            if hasattr(self.cfg, "ttt_param_dicts")
            else self.cfg.param_dicts
        )
        self.optimizer = build_optimizer(optimizer_cfg, self.model, param_dicts)
        self.scaler = self._build_scaler()
        model_initial_state = copy.deepcopy(self.model.state_dict())
        optimizer_initial_state = copy.deepcopy(self.optimizer.state_dict())
        scaler_initial_state = (
            copy.deepcopy(self.scaler.state_dict()) if self.scaler is not None else None
        )

        if version.parse(torch.__version__) >= version.parse("2.4"):
            auto_cast = partial(torch.amp.autocast, device_type="cuda")
        else:
            auto_cast = torch.cuda.amp.autocast

        for idx, data_dict in enumerate(self.test_loader):
            end = time.time()
            data_dict = data_dict[0]
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            pred_save_path = os.path.join(save_path, f"{data_name}_pred.npy")

            if os.path.isfile(pred_save_path):
                logger.info(
                    "%d/%d: %s, loaded pred and label.",
                    idx + 1,
                    len(self.test_loader),
                    data_name,
                )
                pred = np.load(pred_save_path)
                if "origin_segment" in data_dict:
                    segment = data_dict["origin_segment"]
            else:
                pred_tensor = torch.zeros(
                    (segment.size, self.cfg.data.num_pred_classes), device="cuda"
                )
                logger.info(
                    "Per-fragment TTT-KD [%s]: %d fragment(s), %d steps each.",
                    data_name,
                    len(fragment_list),
                    self.cfg.TTT_step,
                )

                for fragment_idx in tqdm(range(len(fragment_list))):
                    input_dict = collate_fn(fragment_list[fragment_idx : fragment_idx + 1])
                    input_dict = self._to_cuda(input_dict)
                    idx_part = input_dict["index"]
                    pred_part, last_loss = self._adapt_fragment(
                        input_dict,
                        model_initial_state,
                        optimizer_initial_state,
                        scaler_initial_state,
                        auto_cast,
                    )

                    batch_start = 0
                    for batch_end in input_dict["offset"]:
                        pred_tensor[idx_part[batch_start:batch_end]] += pred_part[
                            batch_start:batch_end
                        ]
                        batch_start = batch_end

                    logger.info(
                        "Per-fragment TTT-KD [%s, %d/%d]: final kd_loss=%.4f",
                        data_name,
                        fragment_idx + 1,
                        len(fragment_list),
                        float(last_loss) if last_loss is not None else float("nan"),
                    )
                    del input_dict, pred_part
                    if self.cfg.empty_cache:
                        torch.cuda.empty_cache()

                self._reset_fragment_state(
                    model_initial_state,
                    optimizer_initial_state,
                    scaler_initial_state,
                )
                pred = pred_tensor.max(1)[1].cpu().numpy()
                if "origin_segment" in data_dict:
                    assert "inverse" in data_dict
                    pred = pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                np.save(pred_save_path, pred)

            intersection, union, target = intersection_and_union(
                self.convert_model_prediction(pred),
                segment,
                self.n_target_classes,
                self.cfg.data.ignore_index,
            )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)
            record[data_name] = dict(
                intersection=intersection, union=union, target=target
            )

            mask = union != 0
            iou = (
                self.mean_over_classes(intersection / (union + 1e-10))
                if self.prediction_mapping is not None
                else np.mean((intersection / (union + 1e-10))[mask])
            )
            acc = sum(intersection) / (sum(target) + 1e-10)
            m_iou = self.mean_over_classes(intersection_meter.sum / (union_meter.sum + 1e-10))
            m_acc = self.mean_over_classes(intersection_meter.sum / (target_meter.sum + 1e-10))
            batch_time.update(time.time() - end)
            logger.info(
                "Fragment-TTT-KD: %s [%d/%d] Batch %.3f (%.3f) "
                "Accuracy %.4f (%.4f) mIoU %.4f (%.4f)",
                data_name,
                idx + 1,
                len(self.test_loader),
                batch_time.val,
                batch_time.avg,
                acc,
                m_acc,
                iou,
                m_iou,
            )

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)
        self._restore_trainable(requires_grad)

        if comm.is_main_process():
            record = {}
            for process_record in record_sync:
                record.update(process_record)
            intersection = np.sum(
                [meters["intersection"] for meters in record.values()], axis=0
            )
            union = np.sum([meters["union"] for meters in record.values()], axis=0)
            target = np.sum([meters["target"] for meters in record.values()], axis=0)
            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)
            m_iou = self.mean_over_classes(iou_class)
            m_acc = self.mean_over_classes(accuracy_class)
            all_acc = sum(intersection) / (sum(target) + 1e-10)
            logger.info(
                "Val result: mIoU/mAcc/allAcc %.4f/%.4f/%.4f",
                m_iou,
                m_acc,
                all_acc,
            )
            for class_idx in self.eval_class_ids:
                logger.info(
                    "Class_%d - %s Result: iou/accuracy %.4f/%.4f",
                    class_idx,
                    self.cfg.data.names[class_idx],
                    iou_class[class_idx],
                    accuracy_class[class_idx],
                )
            logger.info(
                "<<<<<<<<<<<<<< End Per-Fragment TTT-KD Evaluation <<<<<<<<<<<<<<"
            )


@TESTERS.register_module()
class SemSegTTTKDLoRATester(TesterBase):
    """Scene-level KD adaptation, copied and adapted from SemSegTTTKDTester.

    Only LoRA and explicitly unfrozen heads enter the optimizer. Episodic TTT
    restores source adapters and optimizer state before each scene; online TTT
    carries them across scenes. Both restore the caller's model on completion.
    """

    @staticmethod
    def collate_fn(batch):
        return batch

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _to_device(self, data_dict):
        return {
            key: (
                value.to(self.device, non_blocking=True)
                if isinstance(value, torch.Tensor)
                else value
            )
            for key, value in data_dict.items()
        }

    def _set_ttt_trainable(self):
        requires_grad = {
            name: param.requires_grad for name, param in self.model.named_parameters()
        }
        self.model.configure_ttt_trainable(
            freeze_seghead=self.cfg.get("freeze_seghead", True),
            freeze_kdhead=self.cfg.get("freeze_kdhead", True),
        )
        return requires_grad

    def _snapshot_state(self):
        # Frozen base tensors cannot change in eval mode. Save adapters, optional
        # heads and buffers only, avoiding a second full backbone on the device.
        state = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        state.update(
            {name: value.detach().clone() for name, value in self.model.named_buffers()}
        )
        return state

    @torch.no_grad()
    def _restore_model_state(self, model_state):
        # Include non-persistent buffers (e.g. image-teacher position IDs),
        # which named_buffers exposes but state_dict intentionally omits.
        current = dict(self.model.named_parameters())
        current.update(self.model.named_buffers())
        for name, value in model_state.items():
            current[name].copy_(value)

    def _reset_state(self, model_state, optimizer_state, scaler_state):
        self._restore_model_state(model_state)
        # Optimizer.load_state_dict may retain references to tensors on the same
        # device. Clone the source so momentum cannot contaminate later resets.
        self.optimizer.load_state_dict(copy.deepcopy(optimizer_state))
        if self.scaler is not None:
            self.scaler.load_state_dict(copy.deepcopy(scaler_state))
        self.optimizer.zero_grad(set_to_none=True)

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            enabled=self.cfg.enable_amp and self.device.type == "cuda",
            dtype=AMP_DTYPE[self.cfg.amp_dtype],
        )

    def _adapt_scene(self, scene_dicts, data_name):
        if not scene_dicts:
            raise ValueError("TTTKD LoRA requires at least one scene view")
        self.model.eval()
        for step in range(self.cfg.TTT_step):
            # Labels are excluded from the adaptation input, even if a dataset
            # includes them for evaluation. KD is the sole adaptation objective.
            scene_dict = {
                key: value
                for key, value in scene_dicts[step % len(scene_dicts)].items()
                if key not in ("segment", "origin_segment", "instance")
            }
            self.optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad(), self._autocast():
                output_dict = self.model(scene_dict, mode="ttt")
                loss = output_dict["loss"]
            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    f"Non-finite TTT KD loss in {data_name}, step {step + 1}"
                )
            # No valid image/point pairs produces a graph-connected zero. Skip
            # the optimizer too, so weight decay/momentum cannot adapt on it.
            if loss.detach().item() == 0.0:
                continue
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
            else:
                loss.backward()
            if self.cfg.clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    self.cfg.clip_grad,
                )
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            self.logger.info(
                "TTTKD LoRA [%s] step %d/%d: kd_loss=%.4f",
                data_name,
                step + 1,
                self.cfg.TTT_step,
                output_dict["kd_loss"].item(),
            )

    @torch.no_grad()
    def _inference_fragment(self, fragment_list, n_points):
        pred = torch.zeros(
            (
                n_points,
                self.cfg.data.get("num_pred_classes", self.cfg.data.num_classes),
            ),
            device=self.device,
        )
        self.model.eval()
        for fragment in fragment_list:
            input_dict = self._to_device(collate_fn([fragment]))
            output_dict = self.model(input_dict)
            pred_part = F.softmax(output_dict["seg_logits"], -1)
            pred.index_add_(0, input_dict["index"].long(), pred_part)
        return pred

    def test(self):
        assert self.test_loader.batch_size == 1
        if self.cfg.TTT_step < 0:
            raise ValueError("TTT_step must be non-negative")
        reset_per_scene = self.cfg.get("ttt_reset_per_scene", True)
        if not reset_per_scene and comm.get_world_size() > 1:
            raise ValueError(
                "Online LoRA TTT requires one process to preserve scene order"
            )
        # Each scene adapts independently of other ranks. Bypass DDP reducers,
        # whose original trainable heads may now be frozen or unused by KD.
        wrapped_model = self.model
        self.model = (
            wrapped_model.module if hasattr(wrapped_model, "module") else wrapped_model
        )
        module_modes = {module: module.training for module in self.model.modules()}
        requires_grad = self._set_ttt_trainable()
        source_state = self._snapshot_state()
        try:
            self.model.eval()
            self.optimizer = build_optimizer(
                self.cfg.ttt_optimizer,
                self.model,
                self.cfg.get("ttt_param_dicts") or [],
            )
            self.scaler = None
            if self.cfg.enable_amp and self.device.type == "cuda":
                if version.parse(torch.__version__) >= version.parse("2.4"):
                    self.scaler = torch.amp.GradScaler("cuda")
                else:
                    self.scaler = torch.cuda.amp.GradScaler()
            optimizer_state = copy.deepcopy(self.optimizer.state_dict())
            scaler_state = (
                copy.deepcopy(self.scaler.state_dict())
                if self.scaler is not None
                else None
            )
            self.logger.info(
                "TTTKD LoRA: %d trainable parameters; freeze_seghead=%s, freeze_kdhead=%s, reset_per_scene=%s",
                sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                self.cfg.get("freeze_seghead", True),
                self.cfg.get("freeze_kdhead", True),
                reset_per_scene,
            )
            self._test_scenes(
                source_state, optimizer_state, scaler_state, reset_per_scene
            )
        finally:
            self._restore_model_state(source_state)
            for name, param in self.model.named_parameters():
                param.requires_grad_(requires_grad[name])
                param.grad = None
            for module, training in module_modes.items():
                module.training = training
            self.model = wrapped_model

    def _test_scenes(self, model_state, optimizer_state, scaler_state, reset_per_scene):
        logger = self.logger
        logger.info(">>>>>>>>>>>>>>>> Start TTTKD LoRA Evaluation >>>>>>>>>>>>>>>>")
        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        record = {}
        for idx, batch in enumerate(self.test_loader):
            end = time.time()
            data_dict = batch[0]
            fragment_list = data_dict["fragment_list"]
            segment = data_dict["segment"]
            data_name = data_dict["name"]
            if reset_per_scene:
                self._reset_state(model_state, optimizer_state, scaler_state)
            if self.cfg.TTT_step:
                scene_dicts = data_dict.get("scene_dict_list")
                if scene_dicts is None:
                    if "scene_dict" not in data_dict:
                        raise ValueError(
                            "SemSegTTTKDLoRATester requires scene_dict_list or scene_dict"
                        )
                    scene_dicts = [data_dict["scene_dict"]]
                # Share image features across crops rather than duplicating them.
                shared_features = None
                device_scenes = []
                for scene in scene_dicts:
                    scene = dict(scene)
                    if shared_features is not None:
                        scene.pop("feature2d", None)
                    scene = self._to_device(scene)
                    if shared_features is None:
                        shared_features = scene.get("feature2d")
                    if shared_features is not None:
                        scene["feature2d"] = shared_features
                    device_scenes.append(scene)
                self._adapt_scene(device_scenes, data_name)
                del device_scenes, shared_features, scene
            # Always recompute: cached predictions cannot reproduce online state
            # and may belong to different adaptation settings.
            pred = (
                self._inference_fragment(fragment_list, segment.size)
                .argmax(1)
                .cpu()
                .numpy()
            )
            if "origin_segment" in data_dict:
                pred = pred[data_dict["inverse"]]
                segment = data_dict["origin_segment"]
            np.save(os.path.join(save_path, f"{data_name}_pred.npy"), pred)
            if self.cfg.empty_cache and self.device.type == "cuda":
                torch.cuda.empty_cache()

            intersection, union, target = intersection_and_union(
                self.convert_model_prediction(pred),
                segment,
                self.n_target_classes,
                self.cfg.data.ignore_index,
            )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)
            record[data_name] = dict(
                intersection=intersection, union=union, target=target
            )

            mask = union != 0
            iou_class = intersection / (union + 1e-10)
            iou = (
                self.mean_over_classes(iou_class)
                if self.prediction_mapping is not None
                else np.mean(iou_class[mask])
            )
            acc = sum(intersection) / (sum(target) + 1e-10)
            m_iou = self.mean_over_classes(
                intersection_meter.sum / (union_meter.sum + 1e-10)
            )
            m_acc = self.mean_over_classes(
                intersection_meter.sum / (target_meter.sum + 1e-10)
            )

            batch_time.update(time.time() - end)
            logger.info(
                "TTTKD LoRA: {} [{}/{}]-{} "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Accuracy {acc:.4f} ({m_acc:.4f}) "
                "mIoU {iou:.4f} ({m_iou:.4f})".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    segment.size,
                    batch_time=batch_time,
                    acc=acc,
                    m_acc=m_acc,
                    iou=iou,
                    m_iou=m_iou,
                )
            )

        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            union = np.sum([meters["union"] for _, meters in record.items()], axis=0)
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)
            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)
            mIoU = self.mean_over_classes(iou_class)
            mAcc = self.mean_over_classes(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)
            logger.info(
                "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                    mIoU, mAcc, allAcc
                )
            )
            for i in self.eval_class_ids:
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        iou=iou_class[i],
                        accuracy=accuracy_class[i],
                    )
                )
            logger.info("<<<<<<<<<<<<<<<<< End TTTKD LoRA Evaluation <<<<<<<<<<<<<<<<<")


@TESTERS.register_module()
class SemSegTrainingTester(TesterBase):
    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        record = {}

        writer = SummaryWriter(self.cfg.save_path)

        # build optimizer and scaler
        def build_scaler(self):
            if version.parse(torch.__version__) >= version.parse("2.4"):
                grad_scaler = partial(torch.amp.GradScaler, device="cuda")
            else:
                # deprecated warning
                grad_scaler = torch.cuda.amp.GradScaler
            scaler = grad_scaler() if self.cfg.enable_amp else None
            return scaler
        
        def build_the_optimizer(self):
            return build_optimizer(self.cfg.optimizer, self.model, self.cfg.param_dicts)
        
        def compare_params(before_step_params, after_step_params):
            # 比较参数变化
            total_changed = 0
            total = 0
            total_remained = 0
            for name in before_step_params.keys():
                total += 1
                if not torch.equal(before_step_params[name], after_step_params[name]):
                    # print(f"[Changed] {name}")
                    total_changed += 1
                else:
                    # print(f"[Remained] {name}")
                    total_remained += 1
            logger.info(
                f"Total params: {total}, Changed: {total_changed}, Remained: {total_remained}"
            )
        
        self.optimizer = build_the_optimizer(self)
        self.scaler = build_scaler(self)

    
        # save the current file to the save path
        current_file_path = os.path.abspath(__file__)
        shutil.copy(current_file_path, self.cfg.save_path)
        print(f'文件已保存到 {self.cfg.save_path}')
        
        
        model_initial_state = copy.deepcopy(self.model.state_dict())
        optimizer_initial_state = copy.deepcopy(self.optimizer.state_dict())
        scaler_initial_state = copy.deepcopy(self.scaler.state_dict()) if self.scaler is not None else None
        
        
        # model_initial_state = self.model.state_dict()
        # optimizer_initial_state = self.optimizer.state_dict()
        # scaler_initial_state = self.scaler.state_dict() if self.scaler is not None else None
        
        
        scene_names = []
        ious = []
        m_ious = []
        color_losses = []
        normal_losses = []
        entropys = []

        # if self.cfg.scene_log_interval  or self.cfg.log_iou_per_step:
        # used for debugging
        # intersection_meter_debug = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        # union_meter_debug = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        # target_meter_debug = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        iou_meter_per_step = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        acc_meter_per_step = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        segloss_meter_per_step = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        frag_iou_meter_per_step = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        
        # fragment inference
        for idx, data_dict in enumerate(self.test_loader):
            end = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))
            feat_save_path = os.path.join(save_path, f"{data_name}_feat")
            if os.path.isfile(pred_save_path):
                logger.info(
                    "{}/{}: {}, loaded pred and label.".format(
                        idx + 1, len(self.test_loader), data_name
                    )
                )
                pred = np.load(pred_save_path)
                if "origin_segment" in data_dict.keys():
                    segment = data_dict["origin_segment"]
            else:
                # 只是对完整场景进行backward，后面的fragment就进行inference

                scene_dict = data_dict.pop("scene_dict")
                # scene_dict.pop("segment")
                
                points_num = self.cfg.points_num
                # 如果coord数量超过102400，则随机采样102400个点
                if "coord" in scene_dict and scene_dict["coord"].shape[0] > points_num:
                    N = scene_dict["coord"].shape[0]
                    idx_1 = np.random.choice(N, points_num, replace=False)
                    for k, v in scene_dict.items():
                        if isinstance(v, torch.Tensor) and v.shape[0] == N:
                            scene_dict[k] = v[idx_1]
                    scene_dict["offset"][0] = points_num
                
                for key in scene_dict.keys():
                    if isinstance(scene_dict[key], torch.Tensor):
                        scene_dict[key] = scene_dict[key].cuda(non_blocking=True)
                
                ####################################
                ######## test-time training ########
                ####################################
                
                if version.parse(torch.__version__) >= version.parse("2.4"):
                    auto_cast = partial(torch.amp.autocast, device_type="cuda")
                else:
                    # deprecated warning
                    auto_cast = torch.cuda.amp.autocast

                # segment containing scannet labels only
                # used for computing seg_loss
                segment_scannet = self.convert_segment(scene_dict["segment"])
                # segment_scannet = scene_dict["segment"]

                for i in range(self.cfg.TTT_step):
                    # print(f'step {i}')
                    with auto_cast(
                        enabled=self.cfg.enable_amp, dtype=AMP_DTYPE[self.cfg.amp_dtype]
                    ):
                        # print('forward pass')
                        output_dict = self.model(scene_dict, alternate_segment=segment_scannet)
                        # output_dict = self.model(scene_dict)
                        # print('forward pass done')
                        loss = output_dict["loss"]
                        if "seg_loss" in output_dict.keys():
                            seg_loss = output_dict["seg_loss"]

                    if self.cfg.scene_log_interval > 0 and idx % self.cfg.scene_log_interval == 0:
                        writer.add_scalar(
                            f"train_loss_scene{idx}/coord_loss",
                            output_dict["coord_loss"].item(), i)
                        writer.add_scalar(
                            f"train_loss_scene{idx}/color_loss",
                            output_dict["color_loss"].item(), i)
                        writer.add_scalar(
                            f"train_loss_scene{idx}/normal_loss",
                            output_dict["normal_loss"].item(), i)
                        writer.add_scalar(
                            f"train_loss_scene{idx}/total_entropy",
                            output_dict["total_entropy"].item(), i)
                        writer.add_scalar(
                            f"train_loss_scene{idx}/seg_loss",
                            output_dict["seg_loss"].item(), i)
                        writer.add_scalar(
                            f"train_loss_scene{idx}/loss",
                            output_dict["loss"].item(), i)
                        
                    self.optimizer.zero_grad()

                    if self.cfg.enable_amp:
                        if self.cfg.use_oracle_loss:
                            self.scaler.scale(seg_loss).backward()
                        else:
                            self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        if self.cfg.clip_grad is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.cfg.clip_grad
                            )
                        
                        self.scaler.step(self.optimizer)

                        scaler = self.scaler.get_scale()
                        self.scaler.update()
                        # print('scaler update: ', self.scaler._scale)
                        # if scaler <= self.scaler.get_scale():
                        #     self.scheduler.step()
                    else:
                        if self.cfg.use_oracle_loss:
                            seg_loss.backward()
                        else:
                            loss.backward()
                        if self.cfg.clip_grad is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.cfg.clip_grad
                            )

                        self.optimizer.step()
                        # self.scheduler.step()
                        
                    if self.cfg.empty_cache:
                        torch.cuda.empty_cache()

                    continue

                    # DEBUG: log the loss curve for some scenes
                    if (self.cfg.scene_log_interval > 0 and idx % self.cfg.scene_log_interval == 0) \
                                                        or self.cfg.log_iou_per_step:
                        
                        # DEBUG: another forward pass to log stats
                        # with auto_cast(
                        #     enabled=self.cfg.enable_amp, dtype=AMP_DTYPE[self.cfg.amp_dtype]
                        # ):
                        with torch.no_grad():
                            output_dict = self.model(scene_dict, alternate_segment=segment_scannet)
                            coord_loss = output_dict["coord_loss"]
                            color_loss = output_dict["color_loss"]
                            normal_loss = output_dict["normal_loss"]
                            total_entropy = output_dict["total_entropy"]
                            seg_loss = output_dict["seg_loss"]
                            loss = output_dict["loss"]

                        # DEBUG: log iou
                        assert "origin_segment" not in data_dict.keys()
                        pred = F.softmax(output_dict["seg_logits"], -1)
                        iou, _ = self.get_prediction_stats(pred, scene_dict['segment'])

                        # DEBUG: log the gradient angle
                        if self.cfg.log_gradient:
                            assert False
                            angle = self.get_gradient_angle(loss, seg_loss, self.model, self.optimizer)
                        else:
                            angle = 0.0
                        
                        del output_dict

                        # DEBUG: log iou for fragments
                        if self.cfg.log_iou_fragments:
                            frag_pred, _ = self.inference_fragment(fragment_list, segment.size)
                            frag_iou, _ = self.get_prediction_stats(frag_pred, segment)
                        else:
                            frag_iou = 0.0

                        if self.cfg.log_iou_per_step:
                            iou_meter_per_step[i].update(iou)
                            segloss_meter_per_step[i].update(seg_loss)
                            frag_iou_meter_per_step[i].update(frag_iou)
                            writer.add_scalar(
                                f"stats_per_step/iou_avg",
                                float(iou_meter_per_step[i].avg), i)
                            writer.add_scalar(
                                f"stats_per_step/seg_loss_avg",
                                float(segloss_meter_per_step[i].avg), i)
                            writer.add_scalar(
                                f"stats_per_step/fragment_iou_avg",
                                float(frag_iou_meter_per_step[i].avg), i)
                        
                        if self.cfg.scene_log_interval > 0 and idx % self.cfg.scene_log_interval == 0:
                            writer.add_scalar(
                                f"train_loss_scene{idx}/coord_loss",
                                coord_loss.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/color_loss",
                                color_loss.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/normal_loss",
                                normal_loss.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/total_entropy",
                                total_entropy.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/seg_loss",
                                seg_loss.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/loss",
                                loss.item(), i)
                                                
                            writer.add_scalar(
                                f"stats_per_scene_iou/scene{idx}_iou",
                                float(iou), i)
                        
                            writer.add_scalar(
                                f"stats_per_scene_fragment_avg_iou/scene{idx}_iou",
                                float(frag_iou), i)

                            writer.add_scalar(
                                f"stats_per_scene_angle/scene{idx}_angle_grad_aux_seg",
                                float(angle), i)
                    # DEBUG done
                
                pred, loss_record = self.inference_fragment(fragment_list, segment.size)
                loss, normal_loss, color_loss, coord_loss, total_entropy, seg_loss = loss_record
                
                writer.add_scalar(
                    "loss/coord_loss",
                    np.mean(coord_loss), idx)
                writer.add_scalar(
                    "loss/color_loss",
                    np.mean(color_loss), idx)
                writer.add_scalar(
                    "loss/normal_loss",
                    np.mean(normal_loss), idx)
                writer.add_scalar(
                    "loss/total_entropy",
                    np.mean(total_entropy), idx)
                writer.add_scalar(
                    "loss/seg_loss",   
                    np.mean(seg_loss), idx)
                writer.add_scalar(
                    "loss/loss",
                    np.mean(loss), idx)
                
                ######### reinitalize model and optimizer #########
                self.optimizer.load_state_dict(optimizer_initial_state)
                self.scaler.load_state_dict(scaler_initial_state)
                if self.cfg.TTT_mode == 'standard':
                    self.model.load_state_dict(model_initial_state)
                    
                    logger.info(
                        "Standard mode. Reinitialize model for next scene."
                    )
                ###################################################

                if self.cfg.data.test.type == "ScanNetPPDataset":
                    pred = pred.topk(3, dim=1)[1].data.cpu().numpy()
                else:
                    pred = pred.max(1)[1].data.cpu().numpy()
                
                if "origin_segment" in data_dict.keys():
                    assert "inverse" in data_dict.keys()
                    pred = pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                np.save(pred_save_path, pred)
            
            pred = self.convert_model_prediction(pred)
            
            intersection, union, target = intersection_and_union(
                pred, segment, self.n_target_classes, self.cfg.data.ignore_index
            )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)
            record[data_name] = dict(
                intersection=intersection, union=union, target=target
            )

            if self.cfg.data.test.type == "S3DISDataset":
                # only test on s3dis
                categories = self.eval_class_ids if self.prediction_mapping is not None else [1,2,5,6,7,8,9,10]
                selected_classes = [
                    i for i in categories if union[i] != 0
                ]
                iou_class = intersection / (union + 1e-10)
                iou = (
                    self.mean_over_classes(iou_class)
                    if self.prediction_mapping is not None
                    else np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
                )
                acc = sum(intersection) / (sum(target) + 1e-10)
                m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            # elif self.cfg.data.test.type == "Matterport3DDataset":
            #     # categories = [0,1,4,5,6,7,8,9]
            #     categories = range(0, 20)
            #     selected_classes = [
            #         i for i in categories if union[i] != 0                
            #     ]
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            # elif self.cfg.data.test.type == "BIMNetDataset":
            #     # categories = [0, 1, 4, 5, 9, 10, 12]
            #     categories = [0, 1, 4, 5]
            #     selected_classes = [
            #         i for i in categories if union[i] != 0                
            #     ]
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            # elif self.cfg.data.test.type == "CbimsDataset":
            #     categories = [1, 4, 5, 7]
            #     selected_classes = [
            #         i for i in categories if union[i] != 0
            #     ]
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            # else:
            #     mask = union != 0
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[mask])
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum / (union_meter.sum + 1e-10))
            
            # if self.cfg.data.test.type == "BIMNetDataset":
            #     categories = [0, 1, 2, 3, 4, 5]
            #     selected_classes = [
            #         i for i in categories if union[i] != 0                
            #     ]
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            else:
                mask = union != 0
                iou_class = intersection / (union + 1e-10)
                iou = (
                    self.mean_over_classes(iou_class)
                    if self.prediction_mapping is not None
                    else np.mean(iou_class[mask])
                )
                acc = sum(intersection) / (sum(target) + 1e-10)
                m_iou = self.mean_over_classes(intersection_meter.sum / (union_meter.sum + 1e-10))
            
            # m_acc = np.mean(intersection_meter.sum / (target_meter.sum + 1e-10))

            batch_time.update(time.time() - end)
            logger.info(
                "TTT: {} [{}/{}]-{} "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                # "Accuracy {acc:.4f} ({m_acc:.4f}) "
                "mIoU {iou:.4f} ({m_iou:.4f})".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    segment.size,
                    batch_time=batch_time,
                    acc=acc,
                    # m_acc=m_acc,
                    iou=iou,
                    m_iou=m_iou,
                )
            )
            writer.add_scalar("test/iou",iou, idx)
            writer.add_scalar("test/miou", m_iou, idx)
            
            scene_names.append(data_name)
            ious.append(iou)
            m_ious.append(m_iou)
            
            color_losses.append(color_loss)
            normal_losses.append(normal_loss)
            entropys.append(total_entropy)
        
        data = {
            "name": scene_names,
            "iou": ious,
            "m_iou": m_ious,
            "color_loss": color_losses,
            "normal_loss": normal_losses,
            "total_entropy": entropys
        }
        # record_df = pd.DataFrame(data)

        # record_df.to_excel(
        #     os.path.join(self.cfg.save_path, "record.xlsx"))
        # print("Record DataFrame saved.")
        
        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            union = np.sum([meters["union"] for _, meters in record.items()], axis=0)
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)

            if self.cfg.data.test.type == "S3DISDataset":
                torch.save(
                    dict(intersection=intersection, union=union, target=target),
                    os.path.join(save_path, f"{self.test_loader.dataset.split}.pth"),
                )

            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)
            mIoU = self.mean_over_classes(iou_class)
            mAcc = self.mean_over_classes(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)

            logger.info(
                "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                    mIoU, mAcc, allAcc
                )
            )

            for i in self.eval_class_ids:
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        iou=iou_class[i],
                        accuracy=accuracy_class[i],
                    )
                )

            # if self.cfg.data.test.type != "ScanNetDataset":
            #     if self.cfg.data.test.type == "S3DISDataset":
            #         categories = [1,2,5,6,7,8,9,10]
            #         alternate_names = ["floor", "wall", "window", "door", "table", "chair", "sofa", "bookcase"]

            #     elif self.cfg.data.test.type == "Matterport3DDataset":
            #         categories = range(0, 20)
            #         alternate_names = self.cfg.data.names[i]

            #     elif self.cfg.data.test.type == "BIMNetDataset":
            #         categories = [0, 1, 4, 5]
            #         alternate_names = ["wall", "slab", "door", "window"]

            #     elif self.cfg.data.test.type == "BIMNetDataset":
            #         categories = [1, 4, 5, 7]
            #         alternate_names = ["floor", "door", "wall", "window"]

            #     else:
            #         assert False

            #     for i in range(len(categories)):
            #         logger.info(
            #             "Target_Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
            #                 idx=i,
            #                 name=alternate_names[i],
            #                 iou=iou_class[categories[i]],
            #                 accuracy=accuracy_class[categories[i]],
            #             )
            #         )
            logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
    

    def get_gradient_vector(self, loss, model, optim):
        '''
        WARNING: resets the gradient of the model
        '''
        optim.zero_grad()
        # TODO: set to None???
        # optim.zero_grad(set_to_none=True)

        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward(retain_graph=True)
            # TODO: compute the angle without unscale?
            self.scaler.unscale_(optim)
            if self.cfg.clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.cfg.clip_grad
                )
            # WARNING: This affects the scaler
            self.scaler.update()
            # print('scaler update (skip): ', self.scaler._scale)
            # DO NOT CALL scaler.update() HERE
        else:
            loss.backward(retain_graph=True)
            if self.cfg.clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.cfg.clip_grad
                )

        # get the gradient (and copy to cpu)
        grad = []
        for param_group in optim.param_groups:
            for param in param_group['params']:
                if param.requires_grad:
                    if param.grad is not None:
                        grad.append(param.grad.cpu())
                    else:
                        grad.append(None)
        return grad
    

    def get_gradient_angle(self, loss1, loss2, model, optim):
        '''
        WARNING: resets the gradient of the model
        '''
        grad1 = self.get_gradient_vector(loss1, model, optim)
        grad2 = self.get_gradient_vector(loss2, model, optim)
        
        grad1, grad2 = tuple(zip(*[(x.view(-1), y.view(-1)) for x, y in zip(grad1, grad2) if x is not None and y is not None]))
        grad1, grad2 = torch.cat(grad1), torch.cat(grad2)
        assert grad1.shape[0] == grad2.shape[0]

        if (~torch.isfinite(grad1)).sum() + (~torch.isfinite(grad2)).sum() > 0:
            print(f'Warning: grad1 {torch.isnan(grad1).sum()} nans, {torch.isinf(grad1).sum()} infs, ' + \
                           f'grad2 {torch.isnan(grad2).sum()} nans, {torch.isinf(grad2).sum()} infs')
        angle = torch.nn.CosineSimilarity(dim=0)(grad1, grad2)
        return angle


    def get_prediction_stats(self, pred, segment):
        # seg_logits = output_dict["seg_logits"].clone()

        pred = pred.max(1)[1].data.cpu().numpy()

        if isinstance(segment, torch.Tensor):
            segment = segment.cpu().numpy()
        
        # print(pred.shape, segment.shape)
        pred = self.convert_model_prediction(pred)

        intersection, union, target = intersection_and_union(
            pred, segment, self.n_target_classes, self.cfg.data.ignore_index
        )

        # if self.cfg.data.test.type == "S3DISDataset":
        #     # only test on s3dis
        #     categories = [1,2,5,6,7,8,9,10]
        #     selected_classes = [
        #         c for c in categories if union[c] != 0
        #     ]
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
        #     acc = sum(intersection) / (sum(target) + 1e-10)

        # elif self.cfg.data.test.type == "Matterport3DDataset":
        #     # categories = [0,1,4,5,6,7,8,9]
        #     categories = range(0, 20)
        #     selected_classes = [
        #         c for c in categories if union[c] != 0
        #     ]
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
        #     acc = sum(intersection) / (sum(target) + 1e-10)

        # elif self.cfg.data.test.type == "BIMNetDataset":
        #     # categories = [0, 1, 4, 5, 9, 10, 12]
        #     categories = [0, 1, 4, 5]
        #     selected_classes = [
        #         c for c in categories if union[c] != 0
        #     ]
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
        #     acc = sum(intersection) / (sum(target) + 1e-10)

        # elif self.cfg.data.test.type == "CbimsDataset":
        #     categories = [1, 4, 5, 7]
        #     selected_classes = [
        #         i for i in categories if union[i] != 0
        #     ]
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
        #     acc = sum(intersection) / (sum(target) + 1e-10)
            
        # else:
        #     mask = union != 0
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[mask])
        #     acc = sum(intersection) / (sum(target) + 1e-10)

        if self.cfg.data.test.type == "BIMNetDataset":
            # categories = [0, 1, 4, 5, 9, 10, 12]
            categories = [0, 1, 2, 3, 4, 5]
            selected_classes = [
                c for c in categories if union[c] != 0
            ]
            iou_class = intersection / (union + 1e-10)
            iou = (
                self.mean_over_classes(iou_class)
                if self.prediction_mapping is not None
                else np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            )
            acc = sum(intersection) / (sum(target) + 1e-10)

        else:
            mask = union != 0
            iou_class = intersection / (union + 1e-10)
            iou = (
                self.mean_over_classes(iou_class)
                if self.prediction_mapping is not None
                else np.mean(iou_class[mask])
            )
            acc = sum(intersection) / (sum(target) + 1e-10)
        
        return iou, acc


    def convert_model_prediction(self, pred: torch.tensor) -> torch.tensor:
        # return pred

        def convert_labels(scannet_output, scannet_to_target, default_label):
            output = np.full_like(scannet_output, default_label)
            for scannet_label, target_label in scannet_to_target.items():
                # Set the corresponding S3DIS label where the ScanNet label matches
                output[scannet_output == scannet_label] = target_label
            return output
        
        if self.prediction_mapping is not None:
            return super().convert_model_prediction(pred)

        # Original cross-dataset mappings retained below for reference.
        # if self.cfg.data.test.type == "S3DISDataset":
            # ScanNet to S3DIS mapping
            # scannet_to_s3dis = {
                # 0: 2,   # wall
                # 1: 1,   # floor
                # 4: 8,   # chair
                # 5: 9,   # sofa
                # 6: 7,   # table
                # 7: 6,   # door
                # 9: 10,  # bookshelf -> bookcase
                # 8: 5,   # window
            # }
            # pred = convert_labels(pred, scannet_to_s3dis, default_label=12)

        # elif self.cfg.data.test.type == "Matterport3DDataset":
        #     # ScanNet to matterport3d mapping (almost identical)
        #     # print('mapping output to scannet')
        #     scannet_to_mp3d = {i: i for i in range(0, 20)}
        #     pred = convert_labels(pred, scannet_to_mp3d, default_label=21)

        # elif self.cfg.data.test.type == "BIMNetDataset":
        #     scannet_to_bimnet = {
        #         0: 0,   # wall
        #         1: 1,   # floor
        #         # 2: 9,   # cabinet -> furniture
        #         # 3: 9,   # bed     -> furniture
        #         # 4: 9,   # chair   -> furniture
        #         # 5: 9,   # sofa    -> furniture
        #         # 6: 9,   # table   -> furniture
        #         7: 4,   # door
        #         8: 5,   # window
        #         10: 0,  # picture -> wall
        #         # 11: 9,  # counter -> furniture
        #         # 13: 12, # curtain -> object
        #         # 15: 10, # shower curtain -> sanitary
        #         # 16: 10, # toilet  -> sanitary
        #         # 17: 10, # sink    -> sanitary
        #         # 18: 10, # bathtub -> sanitary
        #         # 10: 0,  # other -> ???
        #     }
        #     pred = convert_labels(pred, scannet_to_bimnet, default_label=13)
        # elif self.cfg.data.test.type == "CbimsDataset":
        #     scannet_to_cbims = {
        #         0: 5,   # wall
        #         1: 1,   # floor
        #         # 2: 12,  # cabinet -> furniture
        #         # 3: 12,  # bed     -> furniture
        #         # 4: 12,  # chair   -> furniture
        #         # 5: 12,  # sofa    -> furniture
        #         # 6: 12,  # table   -> furniture
        #         7: 4,   # door
        #         8: 7,   # window
        #         # 9: 12,  # bookshelf   -> furniture
        #         10: 5,  # picture -> wall
        #         # 11: 9,  # counter -> furniture
        #         # 12: 12, # desk    -> furniture
        #         # 13: 12, # curtain -> object
        #         # 14: 12, # refrigerator    -> furniture
        #         # 15: 10, # shower curtain  -> sanitary
        #         # 16: 10, # toilet  -> sanitary
        #         # 17: 10, # sink    -> sanitary
        #         # 18: 10, # bathtub -> sanitary
        #         # 19: 19, # other -> other
        #     }

        #     pred = convert_labels(pred, scannet_to_cbims, default_label=19)
        
        if self.cfg.data.test.type == "BIMNetDataset":
            scannet_to_bimnet = {
                0: 1,   # ceiling -> floor
                1: 1,   # floor
                2: 0,   # wall
                3: 2,   # beam
                4: 3,   # column
                5: 5,   # window
                6: 4,   # door
                7: 9,   # table
                8: 9,   # chair
                9: 9,   # sofa
                10: 9,  # bookcase
                11: 9,  # board
                12: 13,  # clutter
            }
            pred = convert_labels(pred, scannet_to_bimnet, default_label=13)
        return pred


    def convert_segment(self, segment: torch.tensor) -> torch.tensor:
        # return segment
    
        # if self.cfg.data.test.type == "S3DISDataset":
            # ScanNet to S3DIS mapping
            # scannet_to_s3dis = {
                # 0: 2,   # wall
                # 1: 1,   # floor
                # 4: 8,   # chair
                # 5: 9,   # sofa
                # 6: 7,   # table
                # 7: 6,   # door
                # 9: 10,  # bookshelf -> bookcase
                # 8: 5,   # window
            # }
            # segment_scannet = torch.full_like(segment, -1)
            # for scannet_label, s3dis_label in scannet_to_s3dis.items():
                # segment_scannet[segment == s3dis_label] = scannet_label

        # elif self.cfg.data.test.type == "Matterport3DDataset":
        #     # ScanNet to matterport3d mapping (almost identical)
        #     # print('mapping output to scannet')
        #     scannet_to_mp3d = {i: i for i in range(0, 20)}

        #     segment_scannet = torch.full_like(segment, -1)
        #     for scannet_label, mp3d_label in scannet_to_mp3d.items():
        #         segment_scannet[segment == mp3d_label] = scannet_label

        # elif self.cfg.data.test.type == "BIMNetDataset":
        #     # WARNING: THIS IS WRONG, does not matter with use_oracle_loss = False, fix it later
        #     scannet_to_bimnet = {
        #         0: 0,   # wall
        #         1: 1,   # floor
        #         # 2: 9,   # cabinet -> furniture
        #         # 3: 9,   # bed     -> furniture
        #         # 4: 9,   # chair   -> furniture
        #         # 5: 9,   # sofa    -> furniture
        #         # 6: 9,   # table   -> furniture
        #         7: 4,   # door
        #         8: 5,   # window
        #         # 10: 0,  # picture -> wall
        #         # 11: 9,  # counter -> furniture
        #         # 13: 12, # curtain -> object
        #         # 15: 10, # shower curtain -> sanitary
        #         # 16: 10, # toilet  -> sanitary
        #         # 17: 10, # sink    -> sanitary
        #         # 18: 10, # bathtub -> sanitary
        #         # 10: 0,  # other -> ???
        #     }
        #     segment_scannet = torch.full_like(segment, -1)
        #     for scannet_label, bimnet_label in scannet_to_bimnet.items():
        #         segment_scannet[segment == bimnet_label] = scannet_label

        # elif self.cfg.data.test.type == "CbimsDataset":
        #     scannet_to_cbims = {
        #         0: 5,   # wall
        #         1: 1,   # floor
        #         # 2: 12,  # cabinet -> furniture
        #         # 3: 12,  # bed     -> furniture
        #         # 4: 12,  # chair   -> furniture
        #         # 5: 12,  # sofa    -> furniture
        #         # 6: 12,  # table   -> furniture
        #         7: 4,   # door
        #         8: 7,   # window
        #         # 9: 12,  # bookshelf   -> furniture
        #         # 10: 5,  # picture -> wall
        #         # 11: 9,  # counter -> furniture
        #         # 12: 12, # desk    -> furniture
        #         # 13: 12, # curtain -> object
        #         # 14: 12, # refrigerator    -> furniture
        #         # 15: 10, # shower curtain  -> sanitary
        #         # 16: 10, # toilet  -> sanitary
        #         # 17: 10, # sink    -> sanitary
        #         # 18: 10, # bathtub -> sanitary
        #         # 19: 19, # other -> other
        #     }

        #     segment_scannet = torch.full_like(segment, -1)
        #     for scannet_label, cbims_label in scannet_to_cbims.items():
        #         segment_scannet[segment == cbims_label] = scannet_label

        # else:
            # WARNING: shallow copy should be enough
            # segment_scannet = segment

        # if self.cfg.data.test.type == "BIMNetDataset":
        #     scannet_to_bimnet = {
        #         0: 1,   # ceiling -> floor
        #         1: 1,   # floor
        #         2: 0,   # wall
        #         3: 2,   # beam
        #         4: 3,   # column
        #         5: 5,   # window
        #         6: 4,   # door
        #         7: 9,   # table
        #         8: 9,   # chair
        #         9: 9,   # sofa
        #         10: 9,  # bookcase
        #         11: 9,  # board
        #         12: 13,  # clutter
        #     }

        #     segment_scannet = torch.full_like(segment, -1)
        #     for scannet_label, cbims_label in scannet_to_bimnet.items():
        #         segment_scannet[segment == cbims_label] = scannet_label

        # else:
        #     # WARNING: shallow copy should be enough
        #     segment_scannet = segment

        # return segment_scannet

        return super().convert_segment(segment)

    def inference_fragment(self, fragment_list, n_points):
        """
        Inference on a list of fragments.
        """
        
        loss = []
        normal_loss = []
        color_loss = []
        coord_loss = []
        total_entropy = []
        seg_loss = []

        pred = torch.zeros((n_points, self.cfg.data.num_pred_classes)).cuda()
        # 循环单个场景中的多个fragment。可能有100个左右，13种增强，每个7-8个fragment
        for i in tqdm(range(len(fragment_list))):
            fragment_batch_size = 1
            s_i, e_i = i * fragment_batch_size, min(
                (i + 1) * fragment_batch_size, len(fragment_list)
            )
            input_dict = collate_fn(fragment_list[s_i:e_i])
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            idx_part = input_dict["index"]

            with torch.no_grad():
                output_dict = self.model(input_dict)

                loss.append(output_dict["loss"].item())
                normal_loss.append(output_dict["normal_loss"].item())
                color_loss.append(output_dict["color_loss"].item())
                total_entropy.append(output_dict["total_entropy"].item())
                seg_loss.append(output_dict["seg_loss"].item())
                coord_loss.append(output_dict["coord_loss"].item())

                pred_part = output_dict["seg_logits"]
                pred_part = F.softmax(pred_part, -1)
                if self.cfg.empty_cache:
                    torch.cuda.empty_cache()
                bs = 0
                for be in input_dict["offset"]:
                    pred[idx_part[bs:be], :] += pred_part[bs:be]
                    bs = be

        return pred, (loss, normal_loss, color_loss, coord_loss, total_entropy, seg_loss)


    @staticmethod
    def collate_fn(batch):
        return batch


@TESTERS.register_module()
class SemSegTrainingTesterV2(TesterBase):
    def test(self):
        assert self.test_loader.batch_size == 1
        logger = get_root_logger()
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")

        batch_time = AverageMeter()
        intersection_meter = AverageMeter()
        union_meter = AverageMeter()
        target_meter = AverageMeter()
        self.model.eval()

        save_path = os.path.join(self.cfg.save_path, "result")
        make_dirs(save_path)
        record = {}

        writer = SummaryWriter(self.cfg.save_path)

        # build optimizer and scaler
        def build_scaler(self):
            if version.parse(torch.__version__) >= version.parse("2.4"):
                grad_scaler = partial(torch.amp.GradScaler, device="cuda")
            else:
                # deprecated warning
                grad_scaler = torch.cuda.amp.GradScaler
            scaler = grad_scaler() if self.cfg.enable_amp else None
            return scaler
        
        def build_the_optimizer(self):
            return build_optimizer(self.cfg.optimizer, self.model, self.cfg.param_dicts)
        
        def compare_params(before_step_params, after_step_params):
            # 比较参数变化
            total_changed = 0
            total = 0
            total_remained = 0
            for name in before_step_params.keys():
                total += 1
                if not torch.equal(before_step_params[name], after_step_params[name]):
                    # print(f"[Changed] {name}")
                    total_changed += 1
                else:
                    # print(f"[Remained] {name}")
                    total_remained += 1
            logger.info(
                f"Total params: {total}, Changed: {total_changed}, Remained: {total_remained}"
            )
        
        self.optimizer = build_the_optimizer(self)
        self.scaler = build_scaler(self)

    
        # save the current file to the save path
        current_file_path = os.path.abspath(__file__)
        shutil.copy(current_file_path, self.cfg.save_path)
        print(f'文件已保存到 {self.cfg.save_path}')
        
        
        model_initial_state = copy.deepcopy(self.model.state_dict())
        optimizer_initial_state = copy.deepcopy(self.optimizer.state_dict())
        scaler_initial_state = copy.deepcopy(self.scaler.state_dict()) if self.scaler is not None else None
        
        
        # model_initial_state = self.model.state_dict()
        # optimizer_initial_state = self.optimizer.state_dict()
        # scaler_initial_state = self.scaler.state_dict() if self.scaler is not None else None
        
        
        scene_names = []
        ious = []
        m_ious = []
        color_losses = []
        normal_losses = []
        entropys = []

        # if self.cfg.scene_log_interval  or self.cfg.log_iou_per_step:
        # used for debugging
        # intersection_meter_debug = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        # union_meter_debug = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        # target_meter_debug = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        iou_meter_per_step = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        acc_meter_per_step = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        segloss_meter_per_step = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        frag_iou_meter_per_step = [AverageMeter() for _ in range(self.cfg.TTT_step)]
        
        # fragment inference
        for idx, data_dict in enumerate(self.test_loader):
            end = time.time()
            data_dict = data_dict[0]  # current assume batch size is 1
            fragment_list = data_dict.pop("fragment_list")
            segment = data_dict.pop("segment")
            data_name = data_dict.pop("name")
            pred_save_path = os.path.join(save_path, "{}_pred.npy".format(data_name))
            feat_save_path = os.path.join(save_path, f"{data_name}_feat")
            if os.path.isfile(pred_save_path):
                logger.info(
                    "{}/{}: {}, loaded pred and label.".format(
                        idx + 1, len(self.test_loader), data_name
                    )
                )
                pred = np.load(pred_save_path)
                if "origin_segment" in data_dict.keys():
                    segment = data_dict["origin_segment"]
            else:
                # 只是对完整场景进行backward，后面的fragment就进行inference

                scene_dict = data_dict.pop("scene_dict")
                # scene_dict.pop("segment")
                
                for key in scene_dict.keys():
                    if isinstance(scene_dict[key], torch.Tensor):
                        scene_dict[key] = scene_dict[key].cuda(non_blocking=True)
                
                ####################################
                ######## test-time training ########
                ####################################
                
                if version.parse(torch.__version__) >= version.parse("2.4"):
                    auto_cast = partial(torch.amp.autocast, device_type="cuda")
                else:
                    # deprecated warning
                    auto_cast = torch.cuda.amp.autocast

                # segment containing scannet labels only
                # used for computing seg_loss
                # segment_scannet = self.convert_segment(scene_dict["global_segment"])
                # segment_scannet = scene_dict["segment"]

                for i in range(self.cfg.TTT_step):
                    # print(f'step {i}')
                    with auto_cast(
                        enabled=self.cfg.enable_amp, dtype=AMP_DTYPE[self.cfg.amp_dtype]
                    ):
                        # print('forward pass')
                        # output_dict = self.model(scene_dict, alternate_segment=segment_scannet)
                        output_dict = self.model(scene_dict)
                        # print('forward pass done')
                        loss = output_dict["loss"]
                        if "seg_loss" in output_dict.keys():
                            seg_loss = output_dict["seg_loss"]
                        print(f'step {i}: loss = {loss.item(): .6f}, cont_loss = {output_dict["contrastive_loss"].item(): .6f}')

                    if self.cfg.scene_log_interval > 0 and idx % self.cfg.scene_log_interval == 0:
                        # writer.add_scalar(
                        #     f"train_loss_scene{idx}/coord_loss",
                        #     output_dict["coord_loss"].item(), i)
                        # writer.add_scalar(
                        #     f"train_loss_scene{idx}/color_loss",
                        #     output_dict["color_loss"].item(), i)
                        writer.add_scalar(
                            f"train_loss_scene{idx}/contrastive_loss",
                            output_dict["contrastive_loss"].item(), i)
                        # writer.add_scalar(
                        #     f"train_loss_scene{idx}/total_entropy",
                        #     output_dict["total_entropy"].item(), i)
                        writer.add_scalar(
                            f"train_loss_scene{idx}/seg_loss",
                            output_dict["seg_loss"].item(), i)
                        writer.add_scalar(
                            f"train_loss_scene{idx}/loss",
                            output_dict["loss"].item(), i)
                        
                    self.optimizer.zero_grad()

                    if self.cfg.enable_amp:
                        if self.cfg.use_oracle_loss:
                            self.scaler.scale(seg_loss).backward()
                        else:
                            self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        if self.cfg.clip_grad is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.cfg.clip_grad
                            )
                        
                        self.scaler.step(self.optimizer)

                        scaler = self.scaler.get_scale()
                        self.scaler.update()
                        # print('scaler update: ', self.scaler._scale)
                        # if scaler <= self.scaler.get_scale():
                        #     self.scheduler.step()
                    else:
                        if self.cfg.use_oracle_loss:
                            seg_loss.backward()
                        else:
                            loss.backward()
                        if self.cfg.clip_grad is not None:
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), self.cfg.clip_grad
                            )

                        self.optimizer.step()
                        # self.scheduler.step()
                        
                    if self.cfg.empty_cache:
                        torch.cuda.empty_cache()

                    continue

                    # DEBUG: log the loss curve for some scenes
                    if (self.cfg.scene_log_interval > 0 and idx % self.cfg.scene_log_interval == 0) \
                                                        or self.cfg.log_iou_per_step:
                        
                        # DEBUG: another forward pass to log stats
                        # with auto_cast(
                        #     enabled=self.cfg.enable_amp, dtype=AMP_DTYPE[self.cfg.amp_dtype]
                        # ):
                        with torch.no_grad():
                            output_dict = self.model(scene_dict, alternate_segment=segment_scannet)
                            coord_loss = output_dict["coord_loss"]
                            color_loss = output_dict["color_loss"]
                            normal_loss = output_dict["normal_loss"]
                            total_entropy = output_dict["total_entropy"]
                            seg_loss = output_dict["seg_loss"]
                            loss = output_dict["loss"]

                        # DEBUG: log iou
                        assert "origin_segment" not in data_dict.keys()
                        pred = F.softmax(output_dict["seg_logits"], -1)
                        iou, _ = self.get_prediction_stats(pred, scene_dict['segment'])

                        # DEBUG: log the gradient angle
                        if self.cfg.log_gradient:
                            assert False
                            angle = self.get_gradient_angle(loss, seg_loss, self.model, self.optimizer)
                        else:
                            angle = 0.0
                        
                        del output_dict

                        # DEBUG: log iou for fragments
                        if self.cfg.log_iou_fragments:
                            frag_pred, _ = self.inference_fragment(fragment_list, segment.size)
                            frag_iou, _ = self.get_prediction_stats(frag_pred, segment)
                        else:
                            frag_iou = 0.0

                        if self.cfg.log_iou_per_step:
                            iou_meter_per_step[i].update(iou)
                            segloss_meter_per_step[i].update(seg_loss)
                            frag_iou_meter_per_step[i].update(frag_iou)
                            writer.add_scalar(
                                f"stats_per_step/iou_avg",
                                float(iou_meter_per_step[i].avg), i)
                            writer.add_scalar(
                                f"stats_per_step/seg_loss_avg",
                                float(segloss_meter_per_step[i].avg), i)
                            writer.add_scalar(
                                f"stats_per_step/fragment_iou_avg",
                                float(frag_iou_meter_per_step[i].avg), i)
                        
                        if self.cfg.scene_log_interval > 0 and idx % self.cfg.scene_log_interval == 0:
                            writer.add_scalar(
                                f"train_loss_scene{idx}/coord_loss",
                                coord_loss.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/color_loss",
                                color_loss.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/normal_loss",
                                normal_loss.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/total_entropy",
                                total_entropy.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/seg_loss",
                                seg_loss.item(), i)
                            writer.add_scalar(
                                f"train_loss_scene{idx}/loss",
                                loss.item(), i)
                                                
                            writer.add_scalar(
                                f"stats_per_scene_iou/scene{idx}_iou",
                                float(iou), i)
                        
                            writer.add_scalar(
                                f"stats_per_scene_fragment_avg_iou/scene{idx}_iou",
                                float(frag_iou), i)

                            writer.add_scalar(
                                f"stats_per_scene_angle/scene{idx}_angle_grad_aux_seg",
                                float(angle), i)
                    # DEBUG done
                
                pred, loss_record = self.inference_fragment(fragment_list, segment.size)
                loss, total_entropy, seg_loss = loss_record
                
                # writer.add_scalar(
                #     "loss/contrastive_loss",
                #     np.mean(contrastive_loss), idx)
                # writer.add_scalar(
                #     "loss/total_entropy",
                #     np.mean(total_entropy), idx)
                writer.add_scalar(
                    "loss/seg_loss",   
                    np.mean(seg_loss), idx)
                writer.add_scalar(
                    "loss/loss",
                    np.mean(loss), idx)
                
                ######### reinitalize model and optimizer #########
                self.optimizer.load_state_dict(optimizer_initial_state)
                self.scaler.load_state_dict(scaler_initial_state)
                if self.cfg.TTT_mode == 'standard':
                    self.model.load_state_dict(model_initial_state)
                    
                    logger.info(
                        "Standard mode. Reinitialize model for next scene."
                    )
                ###################################################

                if self.cfg.data.test.type == "ScanNetPPDataset":
                    pred = pred.topk(3, dim=1)[1].data.cpu().numpy()
                else:
                    pred = pred.max(1)[1].data.cpu().numpy()
                
                if "origin_segment" in data_dict.keys():
                    assert "inverse" in data_dict.keys()
                    pred = pred[data_dict["inverse"]]
                    segment = data_dict["origin_segment"]
                np.save(pred_save_path, pred)
            
            pred = self.convert_model_prediction(pred)
            
            intersection, union, target = intersection_and_union(
                pred, segment, self.n_target_classes, self.cfg.data.ignore_index
            )
            intersection_meter.update(intersection)
            union_meter.update(union)
            target_meter.update(target)
            record[data_name] = dict(
                intersection=intersection, union=union, target=target
            )

            if self.cfg.data.test.type == "S3DISDataset":
                # only test on s3dis
                categories = self.eval_class_ids if self.prediction_mapping is not None else [1,2,5,6,7,8,9,10]
                selected_classes = [
                    i for i in categories if union[i] != 0
                ]
                iou_class = intersection / (union + 1e-10)
                iou = (
                    self.mean_over_classes(iou_class)
                    if self.prediction_mapping is not None
                    else np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
                )
                acc = sum(intersection) / (sum(target) + 1e-10)
                m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            # elif self.cfg.data.test.type == "Matterport3DDataset":
            #     # categories = [0,1,4,5,6,7,8,9]
            #     categories = range(0, 20)
            #     selected_classes = [
            #         i for i in categories if union[i] != 0                
            #     ]
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            # elif self.cfg.data.test.type == "BIMNetDataset":
            #     # categories = [0, 1, 4, 5, 9, 10, 12]
            #     categories = [0, 1, 4, 5]
            #     selected_classes = [
            #         i for i in categories if union[i] != 0                
            #     ]
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            # elif self.cfg.data.test.type == "CbimsDataset":
            #     categories = [1, 4, 5, 7]
            #     selected_classes = [
            #         i for i in categories if union[i] != 0
            #     ]
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            # else:
            #     mask = union != 0
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[mask])
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum / (union_meter.sum + 1e-10))
            
            # if self.cfg.data.test.type == "BIMNetDataset":
            #     categories = [0, 1, 2, 3, 4, 5]
            #     selected_classes = [
            #         i for i in categories if union[i] != 0                
            #     ]
            #     iou_class = intersection / (union + 1e-10)
            #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            #     acc = sum(intersection) / (sum(target) + 1e-10)
            #     m_iou = np.mean(intersection_meter.sum[categories] / (union_meter.sum[categories] + 1e-10))

            else:
                mask = union != 0
                iou_class = intersection / (union + 1e-10)
                iou = (
                    self.mean_over_classes(iou_class)
                    if self.prediction_mapping is not None
                    else np.mean(iou_class[mask])
                )
                acc = sum(intersection) / (sum(target) + 1e-10)
                m_iou = self.mean_over_classes(intersection_meter.sum / (union_meter.sum + 1e-10))
            
            # m_acc = np.mean(intersection_meter.sum / (target_meter.sum + 1e-10))

            batch_time.update(time.time() - end)
            logger.info(
                "TTT: {} [{}/{}]-{} "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                # "Accuracy {acc:.4f} ({m_acc:.4f}) "
                "mIoU {iou:.4f} ({m_iou:.4f})".format(
                    data_name,
                    idx + 1,
                    len(self.test_loader),
                    segment.size,
                    batch_time=batch_time,
                    acc=acc,
                    # m_acc=m_acc,
                    iou=iou,
                    m_iou=m_iou,
                )
            )
            writer.add_scalar("test/iou",iou, idx)
            writer.add_scalar("test/miou", m_iou, idx)
            
            scene_names.append(data_name)
            ious.append(iou)
            m_ious.append(m_iou)
            
            # color_losses.append(color_loss)
            # normal_losses.append(normal_loss)
            # entropys.append(total_entropy)
        
        logger.info("Syncing ...")
        comm.synchronize()
        record_sync = comm.gather(record, dst=0)

        if comm.is_main_process():
            record = {}
            for _ in range(len(record_sync)):
                r = record_sync.pop()
                record.update(r)
                del r
            intersection = np.sum(
                [meters["intersection"] for _, meters in record.items()], axis=0
            )
            union = np.sum([meters["union"] for _, meters in record.items()], axis=0)
            target = np.sum([meters["target"] for _, meters in record.items()], axis=0)

            if self.cfg.data.test.type == "S3DISDataset":
                torch.save(
                    dict(intersection=intersection, union=union, target=target),
                    os.path.join(save_path, f"{self.test_loader.dataset.split}.pth"),
                )

            iou_class = intersection / (union + 1e-10)
            accuracy_class = intersection / (target + 1e-10)
            mIoU = self.mean_over_classes(iou_class)
            mAcc = self.mean_over_classes(accuracy_class)
            allAcc = sum(intersection) / (sum(target) + 1e-10)

            logger.info(
                "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}".format(
                    mIoU, mAcc, allAcc
                )
            )

            for i in self.eval_class_ids:
                logger.info(
                    "Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
                        idx=i,
                        name=self.cfg.data.names[i],
                        iou=iou_class[i],
                        accuracy=accuracy_class[i],
                    )
                )

            # if self.cfg.data.test.type != "ScanNetDataset":
            #     if self.cfg.data.test.type == "S3DISDataset":
            #         categories = [1,2,5,6,7,8,9,10]
            #         alternate_names = ["floor", "wall", "window", "door", "table", "chair", "sofa", "bookcase"]

            #     elif self.cfg.data.test.type == "Matterport3DDataset":
            #         categories = range(0, 20)
            #         alternate_names = self.cfg.data.names[i]

            #     elif self.cfg.data.test.type == "BIMNetDataset":
            #         categories = [0, 1, 4, 5]
            #         alternate_names = ["wall", "slab", "door", "window"]

            #     elif self.cfg.data.test.type == "BIMNetDataset":
            #         categories = [1, 4, 5, 7]
            #         alternate_names = ["floor", "door", "wall", "window"]

            #     else:
            #         assert False

            #     for i in range(len(categories)):
            #         logger.info(
            #             "Target_Class_{idx} - {name} Result: iou/accuracy {iou:.4f}/{accuracy:.4f}".format(
            #                 idx=i,
            #                 name=alternate_names[i],
            #                 iou=iou_class[categories[i]],
            #                 accuracy=accuracy_class[categories[i]],
            #             )
            #         )
            logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")
    

    def get_gradient_vector(self, loss, model, optim):
        '''
        WARNING: resets the gradient of the model
        '''
        optim.zero_grad()
        # TODO: set to None???
        # optim.zero_grad(set_to_none=True)

        if self.cfg.enable_amp:
            self.scaler.scale(loss).backward(retain_graph=True)
            # TODO: compute the angle without unscale?
            self.scaler.unscale_(optim)
            if self.cfg.clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.cfg.clip_grad
                )
            # WARNING: This affects the scaler
            self.scaler.update()
            # print('scaler update (skip): ', self.scaler._scale)
            # DO NOT CALL scaler.update() HERE
        else:
            loss.backward(retain_graph=True)
            if self.cfg.clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.cfg.clip_grad
                )

        # get the gradient (and copy to cpu)
        grad = []
        for param_group in optim.param_groups:
            for param in param_group['params']:
                if param.requires_grad:
                    if param.grad is not None:
                        grad.append(param.grad.cpu())
                    else:
                        grad.append(None)
        return grad
    

    def get_gradient_angle(self, loss1, loss2, model, optim):
        '''
        WARNING: resets the gradient of the model
        '''
        grad1 = self.get_gradient_vector(loss1, model, optim)
        grad2 = self.get_gradient_vector(loss2, model, optim)
        
        grad1, grad2 = tuple(zip(*[(x.view(-1), y.view(-1)) for x, y in zip(grad1, grad2) if x is not None and y is not None]))
        grad1, grad2 = torch.cat(grad1), torch.cat(grad2)
        assert grad1.shape[0] == grad2.shape[0]

        if (~torch.isfinite(grad1)).sum() + (~torch.isfinite(grad2)).sum() > 0:
            print(f'Warning: grad1 {torch.isnan(grad1).sum()} nans, {torch.isinf(grad1).sum()} infs, ' + \
                           f'grad2 {torch.isnan(grad2).sum()} nans, {torch.isinf(grad2).sum()} infs')
        angle = torch.nn.CosineSimilarity(dim=0)(grad1, grad2)
        return angle


    def get_prediction_stats(self, pred, segment):
        # seg_logits = output_dict["seg_logits"].clone()

        pred = pred.max(1)[1].data.cpu().numpy()

        if isinstance(segment, torch.Tensor):
            segment = segment.cpu().numpy()
        
        # print(pred.shape, segment.shape)
        pred = self.convert_model_prediction(pred)

        intersection, union, target = intersection_and_union(
            pred, segment, self.n_target_classes, self.cfg.data.ignore_index
        )

        # if self.cfg.data.test.type == "S3DISDataset":
        #     # only test on s3dis
        #     categories = [1,2,5,6,7,8,9,10]
        #     selected_classes = [
        #         c for c in categories if union[c] != 0
        #     ]
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
        #     acc = sum(intersection) / (sum(target) + 1e-10)

        # elif self.cfg.data.test.type == "Matterport3DDataset":
        #     # categories = [0,1,4,5,6,7,8,9]
        #     categories = range(0, 20)
        #     selected_classes = [
        #         c for c in categories if union[c] != 0
        #     ]
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
        #     acc = sum(intersection) / (sum(target) + 1e-10)

        # elif self.cfg.data.test.type == "BIMNetDataset":
        #     # categories = [0, 1, 4, 5, 9, 10, 12]
        #     categories = [0, 1, 4, 5]
        #     selected_classes = [
        #         c for c in categories if union[c] != 0
        #     ]
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
        #     acc = sum(intersection) / (sum(target) + 1e-10)

        # elif self.cfg.data.test.type == "CbimsDataset":
        #     categories = [1, 4, 5, 7]
        #     selected_classes = [
        #         i for i in categories if union[i] != 0
        #     ]
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
        #     acc = sum(intersection) / (sum(target) + 1e-10)
            
        # else:
        #     mask = union != 0
        #     iou_class = intersection / (union + 1e-10)
        #     iou = np.mean(iou_class[mask])
        #     acc = sum(intersection) / (sum(target) + 1e-10)

        if self.cfg.data.test.type == "BIMNetDataset":
            # categories = [0, 1, 4, 5, 9, 10, 12]
            categories = [0, 1, 2, 3, 4, 5]
            selected_classes = [
                c for c in categories if union[c] != 0
            ]
            iou_class = intersection / (union + 1e-10)
            iou = (
                self.mean_over_classes(iou_class)
                if self.prediction_mapping is not None
                else np.mean(iou_class[selected_classes]) if len(selected_classes) > 0 else 0.0
            )
            acc = sum(intersection) / (sum(target) + 1e-10)

        else:
            mask = union != 0
            iou_class = intersection / (union + 1e-10)
            iou = (
                self.mean_over_classes(iou_class)
                if self.prediction_mapping is not None
                else np.mean(iou_class[mask])
            )
            acc = sum(intersection) / (sum(target) + 1e-10)
        
        return iou, acc


    def convert_model_prediction(self, pred: torch.tensor) -> torch.tensor:
        # return pred

        def convert_labels(scannet_output, scannet_to_target, default_label):
            output = np.full_like(scannet_output, default_label)
            for scannet_label, target_label in scannet_to_target.items():
                # Set the corresponding S3DIS label where the ScanNet label matches
                output[scannet_output == scannet_label] = target_label
            return output
        
        if self.prediction_mapping is not None:
            return super().convert_model_prediction(pred)

        # Original cross-dataset mappings retained below for reference.
        # if self.cfg.data.test.type == "S3DISDataset":
            # ScanNet to S3DIS mapping
            # scannet_to_s3dis = {
                # 0: 2,   # wall
                # 1: 1,   # floor
                # 4: 8,   # chair
                # 5: 9,   # sofa
                # 6: 7,   # table
                # 7: 6,   # door
                # 9: 10,  # bookshelf -> bookcase
                # 8: 5,   # window
            # }
            # pred = convert_labels(pred, scannet_to_s3dis, default_label=12)

        # elif self.cfg.data.test.type == "Matterport3DDataset":
        #     # ScanNet to matterport3d mapping (almost identical)
        #     # print('mapping output to scannet')
        #     scannet_to_mp3d = {i: i for i in range(0, 20)}
        #     pred = convert_labels(pred, scannet_to_mp3d, default_label=21)

        # elif self.cfg.data.test.type == "BIMNetDataset":
        #     scannet_to_bimnet = {
        #         0: 0,   # wall
        #         1: 1,   # floor
        #         # 2: 9,   # cabinet -> furniture
        #         # 3: 9,   # bed     -> furniture
        #         # 4: 9,   # chair   -> furniture
        #         # 5: 9,   # sofa    -> furniture
        #         # 6: 9,   # table   -> furniture
        #         7: 4,   # door
        #         8: 5,   # window
        #         10: 0,  # picture -> wall
        #         # 11: 9,  # counter -> furniture
        #         # 13: 12, # curtain -> object
        #         # 15: 10, # shower curtain -> sanitary
        #         # 16: 10, # toilet  -> sanitary
        #         # 17: 10, # sink    -> sanitary
        #         # 18: 10, # bathtub -> sanitary
        #         # 10: 0,  # other -> ???
        #     }
        #     pred = convert_labels(pred, scannet_to_bimnet, default_label=13)
        # elif self.cfg.data.test.type == "CbimsDataset":
        #     scannet_to_cbims = {
        #         0: 5,   # wall
        #         1: 1,   # floor
        #         # 2: 12,  # cabinet -> furniture
        #         # 3: 12,  # bed     -> furniture
        #         # 4: 12,  # chair   -> furniture
        #         # 5: 12,  # sofa    -> furniture
        #         # 6: 12,  # table   -> furniture
        #         7: 4,   # door
        #         8: 7,   # window
        #         # 9: 12,  # bookshelf   -> furniture
        #         10: 5,  # picture -> wall
        #         # 11: 9,  # counter -> furniture
        #         # 12: 12, # desk    -> furniture
        #         # 13: 12, # curtain -> object
        #         # 14: 12, # refrigerator    -> furniture
        #         # 15: 10, # shower curtain  -> sanitary
        #         # 16: 10, # toilet  -> sanitary
        #         # 17: 10, # sink    -> sanitary
        #         # 18: 10, # bathtub -> sanitary
        #         # 19: 19, # other -> other
        #     }

        #     pred = convert_labels(pred, scannet_to_cbims, default_label=19)
        
        if self.cfg.data.test.type == "BIMNetDataset":
            scannet_to_bimnet = {
                0: 1,   # ceiling -> floor
                1: 1,   # floor
                2: 0,   # wall
                3: 2,   # beam
                4: 3,   # column
                5: 5,   # window
                6: 4,   # door
                7: 9,   # table
                8: 9,   # chair
                9: 9,   # sofa
                10: 9,  # bookcase
                11: 9,  # board
                12: 13,  # clutter
            }
            pred = convert_labels(pred, scannet_to_bimnet, default_label=13)
        return pred


    def convert_segment(self, segment: torch.tensor) -> torch.tensor:
        # return segment
    
        # if self.cfg.data.test.type == "S3DISDataset":
            # ScanNet to S3DIS mapping
            # scannet_to_s3dis = {
                # 0: 2,   # wall
                # 1: 1,   # floor
                # 4: 8,   # chair
                # 5: 9,   # sofa
                # 6: 7,   # table
                # 7: 6,   # door
                # 9: 10,  # bookshelf -> bookcase
                # 8: 5,   # window
            # }
            # segment_scannet = torch.full_like(segment, -1)
            # for scannet_label, s3dis_label in scannet_to_s3dis.items():
                # segment_scannet[segment == s3dis_label] = scannet_label

        # elif self.cfg.data.test.type == "Matterport3DDataset":
        #     # ScanNet to matterport3d mapping (almost identical)
        #     # print('mapping output to scannet')
        #     scannet_to_mp3d = {i: i for i in range(0, 20)}

        #     segment_scannet = torch.full_like(segment, -1)
        #     for scannet_label, mp3d_label in scannet_to_mp3d.items():
        #         segment_scannet[segment == mp3d_label] = scannet_label

        # elif self.cfg.data.test.type == "BIMNetDataset":
        #     # WARNING: THIS IS WRONG, does not matter with use_oracle_loss = False, fix it later
        #     scannet_to_bimnet = {
        #         0: 0,   # wall
        #         1: 1,   # floor
        #         # 2: 9,   # cabinet -> furniture
        #         # 3: 9,   # bed     -> furniture
        #         # 4: 9,   # chair   -> furniture
        #         # 5: 9,   # sofa    -> furniture
        #         # 6: 9,   # table   -> furniture
        #         7: 4,   # door
        #         8: 5,   # window
        #         # 10: 0,  # picture -> wall
        #         # 11: 9,  # counter -> furniture
        #         # 13: 12, # curtain -> object
        #         # 15: 10, # shower curtain -> sanitary
        #         # 16: 10, # toilet  -> sanitary
        #         # 17: 10, # sink    -> sanitary
        #         # 18: 10, # bathtub -> sanitary
        #         # 10: 0,  # other -> ???
        #     }
        #     segment_scannet = torch.full_like(segment, -1)
        #     for scannet_label, bimnet_label in scannet_to_bimnet.items():
        #         segment_scannet[segment == bimnet_label] = scannet_label

        # elif self.cfg.data.test.type == "CbimsDataset":
        #     scannet_to_cbims = {
        #         0: 5,   # wall
        #         1: 1,   # floor
        #         # 2: 12,  # cabinet -> furniture
        #         # 3: 12,  # bed     -> furniture
        #         # 4: 12,  # chair   -> furniture
        #         # 5: 12,  # sofa    -> furniture
        #         # 6: 12,  # table   -> furniture
        #         7: 4,   # door
        #         8: 7,   # window
        #         # 9: 12,  # bookshelf   -> furniture
        #         # 10: 5,  # picture -> wall
        #         # 11: 9,  # counter -> furniture
        #         # 12: 12, # desk    -> furniture
        #         # 13: 12, # curtain -> object
        #         # 14: 12, # refrigerator    -> furniture
        #         # 15: 10, # shower curtain  -> sanitary
        #         # 16: 10, # toilet  -> sanitary
        #         # 17: 10, # sink    -> sanitary
        #         # 18: 10, # bathtub -> sanitary
        #         # 19: 19, # other -> other
        #     }

        #     segment_scannet = torch.full_like(segment, -1)
        #     for scannet_label, cbims_label in scannet_to_cbims.items():
        #         segment_scannet[segment == cbims_label] = scannet_label

        # else:
            # WARNING: shallow copy should be enough
            # segment_scannet = segment

        # if self.cfg.data.test.type == "BIMNetDataset":
        #     scannet_to_bimnet = {
        #         0: 1,   # ceiling -> floor
        #         1: 1,   # floor
        #         2: 0,   # wall
        #         3: 2,   # beam
        #         4: 3,   # column
        #         5: 5,   # window
        #         6: 4,   # door
        #         7: 9,   # table
        #         8: 9,   # chair
        #         9: 9,   # sofa
        #         10: 9,  # bookcase
        #         11: 9,  # board
        #         12: 13,  # clutter
        #     }

        #     segment_scannet = torch.full_like(segment, -1)
        #     for scannet_label, cbims_label in scannet_to_bimnet.items():
        #         segment_scannet[segment == cbims_label] = scannet_label

        # else:
        #     # WARNING: shallow copy should be enough
        #     segment_scannet = segment

        # return segment_scannet

        return super().convert_segment(segment)

    def inference_fragment(self, fragment_list, n_points):
        """
        Inference on a list of fragments.
        """
        
        loss = []
        normal_loss = []
        color_loss = []
        coord_loss = []
        total_entropy = []
        seg_loss = []

        pred = torch.zeros((n_points, self.cfg.data.num_pred_classes)).cuda()
        # 循环单个场景中的多个fragment。可能有100个左右，13种增强，每个7-8个fragment
        for i in tqdm(range(len(fragment_list))):
            fragment_batch_size = 1
            s_i, e_i = i * fragment_batch_size, min(
                (i + 1) * fragment_batch_size, len(fragment_list)
            )
            input_dict = collate_fn(fragment_list[s_i:e_i])
            for key in input_dict.keys():
                if isinstance(input_dict[key], torch.Tensor):
                    input_dict[key] = input_dict[key].cuda(non_blocking=True)
            idx_part = input_dict["index"]

            with torch.no_grad():
                output_dict = self.model(input_dict)

                loss.append(output_dict["loss"].item())
                # contrastive_loss.append(output_dict["contrastive_loss"].item())
                # total_entropy.append(output_dict["total_entropy"].item())
                seg_loss.append(output_dict["seg_loss"].item())

                pred_part = output_dict["seg_logits"]
                pred_part = F.softmax(pred_part, -1)
                if self.cfg.empty_cache:
                    torch.cuda.empty_cache()
                bs = 0
                for be in input_dict["offset"]:
                    pred[idx_part[bs:be], :] += pred_part[bs:be]
                    bs = be

        return pred, (loss, total_entropy, seg_loss)


    @staticmethod
    def collate_fn(batch):
        return batch
