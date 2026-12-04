"""
TTT-KD Testers

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com), Yujia Zhang (yujia.zhang.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import copy
import os
import time
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from packaging import version
from tqdm import tqdm

import pointcept.utils.comm as comm
from pointcept.datasets import collate_fn
from pointcept.utils.logger import get_root_logger
from pointcept.utils.misc import (
    AverageMeter,
    intersection_and_union,
    intersection_and_union_gpu,
    make_dirs,
)
from pointcept.utils.optimizer import build_optimizer

from .test import TESTERS, TesterBase

AMP_DTYPE = dict(
    float16=torch.float16,
    bfloat16=torch.bfloat16,
)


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
