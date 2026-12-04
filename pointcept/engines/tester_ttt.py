"""
Scene TTT Testers

Author: Xiaoyang Wu (xiaoyang.wu.cs@gmail.com), Yujia Zhang (yujia.zhang.cs@gmail.com)
Please cite our work if the code is helpful to you.
"""

import copy
import os
import shutil
import time
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from packaging import version
from tensorboardX import SummaryWriter
from tqdm import tqdm

import pointcept.utils.comm as comm
from pointcept.datasets import collate_fn
from pointcept.utils.logger import get_root_logger
from pointcept.utils.misc import AverageMeter, intersection_and_union, make_dirs
from pointcept.utils.optimizer import build_optimizer

from .test import TESTERS, TesterBase

AMP_DTYPE = dict(
    float16=torch.float16,
    bfloat16=torch.bfloat16,
)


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
