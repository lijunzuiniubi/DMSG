"""
COSeg Training script.

"""
import os
import sys
import csv
import subprocess
import shlex
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import os
import time
import random
import numpy as np
import argparse
import shutil
import copy

import torch
import torch.backends.cudnn as cudnn
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.multiprocessing as mp
import torch.distributed as dist
import torch.optim.lr_scheduler as lr_scheduler
from tensorboardX import SummaryWriter
from functools import partial

from util import config
from util.s3dis_fs import S3DIS_FS, S3DIS_FS_TEST, S3DIS_FSForVIS
from util.scannet_v2_fs import Scannetv2_FS, Scannetv2_FS_TEST , Scannet_FSForVIS
from util.common_util import (
    AverageMeter,
    find_free_port,
)
from util.data_util import (
    collate_fn_limit_fs,
    collate_fn_limit_fs_train,
)
from util import transform
from util.logger import get_logger

from util.lr import MultiStepWithWarmup, PolyLR
from util.common_util import load_pretrain_checkpoint, evaluate_metric
from model.DMSS import DMSS
import wandb


# ====================== 新增：显存监控类 ======================
class MemoryMonitor:
    def __init__(self, device=0, save_path="./", phase="train"):
        """
        显存监控类，获取显卡实时显存占用并保存到CSV
        :param device: GPU设备ID
        :param save_path: CSV保存路径
        :param phase: 阶段（train/val），区分保存文件
        """
        self.device = device
        self.save_path = save_path
        self.phase = phase
        self.csv_file = os.path.join(save_path, f"{phase}_memory.csv")

        # 显存记录
        self.memory_records = []  # 存储每个batch的实时显存 (MB)
        self.peak_memory = 0      # 峰值显存 (MB)
        self.avg_memory = 0       # 平均显存 (MB)
        self.min_memory = float('inf')  # 最小显存 (MB)

        # 初始化CSV文件（仅主进程执行）
        self._init_csv()

    def _init_csv(self):
        """初始化CSV文件，写入表头"""
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

        # 仅当文件不存在时写入表头
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'epoch', 'batch_idx', 'real_time_mem_mb',
                    'avg_mem_mb', 'peak_mem_mb', 'min_mem_mb'
                ])

    def _get_gpu_real_memory(self):
        """
        获取显卡实时显存占用（nvidia-smi显示的真实值）
        :return: 实时显存占用 (MB)
        """
        try:
            # 调用nvidia-smi获取指定GPU的显存使用
            cmd = f"nvidia-smi --id={self.device} --query-gpu=memory.used --format=csv,nounits,noheader"
            result = subprocess.check_output(shlex.split(cmd), encoding='utf-8')
            real_mem = float(result.strip())
            return real_mem
        except Exception as e:
            # 失败时返回PyTorch已分配显存作为备用
            print(f"获取实时显存失败，使用PyTorch已分配显存替代: {e}")
            return torch.cuda.memory_allocated(self.device) / 1024 / 1024

    def reset(self):
        """重置显存统计"""
        self.memory_records = []
        self.peak_memory = 0
        self.avg_memory = 0
        self.min_memory = float('inf')

    def record(self, epoch, batch_idx):
        """
        记录当前批次的显存，并更新统计值
        :param epoch: 当前epoch
        :param batch_idx: 当前batch索引
        """
        # 获取实时显存
        current_mem = self._get_gpu_real_memory()
        self.memory_records.append(current_mem)

        # 更新统计值
        self.peak_memory = max(self.peak_memory, current_mem)
        self.min_memory = min(self.min_memory, current_mem)
        self.avg_memory = np.mean(self.memory_records) if self.memory_records else 0

        # 写入CSV
        self._write_to_csv(epoch, batch_idx, current_mem)

    def _write_to_csv(self, epoch, batch_idx, current_mem):
        """写入当前批次的显存数据到CSV"""
        with open(self.csv_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch + 1,  # epoch从1开始
                batch_idx + 1,  # batch从1开始
                round(current_mem, 2),
                round(self.avg_memory, 2),
                round(self.peak_memory, 2),
                round(self.min_memory, 2)
            ])

    def get_stats(self):
        """获取当前阶段的显存统计结果"""
        return {
            'avg_mem_mb': round(self.avg_memory, 2),
            'peak_mem_mb': round(self.peak_memory, 2),
            'min_mem_mb': round(self.min_memory, 2),
            'total_batches': len(self.memory_records)
        }
# ====================== 显存监控类结束 ======================


def get_parser():
    parser = argparse.ArgumentParser(
        description="PyTorch Point Cloud Semantic Segmentation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="COSeg-main2/COSeg-main/config/scannetv2_COSeg_fs.yaml",
        help="config file",
    )
    parser.add_argument(
        "opts",
        help="see config/s3dis_COSeg_fs.yaml for all options",
        default=None,
        nargs=argparse.REMAINDER,
    )
    args = parser.parse_args()
    assert args.config is not None
    cfg = config.load_cfg_from_cfg_file(args.config)
    if args.opts is not None:
        cfg = config.merge_cfg_from_list(cfg, args.opts)
    return cfg


def worker_init_fn(worker_id):
    random.seed(args.manual_seed + worker_id)


def main_process():
    return not args.multiprocessing_distributed or (
        args.multiprocessing_distributed
        and args.rank % args.ngpus_per_node == 0
    )


def main():
    args = get_parser()
    print("args.weight",args.weight)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
        str(x) for x in args.train_gpu
    )

    if not os.path.exists(args['save_path']):
        os.makedirs(args['save_path'])

    if args['manual_seed'] is not None:
        random.seed(args.manual_seed)
        np.random.seed(args.manual_seed)
        torch.manual_seed(args.manual_seed)
        torch.cuda.manual_seed(args.manual_seed)
        torch.cuda.manual_seed_all(args.manual_seed)
        cudnn.benchmark = False
        cudnn.deterministic = True
    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])
    args.distributed = args.world_size > 1 or args.multiprocessing_distributed
    args.ngpus_per_node = len(args.train_gpu)
    if len(args.train_gpu) == 1:
        args.sync_bn = False
        args.distributed = False
        args.multiprocessing_distributed = False
    if args.multiprocessing_distributed:
        port = find_free_port()
        args.dist_url = f"tcp://127.0.0.1:{port}"
        args.world_size = args.ngpus_per_node * args.world_size
        mp.spawn(
            main_worker,
            nprocs=args.ngpus_per_node,
            args=(args.ngpus_per_node, args),
        )
    else:
        main_worker(args.train_gpu, args.ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, argss):
    global args, best_iou
    args, best_iou = argss, 0
    if args.distributed:
        torch.cuda.set_device(gpu)
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(
            backend=args.dist_backend,
            init_method=args.dist_url,
            world_size=args.world_size,
            rank=args.rank,
        )

    # ====================== 新增：初始化显存监控器 ======================
    train_memory_monitor = None
    val_memory_monitor = None
    if main_process():
        # 仅主进程初始化显存监控器（使用第一个GPU设备）
        train_memory_monitor = MemoryMonitor(
            device=args.train_gpu[0],
            save_path=args.save_path,
            phase="train"
        )
        val_memory_monitor = MemoryMonitor(
            device=args.train_gpu[0],
            save_path=args.save_path,
            phase="val"
        )
    # =================================================================

    if main_process():
        global logger, writer
        logger = get_logger(args.save_path)
        writer = SummaryWriter(args.save_path)
        if args.vis:
            wandb.init(
                project="COSeg",
                name=os.path.basename(args.save_path),
                config=args,
            )

    # get model
    model = DMSS(args)

    # ---- 测试 FLOPs 和 Params（最终版：适配所有thop版本+彻底避坑）----
    from thop import profile, clever_format
    import torch
    import torch.nn as nn
    import traceback

    def count_activation_hook(m, x, y):
        """
        通用激活层计数钩子：解决total_ops/total_params双属性报错
        适用于LeakyReLU/ReLU/ReLU6/Sigmoid/GELU等所有逐元素激活层
        """
        # 逐元素操作FLOPs=输出总元素数，初始化total_ops
        m.total_ops = torch.tensor([int(y.numel())], dtype=torch.float32)
        # 激活层无任何可训练参数，total_params直接设0
        m.total_params = torch.tensor([0], dtype=torch.float32)

    if main_process():  # 仅主进程执行，分布式不重复计算
        try:
            # 1. 注册所有易报错的激活层钩子（一次性避坑）
            custom_ops = {
                nn.LeakyReLU: count_activation_hook,
                nn.ReLU: count_activation_hook,
                nn.ReLU6: count_activation_hook,
                nn.PReLU: count_activation_hook,
                nn.Sigmoid: count_activation_hook,
                nn.GELU: count_activation_hook,
                nn.Tanh: count_activation_hook,
            }

            # 2. 模型预处理：适配DDP+安全设为eval+CUDA
            calc_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
            calc_model.eval()
            if not next(calc_model.parameters()).is_cuda:
                calc_model = calc_model.cuda()
            device = next(calc_model.parameters()).device  # 自动匹配模型设备，更灵活

            # 3. 构造点云模型输入（和model.forward参数顺序严格一致）
            support_offset = torch.tensor([0, 4096], dtype=torch.int32, device=device)
            query_offset = torch.tensor([0, 4096], dtype=torch.int32, device=device)
            support_x = torch.randn(4096, 9, device=device)  # 4096点+9维特征（xyz+rgb+normal）
            query_x = torch.randn(4096, 9, device=device)
            support_y = torch.zeros(4096, dtype=torch.long, device=device)
            query_y = torch.zeros(4096, dtype=torch.long, device=device)
            support_base_y = torch.zeros_like(support_y, device=device)
            query_base_y = torch.zeros_like(query_y, device=device)
            sampled_classes = torch.tensor([0], dtype=torch.int32, device=device)

            # 4. 包装输入（严格匹配model.forward参数顺序，不可修改）
            model_inputs = (
                support_offset, support_x, support_y,
                query_offset, query_x, query_y, 0,
                support_base_y, query_base_y, sampled_classes
            )

            # 5. 计算FLOPs/Params（删除ignore_modules，适配所有thop版本）
            with torch.no_grad():
                flops, params = profile(
                    calc_model,
                    inputs=model_inputs,
                    custom_ops=custom_ops,
                    verbose=False  # 关闭冗余打印
                )

            # 6. 格式化输出（G/M/K自动适配，保留3位小数）
            flops_fmt, params_fmt = clever_format([flops, params], "%.3f")
            print("=" * 80)
            print(f"✅ FLOPs/Params计算成功！")
            print(f"📊 模型总FLOPs: {flops_fmt} FLOPs")
            print(f"📊 模型总参数量: {params_fmt}")
            print("=" * 80)

        except Exception as e:
            print("=" * 80)
            print(f"❌ FLOPs/Params计算失败！错误信息：{str(e)}")
            print("📜 详细报错栈：")
            traceback.print_exc()
            print("=" * 80)
    # ---- FLOPs 测试结束 ----



    # set optimizer优化器
    if args.optimizer == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=args.base_lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    elif args.optimizer == "AdamW":
        defaults = {}
        defaults["lr"] = args.base_lr

        params = []
        memo = set()

        for module_name, module in model.named_modules():
            for module_param_name, value in module.named_parameters(
                recurse=False
            ):
                if not value.requires_grad:
                    continue
                if value in memo:
                    continue
                memo.add(value)
                hyperparams = copy.copy(defaults)

                params.append({"params": [value], **hyperparams})

        optimizer = torch.optim.AdamW(
            params, lr=args.base_lr, weight_decay=args.weight_decay
        )

    if main_process():
        logger.info(args)
        logger.info("=> creating model ...")
        logger.info(model)
        logger.info(
            "#Model parameters: {}".format(
                sum([x.nelement() for x in model.parameters()])
            )
        )
        if args.get("max_grad_norm", None):
            logger.info("args.max_grad_norm = {}".format(args.max_grad_norm))

    if args.distributed:
        args.workers = int(
            (args.workers + ngpus_per_node - 1) / ngpus_per_node
        )
        if args.sync_bn:
            if main_process():
                logger.info("use SyncBN")
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = model.cuda()
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[gpu], find_unused_parameters=True
        )
    else:
        model = model.cuda()

    if args.pretrain_backbone:
        model = load_pretrain_checkpoint(model, args.pretrain_backbone, gpu)

    if args.weight:
        if os.path.isfile(args.weight):
            if main_process():
                logger.info("=> loading weight '{}'".format(args.weight))
            checkpoint = torch.load(args.weight)
            pretrained_dict = checkpoint["state_dict"]
            if not isinstance(
                model, torch.nn.parallel.DistributedDataParallel
            ):
                pretrained_dict = {
                    k.replace("module.", ""): v
                    for k, v in pretrained_dict.items()
                }

            model.load_state_dict(pretrained_dict, strict=False)
            if main_process():
                logger.info("=> loaded weight '{}'".format(args.weight))
        else:
            logger.info("=> no weight found at '{}'".format(args.weight))

    if args.resume:
        if os.path.isfile(args.resume):
            if main_process():
                logger.info("=> loading checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(
                args.resume, map_location=lambda storage, loc: storage.cuda()
            )
            args.start_epoch = checkpoint["epoch"]
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler_state_dict = checkpoint["scheduler"]
            best_iou = checkpoint["best_iou"]
            if main_process():
                logger.info(
                    "=> loaded checkpoint '{}' (epoch {})".format(
                        args.resume, checkpoint["epoch"]
                    )
                )
        else:
            if main_process():
                logger.info(
                    "=> no checkpoint found at '{}'".format(args.resume)
                )

    val_transform = None
    if args.data_name == "s3dis":
        if args.forvis:
            val_data = S3DIS_FSForVIS(
                split="test",
                data_root=args.data_root,
                voxel_size=args.voxel_size,
                voxel_max=args.voxel_max,
                transform=val_transform,
                cvfold=args.cvfold,
                num_episode=args.num_episode,
                n_way=args.n_way,
                k_shot=args.k_shot,
                n_queries=args.n_queries,
                target_class=args.target_class,
            )
        else:
            val_data = S3DIS_FS_TEST(
                split=args.eval_split,
                data_root=args.data_root,
                voxel_size=args.voxel_size,
                voxel_max=args.voxel_max,
                transform=val_transform,
                cvfold=args.cvfold,
                num_episode=args.num_episode,
                n_way=args.n_way,
                k_shot=args.k_shot,
                n_queries=args.n_queries,
                num_episode_per_comb=args.num_episode_per_comb,
            )
        valid_calsses = list(val_data.classes)

    elif args.data_name == "scannetv2":
        if args.forvis:
            val_data = Scannet_FSForVIS(
                split="test",
                data_root=args.data_root,
                voxel_size=args.voxel_size,
                voxel_max=args.voxel_max,
                transform=val_transform,
                cvfold=args.cvfold,
                num_episode=args.num_episode,
                n_way=args.n_way,
                k_shot=args.k_shot,
                n_queries=args.n_queries,
                target_class=args.target_class,
            )
        else:
            val_data =  Scannetv2_FS_TEST(
                split=args.eval_split,
                data_root=args.data_root,
                voxel_size=args.voxel_size,
                voxel_max=args.voxel_max,
                transform=val_transform,
                cvfold=args.cvfold,
                num_episode=args.num_episode,
                n_way=args.n_way,
                k_shot=args.k_shot,
                n_queries=args.n_queries,
                num_episode_per_comb=args.num_episode_per_comb,
            )
        valid_calsses = list(val_data.classes)
    else:
        raise ValueError(
            "The dataset {} is not supported.".format(args.data_name)
        )

    if not args.forvis:
        if main_process():
            logger.info(
                "The main process prepares test data while other processes wait..."
            )
            val_data.prepare_test_data()

        if args.distributed:
            dist.barrier()
            val_data.prepare_test_data()

    if args.distributed:
        val_sampler = torch.utils.data.distributed.DistributedSampler(val_data)
    else:
        val_sampler = None
    val_loader = torch.utils.data.DataLoader(
        val_data,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        sampler=val_sampler,
        collate_fn=partial(
            collate_fn_limit_fs, include_scene_names=args.forvis
        ),
    )

    if args.test:
        # ====================== 测试模式下调用validate ======================
        if main_process():
            val_memory_monitor.reset()
        loss_val, mIoU_val, mAcc_val, allAcc_val = validate(
            val_loader, model, valid_calsses, val_memory_monitor, epoch=0  # 测试模式epoch设为0
        )
        # =================================================================
        if main_process():
            writer.close()
            logger.info("==>Test done!")
        return

    if args.data_name == "s3dis":
        train_transform = None
        if args.aug:
            jitter_sigma = args.get("jitter_sigma", 0.01)
            jitter_clip = args.get("jitter_clip", 0.05)
            if main_process():
                logger.info("augmentation all")
                logger.info(
                    "jitter_sigma: {}, jitter_clip: {}".format(
                        jitter_sigma, jitter_clip
                    )
                )
            train_transform = transform.Compose(
                [
                    transform.RandomRotate(
                        along_z=args.get("rotate_along_z", True)
                    ),
                    transform.RandomScale(
                        scale_low=args.get("scale_low", 0.8),
                        scale_high=args.get("scale_high", 1.2),
                    ),
                    transform.RandomJitter(
                        sigma=jitter_sigma, clip=jitter_clip
                    ),
                    transform.RandomDropColor(
                        color_augment=args.get("color_augment", 0.0)
                    ),
                ]
            )
        train_data = S3DIS_FS(
            split="train",
            data_root=args.data_root,
            voxel_size=args.voxel_size,
            voxel_max=args.voxel_max,
            transform=train_transform,
            shuffle_index=True,
            loop=args.loop,
            cvfold=args.cvfold,
            num_episode=args.num_episode,
            n_way=args.n_way,
            k_shot=args.k_shot,
            n_queries=args.n_queries,
        )
        train_calsses = list(train_data.classes)
    elif args.data_name == "scannetv2":
        train_transform = None
        if args.aug:
            if main_process():
                logger.info("use Augmentation")
            train_transform = transform.Compose(
                [
                    transform.RandomRotate(
                        along_z=args.get("rotate_along_z", True)
                    ),
                    transform.RandomScale(
                        scale_low=args.get("scale_low", 0.8),
                        scale_high=args.get("scale_high", 1.2),
                    ),
                    transform.RandomDropColor(
                        color_augment=args.get("color_augment", 0.0)
                    ),
                ]
            )

        train_data = Scannetv2_FS(
            split="train",
            data_root=args.data_root,
            voxel_size=args.voxel_size,
            voxel_max=args.voxel_max,
            transform=train_transform,
            shuffle_index=True,
            loop=args.loop,
            cvfold=args.cvfold,
            num_episode=args.num_episode,
            n_way=args.n_way,
            k_shot=args.k_shot,
            n_queries=args.n_queries,
        )
        train_calsses = list(train_data.classes)
    else:
        raise ValueError(
            "The dataset {} is not supported.".format(args.data_name)
        )

    if main_process():
        logger.info("Train Classes: {}".format(train_calsses))
        logger.info("train_data samples: '{}'".format(len(train_data)))
    if args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_data
        )
    else:
        train_sampler = None
    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=1,
        shuffle=(train_sampler is None),
        num_workers=args.workers,
        pin_memory=True,
        sampler=train_sampler,
        collate_fn=collate_fn_limit_fs_train,
    )

    # set scheduler
    if args.scheduler == "MultiStepWithWarmup":
        assert args.scheduler_update == "step"
        if main_process():
            logger.info(
                "scheduler: MultiStepWithWarmup. scheduler_update: {}".format(
                    args.scheduler_update
                )
            )
        iter_per_epoch = len(train_loader)
        milestones = [
            int(args.epochs * 0.6) * iter_per_epoch,
            int(args.epochs * 0.8) * iter_per_epoch,
        ]
        scheduler = MultiStepWithWarmup(
            optimizer,
            milestones=milestones,
            gamma=0.1,
            warmup=args.warmup,
            warmup_iters=args.warmup_iters,
            warmup_ratio=args.warmup_ratio,
        )
    elif args.scheduler == "MultiStep":
        assert args.scheduler_update == "epoch"
        milestones = (
            [int(x) for x in args.milestones.split(",")]
            if hasattr(args, "milestones")
            else [int(args.epochs * 0.6), int(args.epochs * 0.8)]
        )
        gamma = args.gamma if hasattr(args, "gamma") else 0.1
        if main_process():
            logger.info(
                "scheduler: MultiStep. scheduler_update: {}. milestones: {}, gamma: {}".format(
                    args.scheduler_update, milestones, gamma
                )
            )
        scheduler = lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=gamma
        )

    if args.resume and os.path.isfile(args.resume):
        scheduler.load_state_dict(scheduler_state_dict)
        print("resume scheduler")

    ###################
    # start training #
    ###################

    if args.use_amp:
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            train_sampler.set_epoch(epoch)

        # ====================== 训练阶段显存监控重置 ======================
        if main_process():
            train_memory_monitor.reset()
        # =================================================================

        loss_train, mIoU_train, mAcc_train, allAcc_train = train(
            train_loader,
            model,
            optimizer,
            epoch,
            scaler,
            scheduler,
            train_calsses,
            train_memory_monitor,  # 传入训练显存监控器
        )

        # ====================== 打印训练阶段显存统计 ======================
        if main_process():
            train_mem_stats = train_memory_monitor.get_stats()
            logger.info(
                f"Train Memory Stats (Epoch {epoch+1}): "
                f"Avg={train_mem_stats['avg_mem_mb']}MB, "
                f"Peak={train_mem_stats['peak_mem_mb']}MB, "
                f"Min={train_mem_stats['min_mem_mb']}MB"
            )
        # =================================================================

        if args.scheduler_update == "epoch":
            scheduler.step()
        epoch_log = epoch + 1

        if main_process():
            writer.add_scalar("loss_train", loss_train, epoch_log)
            writer.add_scalar("mIoU_train", mIoU_train, epoch_log)
            writer.add_scalar("mAcc_train", mAcc_train, epoch_log)
            writer.add_scalar("allAcc_train", allAcc_train, epoch_log)

        is_best = False
        if args.evaluate and (epoch_log % args.eval_freq == 0):
            # ====================== 验证阶段显存监控重置 ======================
            if main_process():
                val_memory_monitor.reset()
            # =================================================================

            loss_val, mIoU_val, mAcc_val, allAcc_val = validate(
                val_loader, model, valid_calsses, val_memory_monitor, epoch=epoch  # 传入epoch
            )

            # ====================== 打印验证阶段显存统计 ======================
            if main_process():
                val_mem_stats = val_memory_monitor.get_stats()
                logger.info(
                    f"Val Memory Stats (Epoch {epoch+1}): "
                    f"Avg={val_mem_stats['avg_mem_mb']}MB, "
                    f"Peak={val_mem_stats['peak_mem_mb']}MB, "
                    f"Min={val_mem_stats['min_mem_mb']}MB"
                )
            # =================================================================

            if main_process():
                writer.add_scalar("loss_val", loss_val, epoch_log)
                writer.add_scalar("mIoU_val", mIoU_val, epoch_log)
                writer.add_scalar("mAcc_val", mAcc_val, epoch_log)
                writer.add_scalar("allAcc_val", allAcc_val, epoch_log)
                is_best = mIoU_val > best_iou
                best_iou = max(best_iou, mIoU_val)

        if (epoch_log % args.save_freq == 0) and main_process():
            if not os.path.exists(args.save_path + "/model/"):
                os.makedirs(args.save_path + "/model/")
            filename = args.save_path + "/model/model_last.pth"
            logger.info("Saving checkpoint to: " + filename)
            torch.save({"state_dict": model.state_dict()}, filename)
            if is_best:
                logger.info("Is best")
                shutil.copyfile(
                    filename, args.save_path + "/model/model_best.pth"
                )

    if main_process():
        writer.close()
        logger.info("==>Training done!\nBest Iou: %.3f" % (best_iou))


def train(
    train_loader, model, optimizer, epoch, scaler, scheduler, train_calsses, memory_monitor=None
):
    """
    训练函数
    :param memory_monitor: 训练阶段显存监控器
    """
    batch_time = AverageMeter()
    data_time = AverageMeter()
    loss_meter = AverageMeter()
    intersection_meter = AverageMeter()
    union_meter = AverageMeter()
    target_meter = AverageMeter()
    model.train()
    end = time.time()
    max_iter = args.epochs * len(train_loader)

    for i, (
        support_x,
        support_base_y,
        support_y,
        support_offset,
        query_x,
        query_base_y,
        query_y,
        query_offset,
        sampled_classes,
    ) in enumerate(train_loader):
        data_time.update(time.time() - end)

        query_y = query_y.cuda(non_blocking=True)

        use_amp = args.use_amp
        with torch.amp.autocast('cuda',enabled=use_amp):
            output, loss = model(
                support_offset,
                support_x,
                support_y,
                query_offset,
                query_x,
                query_y,
                epoch,
                support_base_y=support_base_y,
                query_base_y=query_base_y,
                sampled_classes=sampled_classes,
            )

        optimizer.zero_grad()

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if args.scheduler_update == "step":
            scheduler.step()

        output = output.max(1)[1].squeeze(0)
        n = query_y.size(0)
        if args.multiprocessing_distributed:
            loss *= n
            count = query_y.new_tensor([n], dtype=torch.long)
            dist.all_reduce(loss), dist.all_reduce(count)
            n = count.item()
            loss /= n

        intersection, union, target = evaluate_metric(
            output, query_y, sampled_classes, train_calsses, args.ignore_label
        )
        if args.multiprocessing_distributed:
            dist.all_reduce(intersection), dist.all_reduce(
                union
            ), dist.all_reduce(target)
        intersection, union, target = (
            intersection.cpu().numpy(),
            union.cpu().numpy(),
            target.cpu().numpy(),
        )
        intersection_meter.update(intersection), union_meter.update(
            union
        ), target_meter.update(target)

        accuracy = sum(intersection_meter.val) / (
            sum(target_meter.val) + 1e-10
        )
        miou = np.mean(intersection_meter.val / (union_meter.val + 1e-10))
        loss_meter.update(loss.item(), n)
        batch_time.update(time.time() - end)
        end = time.time()

        # calculate remain time
        current_iter = epoch * len(train_loader) + i + 1
        remain_iter = max_iter - current_iter
        remain_time = remain_iter * batch_time.avg
        t_m, t_s = divmod(remain_time, 60)
        t_h, t_m = divmod(t_m, 60)
        remain_time = "{:02d}:{:02d}:{:02d}".format(
            int(t_h), int(t_m), int(t_s)
        )

        # ====================== 记录训练批次显存 ======================
        if main_process() and memory_monitor is not None:
            memory_monitor.record(epoch, i)
        # =================================================================

        if (i + 1) % args.print_freq == 0 and main_process():
            lr = scheduler.get_last_lr()
            if isinstance(lr, list):
                lr = [round(x, 8) for x in lr]
                lr = max(lr)
            elif isinstance(lr, float):
                lr = round(lr, 8)
            logger.info(
                "Epoch: [{}/{}][{}/{}] "
                "Data {data_time.val:.3f} ({data_time.avg:.3f}) "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Remain {remain_time} "
                "Loss {loss_meter.val:.4f} "
                "Lr: {lr} "
                "Accuracy {accuracy:.4f} "
                "miou {miou:.4f}.".format(
                    epoch + 1,
                    args.epochs,
                    i + 1,
                    len(train_loader),
                    batch_time=batch_time,
                    data_time=data_time,
                    remain_time=remain_time,
                    loss_meter=loss_meter,
                    lr=lr,
                    accuracy=accuracy,
                    miou=miou,
                )
            )
        if main_process():
            writer.add_scalar("loss_train_batch", loss_meter.val, current_iter)
            writer.add_scalar(
                "mIoU_train_batch",
                np.mean(intersection / (union + 1e-10)),
                current_iter,
            )
            writer.add_scalar(
                "mAcc_train_batch",
                np.mean(intersection / (target + 1e-10)),
                current_iter,
            )
            writer.add_scalar("allAcc_train_batch", accuracy, current_iter)

    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    accuracy_class = intersection_meter.sum / (target_meter.sum + 1e-10)
    mIoU = np.mean(iou_class)
    mAcc = np.mean(accuracy_class)
    allAcc = sum(intersection_meter.sum) / (sum(target_meter.sum) + 1e-10)
    if main_process():
        logger.info(
            "Train result at epoch [{}/{}]: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}.".format(
                epoch + 1, args.epochs, mIoU, mAcc, allAcc
            )
        )
    return loss_meter.avg, mIoU, mAcc, allAcc


def validate(val_loader, model, valid_calsses, memory_monitor=None, epoch=0):
    """
    验证函数
    :param memory_monitor: 验证阶段显存监控器
    :param epoch: 当前epoch（用于显存记录）
    """
    if main_process():
        logger.info(">>>>>>>>>>>>>>>> Start Evaluation >>>>>>>>>>>>>>>>")
    batch_time = AverageMeter()
    data_time = AverageMeter()
    loss_meter = AverageMeter()
    intersection_meter = AverageMeter()
    union_meter = AverageMeter()
    target_meter = AverageMeter()

    if args.forvis:
        target_class = args.target_class
        pred_path = os.path.join(args.vis_save_path, target_class)
        os.makedirs(pred_path, exist_ok=True)

    torch.cuda.empty_cache()
    model.eval()
    end = time.time()
    for i, batch in enumerate(val_loader):
        if args.forvis:
            (
                support_x,
                support_y,
                support_offset,
                query_x,
                query_y,
                query_offset,
                sampled_classes,
                scene_names,
            ) = batch
        else:
            (
                support_x,
                support_y,
                support_offset,
                query_x,
                query_y,
                query_offset,
                sampled_classes,
            ) = batch

        data_time.update(time.time() - end)

        query_y = query_y.cuda(non_blocking=True)

        with torch.no_grad():
            output, loss = model(
                support_offset,
                support_x,
                support_y,
                query_offset,
                query_x,
                query_y,
                5,
                sampled_classes=sampled_classes,
            )

        output = output.max(1)[1].squeeze(0)
        n = query_y.size(0)
        if args.multiprocessing_distributed:
            loss *= n
            count = query_y.new_tensor([n], dtype=torch.long)
            dist.all_reduce(loss), dist.all_reduce(count)
            n = count.item()
            loss /= n

        intersection, union, target = evaluate_metric(
            output, query_y, sampled_classes, valid_calsses, args.ignore_label
        )

        if args.forvis:
            query_name = scene_names[0]
            support_name = scene_names[1]
            save_dir = os.path.join(pred_path, f"{query_name}_{support_name}")
            os.makedirs(save_dir, exist_ok=True)
            np.save(
                os.path.join(save_dir, "query.npy"),
                query_x.cpu().numpy(),
            )
            np.save(
                os.path.join(save_dir, "querylb.npy"),
                query_y.cpu().numpy(),
            )
            np.save(
                os.path.join(save_dir, "sup.npy"),
                support_x.cpu().numpy(),
            )
            np.save(
                os.path.join(save_dir, "suplb.npy"),
                support_y.cpu().numpy(),
            )
            np.save(
                os.path.join(save_dir, "pred.npy"),
                output.cpu().numpy(),
            )
            torch.cuda.empty_cache()

        if args.multiprocessing_distributed:
            dist.all_reduce(intersection), dist.all_reduce(
                union
            ), dist.all_reduce(target)
        intersection, union, target = (
            intersection.cpu().numpy(),
            union.cpu().numpy(),
            target.cpu().numpy(),
        )
        intersection_meter.update(intersection), union_meter.update(
            union
        ), target_meter.update(target)

        accuracy = sum(intersection_meter.val) / (
            sum(target_meter.val) + 1e-10
        )
        loss_meter.update(loss.item(), n)
        batch_time.update(time.time() - end)
        end = time.time()

        # ====================== 记录验证批次显存 ======================
        if main_process() and memory_monitor is not None:
            memory_monitor.record(epoch=epoch, batch_idx=i)
        # =================================================================

        if (i + 1) % args.print_freq == 0 and main_process():
            logger.info(
                "Test: [{}/{}] "
                "Data {data_time.val:.3f} ({data_time.avg:.3f}) "
                "Batch {batch_time.val:.3f} ({batch_time.avg:.3f}) "
                "Loss {loss_meter.val:.4f} ({loss_meter.avg:.4f}) "
                "Accuracy {accuracy:.4f}.".format(
                    i + 1,
                    len(val_loader),
                    data_time=data_time,
                    batch_time=batch_time,
                    loss_meter=loss_meter,
                    accuracy=accuracy,
                )
            )

    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    accuracy_class = intersection_meter.sum / (target_meter.sum + 1e-10)
    mIoU = np.mean(iou_class)
    mAcc = np.mean(accuracy_class)
    allAcc = sum(intersection_meter.sum) / (sum(target_meter.sum) + 1e-10)
    if main_process():
        logger.info(
            "Val result: mIoU/mAcc/allAcc {:.4f}/{:.4f}/{:.4f}.".format(
                mIoU, mAcc, allAcc
            )
        )
        for i in range(len(valid_calsses)):
            logger.info(
                "Class_{} Result: iou/accuracy {:.4f}/{:.4f}.".format(
                    valid_calsses[i], iou_class[i], accuracy_class[i]
                )
            )
        logger.info("<<<<<<<<<<<<<<<<< End Evaluation <<<<<<<<<<<<<<<<<")

    return loss_meter.avg, mIoU, mAcc, allAcc


if __name__ == "__main__":
    import gc

    gc.collect()
    main()