from typing import Optional, Tuple
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import wandb
from model.stratified_transformer import Stratified
from model.common import MLPWithoutResidual, KPConvResBlock, AggregatorLayer
# 改为直接使用本地实现的函数
# from .coseg import estimate_normals, compute_curvature

import torch_points_kernels as tp
from util.logger import get_logger
from lib.pointops2.functions import pointops
import math


class ChannelGate(nn.Module):
    """适配点云数据的通道注意力模块"""

    def __init__(self, gate_channels, reduction_ratio=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(gate_channels, gate_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(gate_channels // reduction_ratio, gate_channels)
        )
        self.pool_types = ['avg']

    def forward(self, x):
        # x: (B, N, C)
        channel_att_sum = None
        for pool_type in self.pool_types:
            if pool_type == 'avg':
                avg_pool = x.mean(dim=1, keepdim=True)  # (B, 1, C)
                channel_att_raw = self.mlp(avg_pool)

            if channel_att_sum is None:
                channel_att_sum = channel_att_raw
            else:
                channel_att_sum = channel_att_sum + channel_att_raw

        scale = torch.sigmoid(channel_att_sum)  # (B, 1, C)
        return x * scale  # (B, N, C)


class FEM3D(nn.Module):
    """3D点云适配的特征增强模块"""

    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        # 跨样本交互组件
        self.common_v = nn.Linear(in_channels, in_channels // 2)
        self.key = nn.Linear(in_channels, in_channels // 2)
        self.query = nn.Linear(in_channels, in_channels // 2)

        # 特征变换
        self.Trans_s = nn.Sequential(
            nn.Linear(in_channels // 2, in_channels),
            nn.LayerNorm(in_channels)
        )
        self.Trans_q = nn.Sequential(
            nn.Linear(in_channels // 2, in_channels),
            nn.LayerNorm(in_channels)
        )

        # 注意力模块
        self.ChannelGate = ChannelGate(in_channels)

        # 初始化
        nn.init.constant_(self.Trans_s[1].weight, 0)
        nn.init.constant_(self.Trans_s[1].bias, 0)
        nn.init.constant_(self.Trans_q[1].weight, 0)
        nn.init.constant_(self.Trans_q[1].bias, 0)

    def forward(self, q_feats, s_feats):
        """
        q_feats: 查询集特征 (N_q, C)
        s_feats: 支持集特征 (N_s, C)
        """
        #         print(f"Input shapes - q_feats: {q_feats.shape}, s_feats: {s_feats.shape}")
        #         assert q_feats.shape[-1] == self.in_channels, \
        #         f"Input feature dim {q_feats.shape[-1]} != expected {self.in_channels}"
        # 共享特征学习
        v_q = self.common_v(q_feats)  # (N_q, C//2)
        v_s = self.common_v(s_feats)  # (N_s, C//2)

        # 交互注意力
        k = self.key(s_feats)  # (N_s, C//2)
        q = self.query(q_feats)  # (N_q, C//2)

        # 注意力矩阵
        attn_s = F.softmax(torch.matmul(k, q.T), dim=-1)  # (N_s, N_q)
        attn_q = F.softmax(torch.matmul(q, k.T), dim=-1)  # (N_q, N_s)

        # 支持集增强
        p_s = torch.matmul(attn_s, v_s)  # (N_s, C//2)
        p_s = self.Trans_s(p_s)  # (N_s, C)
        E_s = self.ChannelGate(s_feats.unsqueeze(0)).squeeze(0) * p_s
        E_s = E_s + s_feats

        # 查询集增强
        q_s = torch.matmul(attn_q, v_q)  # (N_q, C//2)
        q_s = self.Trans_q(q_s)  # (N_q, C)
        E_q = self.ChannelGate(q_feats.unsqueeze(0)).squeeze(0) * q_s
        E_q = E_q + q_feats

        return E_q, E_s


# 增加


class DMSS(nn.Module):
    def __init__(self, args):
        super(DMSS, self).__init__()
        self.n_way = args.n_way
        self.k_shot = args.k_shot
        self.n_subprototypes = args.n_subprototypes
        self.n_queries = args.n_queries
        self.n_classes = self.n_way + 1
        self.args = args
        self.criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([0.1] + [1 for _ in range(self.n_way)]),
            ignore_index=args.ignore_label,
        )
        self.criterion_base = nn.CrossEntropyLoss(
            ignore_index=args.ignore_label
        )

        # ++++ 新增FEM模块 ++++
        #         self.feat_dim = args.channels[2]  # 192
        #         self.fem_dim = self.feat_dim + self.feat_dim // 2  # 288
        #         self.fem_support = FEM3D(self.fem_dim)
        #         self.fem_query = FEM3D(self.fem_dim)

        args.patch_size = args.grid_size * args.patch_size
        args.window_size = [
            args.patch_size * args.window_size * (2 ** i)
            for i in range(args.num_layers)
        ]
        args.grid_sizes = [
            args.patch_size * (2 ** i) for i in range(args.num_layers)
        ]
        args.quant_sizes = [
            args.quant_size * (2 ** i) for i in range(args.num_layers)
        ]

        if args.data_name == "s3dis":
            self.base_classes = 6
            if args.cvfold == 1:
                self.base_class_to_pred_label = {
                    0: 1,
                    3: 2,
                    4: 3,
                    8: 4,
                    10: 5,
                    11: 6,
                }
            else:
                self.base_class_to_pred_label = {
                    1: 1,
                    2: 2,
                    5: 3,
                    6: 4,
                    7: 5,
                    9: 6,
                }
        else:
            self.base_classes = 10
            if args.cvfold == 1:
                self.base_class_to_pred_label = {
                    2: 1,
                    3: 2,
                    5: 3,
                    6: 4,
                    7: 5,
                    10: 6,
                    12: 7,
                    13: 8,
                    14: 9,
                    19: 10,
                }
            else:
                self.base_class_to_pred_label = {
                    1: 1,
                    4: 2,
                    8: 3,
                    9: 4,
                    11: 5,
                    15: 6,
                    16: 7,
                    17: 8,
                    18: 9,
                    20: 10,
                }

        if self.main_process():
            self.logger = get_logger(args.save_path)

        self.encoder = Stratified(
            args.downsample_scale,
            args.depths,
            args.channels,
            args.num_heads,
            args.window_size,
            args.up_k,
            args.grid_sizes,
            args.quant_sizes,
            rel_query=args.rel_query,
            rel_key=args.rel_key,
            rel_value=args.rel_value,
            drop_path_rate=args.drop_path_rate,
            concat_xyz=args.concat_xyz,
            num_classes=self.args.classes // 2 + 1,
            ratio=args.ratio,
            k=args.k,
            prev_grid_size=args.grid_size,
            sigma=1.0,
            num_layers=args.num_layers,
            stem_transformer=args.stem_transformer,
            backbone=True,
            logger=get_logger(args.save_path),
        )

        self.feat_dim = args.channels[2]

        self.visualization = args.vis

        self.lin1 = nn.Sequential(
            nn.Linear(self.n_subprototypes, self.feat_dim),
            nn.ReLU(inplace=True),
        )

        self.kpconv = KPConvResBlock(
            self.feat_dim, self.feat_dim, 0.04, sigma=2
        )

        self.cls = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(self.feat_dim, self.n_classes),
        )

        self.bk_ffn = nn.Sequential(
            nn.Linear(self.feat_dim + self.feat_dim // 2, 4 * self.feat_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(4 * self.feat_dim, self.feat_dim),
        )

        if self.args.data_name == "s3dis":
            agglayers = 2
        else:
            # agglayers = 4
            agglayers = 4

        print(f"use agglayers {agglayers}")
        self.agglayers = nn.ModuleList(
            [
                AggregatorLayer(
                    hidden_dim=self.feat_dim,
                    guidance_dim=0,
                    nheads=4,
                    attention_type="dynamic_sparse",
                )
                for _ in range(agglayers)
            ]
        )

        if self.n_way == 1:
            self.class_reduce = nn.Sequential(
                nn.LayerNorm(self.feat_dim),
                nn.Conv1d(self.n_classes, 1, kernel_size=1),
                nn.ReLU(inplace=True),
            )
        else:
            self.class_reduce = MLPWithoutResidual(
                self.feat_dim * (self.n_way + 1), self.feat_dim
            )

        self.bg_proto_reduce = MLPWithoutResidual(
            self.n_subprototypes * self.n_way, self.n_subprototypes
        )

        self.init_weights()

        self.register_buffer(
            "base_prototypes", torch.zeros(self.base_classes, self.feat_dim)
        )

    def init_weights(self):
        for name, m in self.named_parameters():
            if "class_attention.base_merge" in name:
                continue
            if m.dim() > 1:
                nn.init.xavier_uniform_(m)

    def main_process(self):
        return not self.args.multiprocessing_distributed or (
                self.args.multiprocessing_distributed
                and self.args.rank % self.args.ngpus_per_node == 0
        )

    def forward(
            self,
            support_offset: torch.Tensor,
            support_x: torch.Tensor,
            support_y: torch.Tensor,
            query_offset: torch.Tensor,
            query_x: torch.Tensor,
            query_y: torch.Tensor,
            epoch: int,
            support_base_y: Optional[torch.Tensor] = None,
            query_base_y: Optional[torch.Tensor] = None,
            sampled_classes: Optional[np.array] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of the COSEG model.

        Args:
            support_offset: Offset of each scene in support inputs. Shape (N_way*K_shot).
            support_x: Support point cloud input with shape (N_support, in_channels).
            support_y: Support masks with shape (N_support).
            query_offset: Offset of each scene in support inputs. Shape (N_way).
            query_x: Query point cloud input with shape (N_query, in_channels).
            query_y: Query labels with shape (N_query).
            epoch: Current epoch.
            support_base_y: Support base class labels with shape (N_support).
            query_base_y: Query base class labels with shape (N_query).
            sampled_classes: Sampled classes in current episode. Shape (N_way).

        Returns:
            query_pred: Predicted class logits for query point clouds. Shape: (1, n_way+1, N_query).
            loss: Forward loss value.
        """

        # get downsampled support features
        (
            support_feat,  # N_s, C
            support_x_low,  # N_s, 3
            support_offset_low,
            support_y_low,  # N_s
            _,
            support_base_y,  # N_s
        ) = self.getFeatures(
            support_x, support_offset, support_y, support_base_y
        )
        # assert not torch.any(
        #     torch.isnan(support_feat)
        # ), "torch.any(torch.isnan(query_pred))"
        # assert not torch.any(
        #     torch.isnan(support_x_low)
        # ), "torch.any(torch.isnan(query_pred))"
        # assert not torch.any(
        #     torch.isnan(support_offset_low)
        # ), "torch.any(torch.isnan(query_pred))"
        # assert not torch.any(
        #     torch.isnan(support_y_low)
        # ), "torch.any(torch.isnan(query_pred))"
        # assert support_y_low.shape[0] == support_x_low.shape[0]
        # split support features and coords into list according to offset
        support_offset_low = support_offset_low[:-1].long().cpu()
        support_feat = torch.tensor_split(support_feat, support_offset_low)
        support_x_low = torch.tensor_split(support_x_low, support_offset_low)
        if support_base_y is not None:
            support_base_y = torch.tensor_split(
                support_base_y, support_offset_low
            )

        # get prototypes
        fg_mask = support_y_low
        bg_mask = torch.logical_not(support_y_low)
        fg_mask = torch.tensor_split(fg_mask, support_offset_low)
        bg_mask = torch.tensor_split(bg_mask, support_offset_low)

        # For k_shot, extract N_pt/k_shot per shot
        fg_prototypes = self.getPrototypes(
            support_x_low,
            support_feat,
            fg_mask,
            k=self.n_subprototypes // self.k_shot,
        )  # N_way*N_pt, C
        # assert not torch.any(
        #     torch.isnan(fg_prototypes)
        # ), "torch.any(torch.isnan(query_pred))"
        bg_prototype = self.getPrototypes(
            support_x_low,
            support_feat,
            bg_mask,
            k=self.n_subprototypes // self.k_shot,
        )  # N_way*N_pt, C
        # assert not torch.any(
        #     torch.isnan(bg_prototype)
        # ), "torch.any(torch.isnan(query_pred))"

        # reduce the number of bg_prototypes to n_subprototypes when N_way > 1
        if bg_prototype.shape[0] > self.n_subprototypes:
            bg_prototype = self.bg_proto_reduce(
                bg_prototype.permute(1, 0)
            ).permute(1, 0)

        sparse_embeddings = torch.cat(
            [bg_prototype, fg_prototypes]
        )  # (N_way+1)*N_pt, C

        # assert not torch.any(
        #     torch.isnan(sparse_embeddings)
        # ), "torch.any(torch.isnan(query_pred))"

        # get downsampled query features
        (
            query_feat,  # N_q, C
            query_x_low,  # N_q, 3
            query_offset_low,
            query_y_low,  # N_q
            q_base_pred,  # N_q, N_base_classes
            query_base_y,  # N_q
        ) = self.getFeatures(query_x, query_offset, query_y, query_base_y)

        # assert not torch.any(
        #     torch.isnan(query_feat)
        # ), "torch.any(torch.isnan(query_pred))"
        # assert not torch.any(
        #     torch.isnan(query_x_low)
        # ), "torch.any(torch.isnan(query_pred))"
        # assert not torch.any(
        #     torch.isnan(query_offset_low)
        # ), "torch.any(torch.isnan(query_pred))"
        # assert not torch.any(
        #     torch.isnan(query_y_low)
        # ), "torch.any(torch.isnan(query_pred))"
        # assert not torch.any(
        #     torch.isnan(q_base_pred)
        # ), "torch.any(torch.isnan(query_pred))"
        #         assert not torch.any(
        #             torch.isnan(query_base_y)
        #         ), "torch.any(torch.isnan(query_pred))"

        # split query features into list according to offset
        query_offset_low_cpu = query_offset_low[:-1].long().cpu()
        query_feat = torch.tensor_split(query_feat, query_offset_low_cpu)
        query_x_low_list = torch.tensor_split(
            query_x_low, query_offset_low_cpu
        )
        if query_base_y is not None:
            query_base_y_list = torch.tensor_split(
                query_base_y, query_offset_low_cpu
            )

        # update base prototypes
        if self.training:
            for base_feat, base_y in zip(
                    list(query_feat) + list(support_feat),
                    list(query_base_y_list) + list(support_base_y),
            ):
                cur_baseclsses = base_y.unique()
                cur_baseclsses = cur_baseclsses[
                    cur_baseclsses != 0
                    ]  # remove background
                for class_label in cur_baseclsses:
                    class_mask = base_y == class_label
                    class_features = (
                            base_feat[class_mask].sum(dim=0) / class_mask.sum()
                    ).detach()  # C
                    # use the current features to update when the base prototype is initialized
                    if torch.all(self.base_prototypes[class_label - 1] == 0):
                        self.base_prototypes[class_label - 1] = class_features
                    else:  # exponential moving average
                        self.base_prototypes[class_label - 1] = (
                                self.base_prototypes[class_label - 1] * 0.995
                                + class_features * 0.005

                        )
            # mask out the base porotype for current target classes which should not be considered as background
            mask_list = [
                self.base_class_to_pred_label[base_cls] - 1
                for base_cls in sampled_classes
            ]
            base_mask = self.base_prototypes.new_ones(
                (self.base_prototypes.shape[0]), dtype=torch.bool
            )
            base_mask[mask_list] = False
            base_avail_pts = self.base_prototypes[base_mask]
            assert len(base_avail_pts) == self.base_classes - self.n_way
        else:
            base_avail_pts = self.base_prototypes

        query_pred = []
        for i, q_feat in enumerate(query_feat):
            # get base guidance, warm up for 1 epoch
            if epoch < 1:
                base_guidance = None
            else:
                base_similarity = F.cosine_similarity(
                    q_feat[:, None, :],  # N_q, 1, C
                    base_avail_pts[None, :, :],  # 1, N_base_classes, C
                    dim=2,
                )  # N_q, N_base_classes
                # max similarity for each query point as the base guidance
                base_guidance = base_similarity.max(dim=1, keepdim=True)[
                    0
                ]  # N_q, 1

            # assert not torch.any(
            #     torch.isnan(q_feat)
            # ), "torch.any(torch.isnan(query_pred))"
            # assert not torch.any(
            #     torch.isnan(sparse_embeddings)
            # ), "torch.any(torch.isnan(query_pred))"

            correlations = F.cosine_similarity(
                q_feat[:, None, :],
                sparse_embeddings[None, :, :],  # 1, (N_way+1)*N_pt, C
                dim=2,
            )  # N_q, (N_way+1)*N_pt

            # assert not torch.any(
            #     torch.isnan(correlations)
            # ), "torch.any(torch.isnan(query_pred))"
            # assert not torch.any(
            #     torch.isnan(sparse_embeddings)
            # ), "torch.any(torch.isnan(query_pred))"

            correlations = (
                self.lin1(
                    correlations.view(
                        correlations.shape[0], self.n_way + 1, -1
                    )  # N_q, (N_way+1), N_pt
                )
                .permute(2, 1, 0)
                .unsqueeze(0)
            )  # 1, C, N_way+1, N_q

            for layer in self.agglayers:
                correlations = layer(
                    correlations, base_guidance
                )  # 1, C, N_way+1, N_q

            # assert not torch.any(
            #     torch.isnan(correlations)
            # ), "torch.any(torch.isnan(query_pred))"

            correlations = (
                correlations.squeeze(0).permute(2, 1, 0).contiguous()
            )  # N_q, N_way+1, C

            # reduce the class dimension
            if self.n_way == 1:
                correlations = self.class_reduce(correlations).squeeze(
                    1
                )  # N_q, C
            else:
                correlations = self.class_reduce(
                    correlations.view(correlations.shape[0], -1)
                )  # N_q, C

            # kpconv layer
            coord = query_x_low_list[i]  # N_q, 3
            batch = torch.zeros(
                correlations.shape[0], dtype=torch.int64, device=coord.device
            )
            sigma = 2.0
            radius = 2.5 * self.args.grid_size * sigma
            neighbors = tp.ball_query(
                radius,
                self.args.max_num_neighbors,
                coord,
                coord,
                mode="partial_dense",
                batch_x=batch,
                batch_y=batch,
            )[
                0
            ]  # N_q, max_num_neighbors
            correlations = self.kpconv(
                correlations, coord, batch, neighbors.clone()
            )  # N_q, C

            # classification layer
            out = self.cls(correlations)  # N_q, n_way+1
            query_pred.append(out)

        query_pred = torch.cat(query_pred)  # N_q, n_way+1

        # assert not torch.any(
        #     torch.isnan(query_pred)
        # ), "torch.any(torch.isnan(query_pred))"
        loss = self.criterion(query_pred, query_y_low)
        if query_base_y is not None:
            loss += self.criterion_base(q_base_pred, query_base_y.cuda())

        final_pred = (
            pointops.interpolation(
                query_x_low,
                query_x[:, :3].cuda().contiguous(),
                query_pred.contiguous(),
                query_offset_low,
                query_offset.cuda(),
            )
            .transpose(0, 1)
            .unsqueeze(0)
        )  # 1, n_way+1, N_query

        # wandb visualization
        if self.visualization:
            self.vis(
                query_offset,
                query_x,
                query_y,
                support_offset,
                support_x,
                support_y,
                final_pred,
            )

        return final_pred, loss

    #     def estimate_normals(self, points, k):
    #         """处理单个场景的点云"""
    #         # points: (N,3)
    #         dist = torch.cdist(points, points)
    #         _, indices = torch.topk(dist, k=k, dim=1, largest=False)

    #         neighbors = points[indices]  # (N, k, 3)
    #         centered = neighbors - points.unsqueeze(1)
    #         cov = torch.matmul(centered.transpose(1,2), centered)

    #         _, _, v = torch.svd(cov)
    #         normals = v[:, :, 2]
    #         normals *= torch.sign(normals[:, 2]).unsqueeze(1)
    #         return normals

    #     def compute_curvature(self, points, k):
    #         """确保points是单个场景的点云 (N,3)"""
    #         # 调试输出
    # #         print(f"\n[Curvature Input] points shape: {points.shape}")

    #         # 1. 计算k近邻
    #         dist = torch.cdist(points, points)  # (N,N)
    #         _, indices = torch.topk(dist, k=k, dim=1, largest=False)  # (N,k)
    # #         print(f"indices shape: {indices.shape}")

    #         # 2. 提取邻域点
    #         neighbors = points[indices]  # (N,k,3)
    # #         print(f"neighbors shape: {neighbors.shape}")

    #         # 3. 中心化
    #         centered = neighbors - points.unsqueeze(1)  # (N,k,3)
    # #         print(f"centered shape: {centered.shape}")

    #         # 4. 计算协方差矩阵
    #         cov = torch.einsum('nki,nkj->nij', centered, centered)  # (N,3,3)
    # #         print(f"cov shape: {cov.shape}")

    #         # 5. 特征值分解
    #         eigenvalues, _ = torch.linalg.eigh(cov)  # (N,3)
    # #         print(f"eigenvalues shape: {eigenvalues.shape}")

    #         # 6. 计算曲率
    #         lambda_sum = eigenvalues.sum(dim=1, keepdim=True) + 1e-6  # (N,1)
    # #         print("lambda_sum",lambda_sum)
    #         curvature = eigenvalues[:, 0] / lambda_sum  # (N,1)
    # #         print(f"Final curvature shape: {curvature.shape}\n")
    #         curvature = torch.diagonal(curvature).unsqueeze(-1)
    #         return curvature

    #     def dynamic_knn_search(self, query, base, k_max, base_radius=2.5):
    #         """动态KNN搜索（调整近邻数量）"""
    #         # 计算点密度
    #         dist = torch.cdist(query, base)  # (N, M)
    #         density = (dist < base_radius).sum(dim=1).float()  # (N,)

    #         # 动态调整k值（基于最大实际值）
    #         k_actual = torch.clamp((density / 2).long(), min=8, max=k_max)
    #         k_uniform = min(k_actual.max().item(), k_max)  # 最大有效k值

    #         # 获取近邻索引
    #         _, neighbor_idx = torch.topk(dist, k=k_uniform, dim=1, largest=False)  # (N, k_uniform)

    #         return neighbor_idx, k_uniform

    def getFeatures(self, ptclouds, offset, gt, query_base_y=None):
        coord, feat = (
            ptclouds[:, :3].contiguous(),
            ptclouds[:, 3:6].contiguous(),
        )
        assert not torch.any(
            torch.isnan(feat)
        ), "torch.any(torch.isnan(query_pred))"

        offset_ = offset.clone()
        offset_[1:] = offset_[1:] - offset_[:-1]
        batch = torch.cat(
            [torch.tensor([ii] * o) for ii, o in enumerate(offset_)], 0
        ).long()  # N_pt

        sigma = 1.0
        radius = 2.5 * self.args.grid_size * sigma
        batch = batch.to(coord.device)
        neighbor_idx = tp.ball_query(  # 原文
            radius,
            self.args.max_num_neighbors,
            coord,
            coord,
            mode="partial_dense",
            batch_x=batch,
            batch_y=batch,
        )[
            0
        ]  # (N_pt, max_num_neighbors)

        # 新代码：动态KNN（添加）
        #         neighbor_idx, _ = self.dynamic_knn_search(
        #             query=coord,
        #             base=coord,
        #             k_max=self.args.max_num_neighbors,
        #             base_radius=2.5*self.args.grid_size
        #         )
        # ================================

        coord, feat, offset, gt = (
            coord.cuda(non_blocking=True),
            feat.cuda(non_blocking=True),
            offset.cuda(non_blocking=True),
            gt.cuda(non_blocking=True),
        )
        # assert not torch.any(
        #     torch.isnan(feat)
        # ), "torch.any(torch.isnan(query_pred))"
        batch = batch.cuda(non_blocking=True)
        neighbor_idx = neighbor_idx.cuda(non_blocking=True)
        assert batch.shape[0] == feat.shape[0]

        if self.args.concat_xyz:
            feat = torch.cat([feat, coord], 1)  # N_pt, 6

        # assert not torch.any(
        #     torch.isnan(feat)
        # ), "torch.any(torch.isnan(query_pred))"
        #         print("feat",feat.shape)
        # downsample the input point clouds
        feat, coord, offset, gt, base_pred, query_base_y = self.encoder(
            feat, coord, offset, batch, neighbor_idx, gt, query_base_y
        )  # (N_down, C_bc) (N_down, 3) (b), (N_down), (N_down, N_base_classes), (N_down)
        # assert not torch.any(
        #     torch.isnan(feat)
        # ), "torch.any(torch.isnan(query_pred))"

        #         # 在调用FEM前添加双重保护
        #         feat = F.layer_norm(feat, normalized_shape=[feat.size(-1)])
        #         feat = torch.clamp(feat, -10, 10)  # 防止极端值

        # #             ++++ 应用FEM增强 ++++
        #         if 'support' in self._get_name():  # 支持集路径
        #             feat, _ = self.fem_support(feat, feat)
        #         else:  # 查询集路径
        #             feat, _ = self.fem_query(feat, feat)
        #         assert not torch.any(
        #             torch.isnan(feat)
        #         ), "torch.any(torch.isnan(query_pred))"

        feat = self.bk_ffn(feat)  # N_down, C
        # assert not torch.any(
        #     torch.isnan(feat)
        # ), "torch.any(torch.isnan(query_pred))"
        return feat, coord, offset, gt, base_pred, query_base_y

    def getPrototypes(self, coords, feats, masks, k=100):
        """
        Extract k prototypes for each scene.

        Args:
            coords: Point coordinates. List of (N_pt, 3).
            feats: Point features. List of (N_pt, C).
            masks: Target class masks. List of (N_pt).
            k: Number of prototypes extracted in each shot (default: 100).

        Return:
            prototypes: Shape (n_way*k_shot*k, C).
        """
        prototypes = []
        for i in range(0, self.n_way * self.k_shot):
            #             try:
            #                 coord = coords[i][:, :3]  # 尝试访问前三个元素
            #             except IndexError as e:
            #                 print(f"IndexError occurred at i={i}: {e}")
            # 可以在这里添加更多的错误处理逻辑
            coord = coords[i][:, :3]  # N_pt, 3
            feat = feats[i]  # N_pt, C
            mask = masks[i].bool()  # N_pt

            coord_mask = coord[mask]
            feat_mask = feat[mask]
            protos = self.getMutiplePrototypes(
                coord_mask, feat_mask, k
            )  # k, C
            prototypes.append(protos)

        prototypes = torch.cat(prototypes)  # n_way*k_shot*k, C
        return prototypes

    def getMutiplePrototypes(self, coord, feat, num_prototypes):
        """
        Extract k prototypes using furthest point samplling

        Args:
            coord: Point coordinates. Shape (N_pt, 3)
            feat: Point features. Shape (N_pt, C).
            num_prototypes: Number of prototypes to extract.
        Return:
            prototypes: Extracted prototypes. Shape: (num_prototypes, C).
        """
        # when the number of points is less than the number of prototypes, pad the points with zero features
        if feat.shape[0] <= num_prototypes:
            no_feats = feat.new_zeros(
                1,
                self.feat_dim,
            ).expand(num_prototypes - feat.shape[0], -1)
            feat = torch.cat([feat, no_feats])
            return feat

        # sample k seeds  by Farthest Point Sampling
        fps_index = pointops.furthestsampling(
            coord,
            torch.cuda.IntTensor([coord.shape[0]]),
            torch.cuda.IntTensor([num_prototypes]),
        ).long()  # (num_prototypes,)

        # use the k seeds as initial centers and compute the point-to-seed distance
        num_prototypes = len(fps_index)
        farthest_seeds = feat[fps_index]  # (num_prototypes, feat_dim)
        distances = torch.linalg.norm(
            feat[:, None, :] - farthest_seeds[None, :, :], dim=2
        )  # (N_pt, num_prototypes)

        # clustering the points to the nearest seed
        assignments = torch.argmin(distances, dim=1)  # (N_pt,)

        # aggregating each cluster to form prototype
        prototypes = torch.zeros(
            (num_prototypes, self.feat_dim), device="cuda"
        )
        for i in range(num_prototypes):
            selected = torch.nonzero(assignments == i).squeeze(
                1
            )  # (N_selected,)
            selected = feat[selected, :]  # (N_selected, C)
            if (
                    len(selected) == 0
            ):  # exists same prototypes (coord not same), points are assigned to the prior prototype
                # simple use the seed as the prototype here
                prototypes[i] = feat[fps_index[i]]
                if self.main_process():
                    self.logger.info("len(selected) == 0")
            else:
                prototypes[i] = selected.mean(0)  # (C,)

        return prototypes

    def vis(
            self,
            query_offset,
            query_x,
            query_y,
            support_offset,
            support_x,
            support_y,
            final_pred,
    ):
        query_offset_cpu = query_offset[:-1].long().cpu()
        query_x_splits = torch.tensor_split(query_x, query_offset_cpu)
        query_y_splits = torch.tensor_split(query_y, query_offset_cpu)
        vis_pred = torch.tensor_split(final_pred, query_offset_cpu, dim=-1)
        support_offset_cpu = support_offset[:-1].long().cpu()
        vis_mask = torch.tensor_split(support_y, support_offset_cpu)

        sp_nps, sp_fgs = [], []
        for i, support_x_split in enumerate(
                torch.tensor_split(support_x, support_offset_cpu)
        ):
            sp_np = (
                support_x_split.detach().cpu().numpy()
            )  # num_points, in_channels
            sp_np[:, 3:6] = sp_np[:, 3:6] * 255.0
            sp_fg = np.concatenate(
                (
                    sp_np[:, :3],
                    vis_mask[i].unsqueeze(-1).detach().cpu().numpy(),
                ),
                axis=-1,
            )
            sp_nps.append(sp_np)
            sp_fgs.append(sp_fg)

        qu_s, qu_gts, qu_pds = [], [], []
        for i, query_x_split in enumerate(query_x_splits):
            qu = (
                query_x_split.detach().cpu().numpy()
            )  # num_points, in_channels
            qu[:, 3:6] = qu[:, 3:6] * 255.0
            result_tensor = torch.where(
                query_y_splits[i] == 255,
                torch.tensor(0, device=query_y.device),
                query_y_splits[i],
            )
            qu_gt = np.concatenate(
                (
                    qu[:, :3],
                    result_tensor.unsqueeze(-1).detach().cpu().numpy(),
                ),
                axis=-1,
            )
            q_prd = np.concatenate(
                (
                    qu[:, :3],
                    vis_pred[i]
                    .squeeze(0)
                    .max(0)[1]
                    .unsqueeze(-1)
                    .detach()
                    .cpu()
                    .numpy(),
                ),
                axis=-1,
            )

            qu_s.append(qu)
            qu_gts.append(qu_gt)
            qu_pds.append(q_prd)

        wandb.log(
            {
                "Support": [
                    wandb.Object3D(sp_nps[i]) for i in range(len(sp_nps))
                ],
                "Support_fg": [
                    wandb.Object3D(sp_fgs[i]) for i in range(len(sp_fgs))
                ],
                "Query": [wandb.Object3D(qu_s[i]) for i in range(len(qu_s))],
                "Query_pred": [
                    wandb.Object3D(qu_pds[i]) for i in range(len(qu_pds))
                ],
                "Query_GT": [
                    wandb.Object3D(qu_gts[i]) for i in range(len(qu_gts))
                ],
            }
        )