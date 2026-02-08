# import sys
#
# from wheel.signatures.djbec import dsa_test
#
# print(f"解释器路径: {sys.executable}")
from fontTools.misc.psOperators import ps_integer
from torch_points3d.core.common_modules import FastBatchNorm1d
from torch_points3d.modules.KPConv.kernels import KPConvLayer

import torch
import torch.nn as nn
from torch_cluster import knn
import torch.nn.functional as F
from einops import rearrange, repeat
# from flash_attn import flash_attn_varlen_func
from timm.models.mobilevit import LinearSelfAttention
from torch.utils.checkpoint import checkpoint


# 是一个关键点卷积残差块，用于在3D点云中提取局部特征。它包含两个线性层和一个关键点卷积层，用于捕获点云中的几何信息。
class KPConvResBlock(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            prev_grid_size,
            sigma=1.0,
            negative_slope=0.2,
            bn_momentum=0.02,
    ):
        super().__init__()
        d_2 = out_channels // 4
        activation = nn.LeakyReLU(negative_slope=negative_slope)
        self.unary_1 = torch.nn.Sequential(
            nn.Linear(in_channels, d_2, bias=False),
            FastBatchNorm1d(d_2, momentum=bn_momentum),
            # FastBatchNorm1d 是 PyTorch 中的一个批标准化（Batch Normalization）层，专门用于一维数据。批标准化是一种常用的神经网络正则化技术，旨在加速神经网络训练，提高训练的稳定性，并改善模型的泛化能力。
            activation,
        )
        self.unary_2 = torch.nn.Sequential(
            nn.Linear(d_2, out_channels, bias=False),
            FastBatchNorm1d(out_channels, momentum=bn_momentum),
            activation,
        )
        self.kpconv = KPConvLayer(
            d_2, d_2, point_influence=prev_grid_size * sigma, add_one=False
        )
        self.bn = FastBatchNorm1d(out_channels, momentum=bn_momentum)
        self.activation = activation

        # 如果输入通道数和输出通道数不同，使用一个线性变换模块（self.shortcut_op）来调整通道数，使其与主路径的输出通道数一致。
        # 如果通道数相同，self.shortcut_op直接使用nn.Identity()，即不进行任何操作
        if in_channels != out_channels:  #
            self.shortcut_op = torch.nn.Sequential(
                nn.Linear(in_channels, out_channels, bias=False),
                FastBatchNorm1d(out_channels, momentum=bn_momentum),
            )
        else:
            self.shortcut_op = nn.Identity()

    def forward(self, feats, xyz, batch, neighbor_idx):
        # feats: [N, C]
        # xyz: [N, 3]
        # batch: [N,]
        # neighbor_idx: [N, M]
        shortcut = feats.clone()
        feats = self.unary_1(feats)
        feats = self.kpconv(xyz, xyz, neighbor_idx, feats)
        feats = self.unary_2(feats)
        shortcut = self.shortcut_op(shortcut)
        feats = feats + shortcut
        return feats


# 这是一个特征映射函数，用于将输入特征通过ELU激活函数进行变换，并加1，以增强模型的非线性表达能力。
def elu_feature_map(x):
    return torch.nn.functional.elu(x) + 1


# 这两个类实现了多头注意力机制，分别对应全注意力和线性注意力。它们用于计算查询、键和值之间的注意力权重，并输出加权的值。
class FullAttention(nn.Module):
    def __init__(self, use_dropout=False, attention_dropout=0.1):
        super().__init__()
        self.use_dropout = use_dropout
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):
        """Multi-head scaled dot-product attention, a.k.a full attention.
        Args:
            queries: [N, L, H, D]
            keys: [N, S, H, D]
            values: [N, S, H, D]
            q_mask: [N, L]
            kv_mask: [N, S]
        Returns:
            queried_values: (N, L, H, D)
        """

        # Compute the unnormalized attention and apply the masks
        QK = torch.einsum("nlhd,nshd->nlsh", queries, keys)
        if kv_mask is not None:
            QK.masked_fill_(
                ~(q_mask[:, :, None, None] * kv_mask[:, None, :, None]),
                float("-inf"),
            )

        # Compute the attention and the weighted average
        softmax_temp = 1.0 / queries.size(3) ** 0.5  # sqrt(D)
        A = torch.softmax(softmax_temp * QK, dim=2)
        if self.use_dropout:
            A = self.dropout(A)

        queried_values = torch.einsum("nlsh,nshd->nlhd", A, values)

        return queried_values.contiguous()


# 这两个类实现了多头注意力机制，分别对应全注意力和线性注意力。它们用于计算查询、键和值之间的注意力权重，并输出加权的值。
class LinearAttention(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.feature_map = elu_feature_map
        self.eps = eps

    def forward(self, queries, keys, values):
        """Multi-Head linear attention proposed in "Transformers are RNNs"
        Args:
            queries: [N, L, H, D]
            keys: [N, S, H, D]
            values: [N, S, H, D]
            q_mask: [N, L]
            kv_mask: [N, S]
        Returns:
            queried_values: (N, L, H, D)
        """
        Q = self.feature_map(queries)
        K = self.feature_map(keys)

        v_length = values.size(1)
        # print("1")
        values = values / v_length  # prevent fp16 overflow
        KV = torch.einsum("nshd,nshv->nhdv", K, values)  # (S,D)' @ S,V
        Z = 1 / (torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + self.eps)
        queried_values = (
                torch.einsum("nlhd,nhdv,nlh->nlhv", Q, KV, Z) * v_length
        )

        return queried_values.contiguous()


# class SparseAttention(nn.Module):
#     def __init__(self, hidden_dim, nheads, window_size=64, sparse_ratio=0.5):
#         super().__init__()  # 64
#         self.hidden_dim = hidden_dim  # 64
#         self.nheads = nheads  #
#         self.window_size = window_size
#         self.sparse_ratio = sparse_ratio
#
#         # 初始化QKV投影层（与原LinearAttention一致）
#         self.q_proj = nn.Linear(hidden_dim, hidden_dim)
#         self.k_proj = nn.Linear(hidden_dim, hidden_dim)
#         self.v_proj = nn.Linear(hidden_dim, hidden_dim)
#
#         # 动态稀疏评分器（可选）
#         self.dynamic_scorer = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim // 4),
#             nn.ReLU(),
#             nn.Linear(hidden_dim // 4, 1)
#         )
#
#     def forward(self, queries, keys, values):
#         """输入输出与原LinearAttention完全一致:
#         Input:
#             queries: [N, L, H, D]
#             keys: [N, S, H, D]
#             values: [N, S, H, D]
#         Output:
#             [N, L, H, D]
#         """
#         queries = queries.float()
#         keys = keys.float()
#         values = values.float()
#
#         # 投影QKV（若输入未投影）
#         # print("queries shape:",queries.shape)
#         # print("q_proj",self.q_proj.weight.shape)
#         q = self.q_proj(queries)  # [N, L, H, D]
#         k = self.k_proj(keys)  # [N, S, H, D]
#         v = self.v_proj(values)  # [N, S, H, D]
#
#         # 生成动态稀疏掩码
#         sparse_mask = self._generate_sparse_mask(q, k)  # [N, H, L, S]
#
#         # 稀疏注意力计算
#         attn = self._sparse_attention(q, k, v, sparse_mask)
#         return attn.contiguous()
#
#     # def _generate_sparse_mask(self, q, k):
#     #     """SpargeAttn动态稀疏掩码生成"""
#     #     N, L, H, D = q.shape
#     #     S = k.shape[1]
#     #     effective_win = min(self.window_size ,S)
#     #     topk = max(1, int(effective_win * self.sparse_ratio))
#     #     topk = min(topk, effective_win)
#     #     # 局部窗口限制
#     #     base_mask = torch.zeros(L, S, device=q.device)
#     #     for i in range(L):
#     #         start = max(0, i - effective_win // 2)
#     #         end = min(S, start + effective_win)
#     #         base_mask[i, start:end] = 1
#     #
#     #     # 动态评分（Query-Key交互）
#     #     q_exp = rearrange(q, "n l h d -> n h l d")  # [N, H, L, D]
#     #     k_exp = rearrange(k, "n s h d -> n h s d")  # [N, H, S, D]
#     #     qk = torch.einsum("nhld,nhsd->nhls", q_exp, k_exp) / (D**0.5) # [N, H, L, S]
#     #
#     #     # 稀疏剪枝（窗口内Top-K）
#     #     qk = qk * base_mask[None, None, :, :]  # 应用窗口限制
#     #     topk = int(self.window_size * self.sparse_ratio)
#     #     topk = min(topk,S)#确保k不超过S
#     #     topk = max(topk,1)
#     #     topk_val, topk_idx = torch.topk(qk, k=topk, dim=-1)  # [N, H, L, topk]
#     #
#     #     # 生成最终掩码
#     #     mask = torch.zeros_like(qk,dtype=torch.bool)
#     #     mask.scatter_(-1, topk_idx, True)
#     #     # print("mask.shape",mask.shape)
#     #     return mask.bool()
#
#     def _generate_sparse_mask(self, q, k):
#         """SpargeAttn动态稀疏掩码生成（修正版）"""
#         N, L, H, D = q.shape
#         S = k.shape[1]
#
#         # 计算有效窗口大小
#         effective_win = min(self.window_size, S)
#         half_win = effective_win // 2
#
#         # 向量化生成基础掩码
#         r = torch.arange(S, device=q.device).view(1, S) - torch.arange(L, device=q.device).view(L, 1)
#         base_mask = (r >= -half_win) & (r <= half_win)
#
#         # 动态评分
#         q_exp = rearrange(q, "n l h d -> n h l d")  # [N, H, L, D]
#         k_exp = rearrange(k, "n s h d -> n h s d")  # [N, H, S, D]
#         qk = torch.einsum("nhld,nhsd->nhls", q_exp, k_exp) / (D ** 0.5)
#
#         # 应用窗口限制（使用负无穷）
#         qk = qk.masked_fill(~base_mask[None, None, :, :], float('-inf'))
#
#         # 动态计算topk
#         topk = max(1, min(int(effective_win * self.sparse_ratio), effective_win))
#         topk_val, topk_idx = torch.topk(qk, k=topk, dim=-1)
#
#         # 生成最终掩码
#         mask = torch.zeros_like(qk, dtype=torch.bool)
#         mask.scatter_(-1, topk_idx, True)
#         return mask
#
#     def _sparse_attention(self, q, k, v, mask):
#         """稀疏注意力计算"""
#         # print("q 统计:", q.min(), q.max(), torch.isnan(q).any())
#         # print("k 统计:", k.min(), k.max(), torch.isnan(k).any())
#         # print("v 统计:", v.min(), v.max(), torch.isnan(v).any())
#         q = torch.clamp(q, min=-1e4, max=1e4)  # 限制输入范围
#         k = torch.clamp(k, min=-1e4, max=1e4)
#
#         # 缩放点积
#         attn = torch.einsum("nlhd,nshd->nlsh", q, k) / (self.hidden_dim ** 0.5)
#         attn = attn.permute(0, 3, 1, 2)  # 调整attn维度顺序
#
#         # 掩码处理
#         attn = attn.masked_fill(~mask, float('-inf'))
#         attn = torch.softmax(attn, dim=-1)
#         # print("v.shape",v.shape)
#         # 聚合Value
#         # print("attn",attn.shape)
#         attn = attn.permute(0, 3, 1, 2)
#         # v = v.permute(0, 1, 2, 3)
#         # print("attn",attn.shape)
#         # print("v",v.shape)
#         output = torch.einsum("nlhs,nshd->nlhd", attn, v)
#         assert not torch.any(torch.isnan(output))
#         # print("output",output.shape)
#         return output
#
#     # def load_from_linear_attn(self, linear_attn_model):
#     #     """从原LinearAttention加载投影层参数（可选）"""
#     #     self.q_proj.load_state_dict(linear_attn_model.q_proj.state_dict())
#     #     self.k_proj.load_state_dict(linear_attn_model.k_proj.state_dict())
#     #     self.v_proj.load_state_dict(linear_attn_model.v_proj.state_dict())


# class SparseAttention(nn.Module):
#     def __init__(self, hidden_dim, nheads, window_size=64, sparse_ratio=0.5):
#         super().__init__()
#         self.hidden_dim = hidden_dim
#         self.nheads = nheads
#         self.window_size = window_size
#         self.sparse_ratio = sparse_ratio
#
#         # QKV投影层
#         self.q_proj = nn.Linear(hidden_dim, hidden_dim)
#         self.k_proj = nn.Linear(hidden_dim, hidden_dim)
#         self.v_proj = nn.Linear(hidden_dim, hidden_dim)
#
#     def forward(self, queries, keys, values):
#         # 强制 FP32 计算
#         original_dtype = queries.dtype
#         queries = queries.float()
#         keys = keys.float()
#         values = values.float()
#
#         q = self.q_proj(queries)  # [N, L, H, D]
#         k = self.k_proj(keys)  # [N, S, H, D]
#         v = self.v_proj(values)  # [N, S, H, D]
#
#         # 生成稀疏掩码
#         mask = self._generate_sparse_mask(q, k)
#
#         # 稳定注意力计算
#         output = self._sparse_attention(q, k, v, mask)
#         return output.to(original_dtype).contiguous()
#
#     def _generate_sparse_mask(self, q, k):
#         N, L, H, D = q.shape
#         S = k.shape[1]
#         effective_win = min(self.window_size, S)  # 动态窗口大小
#         topk = max(1, int(effective_win * self.sparse_ratio))
#
#         # 窗口掩码
#         base_mask = torch.zeros(L, S, device=q.device)
#         for i in range(L):
#             win_start = max(0, i - effective_win // 2)
#             win_end = min(S, win_start + effective_win)
#             base_mask[i, win_start:win_end] = 1
#
#         # 动态评分（缩放点积）
#         q_exp = rearrange(q, "n l h d -> n h l d")
#         k_exp = rearrange(k, "n s h d -> n h s d")
#         qk = torch.einsum("nhld,nhsd->nhls", q_exp, k_exp) / (D ** 0.5)
#
#         # 稀疏剪枝
#         qk = qk * base_mask[None, None, :, :]
#         topk_val, topk_idx = torch.topk(qk, k=topk, dim=-1)
#
#         # 生成布尔型掩码
#         mask = torch.zeros_like(qk, dtype=torch.bool)
#         mask.scatter_(-1, topk_idx, True)
#         return mask
#
#     def _sparse_attention(self, q, k, v, mask):
#         # 缩放点积
#         attn = torch.einsum("nlhd,nshd->nlsh", q, k) / (self.hidden_dim  ** 0.5)
#
#         # 掩码处理
#         attn = attn.permute(0,3,1,2)
#         # 处理全-inf行
#         max_vals = attn.max(dim=-1, keepdim=True).values
#         safe_attn = torch.where(
#             max_vals == float('-inf'),
#             torch.zeros_like(attn),
#             attn - max_vals
#         )
#         attn = torch.softmax(safe_attn, dim=-1)
#
#         # 聚合Value
#         output = torch.einsum("nlsh,nshd->nlhd", attn, v)
#         return output


# class GeometryAwareClustering:
#     """
#     几何感知聚类分块模块
#     核心创新：基于局部曲率特征引导的层次化聚类
#     功能说明：
#     1. 通过曲率分析动态调整聚类半径：高曲率区域（特征丰富区域）使用较小半径，低曲率区域使用较大半径
#     2. 两阶段聚类：先进行粗粒度区域划分，再根据几何特征细化
#     3. 生成具有几何一致性的点云分块，为后续注意力机制提供结构化输入
#
#     主要参数：
#     - init_radius: 基础聚类半径（单位：米）
#     - curvature_thresh: 区分高低曲率的阈值（经验值0.3）
#     - min_cluster_size: 最小簇点数（避免过分割）
#     """
#
#     def __init__(self, init_radius=0.1, curvature_thresh=0.3, min_cluster_size=32):
#         # 初始化几何聚类参数
#         self.radius = init_radius  # 基础搜索半径
#         self.curv_thresh = curvature_thresh  # 曲率阈值
#         self.min_size = min_cluster_size  # 最小簇点数（避免噪声）
#
#     def adaptive_radius_clustering(self, points, radius, min_size):
#         """
#         自适应区域生长聚类算法（类似改进的DBSCAN）
#         算法流程：
#         1. 随机选择未访问点作为种子
#         2. 扩展邻域直到满足密度条件
#         3. 根据区域几何特性动态调整搜索半径
#         4. 重复直到所有点被访问
#
#         参数说明：
#         - points: 输入点云 [N, 3]
#         - radius: 动态调整后的搜索半径
#         - min_size: 最小簇点数
#
#         返回：
#         - cluster_labels: 每个点的簇标签（-1表示噪声）
#         """
#
#         device = points.device
#         N = points.shape[0]
#
#
#
#         # 初始化聚类标签（-1表示未分配）
#         cluster_labels = -1 * torch.ones(N, dtype=torch.long, device=device)
#         current_label = 0  # 当前簇编号
#
#         # 未访问点标记（True表示未访问）
#         unvisited = torch.ones(N, dtype=torch.bool, device=device)
#
#
#
#         while torch.any(unvisited):
#             # 随机选择种子点（区域生长起点）
#             seed_idx = torch.where(unvisited)[0][0]
#             seed = points[seed_idx]
#
#             # 球查询获取邻域点
#             dists = torch.norm(points - seed, dim=1)
#             in_radius = (dists < radius) & unvisited  # 邻域条件掩码
#
#             if in_radius.sum() >= min_size:
#                 # 创建新簇
#                 cluster_labels[in_radius] = current_label
#                 current_label += 1  # 更新簇编号
#
#             # 标记已访问点（无论是否成簇）
#             unvisited[in_radius] = False
#
#         return cluster_labels
#
#     @torch.no_grad()
#     def __call__(self, coords, features=None):
#         """
#         聚类主函数（支持批量处理）
#         处理流程：
#         1. 计算点云曲率特征
#         2. 根据曲率动态调整聚类半径
#         3. 执行层次化聚类
#         4. 生成簇中心特征
#
#         参数：
#         - coords: 点云坐标 [B, N, 3]
#         - features: 点特征 [B, N, C]（可选）
#
#         输出：
#         - cluster_ids: 每个点的簇编号 [B, N]
#         - centroids: 簇中心特征（坐标+特征均值）[B, K, 3+C]
#         """
#         B, N, _ = coords.shape
#         device = coords.device
#         # print("B",B.shape)
#         # print("B",B)
#
#         # 展平多头特征 (如果是4维)
#         if features is not None and features.dim() == 4:
#             features = features.view(B, N, -1)  # [B, N, H*D]
#
#         # 阶段1：计算每个点的曲率（几何特征提取）
#         curvatures = self.calc_curvature(coords)  # [B, N]
#         import matplotlib.pyplot as plt
#
#         cluster_ids = []
#         centroids = []
#
#
#
#         for b in range(B):
#             # 动态半径调整公式：基础半径 * (1 + 曲率权重)
#             # 高曲率区域（>thresh）占比越大，半径越小
#             radius = self.radius * (1 + 0.5 * (curvatures[b] > self.curv_thresh).float().mean())
#
#             # 执行自适应聚类
#             clust = self.adaptive_radius_clustering(
#                 coords[b],
#                 radius=radius,
#                 min_size=self.min_size
#             )
#
#             # 簇中心特征计算（坐标均值 + 特征均值）
#             if features is not None:
#                 # 过滤无效簇标签（-1和越界标签）
#                 current_features = features[b]
#                 valid_clusters = clust.unique()[clust.unique() != -1]
#
#                 clust_feat = []
#                 for c in valid_clusters:
#                     mask = (clust == c)
#                     if mask.sum() == 0:
#                         continue
#                     # 正确索引：current_features[mask] 形状 [num_points, C]
#                     print("mask",mask)
#                     print("mask",mask.shape)
#                     clust_feat.append(current_features[mask//4].mean(0))
#
#                 clust_feat = torch.stack(clust_feat)  # [K, C]
#                 clust_cent = torch.stack([coords[b, clust == c].mean(0) for c in clust.unique()])  # [K, 3]
#                 clust_cent = torch.cat([clust_cent, clust_feat], dim=-1)  # [K, 3+C]
#             else:
#                 clust_cent = torch.stack([coords[b, clust == c].mean(0) for c in clust.unique()])
#
#             cluster_ids.append(clust)
#             centroids.append(clust_cent)
#
#         # 对齐各batch的簇数量（填充对齐）
#         max_k = max([c.shape[0] for c in centroids])
#         cluster_ids = torch.stack([
#             F.pad(c, (0, 0), value=-1) for c in cluster_ids
#         ], dim=0)
#         centroids = torch.stack([
#             F.pad(c, (0, 0, 0, max_k - c.shape[0]), value=0) for c in centroids
#         ], dim=0)
#
#         return cluster_ids, centroids
#
#     def calc_curvature(self, coords):
#         """
#         曲率计算函数（基于局部表面分析）
#         计算流程：
#         1. KNN搜索近邻点（k=10）
#         2. 构建局部协方差矩阵
#         3. 特征值分解得到主曲率
#         4. 曲率计算公式：λ_min / (λ_sum + ε)
#
#         参数：
#         - coords: 输入坐标 [B, N, 3]
#
#         返回：
#         - curvature: 每个点的曲率估计 [B, N]
#         """
#         B, N, _ = coords.shape
#         device = coords.device
#
#         # 展平坐标并生成批索引（用于批量KNN）
#         coords_flat = coords.view(-1, 3)  # [B*N, 3]
#         batch = torch.arange(B, device=device).repeat_interleave(N)  # [B*N]
#
#         # KNN搜索（查找每个点的10个最近邻）
#         _, idx = knn(
#             x=coords_flat,
#             y=coords_flat,
#             k=10,
#             batch_x=batch,
#             batch_y=batch
#         )  # [B*N, 10]
#
#         # 重构邻居坐标张量 [B, N, 10, 3]
#         neighbors = coords_flat[idx].view(B, N, 10, 3)
#
#         # 计算协方差矩阵（局部表面分析）
#         centered = neighbors - neighbors.mean(dim=2, keepdim=True)  # 中心化
#         cov = torch.einsum('bnij,bnik->bnjk', centered, centered) / 9  # 协方差矩阵 [B, N, 3, 3]
#
#         # 确保全精度计算（避免数值不稳定）
#         if cov.dtype != torch.float32:
#             cov = cov.float()
#
#         # 特征值分解（升序排列）
#         eigenvalues = torch.linalg.eigvalsh(cov)  # [B, N, 3]
#
#         # 曲率计算（最小特征值的归一化值）
#         curvature = eigenvalues[:, :, 0] / (eigenvalues.sum(-1) + 1e-6)  # 添加ε防止除零
#
#         # 恢复原始数据类型（与输入一致）
#         if coords.dtype != torch.float32:
#             curvature = curvature.to(coords.dtype)
#
#         return curvature
#
#
# class DynamicSparseAttention(nn.Module):
#     """
#     动态稀疏注意力模块（基于MoBA框架改进）
#     核心创新：
#     1. 几何引导的稀疏注意力：利用点云聚类限制注意力范围
#     2. 层次化路由机制：Top-K选择最相关区域
#     3. 混合注意力模式：自注意力+跨块注意力的自适应融合
#
#     主要参数：
#     - dim: 特征维度
#     - heads: 注意力头数
#     - topk: 路由选择的簇数量
#     - qk_dim: 查询/键的投影维度
#     - cluster_radius: 聚类基础半径
#     """
#
#     def __init__(self, dim=192, heads=4, topk=4, qk_dim=48, cluster_radius=0.5):
#         super().__init__()
#         self.heads = heads
#         self.topk = topk
#         self.scale = (dim // heads) ** -0.5  # 注意力缩放因子
#
#         # 几何聚类模块（核心组件）
#         self.clustering = GeometryAwareClustering(
#             init_radius=cluster_radius,
#             min_cluster_size=32
#         )
#
#         # 验证维度一致性
#         assert dim == heads * qk_dim, "dim必须等于heads * qk_dim"
#
#         # 动态路由参数
#         self.q_proj = nn.Linear(dim, heads * qk_dim, bias=False)#(192,4*48)
#         self.k_proj = nn.Linear(dim, heads * qk_dim, bias=False)
#         self.gate_mlp = nn.Sequential(
#             nn.Linear(3 + dim, 4 * dim),  # 输入：坐标+特征
#             nn.GELU(),
#             nn.Linear(4 * dim, heads)  # 输出每个头的门控值
#         )
#
#     def forward(self, q, k, v, coords=None):
#         """
#         前向传播流程：
#         1. 特征重组：将输入序列转换为点云形式
#         2. 虚拟坐标生成：为特征点分配空间坐标
#         3. 几何聚类：生成空间一致的分块
#         4. 动态路由：计算簇间注意力权重
#         5. 块重组：按簇组织特征数据
#         6. 混合注意力：自注意力与跨块注意力的融合
#
#         参数：
#         - q: 输入序列 [B, L, H, D]（L:空间长度，H:头数，D:每头维度）
#
#         返回：
#         - attn_out: 注意力输出 [B, L, C]
#         """
#         B, L, H, D = q.shape
#         assert H * D == self.q_proj.in_features, "输入特征维度不匹配"
#
#         # 阶段1：特征重组与虚拟坐标生成 --------------------------------------------
#         # 将输入序列转换为点云形式 [B, L*H, C]
#         # print("q",q.shape)#[2, 1722, 4, 48]
#         x = rearrange(q, "b l h d -> b l(h d)")
#         # print("x",x.shape)
#         # x = x.view(B, -1, self.heads, D)
#         # print("x1",x.shape)
#         C = H * D
#         N = L * H  # 总"点"数
#
#         # 生成虚拟3D坐标（假设输入特征具有2D空间结构）
#         x_coord = torch.linspace(0, 1, L).repeat(B, H, 1).to(q.device)  # X方向
#         y_coord = torch.linspace(0, 1, H).repeat(B, L, 1).transpose(1, 2).to(q.device)  # Y方向
#         coords = torch.stack([x_coord, y_coord], dim=-1)  # [B, H, L, 2]
#         coords = rearrange(coords, 'b h l d -> b (h l) d')  # 展平为点云坐标 [B, N, 2]
#         coords = F.pad(coords, (0, 1), value=0)  # 补零Z轴 [B, N, 3]
#
#         # 阶段2：几何感知分块 ----------------------------------------------------
#         cluster_ids, centroids = self.clustering(coords, x)  # 聚类结果
#
#         # print("cluster_ids",cluster_ids.shape)#([2, 6888])
#         # print("centroids",centroids.shape)#([2, 6, 51])
#
#         # x = rearrange(q, "b l h d -> b l(h d)")
#         # print("x",x.shape)#[2, 1722, 4, 48]
#
#         # 阶段3：动态路由计算 ----------------------------------------------------
#         # 查询投影 [B, L, H, qk_dim]
#         Q = self.q_proj(x)
#         Q = rearrange(Q, "b l (h d) -> b l h d", h=self.heads)
#
#         # 键投影（使用簇中心特征）[B, K, H, Dk]
#         K_cent = self.k_proj(centroids[..., 3:]).view(B, -1, self.heads, D)
#
#         # 簇级注意力得分（查询与簇中心的相似度）
#         attn_scores = torch.einsum('bnhd,bkhd->bhnk', Q, K_cent) * self.scale  # [B,H,N,K]
#
#         # 几何约束项（距离衰减函数）
#         dist = torch.cdist(
#             coords.view(B * N, 3),
#             centroids[..., :3].view(B * centroids.size(1), 3)
#         ).view(B, N, -1)  # [B, N, K]
#         dist_mask = torch.sigmoid(-5.0 * dist)  # 距离越近，权重越大
#         # print("dist_mask",dist_mask.shape)
#         # print("attn_scores",attn_scores.shape)
#         # dist_mask = dist_mask.unsqueeze(1)  # 添加维度 h → [B, 1, N, K]
#         # dist_mask = dist_mask.expand(-1, self.heads, -1, -1)  # 复制到所有头 → [B, H, N, K]
#         dist_mask = rearrange(dist_mask, 'b (h n) k -> b h n k', h=4, n=1722)
#         dist_mask = rearrange(dist_mask, 'b h n (k_sub k2) -> b h n k_sub k2', k_sub=6, k2=2)
#         dist_mask = dist_mask[..., 0]  # 形状变为 [2,4,1722,6]
#
#         attn_scores += dist_mask
#
#
#         # Top-K路由选择（每个头独立选择相关簇）
#         topk_scores, topk_indices = torch.topk(attn_scores, k=self.topk, dim=-1)  # [B,H,N,topk]
#
#         topk_indices = torch.clamp(topk_indices, min=0, max=centroids.size(1) - 1)  # 边界保护
#
#         topk_indices =  repeat(topk_indices, 'b h n k -> b h (2 n) k')#强行添加
#         # 阶段4：块重组与混合注意力计算 ------------------------------------------
#         q_block, k_block, v_block, cu_seqlens = self.reorganize_blocks(x, Q, cluster_ids, topk_indices)
#
#         attn_out = self.mixed_attention(q_block, k_block, v_block, cu_seqlens, cu_seqlens)
#
#
#         # 恢复原始形状 [B, L, C]
#         return attn_out.view(B, L, -1)
#
#     def reorganize_blocks(self, x, Q, cluster_ids, topk_indices):
#         # cluster_ids: 聚类结果[B, N]，标记每个位置所属的簇编号
#         #
#         # topk_indices: 每个簇的Top - K关联簇索引[B, H, P, K]（Head数, 最大簇数, TopK值）
#         print("cluster_ids",cluster_ids.shape)
#         print("cluster_ids",cluster_ids)
#         B, N, C = x.shape
#         H, K = self.heads, topk_indices.shape[-1]
#         q_blocks, k_blocks, v_blocks = [], [] ,[]
#         cu_seqlens = [0]
#
#         max_valid_idx = topk_indices.shape[2] - 1 # 最大允许索引值
#         print("max_valid_idx",max_valid_idx)
#         # 修复步骤1：预处理cluster_ids，确保所有ID <= max_valid_idx
#         cluster_ids = torch.where(
#             (cluster_ids == -1) | (cluster_ids > max_valid_idx),
#             -1,
#             cluster_ids
#         )
#
#         for b in range(B):
#             # 修复步骤2：使用增强过滤条件
#             valid_clusters = torch.unique(cluster_ids[b])
#             valid_clusters = valid_clusters[
#                 (valid_clusters != -1) &
#                 (valid_clusters <= max_valid_idx)  # 严格边界检查
#                 ]
#
#             for c in valid_clusters:
#                 # 修复步骤3：二次索引过滤
#                 point_mask = (cluster_ids[b] == c)
#                 point_mask &= (cluster_ids[b] <= max_valid_idx)  # 防御性编程
#                 point_idx = point_mask.nonzero().squeeze(-1)
#                 print("x",x.shape)
#                 if len(point_idx) == 0:
#                     continue
#
#                 # 修复步骤4：动态维度验证
#                 try:
#                     print("x", x.shape)
#                     print("topk_indices",topk_indices.shape)
#                     print("point_idx",point_idx.shape)
#                     # head_topk = topk_indices[b, :, point_idx]
#                 except IndexError as e:
#
#                     print(
#                         f"动态维度检查: b={b}, point_idx.max()={point_idx.max()}, topk_indices.shape={topk_indices.shape}")
#                     raise
#                 print("x", x.shape)
#                 q_block = Q[b, point_idx].contiguous()
#                 print("x", x.shape)
#                 k_block = self.k_proj(x[b, point_idx]).view(-1, H, C // H).contiguous()
#                 print("x", x.shape)
#                 v_block = self.v_proj(x[b, point_idx]).view(-1, H, C // H).contiguous()
#                 print("x", x.shape)
#                 q_blocks.append(q_block)
#                 k_blocks.append(k_block)
#                 v_blocks.append(v_block)
#                 print("x", x.shape)
#                 cu_seqlens.append(cu_seqlens[-1] + len(point_idx))
#                 print("x", x.shape)
#
#         return q_blocks, k_blocks, v_blocks, cu_seqlens
#
#     def mixed_attention(self, q, k, v, cu_seqlens_q, cu_seqlens_k):
#         """
#         混合注意力计算（结合自注意力和跨块注意力）
#         技术要点：
#         1. 使用FlashAttention加速计算
#         2. 门控机制动态融合两种注意力模式
#         3. 因果性约束（跨块注意力）
#         """
#         # 自注意力（块内注意力）
#         self_attn = flash_attn_varlen_func(
#             q, k, v,
#             cu_seqlens_q=cu_seqlens_q,
#             cu_seqlens_k=cu_seqlens_k,
#             max_seqlen_q=(cu_seqlens_q[-1] // self.heads),
#             max_seqlen_k=(cu_seqlens_k[-1] // self.heads),
#             dropout_p=0.0,
#             causal=False  # 非因果自注意力
#         )
#
#         # 跨块注意力（关注前面块的信息）
#         cross_attn = flash_attn_varlen_func(
#             q, k, v,
#             cu_seqlens_q=cu_seqlens_q,
#             cu_seqlens_k=cu_seqlens_k,
#             max_seqlen_q=(cu_seqlens_q[-1] // self.heads),
#             max_seqlen_k=(cu_seqlens_k[-1] // self.heads),
#             dropout_p=0.0,
#             causal=True  # 因果性约束
#         )
#
#         # 自适应门控融合（学习两种注意力的权重）
#         gate = torch.sigmoid(self.gate_mlp(q.mean(dim=1)))  # [S, H]
#         return gate * self_attn + (1 - gate) * cross_attn

# class GeometryAwareClustering(nn.Module):
#     """几何感知动态分块模块 v2.1"""
#
#     def __init__(self, feat_dim=192, base_radius=0.1, curv_thresh=0.3):
#         super().__init__()
#         self.base_radius = nn.Parameter(torch.tensor(base_radius))
#         self.curv_thresh = curv_thresh
#         self.feat_extractor = nn.Sequential(
#             nn.Linear(3, feat_dim // 4),
#             FastBatchNorm1d(feat_dim // 4),
#             nn.GELU(),
#             nn.Linear(feat_dim // 4, feat_dim // 2)
#         )
#
#         # 动态半径预测器
#         self.radius_predictor = nn.Sequential(
#             nn.Linear(feat_dim // 2 + 1, 32),  # 特征+曲率
#             nn.ReLU(),
#             nn.Linear(32, 1),
#             nn.Sigmoid()
#         )
#
#     def calc_geometric_features(self, coords):
#         """计算几何特征 (B,N,3) -> (B,N,feat_dim//2)"""
#         B, N, _ = coords.shape
#         coords_flat = coords.view(-1, 3)
#
#         # KNN几何特征
#         _, idx = knn(coords_flat, coords_flat, k=10)
#         neighbors = coords_flat[idx].view(B, N, 10, 3)
#         centered = neighbors - neighbors.mean(dim=2, keepdim=True)
#         cov = torch.einsum('bnij,bnik->bnjk', centered, centered) / 9
#         eigvals = torch.linalg.eigvalsh(cov)
#         curv = eigvals[..., 0] / (eigvals.sum(-1) + 1e-6)  # (B,N)
#
#         # 特征融合
#         geo_feat = self.feat_extractor(coords)  # (B,N,C//2)
#         return torch.cat([geo_feat, curv.unsqueeze(-1)], dim=-1)  # (B,N,C//2+1)
#
#     def forward(self, coords, features):
#         """动态分块主函数
#         Args:
#             coords: (B,N,3) 点云坐标
#             features: (B,N,C) 点特征
#         Returns:
#             block_feats: (B,K,C) 分块特征
#             block_masks: (B,N) 分块归属标签
#         """
#         B, N, C = features.shape
#
#         # 计算动态半径
#         geo_feat = self.calc_geometric_features(coords)  # (B,N,C//2+1)
#         radii = self.base_radius * self.radius_predictor(geo_feat)  # (B,N,1)
#
#         # 分块生成
#         block_feats = []
#         block_masks = []
#         for b in range(B):
#             clusters = []
#             masks = torch.zeros(N, dtype=torch.long)
#             cluster_id = 1
#
#             # 密度感知聚类
#             for i in torch.randperm(N):  # 随机遍历防偏
#                 if masks[i] == 0:
#                     dist = torch.norm(coords[b] - coords[b, i], dim=1)
#                     mask = (dist < radii[b, i].squeeze()) & (masks == 0)
#                     if mask.sum() >= 16:  # 最小分块大小
#                         # 特征聚合
#                         feat = features[b][mask].mean(0)
#                         clusters.append(feat)
#                         masks[mask] = cluster_id
#                         cluster_id += 1
#
#             # 处理未聚类点
#             unclustered = (masks == 0)
#             if unclustered.sum() > 0:
#                 clusters.append(features[b][unclustered].mean(0))
#                 masks[unclustered] = cluster_id
#
#             block_feats.append(torch.stack(clusters))
#             block_masks.append(masks)
#
#         return torch.nested.nested_tensor(block_feats), torch.stack(block_masks)
#
#
# class DynamicSparseAttention(nn.Module):
#     """动态稀疏注意力 v3.2（支持几何引导）"""
#
#     def __init__(self, hidden_dim=192, nheads=4, topk_ratio=0.3):
#         super().__init__()
#         self.nheads = nheads
#         self.head_dim = hidden_dim // nheads
#         self.topk = int(topk_ratio * hidden_dim)
#
#         # 投影层
#         self.q_proj = nn.Linear(hidden_dim, hidden_dim)
#         self.k_proj = nn.Linear(hidden_dim, hidden_dim)
#         self.v_proj = nn.Linear(hidden_dim, hidden_dim)
#
#         # 几何门控
#         self.geo_gate = nn.Sequential(
#             nn.Linear(3 + 64, nheads),  # 坐标+局部特征
#             nn.Sigmoid()
#         )
#
#         # 局部特征提取
#         self.local_conv = nn.Sequential(
#             nn.Conv1d(hidden_dim, 64, kernel_size=3, padding=1),
#             nn.BatchNorm1d(64),
#             nn.ReLU()
#         )
#
#     def forward(self, query, key, value, coords, block_masks):
#         """
#         Args:
#             query/key/value: (B,N,C)
#             coords: (B,N,3)
#             block_masks: (B,N)
#         """
#         B, N, C = query.shape
#
#         # 几何门控计算
#         local_feat = self.local_conv(query.permute(0, 2, 1)).permute(0, 2, 1)
#         geo_feat = torch.cat([coords, local_feat], dim=-1)
#         gate = self.geo_gate(geo_feat)  # (B,N,H)
#
#         # 动态投影
#         q = rearrange(self.q_proj(query), 'b n (h d) -> b h n d', h=self.nheads)
#         k = rearrange(self.k_proj(key), 'b n (h d) -> b h n d', h=self.nheads)
#         v = rearrange(self.v_proj(value), 'b n (h d) -> b h n d', h=self.nheads)
#
#         # 块内注意力计算
#         attn = torch.einsum('bhid,bhjd->bhij', q, k) / (self.head_dim ** 0.5)
#
#         # 生成块内注意力掩码
#         block_mask = (block_masks.unsqueeze(1) == block_masks.unsqueeze(2))  # (B,N,N)
#         attn = attn.masked_fill(~block_mask.unsqueeze(1), float('-inf'))
#
#         # Top-K稀疏化
#         attn = F.softmax(attn, dim=-1)
#         topk_val, topk_idx = torch.topk(attn, k=self.topk, dim=-1)
#         sparse_attn = torch.zeros_like(attn).scatter(-1, topk_idx, topk_val)
#
#         # 门控增强
#         sparse_attn = sparse_attn * gate.permute(0, 2, 1).unsqueeze(-1)
#
#         # 值聚合
#         output = torch.einsum('bhij,bhjd->bhid', sparse_attn, v)
#         return rearrange(output, 'b h n d -> b n (h d)')
#
#
# class HybridAggregator(nn.Module):
#     """混合特征聚合层（集成动态分块）"""
#
#     def __init__(self, feat_dim=192, nheads=4):
#         super().__init__()
#         self.clustering = GeometryAwareClustering(feat_dim)
#         self.attention = DynamicSparseAttention(feat_dim, nheads)
#         self.gate = nn.Parameter(torch.tensor(0.5))  # 动态分块权重
#
#         # 残差连接
#         self.norm1 = nn.LayerNorm(feat_dim)
#         self.norm2 = nn.LayerNorm(feat_dim)
#         self.mlp = nn.Sequential(
#             nn.Linear(feat_dim, feat_dim * 4),
#             nn.GELU(),
#             nn.Linear(feat_dim * 4, feat_dim)
#         )
#
#     def forward(self, x, coords):
#         """
#         Args:
#             x: (B,N,C) 输入特征
#             coords: (B,N,3) 点云坐标
#         """
#         # 动态分块
#         block_feats, block_masks = self.clustering(coords, x)
#
#         # 分块注意力
#         block_attn = self.attention(x, block_feats, block_feats, coords, block_masks)
#
#         # 残差连接
#         x = self.norm1(x + self.gate * block_attn)
#         x = self.norm2(x + self.mlp(x))
#         return x




# class DynamicSparseAttention(nn.Module):
#     def __init__(self, hidden_dim, nheads, window_size=64, topk_ratio=0.5, gate_dim=256):
#         super().__init__()
#         self.hidden_dim = hidden_dim
#         self.nheads = nheads
#         self.window_size = window_size
#         self.topk_ratio = topk_ratio
#
#         # QKV投影层
#         self.q_proj = nn.Linear(hidden_dim, hidden_dim)#[2,1196,4,48]
#         self.k_proj = nn.Linear(hidden_dim, hidden_dim)
#         self.v_proj = nn.Linear(hidden_dim, hidden_dim)
#
#         # 关键区域门控网络
#         self.gate_network = nn.Sequential(
#             nn.Linear(2 * hidden_dim, gate_dim),  # 输入是Query和Key的拼接
#             nn.ReLU(),
#             nn.Linear(gate_dim, nheads),
#             nn.Sigmoid()  # 输出多头门控值，范围[0,1]
#         )
#
#     def forward(self, queries, keys, values):
#         """输入输出与原模块一致"""
#         queries = queries.float()
#         keys = keys.float()
#         values = values.float()
#
#         # 投影QKV
#         q = self.q_proj(queries)  # [N, L, H, D]
#         k = self.k_proj(keys)  # [N, S, H, D]
#         v = self.v_proj(values)  # [N, S, H, D]
#
#         # 生成动态稀疏掩码和门控值
#         sparse_mask, gate_values = self._generate_gated_mask(q, k)  # [N, H, L, S], [N, L, H]
#
#         # 稀疏注意力计算（带门控）
#         attn = self._gated_sparse_attention(q, k, v, sparse_mask, gate_values)
#         return attn.contiguous()
#
#     def _generate_gated_mask(self, q, k):
#         """生成动态稀疏掩码 + 关键区域门控值"""
#         N, L, H, D = q.shape
#         S = k.shape[1]
#
#         # 步骤1: 生成基础稀疏掩码 ----------------------------------------------
#         # 计算有效窗口
#         effective_win = min(self.window_size, S)
#         half_win = effective_win // 2
#
#         # 向量化窗口掩码
#         r = torch.arange(S, device=q.device).view(1, S) - torch.arange(L, device=q.device).view(L, 1)
#         base_mask = (r >= -half_win) & (r <= half_win)  # [L, S]
#
#         # 动态评分
#         q_exp = rearrange(q, "n l h d -> n h l d")  # [N, H, L, D]
#         k_exp = rearrange(k, "n s h d -> n h s d")  # [N, H, S, D]
#         qk = torch.einsum("nhld,nhsd->nhls", q_exp, k_exp) / (D ** 0.5)  # [N, H, L, S]
#
#         # 窗口内Top-K选择
#         qk = qk.masked_fill(~base_mask[None, None, :, :], float('-inf'))
#         topk = max(1, min(int(effective_win * self.topk_ratio), effective_win))
#         topk_val, topk_idx = torch.topk(qk, k=topk, dim=-1)  # [N, H, L, topk]
#
#         # 生成稀疏掩码
#         sparse_mask = torch.zeros_like(qk, dtype=torch.bool)
#         sparse_mask.scatter_(-1, topk_idx, True)
#
#         # 步骤2: 生成关键区域门控值 ------------------------------------------
#         # 拼接Query和Key的特征（取均值）
#         q_feat = q.mean(dim=2)  # [N, L, D]
#         k_feat = k.mean(dim=2)  # [N, S, D]
#
#         # 通过插值对齐序列长度
#         if S != L:
#             k_feat = F.interpolate(k_feat.permute(0, 2, 1), size=L, mode='linear').permute(0, 2, 1)
#
#         # 拼接特征并生成门控值
#         gate_input = torch.cat([q_feat, k_feat], dim=-1)  # [N, L, 2D]
#         gate_values = self.gate_network(gate_input)  # [N, L, H]
#
#         return sparse_mask, gate_values
#
#     def _gated_sparse_attention(self, q, k, v, mask, gate):
#         """带门控的稀疏注意力计算"""
#         # 计算原始注意力分数
#         attn = torch.einsum("nlhd,nshd->nlsh", q, k) / (self.hidden_dim ** 0.5)  # [N, L, S, H]
#         attn = attn.permute(0, 3, 1, 2)  # [N, H, L, S]
#
#         # 应用门控增强关键区域
#         gate_exp = gate.permute(0, 2, 1).unsqueeze(-1)  # [N, H, L, 1]
#         attn = attn * (1 + gate_exp)  # 门控增强，+1保持原始注意力范围
#
#         # 掩码处理
#         attn = attn.masked_fill(~mask, float('-inf'))
#         attn = torch.softmax(attn, dim=-1)
#         # print("attn",attn.shape)
#         #
#         # print("v",v.shape)
#         # print("q", q.shape)
#         # print("k", k.shape)
#         # 聚合Value
#         output = torch.einsum("nlhs,nshd->nlhd",
#                               attn.permute(0, 3, 1, 2),  # [N, L, S, H]
#                               v)  # [N, S, H, D]
#         return output


# 这是一个注意力层，它结合了查询、键和值的线性变换以及注意力机制，用于处理序列数据。
# class AttentionLayer(nn.Module):
#     def __init__(
#         self, hidden_dim, guidance_dim, nheads=8, attention_type="sparse"
#     ):#hidden_dim64   guidance_dim64
#         super().__init__()
#         self.nheads = nheads
#         self.q = nn.Linear(hidden_dim + guidance_dim, hidden_dim)#(128,64)
#         self.k = nn.Linear(hidden_dim + guidance_dim, hidden_dim)#(128,64)
#         self.v = nn.Linear(hidden_dim, hidden_dim)#(64,64)
#         print("self.q",self.q.weight.shape)
#         if attention_type == "sparse":
#             self.attention = SpargeAttention(
#                 hidden_dim = hidden_dim,#64
#                 nheads = nheads,#64
#                 window_size=64,
#                 sparse_ratio=0.5
#             )
#         # if attention_type == "linear":
#         #     self.attention = LinearAttention()
#         # elif attention_type == "full":
#         #     self.attention = FullAttention()
#         # elif attention_type == "sparse":
#         #     self.attention = SpargeAttention()
#         else:
#             raise NotImplementedError
#
#     def forward(self, x):
#         """
#         Arguments:
#             x: B, L, C
#         """
#         q = self.q(x)
#         k = self.k(x)
#         v = self.v(x)
#
#         q = rearrange(q, "B L (H D) -> B L H D", H=self.nheads)
#         k = rearrange(k, "B S (H D) -> B S H D", H=self.nheads)
#         v = rearrange(v, "B S (H D) -> B S H D", H=self.nheads)
#
#         out = self.attention(q, k, v)
#         out = rearrange(out, "B L H D -> B L (H D)")
#         return out

# 这两个类分别实现了类别变换层和空间变换层，它们结合了注意力机制和多层感知机（MLP），用于处理类别信息和空间信息。


class DynamicSparseAttention(nn.Module):
    """
    内存友好版动态稀疏注意力
    - 生成 TopK 索引时不创建巨型 scores
    - 稀疏注意力分块计算降低峰值显存
    - 融合层用线性权重切片求和（等价于 concat->Linear）
    - 修正 einsum 维度与一些细节
    输入/输出张量形状均保持为 [B, L, H, D]
    """

    def __init__(self, hidden_dim, nheads, block_sizes=(8, 32, 64),
                 topk_ratio=0.25, gate_dim=256, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.nheads = nheads
        self.block_sizes = list(block_sizes)
        self.num_blocks = len(self.block_sizes)
        self.topk_ratio = float(topk_ratio)

        # QKV projections（对每个 head 的 D 维做线性变换）
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        # 多块权重预测器（用全局特征预测各块权重，Softmax 归一）
        self.block_weight_predictor = nn.Sequential(
            nn.Linear(hidden_dim, gate_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(gate_dim, self.num_blocks),
            nn.Softmax(dim=-1)
        )

        # 融合层：等价替代 concat->[Linear,LayerNorm,ReLU]
        # 这里保留一个 Linear 权重，再做“切片求和”，避免构造 [B,L,H,D*num_blocks]
        self.fusion_linear = nn.Linear(hidden_dim * self.num_blocks, hidden_dim, bias=True)
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.fusion_act = nn.ReLU()

        # 门控网络（增强注意力分数）
        self.gate_network = nn.Sequential(
            nn.Linear(2 * hidden_dim, gate_dim),
            nn.ReLU(),
            nn.Linear(gate_dim, nheads),
            # nn.Sigmoid()
        )

        # per-head 位置偏置，加在注意力分数上
        self.position_bias = nn.Parameter(torch.randn(1, nheads, 1, 1))

        # 剪枝相关（占位，推理期可扩展）
        self.block_importance = nn.Parameter(torch.ones(self.num_blocks))
        self.register_buffer('block_ema', torch.zeros(self.num_blocks))

    # ====== 核心：仅生成 TopK 索引（不建巨型 scores），且不记录梯度 ======
    def _generate_topk_indices(self, q, k, block_size: int, token_chunk: int = 256):
        """
        q: [B,L,H,D], k: [B,S,H,D]
        return: topk_idx [B,H,L,topk], effective_win
        仅生成索引；按 token_chunk 批处理，避免 per-token 循环导致卡顿。
        """
        device = q.device
        B, L, H, D = q.shape
        S = k.shape[1]
        if isinstance(block_size, torch.Tensor):
            block_size = int(block_size.item())

        effective_win = min(int(block_size), int(S))
        # print("effective_win",effective_win)
        half_win = (effective_win - 1) // 2
        topk = max(1, int(effective_win * self.topk_ratio))

        qh = rearrange(q, "b l h d -> b h l d").contiguous()
        kh = rearrange(k, "b s h d -> b h s d").contiguous()
        out_idx = torch.empty(B, H, L, topk, dtype=torch.long, device=device)

        with torch.no_grad():
            scale = 1.0 / (D ** 0.5)
            for t0 in range(0, L, token_chunk):
                t1 = min(L, t0 + token_chunk)
                tc = t1 - t0  # 本块 token 数
                qi = qh[:, :, t0:t1, :]  # [B,H,tc,D]

                # 计算每个 i 的窗口 [start_i, end_i)
                idx = torch.arange(t0, t1, device=device)  # 绝对位置
                start = (idx - half_win).clamp_(0, S - 1)  # [tc]
                end = (idx + half_win + 1).clamp_(0, S)  # [tc]
                win = (end - start).clamp_min_(1)  # 每个 i 的窗口大小（边界处可能小于 effective_win）
                max_win = int(effective_win)

                # 为了批量化计算，把每个 i 的窗口都 pad 到相同长度 max_win
                # 构造 [tc, max_win] 的相对索引，再加 start 得到绝对索引
                rel = torch.arange(max_win, device=device).view(1, max_win)  # [1, max_win]
                abs_idx = start.view(tc, 1) + rel  # [tc, max_win]
                abs_idx = torch.minimum(abs_idx, (end - 1).view(tc, 1))  # 超过实际窗口的用末尾元素重复

                # 扩展到 [B,H,tc,max_win,D]，一次 gather 出所有 K 片段
                gather_index = abs_idx.view(1, 1, tc, max_win, 1).expand(B, H, tc, max_win, D)
                k_win = torch.gather(kh.unsqueeze(2).expand(-1, -1, tc, -1, -1), 3, gather_index)  # [B,H,tc,max_win,D]

                # 打分 [B,H,tc,max_win]
                scores = torch.matmul(qi.unsqueeze(3), k_win.transpose(-1, -2)).squeeze(3).mul_(scale)

                # 对每个 i 只在其有效窗口位置上做 topk；为统一处理，我们先把无效位置置为 -inf
                mask = (rel < win.view(tc, 1)).view(1, 1, tc, max_win)  # [1,1,tc,max_win]
                scores = scores.masked_fill(~mask, float("-inf"))

                # 直接 topk；当有效窗口 < topk 时 topk 会返回 -inf 的位置，我们再把它替换为该 i 的最后一个有效索引
                topk_vals, topk_pos = torch.topk(scores, k=min(topk, max_win), dim=-1)  # [B,H,tc,k']
                # 取出真实的索引
                topk_abs = torch.gather(abs_idx.view(1, 1, tc, max_win).expand(B, H, tc, max_win), -1, topk_pos)

                # 如果 k'<topk（发生在边界），用该 i 的窗口最后一个位置来填充
                if topk_abs.shape[-1] < topk:
                    pad = topk - topk_abs.shape[-1]
                    pad_val = (end - 1).view(1, 1, tc, 1).expand(B, H, tc, pad)
                    topk_abs = torch.cat([topk_abs, pad_val], dim=-1)

                out_idx[:, :, t0:t1, :] = topk_abs

                # 可选：偶尔同步一下有助于更快暴露驱动错误（调试期）
                # torch.cuda.synchronize()

        return out_idx, effective_win

    # ====== 稀疏注意力：分块（head/token chunk）计算，降低峰值显存 ======
    def _optimized_sparse_attention_chunked(self, q, k, v, topk_idx, gate,
                                            head_chunk: int = 0, token_chunk: int = 0):
        """
        q/k/v: [B,L/S,H,D], topk_idx: [B,H,L,topk], gate: [B,L,H]
        返回: [B,L,H,D]
        """
        B, L, H, D = q.shape
        topk = topk_idx.shape[-1]

        qh = rearrange(q, "b l h d -> b h l d")
        kh = rearrange(k, "b s h d -> b h s d")
        vh = rearrange(v, "b s h d -> b h s d")

        # 默认 chunk 策略：把 head 分 2 段，token 512 一段（可根据显存调小）
        if head_chunk in (0, None):
            head_chunk = max(1, H // 2) if H > 1 else 1
        if token_chunk in (0, None):
            token_chunk = 512 if L >= 512 else L

        out = q.new_zeros(B, H, L, D)
        scale = 1.0 / (D ** 0.5)
        pos_bias = self.position_bias  # [1,H,1,1]
        gate_bhl1 = gate.permute(0, 2, 1).unsqueeze(-1)  # [B,H,L,1]

        max_index = kh.size(2) - 1
        topk_idx = torch.clamp(topk_idx, 0, max_index)  # 安全边界

        for h0 in range(0, H, head_chunk):
            h1 = min(H, h0 + head_chunk)
            kh_slice = kh[:, h0:h1, :, :]
            vh_slice = vh[:, h0:h1, :, :]
            pb_slice = pos_bias[:, h0:h1, :, :]
            for t0 in range(0, L, token_chunk):
                t1 = min(L, t0 + token_chunk)

                q_slice = qh[:, h0:h1, t0:t1, :]  # [B,hc,tc,D]
                idx_slice = topk_idx[:, h0:h1, t0:t1, :]  # [B,hc,tc,topk]
                gather_index = idx_slice.unsqueeze(-1).expand(-1, -1, -1, -1, D)  # [B,hc,tc,topk,D]

                # 采样 K/V -> [B,hc,tc,topk,D]
                k_sel = torch.gather(kh_slice.unsqueeze(2).expand(-1, -1, t1 - t0, -1, -1), 3, gather_index)
                v_sel = torch.gather(vh_slice.unsqueeze(2).expand(-1, -1, t1 - t0, -1, -1), 3, gather_index)

                # scores: [B,hc,tc,topk]
                scores = torch.matmul(q_slice.unsqueeze(3), k_sel.transpose(-1, -2)).squeeze(3).mul_(scale)
                scores = scores + pb_slice  # 广播到 [B,hc,tc,topk]
                scores = scores * (1.0 + torch.sigmoid(gate_bhl1[:, h0:h1, t0:t1, :]))

                w = F.softmax(scores, dim=-1)  # [B,hc,tc,topk]
                # out_partial: [B,hc,tc,D]
                out[:, h0:h1, t0:t1, :] = torch.einsum("bhlt,bhltd->bhld", w, v_sel)

                # 及时释放切片引用
                del q_slice, idx_slice, gather_index, k_sel, v_sel, scores, w

        return rearrange(out, "b h l d -> b l h d")

    # ====== 融合层：等价于 concat->Linear->LayerNorm->ReLU，但不分配巨型拼接 ======
    def _fuse_blocks_sum_of_linears(self, block_outputs):
        """
        block_outputs: List[[B,L,H,D]]，长度 = num_blocks
        等价于: concat(block_outputs, dim=-1) 经过 self.fusion_linear，再 LayerNorm+ReLU
        数学等价实现：sum_i (Wi @ x_i) + b
        """
        assert len(block_outputs) == self.num_blocks
        B, L, H, D = block_outputs[0].shape

        W = self.fusion_linear.weight  # [D, D*num_blocks]
        b = self.fusion_linear.bias  # [D]
        pieces = []
        for i, xi in enumerate(block_outputs):
            Wi = W[:, i * D:(i + 1) * D]  # [D, D]
            pieces.append(torch.matmul(xi, Wi.t()))  # [B,L,H,D]
        fused = torch.stack(pieces, dim=0).sum(dim=0)  # [B,L,H,D]
        fused = fused + b.view(1, 1, 1, -1)
        fused = self.fusion_norm(fused)
        fused = self.fusion_act(fused)
        return fused

    # ====== （可选）推理期剪枝：此处占位，训练期不启用 ======
    def prune_blocks(self, x, keep_ratio=0.25):
        if self.training or self.num_blocks == 1:
            return x
        return x  # 如需推理剪枝，可在此处按块做 mask（不改变本次实现功能）

    # ====== 前向 ======
    def forward(self, queries, keys, values, head_chunk: int = 0, token_chunk: int = 0):
        """
        queries/keys/values: [B, L/S, H, D]
        返回: [B, L, H, D]
        """
        B, L, H, D = queries.shape
        S = keys.shape[1]
        assert H == self.nheads, f"nheads mismatch: got input H={H}, init={self.nheads}"

        # QKV
        q_proj = self.q_proj(queries)  # [B,L,H,D]
        k_proj = self.k_proj(keys)  # [B,S,H,D]
        v_proj = self.v_proj(values)  # [B,S,H,D]

        # 门控特征
        q_feat = q_proj.mean(dim=2)  # [B,L,D]
        k_feat = k_proj.mean(dim=2)  # [B,S,D]
        if S != L:
            k_feat = F.interpolate(k_feat.permute(0, 2, 1), size=L, mode='nearest').permute(0, 2, 1)
        gate_values = self.gate_network(torch.cat([q_feat, k_feat], dim=-1))  # [B,L,H]
        # gate_values = torch.cat([q_feat, k_feat], dim=-1) # [B,L,H]  #no AGCE

        # 全局特征 -> 预测块权重
        global_feat = queries.mean(dim=1).mean(dim=1)  # [B,D]
        block_weights = self.block_weight_predictor(global_feat)  # [B,num_blocks]

        # 多块注意力：在线计算，避免 stack 与巨型拼接
        block_outputs = []
        weighted_sum = queries.new_zeros(B, L, H, D)

        for bi, block_size in enumerate(self.block_sizes):
            topk_idx, _ = self._generate_topk_indices(q_proj, k_proj, block_size)
            attn = self._optimized_sparse_attention_chunked(
                q_proj, k_proj, v_proj, topk_idx, gate_values,
                head_chunk=head_chunk, token_chunk=token_chunk
            )  # [B,L,H,D]

            block_outputs.append(attn)

            # 在线加权和（避免 stack 后再乘）
            w = block_weights[:, bi].view(B, 1, 1, 1)  # [B,1,1,1]
            weighted_sum = weighted_sum + attn * w

        # 等价融合：sum_i (Wi @ x_i) + b，再 LN+ReLU
        fused = self._fuse_blocks_sum_of_linears(block_outputs)#concat->Linear->LayerNorm->ReLU

        # return fused + weighted_sum

        # 残差样式聚合
        out = fused + weighted_sum

        # 推理期可选剪枝（当前返回原样）
        if (not self.training) and self.num_blocks > 1:
            out = self.prune_blocks(out)

        return out


class ClassTransformerLayer(nn.Module):
    def __init__(
            self,
            hidden_dim=64,
            guidance_dim=64,
            nheads=8,
            attention_type="linear",
    ) -> None:
        super().__init__()
        self.attention = AttentionLayer(
            hidden_dim,
            guidance_dim,
            nheads=nheads,
            attention_type="linear",
        )
        self.MLP = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.norm_xbg = nn.LayerNorm([2, hidden_dim])
        self.base_merge = nn.Conv1d(2, 1, kernel_size=1, bias=False)
        self.base_merge.weight = nn.Parameter(
            torch.tensor([[1.0], [0.0]]).reshape_as(self.base_merge.weight)
        )

    def forward(self, x, base_pred):
        """
        Arguments:
            x: B, C, T, N
            base_pred: N, 1
        """
        B, _, _, N = x.size()
        x_pool = rearrange(x, "B C T N -> (B N) T C")

        if base_pred is not None:
            x_bg = x_pool[:, :1].clone()
            x_pool[:, :1] = self.base_merge(
                self.norm_xbg(
                    torch.cat(
                        [
                            x_bg,
                            base_pred.unsqueeze(-1).repeat(
                                1, 1, x_bg.shape[-1]
                            ),
                        ],
                        dim=1,
                    )
                )
            )  # N, 2, C

        x_pool = x_pool + self.attention(self.norm1(x_pool))
        x_pool = x_pool + self.MLP(self.norm2(x_pool))

        x_pool = rearrange(x_pool, "(B N) T C -> B C T N", N=N)

        x = x + x_pool  # Residual
        return x


# 这两个类分别实现了类别变换层和空间变换层，它们结合了注意力机制和多层感知机（MLP），用于处理类别信息和空间信息。
class SpatialTransformerLayer(nn.Module):
    def __init__(
            self,
            hidden_dim=64,  # 64
            guidance_dim=64,  # 512
            nheads=8,  # 4
            attention_type="dynamic_sparse",
            block_sizes=[16, 64],
    ) -> None:
        super().__init__()
        self.attention = AttentionLayer(
            hidden_dim,  # 64
            guidance_dim,  # 512
            nheads=nheads,  # 4s
            attention_type="dynamic_sparse",
            block_sizes=[16, 32],
        )
        self.MLP = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        """
        Arguments:
            x: B, C, T, N
        """
        B, _, T, N = x.size()
        # print("x",x.shape)#(1,192,2,1586)
        x_pool = rearrange(x, "B C T N -> (B T) N C")
        # print("x_pool",x_pool.shape)#(2,1586,192)
        # print("self.norm1(x_pool)", self.norm1(x_pool).shape)
        # print("self.attention(self.norm1(x_pool))",self.attention(self.norm1(x_pool)).shape)#(2,1586,76128)
        x_pool = x_pool + self.attention(self.norm1(x_pool))  # Attention
        x_pool = x_pool + self.MLP(self.norm2(x_pool))  # MLP

        x_pool = rearrange(x_pool, "(B T) N C -> B C T N", T=T)

        x = x + x_pool  # Residual
        return x


# 这是一个聚合层，它结合了空间注意力和类别注意力，用于整合不同来源的信息。对输入数据进行特征聚合和增强（HCA）
class AggregatorLayer(nn.Module):
    def __init__(
            self,
            hidden_dim=64,
            guidance_dim=512,
            nheads=4,
            block_sizes=[16, 64],
            attention_type="sparse",
            attention_type1="linear",
            topk_ratio=0.3
    ) -> None:
        super().__init__()
        self.spatial_attention = SpatialTransformerLayer(
            hidden_dim,  # 192
            guidance_dim,  # 0
            nheads=nheads,  # 4
            attention_type="dynamic_sparse",
            block_sizes=[16, 32],
        )
        self.class_attention = ClassTransformerLayer(
            hidden_dim,  # 192
            guidance_dim,  # 0
            nheads=nheads,
            attention_type=attention_type1,
        )

    def forward(self, x, basept_guidance):  # x:correlations
        """
        Arguments:
            x: B C T N
        接收输入张量x和基原型指导张量basept_guidance
        """
        # print("x.agg",x.shape)
        x = self.spatial_attention(x)  # 空间注意力层
        x = self.class_attention(x, basept_guidance)  # 类别注意力层
        return x


class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim, guidance_dim, nheads=8, attention_type="sparse", block_sizes=None, topk_ratio=0.5):
        super().__init__()  # hidden_dim 192, guidance_dim 0 nheads=4
        self.nheads = nheads
        self.D = hidden_dim // nheads  # 明确每个头的维度48  192/4
        # print("hidden_dim,guidance_dim,nheads",hidden_dim,guidance_dim,nheads)
        # 从维度 hidden_dim + guidance_dim 映射到维度 hidden_dim。这种操作在特征融合和降维中非常常见，可以生成更高级别的特征表示
        self.q = nn.Linear(hidden_dim + guidance_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim + guidance_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)

        if attention_type == "sparse":
            self.attention = SparseAttention(
                hidden_dim=self.D,  # 传递每个头的维度48
                nheads=self.nheads,
                window_size=64,
                sparse_ratio=0.5
            )
        elif attention_type == "linear":
            self.attention = LinearAttention()
        elif attention_type == "dynamic_sparse":  # 新增类型
            self.attention = DynamicSparseAttention(
                hidden_dim=48,  # 192
                nheads=nheads,
                block_sizes=[8,32,64]
                # block_sizes=[16] #no MBAF
            )
        else:
            raise NotImplementedError

    def forward(self, x):
        B, L, _ = x.shape  # 2,1586,192
        # print("B,L,C",B,L,_)
        # print("x",x.shape)#(2,1586,192)
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        # print("q,k,v",q.shape,k.shape,v.shape)
        # 正确拆分多头
        q = rearrange(q, "B L (H D) -> B L H D", H=self.nheads, D=self.D)  # [2,1196,4,48]
        k = rearrange(k, "B S (H D) -> B S H D", H=self.nheads, D=self.D)
        v = rearrange(v, "B S (H D) -> B S H D", H=self.nheads, D=self.D)
        # print("q,k,v", q.shape, k.shape, v.shape)
        out = self.attention(q, k, v)
        # print("out",out.shape)
        out = rearrange(out, "B L H D -> B L (H D)")

        return out


# 这是一个简单的多层感知机，没有残差连接，用于特征变换。
class MLPWithoutResidual(nn.Module):
    def __init__(self, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.fc2 = nn.Linear(4 * hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

