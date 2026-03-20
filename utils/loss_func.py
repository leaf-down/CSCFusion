# loss_func.py
# -*- coding: utf-8 -*-
"""
可微分 MS-SSIM 损失，实现尽量贴近测试用的多尺度 SSIM 逻辑：
- 使用固定 11x11 高斯核 (sigma=1.5) 计算局部统计量
- 使用 5x5 高斯核 (sigma=1.0) 做下采样金字塔
- 分别计算亮度 l、对比度 c、结构 s 分量
- 使用 reflect padding，行为更接近 Matlab / sewar / 经典实现
- 默认先将 RGB 输出转换为灰度后再计算（与测试方式一致）

用法示例：
    from loss_func import MSSSIMLoss, FusionMSSSIMLoss

    ms_loss = MSSSIMLoss(scales=5)
    fusion_ms_loss = FusionMSSSIMLoss(scales=5)

    loss1 = ms_loss(pred, gt)  # 单参考
    loss2 = fusion_ms_loss(fused, src1, src2)  # 融合任务：对两源都优化 MS-SSIM
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


# -----------------------------
# 工具：RGB → 灰度
# -----------------------------
def rgb_to_gray(x: torch.Tensor) -> torch.Tensor:
    """
    x: (N,C,H,W)，C=1 或 3，值域假定为 [0,1]
    返回: (N,1,H,W) 灰度
    """
    if x.ndim != 4:
        raise ValueError(f"rgb_to_gray expects 4D tensor, got {x.shape}")

    if x.size(1) == 1:
        return x

    if x.size(1) != 3:
        raise ValueError(f"rgb_to_gray expects C=1 or 3, got C={x.size(1)}")

    r = x[:, 0:1, :, :]
    g = x[:, 1:2, :, :]
    b = x[:, 2:3, :, :]
    # 标准 ITU-R BT.601 灰度转换
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray


# -----------------------------
# 高斯核 & 局部统计
# -----------------------------
def _gaussian_kernel_1d(size: int, sigma: float, device, dtype):
    ax = torch.arange(size, device=device, dtype=dtype) - size // 2
    k = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    return k


def _create_gaussian_window_2d(size: int,
                               sigma: float,
                               channels: int,
                               device,
                               dtype):
    """
    生成 (C,1,H,W) 的 2D 高斯核，用于 depthwise conv2d.
    """
    k1d = _gaussian_kernel_1d(size, sigma, device, dtype)
    k2d = torch.outer(k1d, k1d)
    window = k2d.view(1, 1, size, size).repeat(channels, 1, 1, 1)
    return window


def _filter_gaussian(x: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """
    x: (N,C,H,W)
    window: (C,1,ks,ks)，groups=C
    使用 reflect padding 进行高斯滤波
    """
    N, C, H, W = x.shape
    ks = window.shape[-1]
    pad = ks // 2
    # reflect padding 更接近 Matlab / sewar 默认行为
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    out = F.conv2d(x_pad, window, groups=C)
    return out


def _local_stats(x: torch.Tensor, window: torch.Tensor):
    """
    返回局部均值 mu 和方差 sigma（保证非负）
    """
    mu = _filter_gaussian(x, window)
    sigma = _filter_gaussian(x * x, window) - mu * mu
    sigma = torch.clamp(sigma, min=0.0)
    return mu, sigma


# -----------------------------
# 下采样金字塔（高斯平滑 + 2x subsample）
# -----------------------------
def _downsample(x: torch.Tensor) -> torch.Tensor:
    """
    近似 numpy 版:
        k = gaussian_1d(5,1.0)
        x = sepFilter2D(x,k,k)
        x = x[::2, ::2]
    这里使用 5x5 高斯 + subsample.
    """
    N, C, H, W = x.shape
    device = x.device
    dtype = x.dtype

    window = _create_gaussian_window_2d(
        size=5, sigma=1.0, channels=C, device=device, dtype=dtype
    )
    x_blur = _filter_gaussian(x, window)
    x_ds = x_blur[:, :, ::2, ::2]   # H/2, W/2
    return x_ds


# -----------------------------
# 单尺度 SSIM 的 l/c/s
# -----------------------------
def _ms_ssim_single(x: torch.Tensor,
                    y: torch.Tensor,
                    window_11: torch.Tensor):
    """
    对单尺度计算 l, c, s 三项（均取全局平均）。
    x,y: (N,1,H,W)
    window_11: (1,1,11,11)
    """
    C1 = (0.01) ** 2
    C2 = (0.03) ** 2
    C3 = C2 / 2.0

    mu_x, sigma_x = _local_stats(x, window_11)
    mu_y, sigma_y = _local_stats(y, window_11)
    sigma_xy = _filter_gaussian(x * y, window_11) - mu_x * mu_y

    # 亮度项
    l = (2 * mu_x * mu_y + C1) / (mu_x ** 2 + mu_y ** 2 + C1 + EPS)

    # 对比度项
    c = (2 * torch.sqrt(sigma_x * sigma_y + EPS) + C2) / (
        sigma_x + sigma_y + C2 + EPS
    )

    # 结构项
    prod = torch.clamp(sigma_x * sigma_y, min=0.0)
    s = (sigma_xy + C3) / (torch.sqrt(prod + EPS) + C3 + EPS)

    # 避免 NaN / inf
    for t in [l, c, s]:
        invalid = ~torch.isfinite(t)
        t[invalid] = 1.0

    l_mean = l.mean()
    c_mean = c.mean()
    s_mean = s.mean()
    return l_mean, c_mean, s_mean


# -----------------------------
# 多尺度 MS-SSIM 主函数（灰度版）
# -----------------------------
def ms_ssim_gray(x: torch.Tensor,
                 y: torch.Tensor,
                 scales: int = 5) -> torch.Tensor:
    """
    计算灰度图的多尺度 SSIM：
    x, y: (N,1,H,W)，值域假定 [0,1]，N 可>1，这里返回 batch 平均的标量张量。

    返回: 标量 tensor（可用于反向传播）
    """
    if x.shape != y.shape:
        raise ValueError(f"ms_ssim_gray expects same shape, got {x.shape} vs {y.shape}")
    if x.size(1) != 1:
        raise ValueError(f"ms_ssim_gray expects single-channel input, got C={x.size(1)}")

    device = x.device
    dtype = x.dtype

    window_11 = _create_gaussian_window_2d(
        size=11, sigma=1.5, channels=1, device=device, dtype=dtype
    )

    # Wang 论文中给出的 MS-SSIM 权重
    weights = torch.tensor(
        [0.0448, 0.2856, 0.3001, 0.2363, 0.1333],
        device=device,
        dtype=dtype
    )[:scales]

    x_s = x
    y_s = y

    c_list = []
    s_list = []
    l_last = None

    for i in range(scales):
        l, c, s = _ms_ssim_single(x_s, y_s, window_11)

        if not torch.isfinite(l + c + s):
            # 常量块等极端情况，视为完美相似
            return torch.tensor(1.0, device=device, dtype=dtype)

        if i == scales - 1:
            l_last = l

        c_list.append(c)
        s_list.append(s)

        # 下采样到下一尺度
        if i < scales - 1:
            x_s = _downsample(x_s)
            y_s = _downsample(y_s)

    c_t = torch.stack(c_list)  # (scales,)
    s_t = torch.stack(s_list)  # (scales,)

    cs = (c_t * s_t) ** weights
    result = (l_last ** weights[-1]) * torch.prod(cs)

    if not torch.isfinite(result):
        result = torch.tensor(1.0, device=device, dtype=dtype)

    return result


# -----------------------------
# 彩色版MS-SSIM计算
# -----------------------------

def ms_ssim_rgb(img1, img2, scales=5):
    """
    彩色 MS-SSIM：对 R/G/B 三个通道分别计算，再取平均
    img1, img2: (N,3,H,W)
    """
    ms_list = []
    for c in range(3):
        ms_c = ms_ssim_gray(img1[:, c:c+1], img2[:, c:c+1], scales=scales)
        ms_list.append(ms_c)
    return torch.stack(ms_list).mean()



# -----------------------------
# 边缘损失：基于 Sobel 梯度
# -----------------------------
def gradient_l1_loss(fused_gray: torch.Tensor,
                     src_gray: torch.Tensor) -> torch.Tensor:
    """
    fused_gray, src_gray: (N,1,H,W)，[0,1]
    L_edge = ||∇fused - ∇src||_1
    """
    device = fused_gray.device
    dtype = fused_gray.dtype

    sobel_x = torch.tensor([[-1., 0., 1.],
                            [-2., 0., 2.],
                            [-1., 0., 1.]], device=device, dtype=dtype).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1., -2., -1.],
                            [ 0.,  0.,  0.],
                            [ 1.,  2.,  1.]], device=device, dtype=dtype).view(1, 1, 3, 3)

    pad = 1
    f_pad = F.pad(fused_gray, (pad, pad, pad, pad), mode="reflect")
    s_pad = F.pad(src_gray, (pad, pad, pad, pad), mode="reflect")

    gf_x = F.conv2d(f_pad, sobel_x)
    gf_y = F.conv2d(f_pad, sobel_y)
    gs_x = F.conv2d(s_pad, sobel_x)
    gs_y = F.conv2d(s_pad, sobel_y)

    # 可以用梯度幅值，也可以直接对 x,y 分量做 L1，这里统一用幅值
    grad_f = torch.sqrt(gf_x ** 2 + gf_y ** 2 + EPS)
    grad_s = torch.sqrt(gs_x ** 2 + gs_y ** 2 + EPS)

    loss_edge = F.l1_loss(grad_f, grad_s)
    return loss_edge


# -----------------------------
# 损失封装：MSSSIMLoss
# -----------------------------
class MSSSIMLoss(nn.Module):
    """
    单参考 MS-SSIM 损失：
    - 默认自动将 (N,3,H,W) / (N,1,H,W) 转为灰度 (N,1,H,W)
    - 假定输入值域在 [0,1]
    - 返回 loss = 1 - MS-SSIM
    """

    def __init__(self, scales: int = 5):
        super(MSSSIMLoss, self).__init__()
        self.scales = scales

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        pred, target: (N,C,H,W)，C=1 或 3，值域[0,1]
        """
        if pred.shape != target.shape:
            raise ValueError(f"MSSSIMLoss: pred/target shape mismatch {pred.shape} vs {target.shape}")

        # 转灰度
        pred_gray = rgb_to_gray(pred)
        target_gray = rgb_to_gray(target)

        ms = ms_ssim_gray(pred_gray, target_gray, scales=self.scales)
        loss = 1.0 - ms
        return loss


# 完整组合损失：MS-SSIM + L1 + 边缘
class FusionLoss(nn.Module):
    """
    行业常用组合：
        L = α·(1 - MS-SSIM_A) + α·(1 - MS-SSIM_B)
          + β·(L1_A + L1_B) + γ·L_edge

    默认：
        α = 1
        β = 20
        γ = 1
    可根据实验调整。
    """

    def __init__(self,
                 scales: int = 5,
                 alpha_ct: float = 5.0,  # 原为1
                 alpha_mri: float = 5.0,
                 beta: float = 20.0,
                 gamma: float = 1.0):
        super(FusionLoss, self).__init__()
        self.scales = scales
        self.alpha1 = alpha_ct
        self.alpha2 = alpha_mri
        self.beta = beta
        self.gamma = gamma

    def forward(self,
                fused: torch.Tensor,
                src1: torch.Tensor,
                src2: torch.Tensor):
        """
        fused, src1, src2: (N,C,H,W), C=1 or 3, [0,1]
        返回：total_loss, ms_loss, l1_loss, edge_loss  四个值
        """
        if fused.shape != src1.shape or fused.shape != src2.shape:
            raise ValueError(
                f"FusionFullLoss: shape mismatch: fused {fused.shape}, src1 {src1.shape}, src2 {src2.shape}"
            )

        # 转灰度
        fused_gray = rgb_to_gray(fused)
        src1_gray = rgb_to_gray(src1)
        src2_gray = rgb_to_gray(src2)

        # ---- MS-SSIM 部分 ----
        ms1 = ms_ssim_gray(fused_gray, src1_gray, scales=self.scales)
        ms2 = ms_ssim_gray(fused_gray, src2_gray, scales=self.scales)
        loss_ms = (self.alpha1 * (1.0 - ms1)) + (self.alpha2 * (1.0 - ms2))

        # ---- L1 部分 ----
        l1_a = F.l1_loss(fused_gray, src1_gray)
        l1_b = F.l1_loss(fused_gray, src2_gray)
        loss_l1 = self.beta * (l1_a + l1_b)

        # ---- 边缘部分 ----
        # 灰度计算
        edge_a = gradient_l1_loss(fused_gray, src1_gray)
        edge_b = gradient_l1_loss(fused_gray, src2_gray)
        loss_edge = self.gamma * (edge_a + edge_b)

        total = loss_ms + loss_l1 + loss_edge
        return total, loss_ms, loss_l1, loss_edge



class FusionLossPETMRI(nn.Module):
    """
    PET-MRI 专用融合损失 (加入弱彩色 MS-SSIM 来保持颜色纹理)
    """

    def __init__(self,
                 scales=5,
                 alpha=5.0,      # MRI 结构
                 beta=10.0,      # MRI 亮度
                 gamma=1.0,      # MRI 边缘
                 lam=0,        # PET hotspot 彩色注入 L1
                 eta=2.0,        # ⭐弱彩色 MS-SSIM 权重
                 pet_thresh=0.25):
        super(FusionLossPETMRI, self).__init__()

        self.scales = scales
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lam = lam
        self.eta = eta          # ⭐新参数
        self.pet_thresh = pet_thresh


    def forward(self, fused, src1, src2):

        pet = src1
        mri = src2

        # --------------------------------------------------
        # 1) 灰度处理 (MRI 结构主导)
        # --------------------------------------------------
        fused_gray = rgb_to_gray(fused)
        mri_gray = rgb_to_gray(mri)
        pet_gray = rgb_to_gray(pet)

        # MRI 结构 MS-SSIM（最重要）
        ms = ms_ssim_gray(fused_gray, mri_gray, scales=self.scales)
        loss_structure = self.alpha * (1.0 - ms)

        # MRI 亮度保持
        loss_intensity = self.beta * F.l1_loss(fused_gray, mri_gray)

        # MRI 边缘保持
        loss_edge = self.gamma * gradient_l1_loss(fused_gray, mri_gray)


        # --------------------------------------------------
        # 2) PET 热点 mask
        # --------------------------------------------------
        mask = (pet_gray > self.pet_thresh).float()  # (N,1,H,W)


        # --------------------------------------------------
        # 3) PET hotspot 彩色注入（L1）
        # --------------------------------------------------
        color_diff = torch.abs(fused - pet).mean(dim=1, keepdim=True)  # (N,1,H,W)
        loss_color = self.lam * (mask * color_diff).mean()


        # --------------------------------------------------
        # 4) 弱彩色 MS-SSIM (稳定色彩纹理)
        # --------------------------------------------------
        # 直接对 RGB 做 MS-SSIM，但 η 要小（0.1-0.5）
        ms_rgb = ms_ssim_rgb(fused, pet, scales=self.scales)
        # ms_rgb = ms_ssim_gray(fused_gray, pet_gray, scales=self.scales)
        loss_color_ssim = self.eta * (1.0 - ms_rgb)


        # --------------------------------------------------
        # 5) 总损失
        # --------------------------------------------------
        total = (loss_structure +
                 loss_intensity +
                 loss_edge +
                 loss_color +
                 loss_color_ssim)

        return total, loss_structure, loss_intensity, loss_edge, loss_color, loss_color_ssim

