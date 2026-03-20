# python test_sewar.py

import os
import glob
import cv2
import torch
import numpy as np
from tqdm import tqdm
import nibabel as nib
from torchvision.utils import save_image

from utils.fusionDataset import Fusion_dataset
from torch.utils.data import DataLoader


from cscfusion import CSCFusion

# -----------------------------
# sewar 专业指标库
# -----------------------------
from sewar.full_ref import ssim as sewar_ssim
from sewar.full_ref import psnr as sewar_psnr
from sewar.full_ref import vifp as sewar_vifp


# ============================================================
# 1. 递归获得所有图片完整路径
# ============================================================

def recursive_get_images(root):
    exts = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
        files += glob.glob(os.path.join(root, "**", f"*.{ext.upper()}"), recursive=True)
    return sorted(list(set(files)))


# ============================================================
# 灰度 / 彩色两种输入方式
# ============================================================

def load_image_for_model(path, size=256, use_color=False):
    """
    use_color=False → 灰度读入并转 3ch（保持与你训练一致）
    use_color=True  → 彩色 RGB 读入
    """

    if not use_color:
        # 灰度
        img = cv2.imread(path, 0)
        if img is None:
            raise ValueError(f"Cannot read: {path}")
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        img = np.repeat(img, 3, axis=0)  # (3,H,W)
        return torch.from_numpy(img).float()

    else:
        # 彩色
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot read: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC→CHW
        return torch.from_numpy(img).float()


def load_gray_for_metrics(path, size=256):
    img = cv2.imread(path, 0)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return img.astype(np.float32) / 255.0


def tensor_rgb_to_gray(img):
    """模型输出 RGB → 灰度，用于指标"""
    img_np = img.detach().cpu().numpy().transpose(1, 2, 0)
    img_uint8 = (img_np * 255).astype(np.uint8)
    gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return gray


# ============================================================
# 4. 自实现指标（FMI / SCD / Qabf）
# ============================================================

def _mutual_information(x, y, bins=256):
    h, _, _ = np.histogram2d(x.ravel(), y.ravel(), bins=bins)
    pxy = h / np.sum(h)
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / (px[:, None] * py[None, :])[nz])))


def FMI(grayA, grayB, grayF):
    return _mutual_information(grayF, grayA) + _mutual_information(grayF, grayB)


def SCD(grayA, grayB, grayF):
    def safe_corr(x, y):
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return 0.0
        c = np.corrcoef(x, y)[0, 1]
        return c if np.isfinite(c) else 0.0

    f = grayF.flatten()
    return float(abs(safe_corr(f, grayA.flatten()) - safe_corr(f, grayB.flatten())))


def Qabf(grayA, grayB, grayF):
    def sobel_mag(x):
        gx = cv2.Sobel(x, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(x, cv2.CV_32F, 0, 1)
        return np.sqrt(gx * gx + gy * gy) + 1e-12

    EA, EB, EF = sobel_mag(grayA), sobel_mag(grayB), sobel_mag(grayF)
    QA = np.sum(EF * EA) / np.sum(EA)
    QB = np.sum(EF * EB) / np.sum(EB)
    return float((QA + QB) / 2.0)


# ============================================================
# 5. 主测试函数（新增 use_color）
# ============================================================

def test_model(
    model_path,
    data_root,
    vis_name,
    ir_name,
    save_dir="./fusion_results",
    use_color=False,
    use_nii=False,
    save_nii=False,
    batch_size=1
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- 模型 ----
    model = CSCFusion(
        in_chans=3,
        patch_size=4,
        depths=[2, 2, 4, 2],
        dims=[128, 256, 512, 1024],
        depths_decoder=[2, 4, 2, 2],
        dims_decoder=[1024, 512, 256, 128],
        cat_method='none',
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        use_checkpoint=False,
    ).to(device)

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    os.makedirs(save_dir, exist_ok=True)

    # ---- Dataset & DataLoader ----
    dataset = Fusion_dataset(
        split="test",
        data_root=data_root,
        vis_name=vis_name,
        ir_name=ir_name,
        use_color=use_color,
        use_nii=use_nii
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"✔ Loaded {len(dataset)} image pairs.")

    metrics_all = []

    for idx, (vis, ir, names) in enumerate(tqdm(loader)):
        vis = vis.to(device)   # (B,3,H,W)
        ir  = ir.to(device)

        # ---- 推理 ----
        with torch.no_grad():
            fused = model(vis, ir)
            fused = torch.clamp(fused, 0.0, 1.0)

        # ---- 保存结果（PNG or NIfTI） ----
        for b in range(fused.size(0)):
            global_idx = idx * batch_size + b

            if save_nii:
                fname = names[b]  # e.g. BraTS2021_00008_050.nii.gz

                # -------- 解析病例号和 slice --------
                # 去掉后缀
                base = fname.replace(".nii.gz", "").replace(".png", "")

                # 病例号：BraTS2021_00008
                case_id = "_".join(base.split("_")[:2])

                # 最终目录：save_dir/BraTS2021_00008
                case_dir = os.path.join(save_dir, case_id)
                os.makedirs(case_dir, exist_ok=True)

                # 最终文件名：BraTS2021_00008_050.nii.gz
                save_name = f"{base}.nii.gz"
                save_path = os.path.join(case_dir, save_name)

                # -------- 保存为 .nii.gz --------
                gray = tensor_rgb_to_gray(fused[b])  # (H,W)
                gray = gray[:, :, np.newaxis].astype(np.float32)  # (H,W,1)

                affine = np.eye(4)
                nii = nib.Nifti1Image(gray, affine)
                nib.save(nii, save_path)

            else:
                # ========= 原逻辑：保存 PNG（可视化用） =========
                save_name = f"{global_idx:05d}.png"
                save_path = os.path.join(save_dir, save_name)

                if use_color:
                    save_image(fused[b], save_path)
                else:
                    gray = tensor_rgb_to_gray(fused[b])
                    cv2.imwrite(save_path, (gray * 255).astype(np.uint8))

        # ---- 指标（灰度）----
        for b in range(fused.size(0)):
            grayF = tensor_rgb_to_gray(fused[b])

            # ⚠️ 输入 vis / ir 本身已经是 tensor
            grayA = vis[b][0].detach().cpu().numpy()
            grayB = ir[b][0].detach().cpu().numpy()

            A_u8 = (grayA * 255).astype(np.uint8)
            B_u8 = (grayB * 255).astype(np.uint8)
            F_u8 = (grayF * 255).astype(np.uint8)

            SSIM_A = float(sewar_ssim(A_u8, F_u8)[0])
            SSIM_B = float(sewar_ssim(B_u8, F_u8)[0])
            PSNR_A = float(sewar_psnr(A_u8, F_u8))
            PSNR_B = float(sewar_psnr(B_u8, F_u8))
            VIF_A  = float(sewar_vifp(A_u8, F_u8))
            VIF_B  = float(sewar_vifp(B_u8, F_u8))

            FMI_F  = FMI(grayA, grayB, grayF)
            SCD_F  = SCD(grayA, grayB, grayF)
            Qabf_F = Qabf(grayA, grayB, grayF)

            metrics_all.append({
                "SSIM_F": (SSIM_A + SSIM_B) / 2,
                "PSNR_A": PSNR_A,
                "PSNR_B": PSNR_B,
                "VIF_F":  (VIF_A + VIF_B) / 2,
                "FMI": FMI_F,
                "SCD": SCD_F,
                "Qabf": Qabf_F,
            })

    # ---- 平均指标 ----
    print("\n===== AVERAGE METRICS =====")
    for k in metrics_all[0].keys():
        print(f"{k}: {np.mean([m[k] for m in metrics_all]):.6f}")



if __name__ == "__main__":
    test_model(
        model_path="/root/autodl-tmp/crossmamba/model_last/cscfusion/cscfusion_best.pth",
        save_dir="./brast_t2_flair",
        vis_name='t2',
        ir_name='flair',
        data_root="/root/autodl-tmp/crossmamba/dataset/2Dbrast",
        use_color=False,
        use_nii=True,
        save_nii=True,
        batch_size=4
    )
