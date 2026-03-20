import os
import glob
import numpy as np
import cv2
from PIL import Image
import nibabel as nib


import torch
from torch.utils.data import Dataset


def imresize(arr, size, interp='bilinear', mode=None):
    im = Image.fromarray(np.asarray(arr), mode=mode)
    if isinstance(size, (list, tuple)):
        size = (size[1], size[0])
    func = {'nearest': 0, 'lanczos': 1, 'bilinear': 2, 'bicubic': 3, 'cubic': 3}
    imnew = im.resize(size, resample=func[interp])
    return np.array(imnew)


def prepare_data_path_recursive(root):
    """递归扫描 root 下所有图片"""
    exts = ["bmp", "tif", "tiff", "jpg", "jpeg", "png"]
    paths = []
    for ext in exts:
        paths += glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
        paths += glob.glob(os.path.join(root, "**", f"*.{ext.upper()}"), recursive=True)
    paths = sorted(list(set(paths)))
    names = [os.path.basename(p) for p in paths]
    return paths, names


def prepare_nii_path_recursive(root):
    """递归扫描 root 下所有 .nii.gz 文件"""
    paths = glob.glob(os.path.join(root, "**", "*.nii.gz"), recursive=True)
    paths = sorted(list(set(paths)))
    names = [os.path.basename(p) for p in paths]
    return paths, names


class Fusion_dataset(Dataset):
    """
    统一版：支持灰度/彩色读入切换
    -------------------------------------------------
    use_color = False: 与原 fusionDataset 的灰度逻辑完全一致
    use_color = True : 与 TaskFusion_dataset_RGB_PET_MRI 读入方式一致
    """
    def __init__(self,
                 split,
                 data_root="dataset/test",
                 length=0,
                 size=256,
                 vis_name="CT",
                 ir_name="MRI",
                 use_color=False,
                 use_nii=False):
        super().__init__()
        assert split in ["train", "val", "test"]

        self.split = split
        self.size = size
        self.use_color = use_color
        self.use_nii = use_nii
        self.length_override = max(0, int(length))

        ct_dir = os.path.join(data_root, vis_name)
        mri_dir = os.path.join(data_root, ir_name)

        # VIS <- CT, IR <- MRI
        if self.use_nii:
            self.filepath_vis, self.filenames_vis = prepare_nii_path_recursive(ct_dir)
            self.filepath_ir, self.filenames_ir = prepare_nii_path_recursive(mri_dir)
        else:
            self.filepath_vis, self.filenames_vis = prepare_data_path_recursive(ct_dir)
            self.filepath_ir, self.filenames_ir = prepare_data_path_recursive(mri_dir)

        print(f"[Dataset] CT  (VIS) dir: {ct_dir}  -> {len(self.filepath_vis)} files")
        print(f"[Dataset] MRI (IR ) dir: {mri_dir} -> {len(self.filepath_ir)} files")
        print(f"[Dataset] use_color = {self.use_color}")

        if len(self.filepath_vis) == 0 or len(self.filepath_ir) == 0:
            raise RuntimeError(
                "数据为空，请检查 data_root 路径或图片后缀。\n"
                f"  data_root = {data_root}\n"
                f"  ct_dir    = {ct_dir}\n"
                f"  mri_dir   = {mri_dir}\n"
            )

        # 数量不一致时截断
        n = min(len(self.filepath_vis), len(self.filepath_ir))
        if n < len(self.filepath_vis) or n < len(self.filepath_ir):
            print(f"[Dataset] ⚠️ CT 与 MRI 数量不一致，已截断到 {n} 对")
            self.filepath_vis = self.filepath_vis[:n]
            self.filepath_ir  = self.filepath_ir[:n]
            self.filenames_vis = self.filenames_vis[:n]
            self.filenames_ir  = self.filenames_ir[:n]

    @staticmethod
    def center_pad_to_size(img, target):
        """
        img: (H, W)
        target: int
        """
        h, w = img.shape
        pad_h = target - h
        pad_w = target - w

        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        return np.pad(
            img,
            ((top, bottom), (left, right)),
            mode="constant",
            constant_values=0
        )

    def __len__(self):
        return self.length_override if self.length_override > 0 else len(self.filepath_vis)

    def __getitem__(self, index):
        if self.length_override > 0:
            index = index % len(self.filepath_vis)

        vis_path = self.filepath_vis[index]
        ir_path = self.filepath_ir[index]

        # ================================================================
        # ⭐ 分支 0：NIfTI (.nii.gz) 读入（医学影像）
        # ================================================================
        if self.use_nii:
            # 1. 读取 nii.gz（期望是 2D 或 (H,W,1)）
            vis_nii = nib.load(vis_path)
            ir_nii = nib.load(ir_path)

            vis = vis_nii.get_fdata()
            ir = ir_nii.get_fdata()

            # squeeze: (H,W,1) -> (H,W)
            if vis.ndim == 3:
                vis = np.squeeze(vis)
            if ir.ndim == 3:
                ir = np.squeeze(ir)

            if vis.ndim != 2 or ir.ndim != 2:
                raise ValueError(
                    f"NIfTI input must be 2D slice, got vis {vis.shape}, ir {ir.shape}"
                )

            # 2. size 处理策略：优先 padding，必要时才 resize
            H, W = vis.shape
            target = self.size

            if H == target and W == target:
                pass  # 原样，不动
            elif H < target and W < target:
                vis = self.center_pad_to_size(vis, target)
                ir = self.center_pad_to_size(ir, target)
            else:
                # 只有真的比 target 大，才 resize
                vis = imresize(vis, (target, target), interp='bicubic')
                ir = imresize(ir, (target, target), interp='bicubic')


            # 3. 强度归一化（医学影像：min-max，避免除 255）
            def normalize(x):
                x = x.astype(np.float32)
                minv, maxv = x.min(), x.max()
                if maxv > minv:
                    x = (x - minv) / (maxv - minv)
                else:
                    x = np.zeros_like(x)
                return x

            vis = normalize(vis)
            ir = normalize(ir)

            # 4. (H,W) → (1,H,W)
            vis = np.expand_dims(vis, axis=0)
            ir = np.expand_dims(ir, axis=0)

            # 5. (1,H,W) → (3,H,W)，保持与你现有模型完全一致
            vis = np.repeat(vis, 3, axis=0)
            ir = np.repeat(ir, 3, axis=0)

            if self.split == 'train':
                return torch.from_numpy(vis), torch.from_numpy(ir)   # , os.path.basename(vis_path)
            elif self.split == 'test':
                return torch.from_numpy(vis), torch.from_numpy(ir), os.path.basename(vis_path)

        # ================================================================
        # ⭐ 分支 1：灰度读入（与你当前训练逻辑一致）
        # ================================================================
        if not self.use_color:
            vis = cv2.imread(vis_path, 0)     # (H,W)
            ir  = cv2.imread(ir_path, 0)
            if vis is None:
                raise ValueError(f"Failed to load VIS image: {vis_path}")
            if ir is None:
                raise ValueError(f"Failed to load IR image:  {ir_path}")

            vis = imresize(vis, (self.size, self.size), interp='bicubic')
            ir  = imresize(ir,  (self.size, self.size), interp='bicubic')

            vis = np.expand_dims(vis.astype(np.float32) / 255.0, axis=0)  # (1,H,W)
            ir  = np.expand_dims(ir.astype(np.float32) / 255.0, axis=0)

            # 扩展为 (3,H,W)，匹配in_chans=3
            vis = np.repeat(vis, 3, axis=0)
            ir  = np.repeat(ir, 3, axis=0)

            if self.split == 'train':
                return torch.from_numpy(vis), torch.from_numpy(ir)  # , os.path.basename(vis_path)
            elif self.split == 'test':
                return torch.from_numpy(vis), torch.from_numpy(ir), os.path.basename(vis_path)

        # ================================================================
        # ⭐ 分支 2：彩色读入（RGB）
        # ================================================================
        else:
            vis = cv2.imread(vis_path, cv2.IMREAD_COLOR)
            ir  = cv2.imread(ir_path, cv2.IMREAD_COLOR)
            if vis is None:
                raise ValueError(f"Failed to load VIS image: {vis_path}")
            if ir is None:
                raise ValueError(f"Failed to load IR image:  {ir_path}")

            # BGR → RGB
            vis = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            ir  = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB)

            # resize
            vis = cv2.resize(vis, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
            ir  = cv2.resize(ir, (self.size, self.size), interpolation=cv2.INTER_CUBIC)

            # 归一化 & 转换成 (C,H,W)
            vis = np.transpose(vis.astype(np.float32) / 255.0, (2, 0, 1))
            ir  = np.transpose(ir.astype(np.float32) / 255.0, (2, 0, 1))

            if self.split == 'train':
                return torch.from_numpy(vis), torch.from_numpy(ir)  # , os.path.basename(vis_path)
            elif self.split == 'test':
                return torch.from_numpy(vis), torch.from_numpy(ir), os.path.basename(vis_path)



class Fusion_dataset_DPCN_BMP(Dataset):
    """
    专用于 DPCN-Fusion 数据集读取（BMP 文件）
    输出格式与原 Fusion_dataset 完全一致：(3, H, W)
    """
    def __init__(self,
                 data_root="dataset/DPCN",
                 gfp_dir="Test_gfp",
                 phase_dir="Test_pci",
                 size=256):
        super().__init__()
        self.size = size

        self.gfp_dir = os.path.join(data_root, gfp_dir)
        self.phase_dir = os.path.join(data_root, phase_dir)

        self.gfp_paths, _ = prepare_data_path_recursive(self.gfp_dir)
        self.phase_paths, _ = prepare_data_path_recursive(self.phase_dir)

        print(f"[DPCN] GFP dir:   {self.gfp_dir}   -> {len(self.gfp_paths)} files")
        print(f"[DPCN] Phase dir: {self.phase_dir} -> {len(self.phase_paths)} files")

        if len(self.gfp_paths) == 0 or len(self.phase_paths) == 0:
            raise RuntimeError("❌ DPCN 数据集为空，请检查路径")

        # 截断使其数量一致
        n = min(len(self.gfp_paths), len(self.phase_paths))
        self.gfp_paths = self.gfp_paths[:n]
        self.phase_paths = self.phase_paths[:n]

    def __len__(self):
        return len(self.gfp_paths)

    def __getitem__(self, idx):
        gfp_path = self.gfp_paths[idx]
        phase_path = self.phase_paths[idx]

        # 1. 灰度读取 BMP
        gfp = cv2.imread(gfp_path, 0)
        phase = cv2.imread(phase_path, 0)

        if gfp is None:
            raise ValueError(f"Failed to load GFP BMP: {gfp_path}")
        if phase is None:
            raise ValueError(f"Failed to load Phase BMP: {phase_path}")

        # 2. resize
        gfp = imresize(gfp, (self.size, self.size), interp='bicubic')
        phase = imresize(phase, (self.size, self.size), interp='bicubic')

        # 3. 归一化到 0~1
        gfp = gfp.astype(np.float32) / 255.0
        phase = phase.astype(np.float32) / 255.0

        # 4. (H, W) → (1, H, W)
        gfp = np.expand_dims(gfp, axis=0)
        phase = np.expand_dims(phase, axis=0)

        # 5. (1,H,W) → (3,H,W)  保持与你原模型输入一致
        gfp = np.repeat(gfp, 3, axis=0)
        phase = np.repeat(phase, 3, axis=0)

        return torch.from_numpy(gfp), torch.from_numpy(phase)

