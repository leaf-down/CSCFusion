from cscfusion import CSCFusion
from utils.fusionDataset import Fusion_dataset
import argparse
import logging
import os
from utils.logger import setup_logger

from utils.loss_func import FusionLossPETMRI

import torch
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')


def train_fusion(num=0, logger=None, args=None):

    lr_start = args.lr
    modelpth = 'model_last'
    Method = 'cscfusion'
    modelpth = os.path.join(modelpth, Method)
    os.makedirs(modelpth, exist_ok=True)

    # ======================
    # 初始化模型
    # ======================
    fusionmodel = CSCFusion(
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
    ).cuda()
    fusionmodel.train()

    optimizer = torch.optim.Adam(fusionmodel.parameters(), lr=lr_start)

    # ======================
    # 加载数据
    # ======================
    train_dataset = Fusion_dataset(
        'train',
        data_root="/root/autodl-tmp/cscfusion/dataset/PET_MRI_Original",
        length=0,
        vis_name='PET_output',
        ir_name='T1',
        use_color=True
    )
    print("training dataset length: {}".format(len(train_dataset)))

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    train_loader.n_iter = len(train_loader)

    # ======================
    # 损失函数
    # ======================
    criteria_fusion = FusionLossPETMRI(
        scales=5,
        alpha=5.0,  # MRI 结构
        beta=10.0,  # MRI 亮度
        gamma=1.0,  # MRI 边缘
        lam=2.0,  # PET hotspot 彩色注入 L1
        eta=2.0,  # 弱彩色 MS-SSIM 权重
        pet_thresh=0.25
    )

    epoch = args.epochs
    logger.info('Training Fusion Model Start')

    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epoch, eta_min=1e-6
    )

    # ======================
    # best / last 模型路径
    # ======================
    best_loss = float("inf")
    best_model_file = os.path.join(modelpth, 'cscfusion_best.pth')
    last_model_file = os.path.join(modelpth, 'cscfusion_last.pth')

    # ======================
    # 训练循环
    # ======================
    for epo in range(epoch):

        # 每轮损失累加
        epoch_loss_total = 0
        epoch_loss_ms = 0
        epoch_loss_l1 = 0
        epoch_loss_edge = 0
        epoch_loss_color = 0
        epoch_loss_color_ssim = 0

        for it, (image_vis, image_ir) in enumerate(train_loader):

            fusionmodel.train()
            image_vis = image_vis.cuda()
            image_ir = image_ir.cuda()

            fusion_image = fusionmodel(image_vis, image_ir)
            fusion_image = torch.clamp(fusion_image, 0.0, 1.0)

            # 计算损失
            loss_total, loss_ms, loss_l1, loss_edge, loss_color, loss_color_ssim = criteria_fusion(
                fused=fusion_image,
                src1=image_vis,
                src2=image_ir
            )

            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()

            #============================
            # 记录本轮的损失
            #============================
            epoch_loss_total += loss_total.item()
            epoch_loss_ms += loss_ms.item()
            epoch_loss_l1 += loss_l1.item()
            epoch_loss_edge += loss_edge.item()
            epoch_loss_color += loss_color.item()
            epoch_loss_color_ssim += loss_color_ssim.item()

        #============================
        # 每轮结束后计算平均损失
        #============================
        avg_total = epoch_loss_total / train_loader.n_iter
        avg_ms = epoch_loss_ms / train_loader.n_iter
        avg_l1 = epoch_loss_l1 / train_loader.n_iter
        avg_edge = epoch_loss_edge / train_loader.n_iter
        avg_color = epoch_loss_color / train_loader.n_iter
        avg_color_ssim = epoch_loss_color_ssim / train_loader.n_iter

        #============================
        # 打印一次 epoch 日志
        #============================
        logger.info(
            f"[Epoch {epo+1}/{epoch}] "
            f"avg_total={avg_total:.6f}, "
            f"avg_ms={avg_ms:.6f}, "
            f"avg_l1={avg_l1:.6f}, "
            f"avg_edge={avg_edge:.6f}, "
            f"avg_color={avg_color:.6f}, "
            f"avg_color_ssim={avg_color_ssim:.6f}"
            f"best={best_loss:.6f}, "
            f"lr={optimizer.param_groups[0]['lr']:.6e}"
        )

        #============================
        # 判断是否为当前最优 epoch
        #============================
        if avg_total < best_loss:
            best_loss = avg_total
            torch.save(fusionmodel.state_dict(), best_model_file)
            logger.info(f"🔥 Saved BEST model (avg_loss={best_loss:.6f}) → {best_model_file}")

        scheduler.step()

    # ======================
    # 保存最后一轮模型
    # ======================
    torch.save(fusionmodel.state_dict(), last_model_file)
    logger.info(f"Fusion Model Saved (LAST) to: {last_model_file}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Fusion Model')
    parser.add_argument('--model_name', '-M', type=str, default='VFEFM')
    parser.add_argument('--batch_size', '-B', type=int, default=2)
    parser.add_argument('--gpu', '-G', type=int, default=0)
    parser.add_argument('--num_workers', '-j', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()

    torch.cuda.set_device(args.gpu)
    torch.backends.cudnn.benchmark = True

    logpath = './logs'
    logger = logging.getLogger()
    setup_logger(logpath)

    train_fusion(0, logger, args)
    print("Training Done!")