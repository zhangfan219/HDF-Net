import torch
from train import test_dataloader
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
import time
import matplotlib.pyplot as plt

model = torch.load('model57.pth')

sum_iou = 0
sum_dice = 0
num = 0


def calculate_iou(mask1, mask2):
    global num
    # 两张掩码图像形状必须相同
    assert mask1.shape == mask2.shape
    # 掩码图像必须是二值图像
    assert mask1.dtype == torch.bool or mask1.dtype == torch.float32
    assert mask2.dtype == torch.bool or mask2.dtype == torch.float32

    # 将掩码图像转化为布尔类型
    mask1 = mask1.cpu().numpy().astype(np.bool_)
    mask2 = mask2.cpu().numpy().astype(np.bool_)

    # 计算交集
    intersection = np.logical_and(mask1, mask2).sum()
    # 计算并集
    union = np.logical_or(mask1, mask2).sum()

    if union == 0:
        iou = 0
    else:
        num += 1
        iou = intersection / union

    return iou


def test_model(model, dataloader):
    global sum_iou, sum_dice, num
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    # 初始化存储列表
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(dataloader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            # outputs = model(inputs)

            # 使用FP16加速
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
            # 处理维度
            binary_outputs_2d = outputs.squeeze(1)  # (B,1,H,W) -> (B,H,W)
            labels_2d = labels.squeeze(1)  # 同上

            # --- 新增：保存概率和标签 ---
            prob_maps = outputs.cpu().numpy()
            # 检查 prob_maps 是否包含 NaN
            if np.isnan(prob_maps).any():
                print(f"Warning: NaN detected in prob_maps at batch {batch_idx}")
                continue  # 跳过当前批次

            image_probs = np.max(prob_maps, axis=(1, 2, 3))
            all_probs.extend(image_probs.tolist())

            batch_labels = (labels.sum(dim=(1, 2, 3)) > 0).cpu().numpy().astype(int)
            all_labels.extend(batch_labels.tolist())
            # --------------------------

            # 原有IoU和Dice计算
            threshold = 0.5
            binary_outputs = (outputs >= threshold).float()
            iou = calculate_iou(labels, binary_outputs)

            # ------------------------- 新增：可视化部分 -------------------------
            # 仅显示每个batch的一个样本(batch_size=4)
            sample_idx = 3  # 选择第0个样本展示
            input_img = inputs[sample_idx].cpu().numpy()

            # 处理输入图像维度：从 (C,H,W) 转换为 (H,W,C)，并压缩单通道
            if input_img.shape[0] == 1:
                input_img = input_img.transpose(1, 2, 0).squeeze()  # 灰度图：压缩为 (H,W)
            else:
                input_img = input_img.transpose(1, 2, 0)  # RGB图：保持 (H,W,C)

            label_mask = labels_2d[sample_idx].cpu().numpy().astype(np.uint8) * 255  # 转换为0-255
            pred_mask = binary_outputs_2d[sample_idx].cpu().numpy().astype(np.uint8) * 255

            #  创建子图
            # fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            # axes[0].imshow(input_img.squeeze(), cmap='gray')  # 输入图像
            # axes[0].set_title("Input Image")
            # axes[0].axis('off')
            #
            # axes[1].imshow(label_mask, cmap='gray')
            # axes[1].set_title("Ground Truth Mask")
            # axes[1].axis('off')
            #
            # axes[2].imshow(pred_mask, cmap='gray')
            # axes[2].set_title("Predicted Mask")
            # axes[2].axis('off')
            #
            # plt.suptitle(f"Batch {batch_idx} - Sample {sample_idx}")
            # # plt.show()
            # plt.savefig(f"results8/batch_{batch_idx}_sample_{sample_idx}.png")
            # plt.close()

            sum_iou += iou
            dice = (2 * iou) / (1 + iou)
            sum_dice += dice

    # 计算平均IoU和Dice
    if num > 0:
        aver_iou = sum_iou / num
        aver_dice = sum_dice / num
        print(f"Aver_IoU: {aver_iou:.4f}")
        print(f"Aver_Dice: {aver_dice:.4f}")
    else:
        print("No valid samples for IoU and Dice calculation.")

    # 计算AUC ROC
    if len(all_labels) > 0 and len(all_probs) > 0:
        auc = roc_auc_score(all_labels, all_probs)
        print(f"Image-Level AUC ROC: {auc:.4f}")
        # 计算ROC曲线
        fpr, tpr, _ = roc_curve(all_labels, all_probs)

        # 绘制ROC曲线
        plt.figure()
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC curve (AUC = {auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.savefig("roc_curve57.png")
        plt.close()
    else:
        print("No valid samples for AUC ROC calculation.")


if __name__ == '__main__':
    start = time.time()
    test_model(model, test_dataloader)
    end = time.time()
    print(f"测试时间为{round(end - start, 4)}秒")
    print(f"单张图片检测时间为{round((end - start) / len(test_dataloader.dataset), 4)}秒")
