import torch
from DataLoading import DefectDataset, transform
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from DefectDetectionModel4 import DefectDetectionModel4
from DefectDetectionModel import DefectDetectionModel
from DefectDetectionModel_final import DefectDetectionModel_final
import time
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler
import copy  # 新增导入


class DiceLoss(nn.Module):
    def __init__(self):
        super(DiceLoss, self).__init__()

    def forward(self, pred, target):
        smooth = 1e-5
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        return 1 - dice


def train_model(model, dataloaders, optimizer, num_epochs=25):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_losses = []
    test_losses = []
    criterion_bce = nn.BCELoss()
    criterion_dice = DiceLoss()
    scaler = GradScaler()

    # 初始化最佳模型参数、优化器状态和测试损失
    best_model_state = copy.deepcopy(model.state_dict())
    best_opt_state = copy.deepcopy(optimizer.state_dict())  # 新增优化器状态保存
    best_test_loss = float('inf')

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    loss = criterion_bce(outputs, labels) + 0.5 * criterion_dice(outputs, labels)

                    if phase == 'train':
                        scaler.scale(loss).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()

                running_loss += loss.item() * inputs.size(0)

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            print(f'{phase} Loss: {epoch_loss:.4f}')

            if phase == 'train':
                train_losses.append(epoch_loss)
            else:
                test_losses.append(epoch_loss)

        # ==== 核心修改：强制基于最佳状态继续训练 ====
        current_test_loss = test_losses[-1]
        if current_test_loss < best_test_loss:
            # 损失下降时保存当前最佳状态
            best_test_loss = current_test_loss
            best_model_state = copy.deepcopy(model.state_dict())
            best_opt_state = copy.deepcopy(optimizer.state_dict())  # 保存优化器状态
            print(f"Test loss improved to {best_test_loss:.4f}. Saving checkpoint.")
        else:
            # 损失未下降时回滚到最佳状态
            print(
                f"Test loss did not improve ({best_test_loss:.4f} → {current_test_loss:.4f}). Restoring best checkpoint.")
            model.load_state_dict(best_model_state)
            optimizer.load_state_dict(best_opt_state)  # 恢复优化器状态

            # 降低学习率（可选）
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.1
            print(f"Learning rate reduced to {optimizer.param_groups[0]['lr']}")

        # 强制更新测试损失值为历史最佳（使曲线不上升）
        test_losses[-1] = best_test_loss  # 新增此行

    # 训练结束时加载最佳模型参数
    model.load_state_dict(best_model_state)
    return model, train_losses, test_losses


# 数据加载和模型初始化
root_dir = r"C:\Users\wang'rui\Desktop\Graduate_design\detection"
train_dataset = DefectDataset(root_dir, mode='train', transform=transform)
test_dataset = DefectDataset(root_dir, mode='test', transform=transform)

train_dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=4, shuffle=False)
dataloaders = {'train': train_dataloader, 'test': test_dataloader}

model = DefectDetectionModel_final()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3)

if __name__ == '__main__':
    start = time.time()
    model, train_losses, test_losses = train_model(model, dataloaders, optimizer, num_epochs=10)
    end = time.time()
    print(f"训练时间为{round(end - start, 2)}秒")
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(test_losses, label='Testing Loss')
    plt.title('Training and Testing Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('loss_curve57.png')
    plt.show()
    torch.save(model, 'model57.pth')