# AI 对话过程记录

## 基本信息

- **使用模型**：DeepSeek v4 Flash
- **对话时长**：约 3 小时（单次会话）
- **录制方式**：本文件为手动整理的关键对话记录

## 对话阶段记录

### 阶段 1：项目初始化与环境配置
- 安装 entir.io，初始化 Git 仓库
- 搭建项目骨架（requirements.txt、目录结构）

### 阶段 2：数据加载与增强（dataset.py）
- 实现 SimCLRTransform（4 种增强：RandomResizedCrop、HorizontalFlip、ColorJitter、RandomGrayscale）
- 实现 SimCLRDataset 包装类，返回双视图
- **调试**：CIFAR-10 数据路径修正（从 `./data` 调整到 `./data/data`）

### 阶段 3：CNN Encoder（cnn.py → SmallCNN）
- 设计 4 层 Conv2D → BN → ReLU → MaxPool 结构
- **调试**：修复 BatchNorm 通道数不匹配问题
- **调试**：修正 forward 中 `nn.ReLU(x)` 错误用法（改为 `self.relu(x)`）
- **调试**：Conv2d3 输入通道由 128 改为 512
- **调试**：Linear 层输入维度从 `5*5*128` 修正为 `4*4*128`（适配 CIFAR-10 32x32 输入）

### 阶段 4：Projection Head + NT-Xent Loss
- **AI 辅助完成**：NT-Xent Loss 原理讲解和代码实现（loss.py）
- 正负样本构造方式：同一图像的两个视图为正样本，其余 2N-2 个为负样本
- **调试**：修正 `self.project1` 重复定义和 `self.project2` 缺失问题

### 阶段 5：自监督预训练（pretrainloop.py）
- 参数：1000 张图像，batch_size=64，Adam lr=1e-3，temperature=0.5，5 epoch
- **调试**：删除多余的 `from paddle.dataset.common import download`（与 PyTorch CUDA 冲突）
- **调试**：改用 `os.path` 基于脚本路径定位数据，解决工作目录依赖问题
- 结果：Loss 从 4.55 稳定下降到 1.11

### 阶段 6：Linear Probe（linear_probe.py）
- 冻结 encoder，训练 Linear(128 → 10) 分类器
- **调试**：LinearClassifier 引用 `conv_layers` 但 SmallCNN 使用独立层名 → 改为逐层引用
- 结果：训练集准确率 43.83%，测试集准确率 44.25%

### 阶段 7：预测展示（visualize.py）
- 展示 10 张测试图片，绿色=正确，红色=错误
- 图片保存到 `report/figures/predictions.png`

### 阶段 8：Git 提交整理
- 按照 README 要求调整 commit 格式和粒度
- **rebase 操作**：拆分 encoder 和 projection head 为两个独立 commit

## Git 提交记录

```text
1eb480f docs: 完成实验报告
7b3a246 docs: 添加实验报告
4565df4 feat: 添加测试集预测展示脚本
0fce171 feat: 添加 linear probe 训练流程
b02b479 feat: 完成 SimCLR pretrain loop
ffd1c49 feat: 实现 NT-Xent loss
c6a8d79 feat: 添加 projection head
847bcff feat: 实现 ResNet/CNN encoder
68b7615 feat: 加载 CIFAR-10 并实现双视图数据增强
```
