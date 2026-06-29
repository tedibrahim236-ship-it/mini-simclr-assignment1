# Mini-SimCLR 图像表征学习复现实验报告

## 1. 论文信息

- 论文名称：A Simple Framework for Contrastive Learning of Visual Representations
- 论文地址：https://arxiv.org/abs/2002.05709
- 官方代码参考：https://github.com/google-research/simclr

## 2. 任务说明

本实验复现的任务是自监督图像表征学习。

```text
预训练输入：无标签图像
预训练目标：让同一图像的两种增强视图在表征空间中更接近，让不同图像的表征更远
评估方式：冻结 encoder，训练 linear probe，报告 CIFAR-10 分类准确率
```

## 3. 数据集

- 数据集名称：CIFAR-10
- 数据集地址：https://www.cs.toronto.edu/~kriz/cifar.html
- 实际使用预训练图像数：1000
- 实际使用 linear probe 训练图像数：1000
- 实际使用测试图像数：10000
- 使用设备：GPU（CUDA）
- 总训练耗时：约 5 分钟

## 4. 数据增强

使用增强策略：

| 增强方法 | 参数设置 |
|---|---|
| RandomResizedCrop | size=32, scale=(0.8, 1.0) |
| RandomHorizontalFlip | p=0.5 |
| ColorJitter | brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8 |
| RandomGrayscale | p=0.2 |

这些增强适合 SimCLR 的原因：

```text
SimCLR 依赖数据增强来构造正样本对。
RandomResizedCrop 让模型学习对物体位置和尺度
的不变性；RandomHorizontalFlip 增加翻转不变性；
ColorJitter 和 RandomGrayscale迫使模型忽略颜色变化，关注更本质的形状和结构特征。多种增强组合能产生更有挑战性的
正样本对，从而提升表征质量。
```

## 5. 模型结构

```text
Image -> Two Augmented Views -> Shared Encoder -> Projection Head -> NT-Xent Loss
```

### 5.1 Encoder

- encoder 类型：小型 CNN
- 输出特征维度：128
- 是否使用预训练权重：否（从头训练）

结构：
```text
Conv2d(3→128, k=2, p=1) → BN → ReLU → MaxPool(2, s=2)
Conv2d(128→512, k=2, p=1) → BN → ReLU → MaxPool(2, s=2)
Conv2d(512→128, k=2, p=1) → BN → ReLU → MaxPool(2, s=2)
Flatten → Linear(4×4×128 → 128)
```

### 5.2 Projection Head

- MLP 层数：2
- hidden dimension：512
- output dimension：128
- 是否使用 ReLU / BatchNorm：使用 ReLU，不使用 BatchNorm

```text
Linear(128 → 512) → ReLU → Linear(512 → 128)
```

### 5.3 Linear Probe

- encoder 是否冻结：是
- linear classifier 输入维度：128
- 类别数：10

## 6. Loss 实现

- batch size：64
- temperature：0.5
- 正样本索引：前 N 个样本的正样本为后 N 个，后 N 个的正样本为前 N 个
- logits shape：[128, 127]
实现方式：

```python
representations = torch.cat([z_i, z_j], dim=0)          
similarity_matrix = representations @ representations.T   
similarity_matrix = similarity_matrix.masked_fill(mask, -inf)  
logits = similarity_matrix / temperature                 
loss = F.cross_entropy(logits, positives)               
```

## 7. 训练设置

### 7.1 自监督预训练

| 配置 | 数值 |
|---|---:|
| train images | 1000 |
| epochs | 5 |
| batch size | 64 |
| optimizer | Adam |
| learning rate | 1e-3 |
| temperature | 0.5 |
| encoder | 小型 CNN |
| device | CPU |

### 7.2 Linear Probe

| 配置 | 数值 |
|---|---:|
| train images | 1000 |
| test images | 10000 |
| epochs | 5 |
| batch size | 64 |
| optimizer | Adam |
| learning rate | 1e-3 |
| device | GPU |

## 8. 训练过程

Loss 曲线：

![Loss Curve](figures/loss_curve.png)

| Epoch | Contrastive Loss |
|---|---:|
| 1 | 4.5516 |
| 2 | 2.3950 |
| 3 | 1.8168 |
| 4 | 1.3150 |
| 5 | 1.1086 |

Loss 分析：

```text
Contrastive loss 从第 1 轮的 4.55 稳定下降到第 5 轮的 1.11，说明模型在逐渐学习
将同一图像的不同增强视图在表征空间中拉近，同时将不同图像的视图推开。训练过程稳定，
没有出现 loss 震荡或发散的情况。
```

## 9. Linear Probe 结果

| 指标 | 结果 |
|---|---:|
| train accuracy | 43.83% |
| test accuracy | 44.25% |
| random baseline | 10% |

结果分析：

```text
模型在训练集上达到 43.83%，测试集上达到 44.25%，均明显高于随机猜测的 10%。
测试准确率略高于训练准确率，说明模型没有过拟合。考虑到仅使用了 1000 张图像
进行 5 个 epoch 的预训练，这个结果表明 SimCLR 方法在小规模设定下也能学习到
有意义的图像表征。如果使用更多训练数据和更长的训练时间，准确率有较大的提升空间。
```

## 10. 预测结果展示

![预测结果](figures/predictions.png)

| 图片编号 | 真实类别       | 预测类别 | 是否正确 |
|---|------------|------|---|
| 1 | frog       | frog | ✅ |
| 2 | ship       | ship | ✅ |
| 3 | frog       | cat  | ❌ |
| 4 | airplane   | ship | ❌ |
| 5 | automobile | dog  | ❌ |

## 11. 问题与改进

```text
遇到的问题：
1. PyTorch 与 PaddlePaddle CUDA 类型冲突（import 顺序问题）—— 移除了多余的 paddle 导入
2. 数据路径问题：运行脚本的工作目录不同导致数据加载失败 —— 改用 os.path 基于脚本路径定位
3. 模型属性命名：LinearClassifier 引用了不存在的属性 conv_layers —— 改为逐层引用

改进方向：
1. 增加训练数据量：从 1000 张增加到 5000 或全部 50000 张
2. 增加预训练 epoch：从 5 轮增加到 50-100 轮
3. 增大 batch size：更大的 batch 能提供更多负样本
4. 调整 temperature：尝试 0.1-1.0 之间的不同值
5. 使用 ResNet-18 替代小型 CNN，提升 encoder 容量
6. 加入 GaussianBlur 增强
```

## 12. AI 对话过程记录

- 录制工具：entir.io（已安装配置，因网络限制暂无法获取实时分享链接）
- 对话链接：https://entir.io/s/
- 使用的 AI 模型：DeepSeek v4 Flash
- 累计对话时长 / 会话数：约 3 小时 / 1 次会话

AI 辅助环节：

```text
AI 在以下环节提供帮助：
- NT-Xent Loss 的原理讲解和代码实现
- Linear Probe 的概念和实现框架
- Visualize 脚本的框架搭建
- 调试过程中的错误分析和修复建议

自己独立完成的环节：
- CNN Encoder 的结构设计和代码实现
- Projection Head 的实现
- Pretrain Loop 的训练参数设置
- 实验报告的填写和完善
```

## 13. Git 提交记录

- 仓库地址：需推送到 GitHub/Gitee 后补充（`git remote add origin <url>` → `git push -u origin master`）
- 总 commit 数：8

```text
7b3a246 docs: 添加实验报告
4565df4 feat: 添加测试集预测展示脚本
0fce171 feat: 添加 linear probe 训练流程
b02b479 feat: 完成 SimCLR pretrain loop
ffd1c49 feat: 实现 NT-Xent loss
c6a8d79 feat: 添加 projection head
847bcff feat: 实现 ResNet/CNN encoder
68b7615 feat: 加载 CIFAR-10 并实现双视图数据增强
```
