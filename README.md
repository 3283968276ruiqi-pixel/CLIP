# CLIP：从零实现图文对比学习

本项目使用 PyTorch 从零实现一个简化版 CLIP（Contrastive Language-Image Pre-training），通过图像编码器和文本编码器分别提取图像与文本特征，并利用对比学习实现图文语义匹配。

项目主要用于理解 CLIP 的核心架构、训练流程和图文相似度计算。

## 核心内容

Vision Transformer 风格的图像编码器

Transformer 文本编码器

图像与文本特征映射

特征归一化与相似度计算

图文对比学习损失函数

Dataset 与 DataLoader

模型训练、保存与加载

图文相似度推理

## 项目结构
```
CLIP/
├── Models/
│   ├── clip_model.py
│   ├── clip_training.py
│   ├── contrastive_loss.py
│   ├── image_encoder.py
│   └── text_encoder.py
├── notebooks/
│   ├── 01_image_encoder.ipynb
│   ├── 02_text_encoder.ipynb
│   ├── 03_clip_model.ipynb
│   ├── 04_contrastive_loss.ipynb
│   └── 05_clip_training.ipynb
├── data/
├── checkpoints/
├── requirements.txt
├── .gitignore
└── README.md
```

## 数据集
使用 Flickr8k 数据集进行图文数据读取与训练流程测试。

数据集未包含在本仓库中，需要自行准备。

## 运行说明
安装依赖：
```
pip install -r requirements.txt
```
本项目训练实验使用 CPU 完成。

## 实验说明
项目使用 Flickr8k 的小规模数据子集进行训练流程验证。

由于模型采用随机初始化、简化 Tokenizer，且训练数据量和训练轮数有限，因此实验结果主要用于验证模型结构、损失计算和推理流程，不代表模型已经具备可靠的图文语义理解能力。

















