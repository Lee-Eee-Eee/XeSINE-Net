# XeSINE-Net

**State Inference and Nuclide Evolution**

从稀疏热中子通量读数估计碘氙初态，预报压水堆三维氙场和相对功率形状。

[English](README.en.md) · [数据和模型说明](docs/data.md) · [下载数据](https://github.com/Lee-Eee-Eee/XeSINE-Net/releases/tag/v0.1.0)

![XeSINE-Net 的注意力观测、双速率推进和 H4 功率读出](docs/architecture.png)

## 模型

- **状态估计。** 交叉注意力给虚拟扫描读数校权和去偏，结合物理灵敏度与观测误差的相关性求碘氙初态。
- **三维推进。** Bateman 中点积分演化三维库存。固定门 CfC 在额定尾段调节碘产生与氙俘获两条速率。
- **功率读出。** H4 从碘氙库存的低维表示估计相对功率形状。

第 205 轮验证包含 32 组新前史，每组在 L0、L1 两种装载上各生成一条 72 小时参考轨迹。按 6 小时匹配容差，整网匹配 9/11 个参考周期，时空插值为 6/11，等参 MLP 为 9/11。三种方法在阴性轨迹上分别误报 7/53、16/53、4/53。逐例比较见[冻结结果](research/validation205/results205.json)。参考场来自 DONJON/REP900 数值模拟，结果适用于有对应标定的 L0/L1 工况。

## 复算

Python 3.12。冻结回放在 CPU 上运行。

~~~sh
python -m pip install -r requirements.txt
python fetch_assets.py inference
python replay.py --case X20509_L0
~~~

推理资产包含扫描观测和降阶系数，约 217 MB。仓库内含三组冻结观测器权重、双速率头、H4 参数和评分代码。下载完整验证档后，用 `--verify` 和原始预测的数组逐项核对。

~~~sh
python fetch_assets.py evaluation
python replay.py --case X20509_L0 --case X20509_L1 --verify --score
~~~

观测器可用 44 条训练缓存重新拟合。数据包也保留了 12 条开发案例，重训输出保存在单独目录。

~~~sh
python fetch_assets.py training
python train_observer.py --check-only
python train_observer.py --seed 18801
~~~

## 一维备选实验

[一维模型代码](code/xenon_axial_feedback.py)与[开环和 PI 对照数据](results/route1_control_check_v1)随仓库分发。执行 `python axial.py control` 从同一初态重算两条支路。方程、归一化和扫参入口见[一维说明](docs/axial.md)。

## 许可

原创代码和训练权重按 [MITNC-1.0](LICENSE) 发布，原创模拟数据按 [CC BY 4.0](DATA_LICENSE.md) 发布。CfC 上游源码保留 [Apache-2.0](research/rep900_factorial113/vendor/NCPS_LICENSE) 授权。[引用信息](CITATION.cff)
