# 一维轴向氙振荡

模型只沿高度求解，采用 400 cm、79 个内部节点与零通量边界。每次更新碘氙积分的子阶段重算准静态通量。外加吸收主要作用于上部，裂变生成、碘衰变和氙俘获共同改变后续通量与库存。

| 数据目录 | 实验 | 结果 |
| --- | --- | --- |
| [route1_control_check_v1](../results/route1_control_check_v1) | 14 h 从同一状态分为固定吸收和 PI 有效吸收 | 24–72 h 功率 AO 的 RMS 由 4.473 降至 0.360 pp |
| [route1_topic19_sweep_v1](../results/route1_topic19_sweep_v1) | 九组平均通量和吸收脉冲，以及对称平衡的小扰动模态 | `p1_a2_open.npz` 的三个氙库存谷间距均为 30.5 h。独立线性化给出 30.21 h |

`python axial.py control` 执行同初态对照。`python axial.py sweep` 执行九组扫参。脚本默认将复算输出存入 `replay_output/`。

局部通量、碘、氙及控制量按有效模型定义归一化，PI 操作量是有效吸收。AO 为上下区功率差与总功率之比，扣除初始平衡后以百分点（pp）表示。
