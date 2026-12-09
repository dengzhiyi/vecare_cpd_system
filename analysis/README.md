# 实测数据分析脚本（analysis/）

本目录包含对三批真实录音的验证与可视化脚本，用于复现项目 README 之外的**真实硬件实测结果**。

## 数据来源

录音文件位于本地（不在本仓库内）：

- `F:/chengxu/body_detect/recordings/1209_dual/` —— 5 场景数据集（S1 空舱 / S2 抗干扰 / S3 静止呼吸 / S4 微动 / S5 弱呼吸极限）
- `F:/chengxu/body_detect/recordings/1205/probe18k_30gain/` —— 30dB 增益批次（空车 + 左后有人）
- `F:/chengxu/body_detect/recordings/1203/xiaopeng/` —— 双扬声器同频并发批次

录音参数：48kHz 采样率、40s 时长、`probe18k.wav` 激励、双声道播放 + 单麦克风录音。

## 脚本清单

| 脚本 | 作用 | 输出 |
|---|---|---|
| `validate_1209.py` | 1209_dual 留一空车标定验收 | `data/1209_dual_results.json` |
| `plot_1209.py` | 1209 结果可视化 | `data/figs/`（5 张 PNG） |
| `validate_1205.py` | 1205 批次留一标定验收 | `data/1205_acceptance.json`、`data/1205_dizao_acceptance.json` |
| `plot_1205.py` | 1205 结果可视化 | `data/figs_1205/`（4 张 PNG） |

## 复现方法

```bash
# 1. 1209 验证
python analysis/validate_1209.py

# 2. 1209 绘图
python analysis/plot_1209.py

# 3. 1205 验证 + 绘图
python analysis/validate_1205.py
python analysis/plot_1205.py
```

依赖：`numpy`、`matplotlib`，以及项目自身的 `core` 模块（无需额外安装）。

## 关键结论摘要

- **1209_dual**：S1 误报 5.0%、S2 抗干扰 0 误报、S3 静止呼吸 81.8%、S4 微动 100%、S5 弱呼吸 70%。
  - 检出率呈现清晰物理梯度：活跃 > 静止 > 弱呼吸。
  - 左后（zuohou）检出率仅 38%，是「右前+右后双扬声器 + 中轴单麦」布局下的几何远点 + 遮挡死角。
- **1205_30gain**：有人检出 50%（左后）、空车误报 12.5%，标定阈值 0.616。
- **跨批阈值不可复用**：1205(0.616) ≈ 1209(0.627) 因布置接近而接近，但 xiaopeng(0.670) 明显不同——空车背景 g_level 分布随硬件/布置变化，标定必须 per-device。

## 与论文（VeCare, NSDI'23）的关系

- 论文的布置是「左前门 + 右前门」对称双扬声器 + 单麦克风，9 个位置 100% 检出、无盲区。
- 本项目的实测暴露了「单侧双扬声器」布置下的不对称死角问题，详见各报告的布局归因章节。
