# README_EXPERIMENTS：小论文实验如何运行

## 表 6 主对比实验
运行：`bash paper_experiments/run_table6.sh`。
配置：`configs/experiments/table6_*.json`。
覆盖：PPO、Safe-PPO、DIPO、DIMPO 变体、PAS-DIMPO。

## 表 7 动作掩码/安全内化消融
运行：`bash paper_experiments/run_table7.sh`。
配置：`table7_no_soft_mask.json`、`table7_no_hard_mask.json`，与 `table6_pas_dimpo_hard.json` 对比。

## 表 8 交通密度泛化
运行：`bash paper_experiments/run_table8.sh`。
配置：`traffic_density=1/2/3`，对应 low/medium/high。

## 表 9 DDIM eta 敏感性
运行：`bash paper_experiments/run_table9.sh`。
配置：`eta=0/0.03/0.10`。

## 表 10 DDIM 步数与推理延迟
运行：`bash paper_experiments/run_table10.sh`。
配置：固定 K=2/6/12 与 adaptive K。

## 表 11 观测噪声鲁棒性
运行：`bash paper_experiments/run_table11.sh`。
配置：`obs_noise_std=0/0.03/0.05`。

## 表 12 Reduced visibility
运行：`bash paper_experiments/run_table12.sh`。
注意：当前单文件实现固定 83 维、14 个邻车。若论文必须严格改变可见车辆数，需要继续把 `PAPER_MAX_NEIGHBORS` 改成命令行可配置，并同步调整 `state_dim`。本项目已保留表 12 配置占位和说明，避免误称已完整实现。

## 表 13-16 压力测试
运行：分别执行 `run_table13.sh` 到 `run_table16.sh`。
包括短合流距离、奖励/速度相关参数、aggressive HDV、噪声+aggressive+短距离组合困难场景。
