# PAS-DIMPO: Priority-Aware Adaptive Safe Diffusion-Implicit Policy Optimization for Real-Time Highway On-Ramp Merging
# PAS-DIMPO：面向高速匝道实时汇流的优先级感知自适应安全扩散隐式策略优化算法
# 实验环境
<img width="854" height="173" alt="image" src="https://github.com/user-attachments/assets/bb3f2d4b-93d4-4b04-9571-19d0c43d7c13" />

## 1. 先配置环境

```bash
conda env create -f environment.yml
conda activate pas_dimpo_paper
pip install -r requirements.txt
```

## 2. 快速检查

```bash
python tools/check_project.py
```

## 3. 运行单个实验

```bash
python scripts/run_from_config.py --config configs/experiments/table6_pas_dimpo_hard.json
```

冒烟测试：

```bash
python scripts/run_from_config.py --config configs/experiments/table6_pas_dimpo_hard.json --override num_steps=1000 --override eval_episodes=2 --override device=cpu
```

## 4. 按论文表运行

```bash
bash paper_experiments/run_table6.sh
bash paper_experiments/run_table7.sh
bash paper_experiments/run_table8.sh
bash paper_experiments/run_table9.sh
bash paper_experiments/run_table10.sh
bash paper_experiments/run_table11.sh
bash paper_experiments/run_table12.sh
bash paper_experiments/run_table13.sh
bash paper_experiments/run_table14.sh
bash paper_experiments/run_table15.sh
bash paper_experiments/run_table16.sh
```

## 5. 目录说明

```text
src/pas_dimpo/pas_dimpo_full.py              # 原始完整实现，保证核心逻辑不丢
src/pas_dimpo/envs/merge_env_pro.py          # 环境、状态、奖励、动作安全过滤
src/pas_dimpo/agents/pas_dimpo_agent.py      # PAS/AM-DIMPO 智能体
src/pas_dimpo/replay/prioritized_replay.py   # 多准则联合优先经验回放
src/pas_dimpo/models/diffusion_actor.py      # diffusion actor + DDIM scheduler
src/pas_dimpo/models/critic.py               # twin critic
configs/env/paper_env_default.json           # 环境配置
configs/algo/pas_dimpo_default.json          # 算法配置
configs/experiments/*.json                   # 小论文表 6-16 对应实验配置
paper_experiments/*.sh                       # 每张表一键运行脚本
docs/PAPER_CODE_ALIGNMENT.md                 # 论文—代码—配置一一对应表
```
