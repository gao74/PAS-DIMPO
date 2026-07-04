# 小论文—项目文件—实验配置一一对应表

| 小论文内容/实验 | 项目文件 | 配置/运行脚本 | 状态 |
|---|---|---|---|
| 状态空间 `s_t=[s_ego,s_nbr,s_gap,s_geo,s_dens]`，83维 | `src/pas_dimpo/envs/merge_env_pro.py`，实际实现位于 `pas_dimpo_full.py::MergeEnvPro` | `configs/env/paper_env_default.json` | 已对应 |
| 奖励拆分 `r_col+r_spd+r_head+r_merge+r_lane+r_smooth+r_back` | `MergeEnvPro._agent_reward` | env/algo 配置中的 reward 参数 | 已对应 |
| Off-policy twin-critic diffusion actor-critic | `agents/pas_dimpo_agent.py`、`models/critic.py`、`models/diffusion_actor.py` | `configs/algo/pas_dimpo_default.json` | 已对应 |
| 多准则联合优先经验回放 | `replay/prioritized_replay.py` | `replay_w_td/replay_w_re/replay_w_av` | 已对应 |
| 密度自适应 DDIM | `models/diffusion_actor.py`、`agents/pas_dimpo_agent.py` | `ddim_k_sparse/moderate/dense` | 已对应 |
| 软硬结合动作掩码 | `MergeEnvPro.safety_filter`、`PASDIMPOAgent` | `use_hard_mask/use_soft_mask` | 已对应 |
| 表 6 主对比 | `main.py` + SB3/PAS-DIMPO 入口 | `paper_experiments/run_table6.sh` | 已给入口 |
| 表 7 掩码消融 | 同上 | `paper_experiments/run_table7.sh` | 已给入口 |
| 表 8 密度泛化 | `MergeEnvPro._reset` 的 density mapping | `run_table8.sh` | 已给入口 |
| 表 9 eta 敏感性 | `DiffusionScheduler.ddim_step` | `run_table9.sh` | 已给入口 |
| 表 10 K/延迟 | `PASDIMPOAgent._choose_ddim_steps` | `run_table10.sh` | 已给入口 |
| 表 11 噪声鲁棒 | `MergeEnvPro._apply_obs_noise` | `run_table11.sh` | 已给入口 |
| 表 12 Reduced visibility | `MergeEnvPro.PAPER_MAX_NEIGHBORS` | `run_table12.sh` | 当前为占位，需继续参数化 state_dim |
| 表 13-16 压力测试 | env config 参数 | `run_table13.sh` - `run_table16.sh` | 已给入口，具体参数可按论文最终表格继续微调 |

## 重要说明

为了保证你上传的单文件实现不被拆分过程破坏，工程采用“完整实现保留 + 模块化 re-export + 配置化运行”的方式。也就是说，真正运行时仍调用 `pas_dimpo_full.py` 中已经验证的类和函数；拆分文件用于工程结构、论文对应和后续维护。
