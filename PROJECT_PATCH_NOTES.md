# PROJECT_PATCH_NOTES

1. 已将单文件脚本放入 `src/pas_dimpo/pas_dimpo_full.py`。
2. 已按论文结构补充模块化文件，但为避免数值逻辑改变，模块化文件采用 re-export 方式引用完整实现。
3. 已补充 `environment.yml`、`requirements.txt`、环境配置、算法配置、实验配置矩阵。
4. 已补充每张论文实验表的运行脚本。
5. 已标注表 12 Reduced visibility 仍需要把固定 83 维状态进一步改为可配置状态维度，否则不能严格复现不同可见车辆数实验。
