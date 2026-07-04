# -*- coding: utf-8 -*-
import subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
cmds=[[sys.executable,'-m','py_compile',str(R/'main.py'),str(R/'src/pas_dimpo/pas_dimpo_full.py'),str(R/'scripts/run_from_config.py'),str(R/'scripts/run_experiment_matrix.py')],[sys.executable,str(R/'scripts/run_from_config.py'),'--config',str(R/'configs/experiments/table6_pas_dimpo_hard.json'),'--dry-run']]
for c in cmds:
 print(' '.join(c)); subprocess.check_call(c,cwd=str(R))
print('project check passed')
