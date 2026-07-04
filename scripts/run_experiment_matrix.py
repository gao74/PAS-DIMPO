# -*- coding: utf-8 -*-
import argparse, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument('--matrix', default='configs/experiment_matrix.json'); p.add_argument('--only-table', default=''); p.add_argument('--dry-run', action='store_true'); args=p.parse_args()
    matrix=json.loads((ROOT/args.matrix).read_text(encoding='utf-8'))
    for item in matrix['experiments']:
        if args.only_table and item.get('table') != args.only_table: continue
        cmd=[sys.executable, str(ROOT/'scripts/run_from_config.py'), '--config', str(ROOT/item['config'])]
        if args.dry_run: cmd.append('--dry-run')
        print('\n[RUN]', item.get('table'), item.get('name'))
        if args.dry_run: print(' '.join(cmd))
        else: subprocess.check_call(cmd,cwd=str(ROOT))
if __name__=='__main__': main()
