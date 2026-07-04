# -*- coding: utf-8 -*-
import argparse, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description='Run one paper experiment from JSON config')
    p.add_argument('--config', required=True)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--override', action='append', default=[], help='arg=value, e.g. num_steps=1000')
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding='utf-8'))
    cli={}
    for group in ['cli','env','algo','train','output']:
        if isinstance(cfg.get(group), dict): cli.update(cfg[group])
    for ov in args.override:
        k,v=ov.split('=',1)
        if v.lower() in ('true','false'): cli[k]=v.lower()=='true'
        else:
            try: cli[k]=int(v)
            except ValueError:
                try: cli[k]=float(v)
                except ValueError: cli[k]=v
    cmd=[sys.executable, str(ROOT/'main.py')]
    for k,v in cli.items():
        if isinstance(v,bool):
            if v: cmd.append(f'--{k}')
        else: cmd += [f'--{k}', str(v)]
    print(' '.join(cmd))
    if not args.dry_run: subprocess.check_call(cmd, cwd=str(ROOT))
if __name__=='__main__': main()
