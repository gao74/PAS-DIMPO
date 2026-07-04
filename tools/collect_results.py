# -*- coding: utf-8 -*-
import argparse,json,csv
from pathlib import Path
def main():
 p=argparse.ArgumentParser(); p.add_argument('--root',default='outputs'); p.add_argument('--out',default='outputs/summary.csv'); a=p.parse_args(); rows=[]
 for f in Path(a.root).rglob('*.json'):
  if 'summary' in f.name or 'eval' in f.name:
   try:
    d=json.loads(f.read_text(encoding='utf-8')); d['source_file']=str(f); rows.append(d)
   except Exception: pass
 Path(a.out).parent.mkdir(parents=True,exist_ok=True)
 keys=sorted(set().union(*[r.keys() for r in rows])) if rows else ['source_file']
 with open(a.out,'w',newline='',encoding='utf-8') as fp:
  w=csv.DictWriter(fp,fieldnames=keys); w.writeheader(); w.writerows(rows)
 print('saved',a.out,'rows',len(rows))
if __name__=='__main__': main()
