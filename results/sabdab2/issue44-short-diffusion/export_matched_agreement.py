"""Export exact paired agreement rows from committed CPU score shards."""
import argparse
import csv
import gzip
import json
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('score_root',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
cols=['input_id','split','seed','instance','ref_chain1','ref_chain2','old_agreement','new_agreement']
with gzip.open(args.output,'wt',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
    for marker in sorted((args.score_root/'cpu_scores').glob('*/complete.json')):
        for row in json.loads((marker.parent/'summary.json').read_text()):
            writer.writerow({key:row[key] for key in cols})
