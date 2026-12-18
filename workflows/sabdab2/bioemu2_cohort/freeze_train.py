"""Capture only the completed Train 15-seed grid from an atomic master snapshot."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import os
import time


def freeze(fold_root, output):
    bank = fold_root / 'train_pose15'
    marker = json.loads((bank/'train15-complete.json').read_text())
    assert marker['seeds_per_input']==15 and marker['poses_per_seed']==30
    expected = marker['rows']
    source = bank/'sabdab2_train_val_master.csv'
    output.mkdir(parents=True,exist_ok=True)
    snapshot=output/'train15_scores.csv.gz'
    metadata=output/'snapshot.json'
    if snapshot.exists() or metadata.exists():raise RuntimeError('Snapshot already exists; use it unchanged')
    digest=hashlib.sha256(); count=0
    temp=snapshot.with_suffix('.part')
    with source.open('rb') as inp, temp.open('wb') as raw:
        # Publishing uses atomic replacement, so the open descriptor stays immutable.
        first=os.fstat(inp.fileno());header=inp.readline()
        cols=header.rstrip(b'\r\n').split(b',');assert cols[:5]==[b'split',b'input_id',b'instance',b'seed',b'sample_id']
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,compresslevel=1,mtime=0) as out:
            out.write(header);digest.update(header)
            for row in inp:
                if not row.startswith(b'train,'):continue
                fields=row.split(b',',4)
                if not 500000<=int(fields[3])<=500014:continue
                out.write(row);digest.update(row);count+=1
        final=os.fstat(inp.fileno())
        assert (first.st_ino,first.st_size,first.st_mtime_ns)==(final.st_ino,final.st_size,final.st_mtime_ns)
    if count!=expected:raise RuntimeError(f'Expected {expected} Train rows, observed {count}')
    temp.replace(snapshot)
    record={'source':'train_pose15/sabdab2_train_val_master.csv','source_inode':first.st_ino,
           'source_size_bytes':first.st_size,'source_mtime_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(first.st_mtime)),
           'snapshot_file':snapshot.name,'snapshot_sha256_uncompressed_csv':digest.hexdigest(),
           'snapshot_compressed_bytes':snapshot.stat().st_size,'train_rows':count,'seed_range':[500000,500014],
           'completed_train_marker':{k:v for k,v in marker.items() if k!='csv'},
           'inventory_sha256':hashlib.sha256((bank/'inventory_train_val.json').read_bytes()).hexdigest()}
    metadata.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('fold_root',type=Path);parser.add_argument('output',type=Path);a=parser.parse_args();freeze(a.fold_root,a.output)
