"""Independent cross-check (issue #47 section 4): compare #47's pass-15 poses against
#43's pass-15 poses for the overlapping (input, seed) pairs at sample IDs 0-4.

#43 is a separate implementation with its own patched backend and 30 samples per seed,
so an exact coordinate match is strong evidence the fixed-depth replay is faithful.
Read-only. Reports, never gates.
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/issue47-fixed15'
INDEX43=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/tmp/claude-1004/-home-ebrahim-confidence-recalibration/d68d923a-c929-4ce4-bdef-d5300b0cc024/scratchpad/i43_pose_index.csv')

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def coords(path):
    """Cartesian coordinates in file order, from the CIF atom_site loop."""
    xs=[]
    with open(path) as f:
        header=[];inloop=False
        for line in f:
            s=line.strip()
            if s.startswith('_atom_site.'):
                header.append(s.split('.')[1]);inloop=True;continue
            if inloop:
                if not s or s.startswith('#') or s.startswith('loop_') or s.startswith('_'):
                    if xs: break
                    inloop=False;header=[];continue
                parts=s.split()
                if len(parts)<len(header): break
                row=dict(zip(header,parts))
                xs.append([float(row['Cartn_x']),float(row['Cartn_y']),float(row['Cartn_z'])])
    return np.asarray(xs)

def main():
    rows=[r for r in csv.DictReader(INDEX43.open()) if int(r['sample_id'])<=4]
    out=[];missing=0
    for r in rows:
        key=f"{r['input_id']}-s{r['seed']}"
        new_dir=D/'final'/key
        if not (new_dir/'complete.json').exists(): missing+=1;continue
        index=json.loads((new_dir/'pose-index.json').read_text())
        entry,=[p for p in index['poses'] if p['sample_id']==int(r['sample_id'])]
        old=Path(r['pose_cif'])
        if not old.is_file(): missing+=1;continue
        new=Path(entry['pose_cif'])
        same_sha=sha(new)==r['coordinate_sha256']
        a,b=coords(new),coords(old)
        if a.shape!=b.shape:
            out.append(dict(key=key,sample_id=int(r['sample_id']),sha_match=False,
                            max_abs=None,rmsd=None,note=f'shape {a.shape} vs {b.shape}'))
            continue
        d=a-b
        out.append(dict(key=key,sample_id=int(r['sample_id']),
                        diffusion_seed_match=int(r['diffusion_seed'])==int(entry['diffusion_seed']),
                        sha_match=same_sha,
                        max_abs=float(np.abs(d).max()),
                        rmsd=float(np.sqrt((d**2).sum(axis=1).mean())),
                        atoms=int(a.shape[0]),note=''))
    target=D/'check43_overlap.json'
    summary=dict(compared=len(out),not_yet_generated=missing,
                 sha_matches=sum(1 for r in out if r['sha_match']),
                 diffusion_seed_matches=sum(1 for r in out if r.get('diffusion_seed_match')),
                 max_abs_overall=max([r['max_abs'] for r in out if r['max_abs'] is not None],default=None),
                 max_rmsd_overall=max([r['rmsd'] for r in out if r['rmsd'] is not None],default=None),
                 rows=out)
    target.write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))

if __name__=='__main__': main()
