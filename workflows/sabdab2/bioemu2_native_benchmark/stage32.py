"""CPU-only preflight of the exact 90 poses identified by the scoring ledger."""
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct
import subprocess as sp
import sys
import tarfile
import time
import zlib

HOME=Path.home()
F=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
PREVIOUS=F/'training_ready/bioemu2-native-benchmark31'
D=F/'training_ready/bioemu2-native-benchmark32'
sys.path.insert(0,str(PREVIOUS))
from stage import sha,verify,source_coords,flags


def static_identity(feature):
    """Evidence independent of the native worker's exact-byte cache comparison."""
    idx={row[1]:row for l in (feature/'model.idx').read_text().splitlines() if len(row:=l.split())>=3}
    data=(feature/'model.bin').read_bytes(); fields={}
    for name,row in sorted(idx.items()):
        if name in ('x0','coords_cond','job.seed'):continue
        if row[0]=='m':fields[name]=row[2]
        else:
            off,n=map(int,row[2:]);fields[name]=row[0]+':'+hashlib.sha256(data[off*4:(off+n)*4]).hexdigest()
    for name in ('pdb.template','confidence.template.json'):fields[name]=sha(feature/name)
    return idx,data,fields


def float_array(data,row):
    off,n=map(int,row[2:]);return struct.unpack_from('<'+'f'*n,data,off*4)


def extract_bundle(archive,members,group):
    """Extract only the verified expected files, never follow tar paths."""
    proc=sp.Popen(['zstd','-qdc','--',str(archive)],stdout=sp.PIPE)
    got=set()
    try:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
            for item in tar:
                assert item.isfile() and item.name in members and item.name not in got,item.name
                sample=members[item.name];dst=group/f'{sample:02d}';dst.mkdir(exist_ok=True)
                (dst/'original.cif').write_bytes(tar.extractfile(item).read());got.add(item.name)
        assert proc.wait()==0 and got==set(members)
    finally:
        if proc.poll() is None:proc.kill();proc.wait()


def main():
    started=time.monotonic();pre=json.loads((PREVIOUS/'preflight.json').read_text());ledger=F/'train_pose15/progress.sqlite3';result=[];all_seeds=set()
    for group_id,v in enumerate(pre['inputs']):
        name=v['size'];group=D/'inputs'/name;group.mkdir(parents=True,exist_ok=True)
        ident=v['input_id'];base=v['seed'];anchor=v['sample']; archive=F/v['source_archive'];verify(archive,v['archive_sha256'])
        with sqlite3.connect(f'file:{ledger}?mode=ro',uri=True) as db:
            row=db.execute('SELECT rows FROM bundles WHERE key=?',(f'{ident}-s{base}',)).fetchone();assert row
        records=json.loads(zlib.decompress(row[0]));members={}
        for rec in records:
            assert rec['input_id']==ident and int(rec['seed'])==base and rec['pose_archive']==v['source_archive']
            members.setdefault(int(rec['sample_id']),set()).add(rec['pose_member'])
        assert set(members)==set(range(30)) and all(len(x)==1 for x in members.values())
        source_member={sample:next(iter(m)) for sample,m in members.items()};assert len(set(source_member.values()))==30
        extract_bundle(archive,{m:s for s,m in source_member.items()},group)
        staged_job=PREVIOUS/'inputs'/name/'job.json';verify(staged_job,v['staged_job_sha256']);job=group/'job.json';job.write_bytes(staged_job.read_bytes())
        exact_fields=None;coordinate_checksums=set();pose_rows=[];max_err=0;max_condition_error=0
        for sample in [anchor]+[i for i in range(30) if i!=anchor]:
            dst=group/f'{sample:02d}';original=dst/'original.cif';ck=sha(original);assert ck not in coordinate_checksums;coordinate_checksums.add(ck)
            if sample==anchor:assert ck==v['coordinate_sha256']
            rng=base if sample==anchor else 32000000+group_id*100+sample;assert rng not in all_seeds;all_seeds.add(rng)
            # Jobs are shared byte-for-byte; x0 and centered coords_cond are independently exported for every pose.
            feature=dst/'features';args=[f'--job={job}',f'--propagate-from={original}',f'--ccd={HOME}/common/components.cif','--samples=1','--lag-ns=70','--propagation-steps=1','--mode=equilibrium']
            with (dst/'preflight.log').open('wb') as log:
                sp.run([str(PREVIOUS/'source/cpp/featurise/bioemu2-featurise'),str(feature),*args],stdout=log,stderr=sp.STDOUT,check=True,timeout=150)
            idx,data,fields=static_identity(feature)
            assert [float(idx[k][2]) for k in ['meta/dt','meta/is_dynamics_conditioned','meta/propagation_steps','meta/mode']]==[70000,1,1,1]
            if exact_fields is None:exact_fields=fields
            else:assert fields==exact_fields, f'{name} sample {sample}: static input changes {[k for k in set(fields)|set(exact_fields) if fields.get(k)!=exact_fields.get(k)]}'
            native=json.loads((feature/'confidence.template.json').read_text());atoms=native['atoms'];keys=[(a[1],a[2],a[4]) for a in atoms];coords=source_coords(original)
            assert len(native['tokens'])==v['tokens'] and len(keys)==len(set(keys))==v['atom_count']; assert set(coords)-set(keys)=={tuple(x) for x in v['omitted_terminal_atoms']};assert set(keys)<=set(coords)
            x0=float_array(data,idx['x0']);cond=float_array(data,idx['coords_cond']);mean=[sum(x0[3*a[0]+i] for a in atoms)/len(atoms) for i in range(3)]
            err=max(abs(x0[3*a[0]+i]-coords[a[1],a[2],a[4]][i]) for a in atoms for i in range(3));c_err=max(abs(cond[3*a[0]+i]-(x0[3*a[0]+i]-mean[i])) for a in atoms for i in range(3))
            assert err<1e-4 and c_err<1e-4 and all(map(math.isfinite,x0)) and all(map(math.isfinite,cond)),(err,c_err)
            max_err=max(max_err,err);max_condition_error=max(max_condition_error,c_err)
            pose_rows.append(dict(sample=sample,member=source_member[sample],source_sha256=ck,feature_bin_sha256=sha(feature/'model.bin'),feature_idx_sha256=sha(feature/'model.idx'),rng_seed=rng,mapping_max_abs_error_angstrom=err,centered_condition_max_abs_error_angstrom=c_err))
        result.append(dict(v,poses=pose_rows,static_fields_sha256=hashlib.sha256(json.dumps(exact_fields,sort_keys=True).encode()).hexdigest(),static_field_count=len(exact_fields),max_mapping_error_angstrom=max_err,max_conditioning_error_angstrom=max_condition_error,msa_rows=int(idx['meta/msa_rows'][2])))
        print(f'{name}: all 30 source and conditioning checks passed, static fields identical, MSA rows {idx["meta/msa_rows"][2]}',flush=True)
    assert len(all_seeds)==90
    (D/'preflight.json').write_text(json.dumps({'groups':result,'cpu_preflight_seconds':time.monotonic()-started,'source_revision':pre['source_revision'],'weight_sha256':pre['weight_sha256']},indent=2)+'\n')

if __name__=='__main__':main()
