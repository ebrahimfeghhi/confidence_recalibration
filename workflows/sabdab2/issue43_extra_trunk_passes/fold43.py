"""Run only the 15-pass extension, with read-only pass-10 verification against original caches."""
import argparse,collections,csv,hashlib,json,os,shutil,subprocess as sp,sys,time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from select43 import F,D,sha

ROOT=Path.home();S=D/'selection_cached_gap02.json';BIN=D/'backend/cf-af3';OUT=D/'extended';GEN=F/'train_generation';PY=ROOT/'Protenix/.venv/bin/python'
WEIGHTS=F/'cuda_weights/af3am-protenix2';CCD=ROOT/'common/components.cif'
sys.path[:0]=[str(GEN),str(F),str(ROOT/'Protenix')]


def atomic(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def frozen():
    assert sha(S)==S.with_suffix('.sha256').read_text().strip()
    a=json.loads(S.read_text());v=json.loads((D/'depth_verification94.json').read_text())
    assert v['selection_sha256']==sha(S) and v['checked']==v['cached_ci_N_cycle_verified']==188 and len(a['inputs'])==94
    return [(g,r) for g in a['inputs'] for r in g['chosen']]


def bf16_to_float(x):return (x.astype(np.uint32)<<16).view(np.float32)


def prefix_verify(prefix,g,r,temp):
    receipt=r['original_metadata'];arch=(F/r['archive']).parent;raw=temp/'original.npz'
    with raw.open('wb') as out,sp.Popen(['zstd','-qdc',str(arch/'trunk.npz.shuffle.zst')],stdout=sp.PIPE) as z:
        sp.run([str(GEN/'trunk_archive_shuffle'),'decode'],stdin=z.stdout,stdout=out,check=True);z.stdout.close();assert z.wait()==0
    assert sha(raw)==receipt['trunk_raw_sha256']
    with np.load(raw,allow_pickle=False) as data:
        assert int(data['ci_N_cycle'])==10
        pair=data['z_trunk'];single=data['ci_s_trunk_f32']
    assert pair.dtype==np.uint16;native_pair=prefix/'pair10.bf16';native_float=prefix/'pair10.f32';assert native_pair.exists()!=native_float.exists()
    a=np.memmap(native_pair if native_pair.exists() else native_float,mode='r',dtype='<u2' if native_pair.exists() else '<f4',shape=pair.shape)
    b=np.memmap(prefix/'single10.f32',mode='r',dtype='<f4',shape=single.shape)
    num=den=0.;eq=0;total=0;max_error=0.
    for start in range(0,len(pair),8):
        orig=bf16_to_float(pair[start:start+8]);fresh=bf16_to_float(a[start:start+8]) if native_pair.exists() else np.asarray(a[start:start+8]);assert np.isfinite(fresh).all()
        delta=fresh.astype(np.float64)-orig;num+=float(np.sum(delta*delta));den+=float(np.sum(orig.astype(np.float64)**2));eq+=int(np.sum(fresh==orig));total+=orig.size;max_error=max(max_error,float(np.abs(delta).max()))
    pair_rel=float(np.sqrt(num/max(den,1e-30)));single_rel=float(np.linalg.norm((b-single).astype(float))/max(np.linalg.norm(single.astype(float)),1e-30));single_eq=float(np.mean(b==single))
    report=dict(input_id=g['input_id'],seed=r['seed'],pair_relative_l2=pair_rel,single_relative_l2=single_rel,pair_exact_fraction=eq/total,single_exact_fraction=single_eq,pair_max_abs_difference=max_error,original_sha256=receipt['trunk_raw_sha256'],prefix_pair_sha256=sha(native_pair if native_pair.exists() else native_float),prefix_single_sha256=sha(prefix/'single10.f32'),pass10_verified=pair_rel<=.002 and single_rel<=.002)
    raw.unlink();del pair,single,a,b
    return report


def fold_one(g,r,uuid,pilot=False):
    from cuda_training_cache import prepare,pose_atoms
    import generate as prior
    ident=g['input_id'];seed=r['seed'];key=f'{ident}-s{seed}';dest=(D/'pilot' if pilot else OUT)/key
    if (dest/'ready.json').exists():return
    if dest.exists():raise RuntimeError(f'Unexpected incomplete result at {dest}')
    (D/'scratch').mkdir(exist_ok=True);began=time.monotonic();assert sha(F/r['archive'])==r['archive_sha256']
    original_meta=json.loads(((F/r['archive']).parent/'trunk.json').read_text());featuriser=Path(original_meta['featuriser']);assert featuriser.exists() and original_meta['trunk_passes']==10
    with TemporaryDirectory(prefix=key+'-',dir=D/'scratch') as td:
        temp=Path(td);feat=temp/'input';prefix=temp/'prefix';prefix.mkdir();job=Path(g['job']);assert original_meta['source_job']==str(job)
        os.environ['PROTENIX_ROOT_DIR']=str(ROOT);prepare(job,feat,featuriser,CCD,seed)
        env=prior.runtime_env(temp);env.update(CUDA_VISIBLE_DEVICES=uuid,CUDA_CACHE_PATH=str(D/'cuda-cache'),ISSUE43_PREFIX_DIR=str(prefix));(D/'cuda-cache').mkdir(exist_ok=True)
        if pilot:env['ISSUE43_TRUNK_ONLY']='1'
        else:env.pop('ISSUE43_TRUNK_ONLY',None)
        cmd=[str(BIN),str(feat/'features'),f'--bundle={WEIGHTS}','--family=protenix2','--fast','--memory=90',f'--seed={seed}','--recycles=14','--steps=200','--samples=30','--poses-and-scores-only',f'--out={temp/"pose.cif"}']
        log=temp/'fold.log';with_log=log.open('wb')
        try:sp.run(cmd,env=env,stdout=with_log,stderr=sp.STDOUT,check=True,timeout=1200)
        except BaseException:
            dest.mkdir(parents=True,exist_ok=True);shutil.copy2(log,dest/'failed-fold.log');raise
        finally:with_log.close()
        assert 'issue43: captured read-only trunk state at pass 10' in log.read_text(errors='replace')
        report=prefix_verify(prefix,g,r,temp)
        if not report['pass10_verified']:
            dest.mkdir(parents=True,exist_ok=True);atomic(dest/'prefix_failed.json',report);shutil.copy2(log,dest/'fold.log');raise RuntimeError(f'Prefix mismatch {key}: {report}')
        ready=temp/'ready';ready.mkdir();atomic(ready/'prefix_verification.json',report);shutil.copy2(log,ready/'fold.log')
        if not pilot:
            with np.load(feat/'native_head_features.npz',allow_pickle=False) as n:expected={tuple(v) for v in n['atom_ids']}
            report0=json.loads((feat/'input_report.json').read_text());axes=report0['chain_ids'];poses=[]
            for i in range(30):
                cif=temp/f'pose_sample{i}.cif';conf=temp/f'pose_sample{i}_summary_confidences.json';names,xyz=pose_atoms(cif);q=json.loads(conf.read_text());m=np.asarray(q['chain_pair_iptm'])
                assert len(names)==len(expected) and set(names)==expected and np.isfinite(xyz).all() and q['chain_pair_iptm_chain_ids']==axes and m.shape==(len(axes),len(axes)) and np.isfinite(m).all() and (m>=0).all() and (m<=1).all()
                cif.rename(ready/cif.name);conf.rename(ready/conf.name);poses.append(dict(sample_id=i,pose_cif=str(dest/cif.name),summary_confidences=str(dest/conf.name),diffusion_seed=seed+(i<<32),coordinate_sha256=sha(ready/cif.name),confidence_sha256=sha(ready/conf.name)))
            atomic(ready/'pose-index.json',dict(seed=seed,passes=15,baseline_passes=10,poses=poses))
        atomic(ready/'ready.json',dict(input_id=ident,seed=seed,label=r['label'],baseline_passes=10,extended_passes=15,pilot=pilot,seconds=time.monotonic()-began,backend_sha256=sha(BIN),original_archive_sha256=r['archive_sha256'],selection_sha256=sha(S)));dest.parent.mkdir(exist_ok=True);ready.rename(dest)
    print('pilot' if pilot else 'fold',key,'seconds',round(time.monotonic()-began,2),'prefix rel',report['pair_relative_l2'],report['single_relative_l2'],flush=True)


def lanes():
    tasks=sorted(frozen(),key=lambda v:(-v[0]['tokens'],v[0]['input_id'],v[1]['seed']));lanes=[[],[],[]];cost=[0.,0.,0.]
    for g,r in tasks:
        i=int(np.argmin(cost));lanes[i].append((g,r));cost[i]+=3e5+g['tokens']**2
    return lanes


def main(mode,rank,uuid):
    if mode=='pilot':
        tasks=sorted(frozen(),key=lambda t:(t[0]['tokens'],t[0]['input_id'],t[1]['seed']));k=[0,len(tasks)//2,-1][rank];g,r=tasks[k];fold_one(g,r,uuid,True)
    else:
        for g,r in lanes()[rank]:
            if (D/'stop_requested').exists():return
            fold_one(g,r,uuid)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pilot','full']);p.add_argument('rank',type=int);p.add_argument('uuid');a=p.parse_args();main(a.mode,a.rank,a.uuid)
