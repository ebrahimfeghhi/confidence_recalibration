"""Select and freeze the issue-33 Train cohort, verifying every original pose on CPU."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import shutil
import subprocess as sp
import tarfile
import time

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HOME=Path.home()
F=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/bioemu2-native-pilot33'
NATIVE=F/'training_ready/bioemu2-native-benchmark32'
WEIGHTS=F/'training_ready/bioemu2-native-benchmark31/weights/af3am-bioemu2'
SNAPSHOT=HOME/'bioemu2-issue24/cohort25-private/train15_scores.csv.gz'
META=SNAPSHOT.with_name('snapshot.json')
INV=F/'train_pose15/inventory_train_val.json'
INSTANCES=F/'msa_only_jobs/instances.csv'
SEEDS=range(500000,500015)
GRID=[(s,k) for s in SEEDS for k in range(30)]
SELECTION_SEED=20261219
BOUND=2000
WORKERS=12


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def atomic(path,value):
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def groups_for_train(inv):
    # Reuse the exact merged group construction that generated the validation draft.
    path=F/'training_ready/validation_draft/build.py';spec=importlib.util.spec_from_file_location('validation_build',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with INSTANCES.open() as f:rows=[r for r in csv.DictReader(f) if r['split']=='train' and int(r['tokens_nominal'])<=BOUND]
    groups=module.group_examples(rows);lookup={};metadata={}
    for group in groups:
        cluster_ids=sorted({r['ab_ag_cluster'] for r in group},key=lambda x:(int(x) if x.isdigit() else math.inf,x))
        group_id='merged:'+','.join(cluster_ids)
        members={r['input_id'] for r in group};splits={inv['split_by_input'].get(i) for i in members}-{None}
        assert not {'train','val'}<=splits,group_id
        metadata[group_id]={'clusters':cluster_ids,'pdb_count':len({r['pdb_id'] for r in group}),'input_count':len(members)}
        for r in group:
            ident=r['input_id'];assert ident not in lookup or lookup[ident]==group_id;lookup[ident]=group_id
    return lookup,metadata,sha(path)


def eligible_interfaces():
    meta=json.loads(META.read_text());assert sha(INV)==meta['inventory_sha256']
    with gzip.open(SNAPSHOT,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['snapshot_sha256_uncompressed_csv']
    inv=json.loads(INV.read_text());lookup,groups,group_code_sha=groups_for_train(inv)
    cols=['split','input_id','instance','seed','sample_id','ref_chain1','ref_chain2','model_chain1','model_chain2','dockq','iptm','status','mapping_method','pose_archive','pose_member']
    df=pd.read_csv(SNAPSHOT,usecols=cols,keep_default_na=False,dtype={k:str for k in cols if k not in ['seed','sample_id']});assert len(df)==meta['train_rows'] and set(df.split)=={'train'};assert set(df.input_id)=={k for k,v in inv['split_by_input'].items() if v=='train'}
    df=df[df.status=='scored'].copy();df['dockq']=pd.to_numeric(df['dockq'],errors='raise');df['iptm']=pd.to_numeric(df['iptm'],errors='raise');assert np.isfinite(df[['dockq','iptm']].to_numpy()).all();assert len(df)==3052800
    candidates=defaultdict(list);counts=Counter()
    for key,part in df.groupby(['input_id','instance','ref_chain1','ref_chain2'],sort=True):
        ident,instance,r1,r2=key;plan=inv['inputs'][ident];assert (r1,r2) in {tuple(sorted(x)) for x in inv['native'][instance]};assert len(part)==450 and set(zip(part.seed,part.sample_id))==set(GRID)
        assert part.dockq.between(0,1).all() and part.iptm.between(0,1).all();q=part.dockq.to_numpy();lo=float(q.min());hi=float(q.max());good=int((q>=.23).sum());bad=450-good
        if round(hi-lo,12)<.40:counts['range_below_0.40']+=1;continue
        if min(good,bad)<2:counts['fewer_than_two_either_class']+=1;continue
        if ident not in lookup or not plan['standard_residues'] or plan['tokens']>BOUND:counts['unsupported_metadata']+=1;continue
        winner=part.sort_values(['iptm','seed','sample_id'],ascending=[False,True,True],kind='stable').iloc[0];allowed=plan['allowed_chains'][instance]
        assert all(a!=b and a in allowed[r1] and b in allowed[r2] for a,b in zip(part.model_chain1,part.model_chain2));assert not plan['equivalent_chains'] or set(part.mapping_method)=={'max_total_dockq'}
        entries=[]
        for row in part.sort_values(['seed','sample_id']).itertuples(index=False):
            entries.append(dict(seed=int(row.seed),sample=int(row.sample_id),dockq=float(row.dockq),iptm=float(row.iptm),model_pair=[row.model_chain1,row.model_chain2],mapping_method=row.mapping_method,archive=row.pose_archive,member=row.pose_member))
        candidates[ident].append(dict(input_id=ident,instance=instance,reference_pair=[r1,r2],merged_group=lookup[ident],cluster_ids=groups[lookup[ident]]['clusters'],tokens=int(plan['tokens']),job=plan['job'],input_sha256=plan['input_sha256'],min_dockq=lo,max_dockq=hi,dockq_range=hi-lo,acceptable=good,incorrect=bad,winner=dict(seed=int(winner.seed),sample=int(winner.sample_id),dockq=float(winner.dockq),iptm=float(winner.iptm)),stratum='acceptable' if winner.dockq>=.23 else 'incorrect',poses=entries))
    provenance={'snapshot_sha256':meta['snapshot_sha256_uncompressed_csv'],'inventory_sha256':meta['inventory_sha256'],'instances_sha256':sha(INSTANCES),'group_builder_sha256':group_code_sha,'selection_seed':SELECTION_SEED,'all_merged_groups':len(groups),'exclusions_interface_counts':dict(counts)}
    # Choose one eligible interface uniformly per input, before stratification. The primary cannot change after selection.
    for minimum in (10,5,2):
        rng=random.Random(SELECTION_SEED);options=defaultdict(lambda:defaultdict(list))
        for ident,entries in sorted(candidates.items()):
            elig=[e for e in entries if min(e['acceptable'],e['incorrect'])>=minimum]
            if elig:
                e=rng.choice(elig);options[e['stratum']][e['merged_group']].append(e)
        union=set(options['acceptable'])|set(options['incorrect']);print(f'Minimum {minimum}: {len(union)} qualifying merged groups, acceptable {len(options["acceptable"])}, incorrect {len(options["incorrect"])}',flush=True)
        if len(union)>=50:
            a=min(25,len(options['acceptable']));b=min(25,len(options['incorrect']));a=max(a,50-len(options['incorrect']));b=50-a
            assert a<=len(options['acceptable']) and b<=len(options['incorrect'])
            provenance.update(minimum_per_class=minimum,eligible_groups=len(union),eligible_inputs=sum(len(x) for by_group in options.values() for x in by_group.values()),group_counts_by_stratum={s:len(options[s]) for s in ('acceptable','incorrect')},planned_strata={'acceptable':a,'incorrect':b})
            return options,provenance
    raise RuntimeError('Fewer than 50 eligible merged groups even after relaxation')


def choose(options,remaining,used,rng):
    picked=[]
    for step in range(sum(remaining.values())):
        s=('acceptable','incorrect')[step%2]
        if not remaining[s]:s='incorrect' if s=='acceptable' else 'acceptable'
        other='incorrect' if s=='acceptable' else 'acceptable';remaining[s]-=1
        feasible=[]
        for g,entries in sorted(options[s].items()):
            if g in used or not entries:continue
            blocked=used|{g};left={k:set(x for x,v in options[k].items() if v and x not in blocked) for k in remaining}
            if all(len(left[k])>=remaining[k] for k in remaining) and len(left[s]|left[other])>=sum(remaining.values()):feasible.append(g)
        if not feasible:raise RuntimeError(f'Cannot fill remaining distinct groups for {s}')
        g=rng.choice(feasible);e=rng.choice(options[s][g]);used.add(g);picked.append(e)
    return picked


def archive_records(archive,expected):
    proc=sp.Popen(['zstd','-qdc','--',str(archive)],stdout=sp.PIPE);found=set()
    try:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as tf:
            for member in tf:
                if member.name not in expected:continue
                assert member.isfile() and member.name not in found;found.add(member.name)
                yield expected[member.name],tf.extractfile(member).read()
        assert proc.wait()==0 and found==set(expected),(archive,found,set(expected)-found)
    finally:
        if proc.poll() is None:proc.kill();proc.wait()


def parse_cif(raw):
    b=gemmi.cif.read_string(raw.decode()).sole_block();cols=['auth_asym_id','auth_seq_id','label_seq_id','label_atom_id','label_comp_id','Cartn_x','Cartn_y','Cartn_z','group_PDB','pdbx_PDB_model_num','label_alt_id','pdbx_PDB_ins_code']
    rows=b.find('_atom_site.',cols);assert len(rows)>0
    keys=[];names=[];xyz=[]
    for r in rows:
        assert r[8]=='ATOM' and r[9]=='1' and r[10] in ('.','?') and r[11] in ('.','?') and int(r[1])==int(r[2])
        keys.append((r[0],int(r[2]),r[3]));names.append(r[4]);xyz.append((float(r[5]),float(r[6]),float(r[7])))
    coords=np.asarray(xyz,dtype=np.float64);assert len(keys)==len(set(keys)) and np.isfinite(coords).all()
    return keys,names,coords


def read_idx(feature):return {r[1]:r for line in (feature/'model.idx').read_text().splitlines() if len(r:=line.split())>=3}


def field(data,idx,name):
    offset,count=map(int,idx[name][2:]);return np.frombuffer(data,dtype='<f4',count=count,offset=offset*4)


def conditioning(xyz,padded):
    # The native parser casts each source coordinate to float before subtracting the double-precision mean.
    x0=np.zeros((padded,3),dtype='<f4');x0[:len(xyz)]=xyz
    cond=np.zeros_like(x0);x=x0[:len(xyz)].astype(np.float64);cond[:len(xyz)]=x-x.mean(axis=0)
    return x0,cond


def run_featuriser(job,cif,out):
    with (out.parent/(out.name+'.log')).open('wb') as f:
        sp.run([str(NATIVE/'source/cpp/featurise/bioemu2-featurise'),str(out),f'--job={job}',f'--propagate-from={cif}',f'--ccd={HOME}/common/components.cif','--samples=1','--lag-ns=70','--propagation-steps=1','--mode=equilibrium'],stdout=f,stderr=sp.STDOUT,check=True,timeout=150)


def preflight_one(e):
    ident=e['input_id'];dst=D/'inputs'/ident;dst.mkdir(parents=True,exist_ok=False);begin=time.monotonic()
    try:
        import string
        chainseq={};msas={};pro=Path(e['job']);entries=json.loads(pro.read_text())[0]['sequences'];sequences=[];delete=str.maketrans('','',string.ascii_lowercase+'.')
        for row in entries:
            p=row['proteinChain'];seq=p['sequence'];ids=p['id'] if isinstance(p['id'],list) else [p['id']];assert len(ids)==p['count']
            raw=Path(p['unpairedMsaPath']).read_bytes();msa=raw.decode();aligned=[];current=[]
            for line in msa.splitlines():
                if line.startswith('>'):
                    if current:aligned.append(''.join(current));current=[]
                elif line.strip():current.append(line.strip())
            if current:aligned.append(''.join(current))
            assert aligned and aligned[0].translate(delete).replace('-','').upper()==seq and all(len(a.translate(delete))==len(seq) for a in aligned)
            for chain in ids:
                assert chain not in chainseq and len(chain)==1;chainseq[chain]=seq;msas[chain]={'path':p['unpairedMsaPath'],'sha256':hashlib.sha256(raw).hexdigest(),'rows':len(aligned)};sequences.append({'protein':{'id':chain,'sequence':seq,'unpairedMsa':msa,'pairedMsa':'','templates':[]}})
        assert sum(map(len,chainseq.values()))==e['tokens']
        job=dst/'job.json';atomic(job,{'name':ident,'modelSeeds':[e['poses'][0]['seed']],'sequences':sequences,'dialect':'alphafold3','version':2})
        by_archive=defaultdict(dict)
        for i,p in enumerate(e['poses']):assert p['member'] not in by_archive[p['archive']];by_archive[p['archive']][p['member']]=i
        assert len(by_archive)==15 and all(len(m)==30 for m in by_archive.values())
        expected_oxt={(c,len(seq),'OXT') for c,seq in chainseq.items()};source_hashes=set();archive_sha={};native=None;initial=None;mask_file=None;maxerr=0.;maxcerr=0.;proof={};n=0
        for ar,members in by_archive.items():
            archive=F/ar;archive_sha[ar]=sha(archive)
            for i,raw in archive_records(archive,members):
                p=e['poses'][i];digest=hashlib.sha256(raw).hexdigest();assert digest not in source_hashes;source_hashes.add(digest);p['source_sha256']=digest;p['archive_sha256']=archive_sha[ar]
                keys,names,xyz=parse_cif(raw);key_index={k:j for j,k in enumerate(keys)}
                if native is None:
                    first=dst/'first.cif';first.write_bytes(raw);native=dst/'base_features';run_featuriser(job,first,native);first.unlink();idx=read_idx(native);data=(native/'model.bin').read_bytes();top=json.loads((native/'confidence.template.json').read_text());atoms=top['atoms'];assert len(top['tokens'])==e['tokens'];native_keys=[(a[1],a[2],a[4]) for a in atoms];native_names=[a[3] for a in atoms];assert len(native_keys)==len(set(native_keys)) and [a[0] for a in atoms]==list(range(len(atoms)))
                    N=len(native_keys);padded=int(idx['meta/atoms'][2]);assert int(idx['meta/real_atoms'][2])==N;assert [float(idx[k][2]) for k in ('meta/dt','meta/is_dynamics_conditioned','meta/propagation_steps','meta/mode')]==[70000,1,1,1]
                    assert all(gemmi.find_tabulated_residue(a[3]).one_letter_code==chainseq[a[1]][a[2]-1] for a in atoms)
                    ca=np.asarray([j for j,k in enumerate(native_keys) if k[2]=='CA'],dtype=np.int32);assert len(ca)==e['tokens'];ca_by_key={native_keys[j][:2]:v for v,j in enumerate(ca)}
                    initial=np.lib.format.open_memmap(dst/'start_xyz_angstrom.npy',mode='w+',dtype=np.float32,shape=(450,N,3));mask_file=np.lib.format.open_memmap(dst/'pose_ca_mask.npy',mode='w+',dtype=np.bool_,shape=(450,len(ca)))
                    base_bytes=bytearray(data);proof['first_sample']=i
                assert set(keys)-set(native_keys)<=expected_oxt and set(native_keys)<=set(keys)
                order=[key_index[k] for k in native_keys];assert [names[j] for j in order]==native_names
                model_xyz=xyz[order];initial[i]=model_xyz;x0,cond=conditioning(model_xyz,padded);err=float(np.max(np.abs(x0[:N].astype(float)-model_xyz)));assert err<.0001;maxerr=max(err,maxerr)
                a,b=p['model_pair'];ai=np.asarray([j for j,k in enumerate(keys) if k[0]==a]);bi=np.asarray([j for j,k in enumerate(keys) if k[0]==b]);assert len(ai) and len(bi)
                near_a=cKDTree(xyz[bi]).query(xyz[ai],k=1)[0]<8;near_b=cKDTree(xyz[ai]).query(xyz[bi],k=1)[0]<8
                selected={ca_by_key[keys[j][:2]] for j in np.concatenate((ai[near_a],bi[near_b]))};mask_file[i]=False
                if selected:mask_file[i,list(selected)]=True
                p['mask_ca_count']=len(selected);p['mask_defined']=len(selected)>=3
                # CPU parity: native feature export on first and final indexed pose, exact immutable feature parity and fresh pose fields.
                if i in (proof['first_sample'],449):
                    if i==proof['first_sample']:ref_dir=native;ref_idx=idx;ref=data
                    else:
                        probe=dst/'last.cif';probe.write_bytes(raw);ref_dir=dst/'last_features';run_featuriser(job,probe,ref_dir);probe.unlink();ref_idx=read_idx(ref_dir);ref=(ref_dir/'model.bin').read_bytes()
                        assert idx==ref_idx and (ref_dir/'pdb.template').read_bytes()==(native/'pdb.template').read_bytes() and (ref_dir/'confidence.template.json').read_bytes()==(native/'confidence.template.json').read_bytes()
                    assert np.array_equal(x0.ravel(),field(ref,ref_idx,'x0'));ce=float(np.max(np.abs(cond.ravel()-field(ref,ref_idx,'coords_cond'))));assert ce<1e-5;maxcerr=max(maxcerr,ce)
                    patched=bytearray(base_bytes)
                    for key,arr in [('x0',x0),('coords_cond',cond)]:
                        offset,count=map(int,idx[key][2:]);assert arr.size==count;patched[offset*4:(offset+count)*4]=arr.tobytes()
                    # Clear just the conditioned coordinate fields, compare the entire invariant binary byte-for-byte.
                    reference=bytearray(ref)
                    for key in ('x0','coords_cond'):
                        offset,count=map(int,idx[key][2:]);patched[offset*4:(offset+count)*4]=bytes(count*4);reference[offset*4:(offset+count)*4]=bytes(count*4)
                    assert patched==reference
                    if i==449:shutil.rmtree(ref_dir)
                n+=1
        assert n==450 and len(source_hashes)==450;initial.flush();mask_file.flush();del initial,mask_file
        # Source shape/size bound is conservatively screened using the actual native buffers and allocator's adaptive chunks. No GPU preflight endpoints.
        t=e['tokens'];msa_rows=int(idx['meta/msa_rows'][2]);pair_gb=t*t*256*4/1e9;rough_min_gb=4+14*pair_gb+max(1.,padded*128*4*16*4/1e9)+3*msa_rows*t*64*4/1e9
        assert rough_min_gb<88,(t,rough_min_gb)
        e.update(job_sha256=sha(pro),staged_job_sha256=sha(job),local_msa=msas,chain_sequence_sha256={c:hashlib.sha256(s.encode()).hexdigest() for c,s in chainseq.items()},atoms=N,padded_atoms=padded,msa_rows=msa_rows,archive_sha256=archive_sha,base_feature_sha256={p.name:sha(p) for p in native.iterdir() if p.is_file()},source_coordinate_array_sha256=sha(dst/'start_xyz_angstrom.npy'),mask_array_sha256=sha(dst/'pose_ca_mask.npy'),ca_indices=ca.tolist(),mapping_max_abs_error_angstrom=maxerr,conditioning_native_probe_max_abs_error_angstrom=maxcerr,native_feature_proof=proof,conservative_memory_screen_gb=rough_min_gb,preflight_seconds=time.monotonic()-begin)
        atomic(dst/'verified.json',e);return e,None
    except Exception as exc:
        # Only these private candidate staging outputs are disposable; preserve original archive and job data.
        shutil.rmtree(dst);return None,{'input_id':ident,'group':e['merged_group'],'stratum':e['stratum'],'reason':f'{type(exc).__name__}: {str(exc)[:350]}'}


def main():
    D.mkdir(parents=True,exist_ok=True);(D/'inputs').mkdir(exist_ok=True)
    assert not (D/'manifest.json').exists();options,provenance=eligible_interfaces();rng=random.Random(SELECTION_SEED);remaining=dict(provenance['planned_strata']);used=set();done=[];failures=[];staged=choose(options,remaining.copy(),used,rng)
    while staged:
        # Some candidate inputs may be unusable. Freeze only after all 450 poses pass; replace in the identical stratum.
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures={pool.submit(preflight_one,e):e for e in staged};failed=[]
            for future in as_completed(futures):
                e=futures[future];verified,error=future.result()
                if error:
                    failures.append(error);failed.append(e);used.remove(e['merged_group']);options[e['stratum']][e['merged_group']]=[v for v in options[e['stratum']][e['merged_group']] if v['input_id']!=e['input_id']];print(f'EXCLUDED {error}',flush=True)
                else:done.append(verified);remaining[e['stratum']]-=1;print(f'Verified {len(done)}/50 {e["input_id"]} {e["tokens"]} tokens {e["stratum"]} in {verified["preflight_seconds"]:.1f}s',flush=True)
                atomic(D/'preflight-progress.json',{'complete':len(done),'failures':failures,'remaining':remaining})
        if not any(remaining.values()):break
        # Draw replacements from remaining feasible groups, preserving the stratum and prior verified picks.
        staged=choose(options,remaining.copy(),used,rng)
    assert len(done)==len({e['input_id'] for e in done})==len({e['merged_group'] for e in done})==50
    done.sort(key=lambda e:e['input_id']);
    for i,e in enumerate(done):
        e['cohort_index']=i
        for j,p in enumerate(e['poses']):p['rng_seed']=330000000+i*450+j
    assert len({p['rng_seed'] for e in done for p in e['poses']})==22500
    # Empirical warm rate model from #32; for lengths >1008, use conservative quadratic scaling beyond the largest measured size.
    def estimate(t):
        if t<=308:return .95
        if t<=590:return .95+(t-308)/(590-308)*.65
        if t<=1008:return 1.60+(t-590)/(1008-590)*1.15
        return 2.75*(t/1008)**2
    for e in done:e['estimated_seconds']=450*estimate(e['tokens'])+10
    # Longest estimated groups first, assign whole complexes to the lightest predicted rank.
    ranks={str(c):[] for c in (3,4,7)};loads={c:0. for c in ranks}
    for e in sorted(done,key=lambda e:(-e['estimated_seconds'],e['input_id'])):
        c=min(loads,key=lambda c:(loads[c],c));ranks[c].append(e['input_id']);loads[c]+=e['estimated_seconds']
    assert all(ranks.values())
    stage_bytes=sum(p.stat().st_size for p in (D/'inputs').rglob('*') if p.is_file());output_bytes=sum(e['atoms']*3*4*450 for e in done);quota=sp.check_output(['quota','-w'],text=True);print(quota,flush=True)
    # Linux quota reports blocks in KiB. Check available disk and the user's quota before authorizing handoff.
    quota_line=next(line.split() for line in quota.splitlines() if '/dev/' in line);used_kib=int(quota_line[1].rstrip('*'));limit_kib=int(quota_line[3]);headroom=(limit_kib-used_kib)*1024
    assert headroom>100e9+output_bytes*1.3+2e9,(headroom,output_bytes);assert shutil.disk_usage(D).free>headroom
    result={'selection':provenance,'exclusions':failures,'inputs':done,'ranks':ranks,'estimated_rank_seconds':loads,'estimated_wall_seconds':max(loads.values()),'staged_bytes':stage_bytes,'estimated_endpoint_array_bytes_uncompressed':output_bytes,'account_quota_headroom_bytes':headroom,'native_source_revision':'836606c4a6b3fd04d430ad81b2e0ac653c1dd1eb','native_binary_sha256':sha(NATIVE/'source/cf-bioemu2'),'native_patch_sha256':sha(NATIVE/'trunk-cache.patch'),'weights_sha256':sha(WEIGHTS/'bioemu2.int8.bin.zst'),'poses':22500,'rng_seed_rule':'330000000 + 450*cohort_index + pose_index'}
    atomic(D/'manifest.json',result);(D/'manifest.sha256').write_text(sha(D/'manifest.json')+'\n');print('FROZEN',len(done),'complexes',sha(D/'manifest.json'),loads,flush=True)

if __name__=='__main__':main()
