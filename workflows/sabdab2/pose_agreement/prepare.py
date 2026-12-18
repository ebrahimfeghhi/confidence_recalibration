"""Freeze complete current Train/Val score bundles and build compact agreement plans."""
import argparse,csv,gzip,hashlib,json,os
from collections import Counter,defaultdict
from pathlib import Path
import pandas as pd


def atomic_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def prepare(fold,output,refresh=False,max_seeds=15):
    source=fold/'train_pose15/sabdab2_train_val_master.csv';inventory=fold/'train_pose15/inventory_train_val.json'
    inv=json.loads(inventory.read_text());meta_path=output/'snapshot.json';snapshot=output/'scores_snapshot.csv.gz'
    if refresh or not snapshot.exists():
        tmp=snapshot.with_suffix('.part');h=hashlib.sha256();counts=Counter()
        with source.open('rb') as f,tmp.open('wb') as raw:
            before=os.fstat(f.fileno());head=f.readline();h.update(head)
            with gzip.GzipFile(filename='',fileobj=raw,mode='wb',compresslevel=1,mtime=0) as dest:
                dest.write(head)
                for line in f:
                    fields=line.split(b',',4);split=fields[0]
                    if split not in (b'train',b'val'):raise ValueError('Unexpected split in source')
                    if not 500000<=int(fields[3])<500000+max_seeds:continue
                    counts[split.decode()]+=1;h.update(line);dest.write(line)
            after=os.fstat(f.fileno());assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
        tmp.replace(snapshot);atomic_json(meta_path,{'source':'train_pose15/sabdab2_train_val_master.csv','source_sha256':h.hexdigest(),'source_mtime_ns':before.st_mtime_ns,'max_seeds':max_seeds,'rows':dict(counts),'inventory_sha256':hashlib.sha256(inventory.read_bytes()).hexdigest()})
    meta=json.loads(meta_path.read_text());assert meta.get('max_seeds',15)==max_seeds;assert hashlib.sha256(inventory.read_bytes()).hexdigest()==meta['inventory_sha256']
    with gzip.open(snapshot,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['source_sha256']
    df=pd.read_csv(snapshot,keep_default_na=False,dtype={k:str for k in ('ref_chain1','ref_chain2','model_chain1','model_chain2','dockq','iptm','mapping_method')})
    assert set(df.split)=={'train','val'} and set(df.input_id)==set(inv['inputs'])
    inventory_out=[];stats=defaultdict(Counter)
    for i,(ident,rows) in enumerate(df.groupby('input_id',sort=True),1):
        split=inv['split_by_input'][ident];assert set(rows.split)=={split};plan=inv['inputs'][ident]
        seed_ids=sorted(set(map(int,rows.seed)));grid={(s,p) for s in seed_ids for p in range(30)}
        assert seed_ids==list(range(500000,500000+len(seed_ids)))
        if split=='train':assert len(seed_ids)==max_seeds
        assert set(zip(rows.seed,rows.sample_id))==grid
        expected={(instance,*sorted(pair)):tuple(sorted(pair)) in {tuple(sorted(x)) for x in inv['native'][instance]} for instance in plan['instances'] for pair in inv['chains'][instance]}
        poses={};by_iface=defaultdict(dict);seen=defaultdict(set);maps=defaultdict(dict);reverse=defaultdict(dict)
        for r in rows.itertuples(index=False):
            key=(r.instance,r.ref_chain1,r.ref_chain2);ps=(int(r.seed),int(r.sample_id));assert key in expected and ps not in seen[key];seen[key].add(ps)
            identity=(r.pose_archive,r.pose_member);assert all(identity) and poses.setdefault(ps,identity)==identity
            if expected[key]:
                assert r.status=='scored' and 0<=float(r.dockq)<=1 and 0<=float(r.iptm)<=1
                if plan['equivalent_chains']:assert r.mapping_method=='max_total_dockq'
                pair=(r.model_chain1,r.model_chain2);assert pair[0]!=pair[1] and all(pair)
                mapping=maps[r.instance,*ps];rev=reverse[r.instance,*ps]
                for ref,m in zip(key[1:],pair):
                    assert m in plan['allowed_chains'][r.instance][ref] and mapping.setdefault(ref,m)==m and rev.setdefault(m,ref)==ref
                by_iface[key][ps]=(pair,float(r.dockq),float(r.iptm))
            else:assert r.status=='no_native_contact' and not any((r.dockq,r.iptm,r.model_chain1,r.model_chain2))
        assert set(seen)==set(expected) and all(v==grid for v in seen.values()) and len(poses)==len(grid)
        pose_order=sorted(grid);pose_records=[{'seed':s,'sample':p,'archive':poses[s,p][0],'member':poses[s,p][1]} for s,p in pose_order]
        for archive in {x['archive'] for x in pose_records}:assert (fold/archive).is_file(),archive
        iface_records=[{'key':list(k),'model_pairs':[by_iface[k][ps][0] for ps in pose_order],
                        'native_dockq':[by_iface[k][ps][1] for ps in pose_order],'shipped_iptm':[by_iface[k][ps][2] for ps in pose_order]} for k in sorted(by_iface)]
        assert len(iface_records)==sum(expected.values())
        # Conservative workspace admission based on estimated maximum chain-pair contact grid.
        job=json.loads(Path(plan['job']).read_text())[0];lengths={}
        for entry in job['sequences']:
            r=entry['proteinChain'];ids=r['id'];ids=[ids] if isinstance(ids,str) else ids
            for c in ids:lengths[c]=len(r['sequence'])
        product=max((lengths[a]*lengths[b] for x in iface_records for a,b in x['model_pairs']),default=1)
        estimate=650_000_000+len(grid)*product*12+2*product*100*4*2
        doc={'input_id':ident,'split':split,'tokens':plan['tokens'],'poses':pose_records,'interfaces':iface_records,'estimated_peak_bytes':estimate}
        signature=hashlib.sha256(json.dumps(doc,sort_keys=True,separators=(',',':')).encode()).hexdigest();doc['source_hash']=signature
        path=output/'plans'/f'{ident}.json.gz';tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=1) as g:g.write(json.dumps(doc,separators=(',',':')).encode())
        tmp.replace(path)
        inventory_out.append({'input_id':ident,'split':split,'tokens':plan['tokens'],'poses':len(grid),'interfaces':len(iface_records),'estimated_peak_bytes':estimate,'source_hash':signature})
        stats[split]['inputs']+=1;stats[split]['poses']+=len(grid);stats[split]['interfaces']+=len(iface_records);stats[split]['directional_pairs']+=len(iface_records)*len(grid)*(len(grid)-1);stats[split][f'inputs_with_{len(grid)}_poses']+=1
        if i%500==0:print(f'Prepared {i}/{len(inv["inputs"])} plans',flush=True)
    atomic_json(output/'plan_index.json',{'snapshot':meta,'coverage':stats,'inputs':inventory_out})
    print(json.dumps(stats,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',type=Path);p.add_argument('output',type=Path);p.add_argument('--refresh',action='store_true');p.add_argument('--max-seeds',type=int,default=15);a=p.parse_args();prepare(a.fold,a.output,a.refresh,a.max_seeds)
