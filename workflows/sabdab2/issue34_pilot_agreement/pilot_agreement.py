"""Issue 34: frozen 50-complex, original-fold agreement comparison (CPU only)."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/bioemu2-native-pilot33'
BANK=F/'training_ready/pose-to-pose-dockq-15seeds'
OUT=D/'analysis/issue34-pilot-agreement'
GRID=[(s,k) for s in range(500000,500015) for k in range(30)]
KEYS=['input_id','instance','ref_chain1','ref_chain2','seed','sample']
BASE=['shipped_iptm','initial_contacts_5A','initial_interface_residues_10A','density']
MODELS={'iptm':[], 'ridge3':BASE[:3], 'ridge4':BASE, 'ridge4_all':BASE+['all_agreement'], 'ridge4_within':BASE+['within_seed_agreement'], 'ridge4_both':BASE+['all_agreement','within_seed_agreement']}
THRESHOLDS=(.23,.49,.80)
KS=(1,5,10)


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def agreement(matrix,undefined,seeds):
    matrix=np.asarray(matrix,dtype=np.float64);undefined=np.asarray(undefined,dtype=bool);n=len(seeds)
    assert matrix.shape==(n,n) and undefined.shape==(n,)
    valid=np.isfinite(matrix)&np.isfinite(matrix.T)&~undefined[:,None]&~undefined[None,:]
    np.fill_diagonal(valid,False)
    sim=(matrix+matrix.T)/2.0
    def reduce(mask):
        counts=mask.sum(axis=1);sums=np.where(mask,sim,0.0).sum(axis=1,dtype=np.float64);means=np.full(n,np.nan);np.divide(sums,counts,out=means,where=counts>0)
        assert np.all((means[np.isfinite(means)]>=0)&(means[np.isfinite(means)]<=1.000001))
        return means,counts
    all_mean,all_count=reduce(valid);within,within_count=reduce(valid&(seeds[:,None]==seeds[None,:]))
    assert (all_count<=449).all() and (within_count<=29).all() and (within_count<=all_count).all()
    return all_mean,all_count,within,within_count


def load_features():
    manifest=json.loads((D/'manifest.json').read_text());assert sha(D/'manifest.json')==(D/'manifest.sha256').read_text().strip()
    data=pd.read_csv(D/'analysis/displacement_metrics/pose_displacement_metrics.csv.gz',float_precision='round_trip');assert len(data)==22500 and len(manifest['inputs'])==50 and not data.duplicated(KEYS).any()
    index=json.loads((BANK/'plan_index.json').read_text());entry={e['input_id']:e for e in index['inputs'] if e['split']=='train'}
    features=[];audits=[]
    for g in manifest['inputs']:
        ident=g['input_id'];assert ident in entry;key=[g['instance'],*g['reference_pair']]
        rows=data[data.input_id==ident].sort_values(['seed','sample']);assert rows[KEYS[1:4]].drop_duplicates().values.tolist()==[key];assert list(zip(rows.seed,rows['sample']))==GRID
        assert [(p['seed'],p['sample']) for p in g['poses']]==GRID
        filename=BANK/'train'/f'{ident}.npz';assert filename.is_file()
        # Verify each cache input stamp against its previously published plan and the #33 archive checksums.
        with gzip.open(BANK/'plans'/f'{ident}.json.gz','rt') as f:plan=json.load(f)
        assert plan['source_hash']==entry[ident]['source_hash'];assert plan['split']=='train'
        assert [(p['seed'],p['sample']) for p in plan['poses']]==GRID
        assert [(p['archive'],p['member']) for p in plan['poses']]==[(p['archive'],p['member']) for p in g['poses']]
        with np.load(filename,allow_pickle=False) as z:
            assert str(z['source_hash'])==entry[ident]['source_hash'] and str(z['input_id'])==ident
            assert list(zip(z['seed_ids'],z['sample_ids']))==GRID
            selected=np.flatnonzero((z['interfaces']==np.asarray(key)).all(1));assert len(selected)==1;at=int(selected[0]);pairs=z['model_chain_pairs'][at]
            assert pairs.tolist()==[p['model_pair'] for p in g['poses']]==rows[['model_chain1','model_chain2']].values.tolist()
            assert np.allclose(z['native_dockq'][at],rows.native_dockq,rtol=0,atol=5e-8);assert np.allclose(z['shipped_iptm'][at],rows.shipped_iptm,rtol=0,atol=1e-12)
            assert json.loads(str(z['archive_sha256_json']))==g['archive_sha256']
            assert np.allclose(rows.native_dockq,[p['dockq'] for p in g['poses']],rtol=0,atol=1e-12) and np.allclose(rows.shipped_iptm,[p['iptm'] for p in g['poses']],rtol=0,atol=1e-12)
            raw=z['dockq'][at];flag=z['no_contact_reference'][at];assert np.isfinite(raw).all() and raw.min()>=0 and raw.max()<=1.000001;assert np.all(raw[flag]==0)
            all_mean,all_count,within,within_count=agreement(raw,flag,z['seed_ids'])
            rows=rows.assign(all_agreement=all_mean,all_valid_neighbors=all_count,within_seed_agreement=within,within_seed_valid_neighbors=within_count,cache_no_contact_reference=flag,
                density=rows.initial_contacts_5A/np.maximum(rows.initial_interface_residues_10A,1),matrix_source_hash=entry[ident]['source_hash'],merged_group=g['merged_group'])
            audit={'input_id':ident,'no_contact_references':int(flag.sum()),'all_no_valid_neighbors':int((all_count==0).sum()),'within_no_valid_neighbors':int((within_count==0).sum()),'valid_all_neighbors_min':int(all_count.min()),'valid_within_neighbors_min':int(within_count.min()),'file_sha256':sha(filename),'atom_policy':str(z['atom_policy'][at]),'equivalent_chain_mapping':sum(p['mapping_method']=='max_total_dockq' for p in g['poses'])}
            audits.append(audit);features.append(rows)
    df=pd.concat(features,ignore_index=True).sort_values(['cohort_index','seed','sample']).reset_index(drop=True);assert df.merged_group.nunique()==df.input_id.nunique()==50;assert len(df)==22500
    # Explicitly verify that the frozen #33 fold test-ID lists cover each input once; one group per pilot input.
    summary=json.loads((D/'analysis/summary.json').read_text());fold_ids={int(r['fold']):r['test_ids'] for r in summary['folds']};assert sorted(fold_ids)==list(range(5)) and all(len(v)==10 for v in fold_ids.values());assert len(set(sum(fold_ids.values(),[])))==50 and set(sum(fold_ids.values(),[]))==set(df.input_id);fold={ident:f for f,ids in fold_ids.items() for ident in ids};df['fold']=df.input_id.map(fold)
    return df,audits,fold_ids


def percentile(v):
    values=np.asarray(v,dtype=np.float64);valid=np.isfinite(values);out=np.full(len(values),.5)
    n=int(valid.sum())
    if n>1:out[valid]=(rankdata(values[valid],method='average')-1)/(n-1)
    return out


def fit_and_pick(df,scope):
    data=df.copy().reset_index(drop=True)
    # Rankings are recalculated separately inside every retained interface pool.
    columns=list(dict.fromkeys(BASE+['all_agreement','within_seed_agreement','native_dockq']))
    for c in columns:data['rank_'+c]=data.groupby('input_id',sort=False)[c].transform(percentile)
    data['weight']=1/data.groupby('input_id').input_id.transform('size')
    assert np.allclose(data.groupby('input_id').weight.sum(),1)
    for name,cols in MODELS.items():
        if name=='iptm':data['score_'+name]=data.shipped_iptm;continue
        data['score_'+name]=np.nan
        for fold in range(5):
            test=data.fold==fold;train=~test;assert data.loc[test,'input_id'].nunique()==10 and data.loc[train,'input_id'].nunique()==40
            X=['rank_'+c for c in cols];w=data.loc[train,'weight'].to_numpy();w=w/w.mean()
            ridge=Ridge(alpha=10,fit_intercept=True);ridge.fit(data.loc[train,X],data.loc[train,'rank_native_dockq'],sample_weight=w);data.loc[test,'score_'+name]=ridge.predict(data.loc[test,X])
        assert data['score_'+name].notna().all()
    picks=[]
    for ident,g in data.groupby('input_id',sort=True):
        assert len(g)>=10
        for name in MODELS:
            ranking=g.sort_values(['score_'+name,'shipped_iptm','seed','sample'],ascending=[False,False,True,True],kind='stable')
            row={'scope':scope,'input_id':ident,'stratum':g.stratum.iloc[0],'merged_group':g.merged_group.iloc[0],'fold':int(g.fold.iloc[0]),'method':name,'candidate_count':len(g),'selected_seed':int(ranking.iloc[0].seed),'selected_sample':int(ranking.iloc[0]['sample']),'selected_iptm':float(ranking.iloc[0].shipped_iptm),'selected_score':float(ranking.iloc[0]['score_'+name])}
            for k in KS:
                best=float(ranking.native_dockq.iloc[:k].max());row[f'best_dockq_{k}']=best
                for t in THRESHOLDS:row[f'success_{t:.2f}_{k}']=int(best>=t)
            picks.append(row)
    return pd.DataFrame(picks)


def summarize(picks):
    rows=[];deltas=[];rng=np.random.default_rng(20261219)
    for scope,p in picks.groupby('scope',sort=False):
        for name,g in p.groupby('method',sort=False):
            assert len(g)==50 and g.input_id.nunique()==50
            row={'scope':scope,'method':name,'inputs':len(g)}
            for k in KS:
                row[f'mean_best_dockq_{k}']=g[f'best_dockq_{k}'].mean()
                for t in THRESHOLDS:row[f'count_success_{t:.2f}_{k}']=g[f'success_{t:.2f}_{k}'].sum()
            rows.append(row)
        pairs=[('ridge3','iptm'),('ridge4','iptm'),('ridge4','ridge3'),('ridge4_all','ridge4'),('ridge4_within','ridge4'),('ridge4_both','ridge4'),('ridge4_both','ridge4_all')]
        by={n:g.set_index('input_id').sort_index() for n,g in p.groupby('method')}
        for a,b in pairs:
            v=by[a];w=by[b];assert v.index.equals(w.index) and v.merged_group.equals(w.merged_group)
            for s in ['all','acceptable','incorrect']:
                ids=v.index if s=='all' else v.index[v.stratum==s];assert len(set(v.loc[ids,'merged_group']))==len(ids)
                boot=rng.integers(len(ids),size=(10000,len(ids)))
                for k in KS:
                    for field in [f'best_dockq_{k}']+[f'success_{t:.2f}_{k}' for t in THRESHOLDS]:
                        dif=(v.loc[ids,field]-w.loc[ids,field]).to_numpy(float);ci=np.quantile(dif[boot].mean(axis=1),[.025,.975]);rec=dict(scope=scope,method=a,baseline=b,stratum=s,k=k,metric=field,paired_mean=float(dif.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),n=len(ids))
                        if field.startswith('success'):
                            rec.update(rescues=int((dif>0).sum()),losses=int((dif<0).sum()))
                        deltas.append(rec)
    return pd.DataFrame(rows),pd.DataFrame(deltas)


def main():
    start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True);df,audits,folds=load_features();common=df.dropna(subset=['irmsd_A','lrmsd_antibody_A','fnat','dockq_similarity']);assert len(common)==21630
    # Synthetic diagonal/undefined-direction test, including a singleton no-neighbor pose.
    m=np.arange(16,dtype=float).reshape(4,4)/16;am,ac,wm,wc=agreement(m,np.array([False,True,False,False]),np.array([0,0,1,1]));assert ac.tolist()==[2,0,2,2] and wc.tolist()==[0,0,1,1] and np.isnan(am[1]) and np.isnan(wm[0]) and np.isclose(wm[2],(m[2,3]+m[3,2])/2)
    assert np.allclose(percentile([1,1,3,np.nan]),[.25,.25,1,.5])
    df['in_common_pool']=df.index.isin(common.index)
    cols=KEYS+['model_chain1','model_chain2','stratum','merged_group','fold','shipped_iptm','native_dockq','initial_contacts_5A','initial_interface_residues_10A','density','all_agreement','all_valid_neighbors','within_seed_agreement','within_seed_valid_neighbors','cache_no_contact_reference','matrix_source_hash','in_common_pool']
    df[cols].to_csv(OUT/'pilot_features.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    picks=pd.concat([fit_and_pick(common,'common_21630'),fit_and_pick(df,'all_22500')],ignore_index=True);summary,deltas=summarize(picks)
    base=summary[summary.scope=='common_21630'].set_index('method');assert base.loc['iptm','count_success_0.23_1']==25 and abs(base.loc['iptm','mean_best_dockq_1']-.41078)<1e-10
    assert base.loc['ridge3','count_success_0.23_1']==26,base.loc['ridge3'].to_dict()
    assert base.loc['ridge4','count_success_0.23_1']==29 and abs(base.loc['ridge4','mean_best_dockq_1']-.43984)<1e-5,base.loc['ridge4'].to_dict()
    picks.to_csv(OUT/'per_complex_picks.csv',index=False);summary.to_csv(OUT/'summary.csv',index=False);deltas.to_csv(OUT/'paired_changes.csv',index=False)
    info={'manifest_sha256':sha(D/'manifest.json'),'matrix_bank_snapshot_sha256':sha(BANK/'snapshot.json'),'folds_source_sha256':sha(D/'analysis/summary.json'),'fold_test_ids':folds,'audits':audits,'coverage':{'inputs':50,'poses':len(df),'common_poses':len(common),'no_contact_references':sum(a['no_contact_references'] for a in audits),'all_no_valid_neighbors':sum(a['all_no_valid_neighbors'] for a in audits),'within_no_valid_neighbors':sum(a['within_no_valid_neighbors'] for a in audits),'all_missing_common':int(common.all_agreement.isna().sum()),'within_missing_common':int(common.within_seed_agreement.isna().sum()),'equivalent_copy_mapping_rows':sum(a['equivalent_chain_mapping'] for a in audits)},'elapsed_seconds':time.monotonic()-start}
    (OUT/'audit.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info['coverage'],indent=2));print(summary[['scope','method','mean_best_dockq_1','count_success_0.23_1','count_success_0.23_5','count_success_0.23_10','mean_best_dockq_5','mean_best_dockq_10']].to_string(index=False));print(deltas[(deltas.scope=='common_21630')&(deltas.stratum=='all')&(deltas.k==1)&deltas.metric.isin(['best_dockq_1','success_0.23_1'])].to_string(index=False))

if __name__=='__main__':main()
