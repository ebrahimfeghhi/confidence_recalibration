"""Exact-pair BioEmu2 structural similarity and within-complex partial Spearman."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

F = Path.home() / 'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D = F / 'training_ready/bioemu2-native-pilot33'
OUT = D / 'analysis/displacement_metrics'
BB = ('N', 'CA', 'C', 'O')
METRICS = {'irmsd_A': -1, 'lrmsd_antibody_A': -1, 'fnat': 1, 'dockq_similarity': 1}
SENSITIVITY = {'irmsd_ca8_A': -1, 'lrmsd_standard_A': -1, 'dockq_antigen_receptor': 1}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fit(mobile, reference):
    """Return proper rotation and translation mapping mobile onto reference."""
    mobile = np.asarray(mobile, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    assert mobile.shape == reference.shape and mobile.ndim == 2 and mobile.shape[1] == 3 and len(mobile) >= 3
    a, b = mobile.mean(axis=0), reference.mean(axis=0)
    u, _, vt = np.linalg.svd((mobile - a).T @ (reference - b))
    s = np.eye(3); s[2, 2] = np.linalg.det(u @ vt)
    rot = u @ s @ vt
    return rot, b - a @ rot


def rmsd(a, b):
    return float(np.sqrt(np.mean(np.sum((a - b)**2, axis=-1))))


def contact_distances(x, y, radius):
    """Sparse pairs of atoms, with strict cutoff as in DockQ."""
    arr = cKDTree(x).sparse_distance_matrix(cKDTree(y), radius, output_type='ndarray')
    return arr[arr['v'] < radius]


def layout(atoms):
    by_chain = {}
    for chain in sorted({a[1] for a in atoms}):
        group = [a for a in atoms if a[1] == chain]
        assert all(a[5] not in ('H', 'D') for a in group)
        lookup = {(a[2], a[4]): a[0] for a in group}
        residues = sorted({a[2] for a in group}); assert residues == list(range(1, len(residues)+1))
        assert len(lookup) == len(group)
        by_chain[chain] = {'atom': np.asarray([a[0] for a in group]), 'res': np.asarray([a[2]-1 for a in group]),
                           'bb': np.asarray([[lookup[r, a] for a in BB] for r in residues]), 'nres': len(residues)}
    return by_chain


def metric_pair(start, end, chain1, chain2, antibody_index):
    c = [chain1, chain2]
    x = np.asarray(start, dtype=np.float64); y = np.asarray(end, dtype=np.float64)
    h = [x[k['atom']] for k in c]; z = [y[k['atom']] for k in c]
    ref10 = contact_distances(h[0], h[1], 10.0)
    ref5 = ref10[ref10['v'] < 5.0]
    n2 = c[1]['nres']
    def residue_pairs(a):
        return np.unique(c[0]['res'][a['i']] * n2 + c[1]['res'][a['j']])
    original = residue_pairs(ref5)
    if len(original):
        kept = np.intersect1d(original, residue_pairs(contact_distances(z[0], z[1], 5.0)), assume_unique=True)
        fnat = len(kept) / len(original)
    else:
        kept = []; fnat = None
    interface = [np.unique(c[0]['res'][ref10['i']]), np.unique(c[1]['res'][ref10['j']])]
    bb = [k['bb'].ravel() for k in c]
    ir = None
    if len(ref10):
        ibb = np.concatenate([k['bb'][ir].ravel() for k, ir in zip(c, interface)])
        r, t = fit(y[ibb], x[ibb]); ir = rmsd(y[ibb] @ r + t, x[ibb])
    def lr_for(receptor):
        ligand = 1-receptor; r, t = fit(y[bb[receptor]], x[bb[receptor]])
        return rmsd(y[bb[ligand]] @ r + t, x[bb[ligand]])
    antigen = 1-antibody_index
    standard_receptor = 0 if c[0]['nres'] > c[1]['nres'] else 1
    lr_ab = lr_for(antigen)
    lr_standard = lr_ab if antigen == standard_receptor else lr_for(standard_receptor)
    def dq(lr):
        return None if fnat is None else (fnat + 1/(1+(ir/1.5)**2) + 1/(1+(lr/8.5)**2))/3
    return {'irmsd_A': ir, 'lrmsd_antibody_A': lr_ab, 'lrmsd_standard_A': lr_standard,
            'fnat': fnat, 'dockq_similarity': dq(lr_standard), 'dockq_antigen_receptor': dq(lr_ab),
            'initial_contacts_5A': len(original), 'retained_contacts_5A': len(kept),
            'initial_interface_residues_10A': len(interface[0])+len(interface[1]),
            'standard_receptor_is_antigen': standard_receptor == antigen}


def score_group(group):
    ident = group['input_id']; src = D/'inputs'/ident; dest = D/'endpoints'/ident
    atoms = json.loads((src/'base_features/confidence.template.json').read_text())['atoms']
    assert [a[0] for a in atoms] == list(range(group['atoms']))
    chains = layout(atoms)
    roles = {(r['instance'], r['reference_label_chain']): r['role'] for r in csv.DictReader((F/'msa_only_jobs/chain_roles.csv').open())}
    role = [roles[group['instance'], c] for c in group['reference_pair']]
    assert role.count('antigen') == 1 and set(role)-{'antigen'} <= {'heavy', 'light'}
    ab = 1-role.index('antigen')
    assert sha(src/'start_xyz_angstrom.npy') == group['source_coordinate_array_sha256']
    assert sha(src/'pose_ca_mask.npy') == group['mask_array_sha256']
    starts = np.load(src/'start_xyz_angstrom.npy', mmap_mode='r'); assert starts.shape == (450, group['atoms'], 3)
    geometry = json.loads((D/'analysis/geometry'/f'{ident}.json').read_text())['rows']
    assert len(geometry) == 450
    rows = []
    for i, (p, old) in enumerate(zip(group['poses'], geometry, strict=True)):
        name = f's{p["seed"]}-p{p["sample"]:02d}'
        record = json.loads((dest/f'{name}.json').read_text()); coords = dest/f'{name}.npy'
        assert record['status'] == 'complete' and record['source_sha256'] == p['source_sha256'] and record['coordinates_sha256'] == sha(coords)
        assert old['seed'] == p['seed'] and old['sample'] == p['sample'] and old['model_pair'] == p['model_pair']
        end = np.load(coords, allow_pickle=False); assert end.shape == starts[i].shape and np.isfinite(end).all()
        a,b = p['model_pair']; assert a != b
        metrics = metric_pair(starts[i], end, chains[a], chains[b], ab)
        rows.append({'input_id': ident, 'cohort_index': group['cohort_index'], 'stratum': group['stratum'], 'instance': group['instance'],
                     'ref_chain1': group['reference_pair'][0], 'ref_chain2': group['reference_pair'][1],
                     'model_chain1': a, 'model_chain2': b, 'model_antibody_chain': (a,b)[ab], 'model_antigen_chain': (a,b)[1-ab],
                     'seed': p['seed'], 'sample': p['sample'], 'native_dockq': p['dockq'], 'shipped_iptm': p['iptm'],
                     'irmsd_ca8_A': old['final_interface_displacement_angstrom'], 'physicality_valid': old['geometry_valid'], **metrics})
    return rows


def partial_spearman(x, y, z):
    if len(x) < 4: return None, None
    rx, ry, rz = (rankdata(v, method='average') for v in (x,y,z))
    if min(np.ptp(rx), np.ptp(ry), np.ptp(rz)) == 0:
        return None, None
    raw = float(np.corrcoef(rx, ry)[0,1])
    design = np.column_stack((np.ones(len(rz)), rz))
    ex = rx - design @ np.linalg.lstsq(design, rx, rcond=None)[0]
    ey = ry - design @ np.linalg.lstsq(design, ry, rcond=None)[0]
    if np.linalg.norm(ex) < 1e-8 or np.linalg.norm(ey) < 1e-8: return raw, None
    return raw, float(np.corrcoef(ex, ey)[0,1])


def within_complex(df):
    rows=[]
    for (ident, stratum), group in df.groupby(['input_id','stratum'], sort=True):
        common=group.dropna(subset=list(METRICS));
        for metric, sign in {**METRICS, **SENSITIVITY}.items():
            for scope, data in [('available', group.dropna(subset=[metric])), ('common_four', common.dropna(subset=[metric]))]:
                raw, partial=partial_spearman(data[metric], data.native_dockq, data.shipped_iptm)
                rows.append(dict(input_id=ident,stratum=stratum,metric=metric,scope=scope,n=len(data),undefined=450-len(data),raw_spearman=raw,partial_spearman=partial,
                                 stability_partial=sign*partial if partial is not None else None, stability_raw=sign*raw if raw is not None else None))
    return pd.DataFrame(rows)


def summarize(per):
    rng=np.random.default_rng(20261219); rows=[]
    for stratum in ('all','acceptable','incorrect'):
        source=per if stratum=='all' else per[per.stratum==stratum]
        for (metric,scope), g in source.groupby(['metric','scope'],sort=False):
            values=g.stability_partial.dropna().to_numpy(dtype=float);raw=g.stability_raw.dropna().to_numpy(dtype=float)
            ci=np.quantile(values[rng.integers(len(values),size=(10000,len(values)))].mean(1),[.025,.975]) if len(values) else [np.nan,np.nan]
            rows.append(dict(stratum=stratum,metric=metric,scope=scope,complexes=len(g),defined_complexes=len(values),poses=int(g.n.sum()),undefined_poses=int(g.undefined.sum()),raw_mean=float(raw.mean()) if len(raw) else None,
                partial_mean=float(values.mean()) if len(values) else None,partial_median=float(np.median(values)) if len(values) else None,
                partial_q25=float(np.quantile(values,.25)) if len(values) else None,partial_q75=float(np.quantile(values,.75)) if len(values) else None,positive_complexes=int((values>0).sum()),ci_low=float(ci[0]),ci_high=float(ci[1])))
    return pd.DataFrame(rows)


def plot(per,summary):
    labels={'irmsd_A':'− iRMSD','lrmsd_antibody_A':'− LRMSD','fnat':'Fnat','dockq_similarity':'DockQ'}
    fig,ax=plt.subplots(figsize=(9.0,4.9),layout='constrained'); rng=np.random.default_rng(77)
    for i,(metric,label) in enumerate(labels.items()):
        data=per[(per.metric==metric)&(per.scope=='common_four')]
        for j,(s,c) in enumerate([('acceptable','#287F91'),('incorrect','#CC7A47')]):
            d=data[data.stratum==s].stability_partial.dropna(); center=i+(-.15 if j==0 else .15)
            ax.scatter(center+rng.uniform(-.09,.09,len(d)),d,s=24,alpha=.68,color=c,edgecolor='none',label=f'{s.capitalize()} iPTM winner' if i==0 else None)
            if len(d): ax.plot([center-.10,center+.10],[d.mean(),d.mean()],color=c,lw=3)
    ax.axhline(0,color='#999999',lw=1);ax.set(xticks=list(range(4)),xticklabels=list(labels.values()),ylabel='Partial Spearman with native DockQ\n(controlling for shipped iPTM)');ax.set_title('BioEmu2 structural stability after controlling for iPTM',loc='left',fontsize=14,fontweight='bold');ax.legend(frameon=False,ncols=2,loc='upper center',bbox_to_anchor=(.5,-.12));ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'partial_spearman.png',dpi=180);fig.savefig(OUT/'partial_spearman.pdf');plt.close(fig)


def guard(previous):
    cg=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice');now=time.monotonic();ram=int((cg/'memory.current').read_text());avail=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'));cpu=int((cg/'cpu.stat').read_text().splitlines()[0].split()[1]);cores=(cpu-previous[1])/1e6/(now-previous[0]) if previous else 0
    if not(ram<190e9 and avail>120e9 and cores<64):raise RuntimeError(f'Account guard {ram/1e9:.1f} GB RAM, {avail/1e9:.1f} GB host available, {cores:.1f} cores')
    with (OUT/'resource.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'account_ram_bytes':ram,'host_available_bytes':avail,'account_cores':cores})+'\n')
    return now,cpu


def main():
    OUT.mkdir(parents=True,exist_ok=True); manifest=json.loads((D/'manifest.json').read_text());assert sha(D/'manifest.json')==(D/'manifest.sha256').read_text().strip()
    assert json.loads((D/'execution_summary.json').read_text())['completed']==22500
    results=[];previous=None;begin=time.monotonic()
    with ProcessPoolExecutor(max_workers=12) as executor:
        active={executor.submit(score_group,g):g['input_id'] for g in manifest['inputs']}
        try:
            while active:
                previous=guard(previous);done,_=wait(active,timeout=3,return_when=FIRST_COMPLETED)
                for future in done:
                    ident=active.pop(future);r=future.result();results.extend(r);print(f'{len(results)//450}/50 {ident}',flush=True)
        except BaseException:
            for process in executor._processes.values():process.terminate()
            raise
    df=pd.DataFrame(results).sort_values(['cohort_index','seed','sample']);assert len(df)==22500 and not df.duplicated(['input_id','seed','sample']).any();assert df.groupby('input_id').size().eq(450).all()
    for metric in ('fnat','dockq_similarity','dockq_antigen_receptor'): assert df[metric].dropna().between(0,1).all()
    df.to_csv(OUT/'pose_displacement_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0});per=within_complex(df);per.to_csv(OUT/'partial_spearman_by_complex.csv',index=False);s=summarize(per);s.to_csv(OUT/'partial_spearman_summary.csv',index=False);plot(per,s)
    info={'source_manifest_sha256':sha(D/'manifest.json'),'poses':len(df),'complexes':50,'geometry_flagged_retained':int((~df.physicality_valid).sum()),'undefined':{k:int(df[k].isna().sum()) for k in {**METRICS,**SENSITIVITY}},'common_four_defined':int(df.dropna(subset=list(METRICS)).shape[0]),'standard_receptor_is_antigen_inputs':int(df.groupby('input_id').standard_receptor_is_antigen.first().sum()),'elapsed_seconds':time.monotonic()-begin}
    (OUT/'coverage.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info,indent=2),flush=True);print(s[(s.scope=='common_four')&s.metric.isin(METRICS)].to_string(index=False),flush=True)

if __name__=='__main__':main()
