"""Compare matched-array metrics with installed DockQ v2 on real saved endpoints."""
import csv
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from displacement_metrics import D,F,OUT,layout,metric_pair


def write_pdb(path, atoms, xyz, pair):
    with path.open('w') as f:
        serial=0
        for a in atoms:
            if a[1] not in pair:continue
            serial+=1;x,y,z=xyz[a[0]]
            name=a[4] if len(a[4])==4 else f' {a[4]:<3}'
            f.write(f'ATOM  {serial:5d} {name:4s} {a[3]:3s} {a[1]:1s}{a[2]:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {a[5]:>2s}\n')
        f.write('END\n')


def main():
    m=json.loads((D/'manifest.json').read_text());groups={g['input_id']:g for g in m['inputs']};rows=pd.read_csv(OUT/'pose_displacement_metrics.csv.gz');chosen=[]
    for flag in (True,False):
        valid=rows[(rows.standard_receptor_is_antigen==flag)&rows.dockq_similarity.notna()];ids=sorted(valid.input_id.unique(),key=lambda x:groups[x]['tokens']);
        for id in [ids[0],ids[len(ids)//2],ids[-1]]:
            part=valid[valid.input_id==id];chosen.extend([part.iloc[0],part.iloc[len(part)//2]])
    chosen.extend([rows[rows.initial_contacts_5A.eq(0)].iloc[0],rows[rows.initial_interface_residues_10A.eq(0)].iloc[0]])
    results=[];official=Path.home()/'esm/.dockq_venv/bin/python'
    code='''import json,sys\nimport importlib\nfrom DockQ.DockQ import load_PDB,run_on_all_native_interfaces\nfrom DockQ.operations_nocy import residue_distances,get_fnat_stats\nmodule=importlib.import_module('DockQ.DockQ')\nmodule.residue_distances=residue_distances\nmodule.get_fnat_stats=get_fnat_stats\nfrom importlib.metadata import version\na,b=sys.argv[3:5]\nref=load_PDB(sys.argv[1]);model=load_PDB(sys.argv[2]);v,_=run_on_all_native_interfaces(model,ref,chain_map={a:a,b:b},no_align=True)\nprint(json.dumps({'package_version':version('DockQ'),'result':next(iter(v.values())) if v else None},default=lambda x:x.item()))'''
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        root=Path(tmp)
        for k,row in enumerate(chosen):
            g=groups[row.input_id];src=D/'inputs'/g['input_id'];atoms=json.loads((src/'base_features/confidence.template.json').read_text())['atoms'];cs=layout(atoms);i=next(i for i,p in enumerate(g['poses']) if p['seed']==row.seed and p['sample']==row['sample']);s=np.load(src/'start_xyz_angstrom.npy',mmap_mode='r')[i];name=f's{int(row.seed)}-p{int(row["sample"]):02d}';e=np.load(D/'endpoints'/g['input_id']/f'{name}.npy');pair=(row.model_chain1,row.model_chain2);ab=pair.index(row.model_antibody_chain)
            ref=root/f'{k}_start.pdb';end=root/f'{k}_endpoint.pdb';write_pdb(ref,atoms,s,pair);write_pdb(end,atoms,e,pair)
            # Compare both implementations on identical PDB-precision coordinates.
            a=metric_pair(np.round(s.astype(np.float64),3),np.round(e.astype(np.float64),3),cs[pair[0]],cs[pair[1]],ab)
            v=json.loads(subprocess.check_output([str(official),'-c',code,str(ref),str(end),*pair],text=True));b=v['result']
            if b is None:
                assert a['dockq_similarity'] is None and a['fnat'] is None
                diff=None
            else:
                diff={'iRMSD':abs(a['irmsd_A']-b['iRMSD']),'LRMSD':abs(a['lrmsd_standard_A']-b['LRMSD']),'Fnat':abs(a['fnat']-b['fnat']),'DockQ':abs(a['dockq_similarity']-b['DockQ'])}
                assert a['initial_contacts_5A']==b['nat_total'] and a['retained_contacts_5A']==b['nat_correct'],(g['input_id'],name,a,b)
                assert diff['iRMSD']<.001 and diff['LRMSD']<.001 and diff['Fnat']<1e-8 and diff['DockQ']<.0001,diff
            results.append({'input_id':g['input_id'],'tokens':g['tokens'],'seed':int(row.seed),'sample':int(row['sample']),'pair':pair,'version':v['package_version'],'distance_backend':'exhaustive operations_nocy','undefined':b is None,'absolute_differences':diff})
            print(k+1, g['input_id'],name,diff,flush=True)
    (OUT/'dockq_validation.json').write_text(json.dumps({'validated':len(results),'distance_backend':'DockQ exhaustive operations_nocy','cython_discrepancy':{'input_id':'msa_ca1d560c6eafae7555d5d16e','seed':500007,'sample':13,'exact_initial_contacts':29,'cython_initial_contacts':26,'exact_10A_residue_pairs':249,'cython_10A_residue_pairs':224,'cause':'installed Cython residue_distances early-exits a residue pair when a tested squared distance exceeds 1000 Angstrom^2, missing other close atom pairs in malformed residues; exhaustive NumPy and KD-tree use the actual minimum'},'cases':results},indent=2)+'\n')

if __name__=='__main__':main()
