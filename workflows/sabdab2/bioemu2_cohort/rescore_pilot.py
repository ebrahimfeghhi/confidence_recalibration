"""CPU-only independent first-replica measurement of the saved issue #24 pilot."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from verify_cohort import read_coordinates,mask
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'bioemu2_pilot'))
from verify_cpu import local_only,topology_keys
from metrics import fitted_rmsd,summarize_replicas

HERE=Path(__file__).resolve().parent
PILOT=HERE.parent/'bioemu2_pilot'
ROOT=Path.home()/'bioemu2-issue24'


def rescore():
    _,bioemu=local_only()
    manifest=json.loads((PILOT/'input_verification.json').read_text());audit=json.loads((PILOT/'autohmd_audit.json').read_text())
    job=Path(manifest['job_path']);assert hashlib.sha256(job.read_bytes()).hexdigest()==manifest['job_sha256']
    seqs={row['proteinChain']['id'][0]:row['proteinChain']['sequence'] for row in json.loads(job.read_text())[0]['sequences']}
    system=bioemu.System(entities=[bioemu.Protein(asym_ids=[c],sequence=s) for c,s in seqs.items()])
    keys,names=topology_keys(system.topology);lookup={k:i for i,k in enumerate(keys)}
    coordinates={};masks={}
    for label,record in manifest['poses'].items():
        path=Path(record['coordinate_path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==record['coordinate_sha256']
        coords,resnames,observed,_=read_coordinates(path);assert observed==seqs and resnames==names
        coordinates[label]=np.array([coords[k] for k in keys])
        masks[label]=set(mask(coords,manifest['primary_model_chain_pair']))
        original=set((*r,'CA') for r in audit['poses'][label]['original_interface_contacts']['8.0']['light_antigen_contact_residues'])
        assert masks[label]==original
    result={'source':'issue #24 matched-pose pilot, CPU remeasurement of saved trajectories','input_id':manifest['input_id'],
            'reference_instance':manifest['instance'],'model_pair':manifest['primary_model_chain_pair'],
            'mask_definition':'each pose’s own initial 8 Å contact-residue CA mask for selected model chain pair',
            'pose_specific_CA_counts':{k:len(v) for k,v in masks.items()},'replicas_per_pose':1,
            'coordinate_units':'angstrom','poses':{}}
    for label in ('good','bad'):
        idx=[lookup[k] for k in sorted(masks[label])]
        values=[];records=[]
        for r in range(1):
            path=ROOT/'pilot-results'/f'full-r{r}-{label}.npz'
            with np.load(path,allow_pickle=False) as data:
                xyz=data['xyz_nm'];times=data['time_ps'];assert xyz.shape==(71,len(keys),3) and np.allclose(times,np.arange(71)*1000)
                error=float(np.max(np.abs(xyz[0].astype(float)*10-coordinates[label])));assert error<0.0005
                values.append([fitted_rmsd(frame[idx].astype(float)*10,coordinates[label][idx]) for frame in xyz[1:]])
                saved=json.loads(path.with_suffix('.json').read_text())['irmsd_angstrom']['original_light_antigen'][1:]
                assert np.allclose(values[0],saved,atol=1e-5,rtol=1e-5)
            with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
            records.append({'replica':r,'trajectory_file':path.name,'trajectory_sha256':digest,'t0_max_error_angstrom':error})
        result['poses'][label]={'summary':summarize_replicas(values),'trajectory_records':records,
                                'dockq':float(manifest['poses'][label]['scores']['light']['dockq']),
                                'iptm':float(manifest['poses'][label]['scores']['light']['iptm'])}
    result['signed_delta']=result['poses']['good']['summary']['replica_averaged_mean']-result['poses']['bad']['summary']['replica_averaged_mean']
    print(json.dumps(result,indent=2))

if __name__=='__main__':rescore()
