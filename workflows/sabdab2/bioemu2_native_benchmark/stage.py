"""Stage exactly the three original issue-31 poses and validate native features on CPU."""
import hashlib
import json
import math
from pathlib import Path
import subprocess as sp
import time
import shlex
import struct

HOME=Path.home()
REPO=HOME/'confidence_recalibration'
F=REPO/'extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/bioemu2-native-benchmark31'
COHORT=HOME/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_cohort/cohort_manifest.json'
INPUTS=[('small','msa_e90ed16a6e7e4922f3a052c1',308,500011,19),('medium','msa_186fdd1abb187ee099d20348',590,500006,13),('large','msa_03913cef1e1e8eaac0a8073a',1008,500010,20)]
CCD=HOME/'common/components.cif'

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def verify(path,expected):
    assert sha(path)==expected, f'Checksum mismatch: {path}'

def source_coords(path):
    columns=[]; coords={}
    for line in path.read_text().splitlines():
        if line.startswith('_atom_site.'):
            columns.append(line.split()[0][len('_atom_site.'):]); continue
        if not line.startswith(('ATOM ','HETATM ')):continue
        v=dict(zip(columns,shlex.split(line))); key=(v['auth_asym_id'],int(v['label_seq_id']),v['label_atom_id'])
        xyz=tuple(float(v['Cartn_'+a]) for a in 'xyz'); assert all(map(math.isfinite,xyz)); assert key not in coords
        coords[key]=xyz
    assert coords
    return coords

def flags(directory):
    return [f'--job={directory}/job.json',f'--propagate-from={directory}/original.cif',f'--ccd={CCD}','--samples=1','--lag-ns=70','--propagation-steps=1','--mode=equilibrium']

def main():
    cohort=json.loads(COHORT.read_text())
    staged=[]
    for size,ident,tokens,seed,sample in INPUTS:
        matches=[(r['round_id'],g,r[g],p) for r in cohort['rounds'] for g in ['A','B'] if r[g]['input_id']==ident for p in ['acceptable','incorrect'] if (r[g][p]['seed'],r[g][p]['sample_id'])==(seed,sample)]
        assert len(matches)==1
        rnd,g,rec,p=matches[0]; pose=rec[p]; assert rec['tokens']==tokens
        dst=D/'inputs'/size; dst.mkdir(parents=True,exist_ok=True)
        ar=F/pose['pose_archive']; verify(ar,pose['archive_sha256']); original=dst/'original.cif'
        with original.open('wb') as out: sp.run(['tar','--zstd','-xOf',str(ar),pose['pose_member']],stdout=out,check=True)
        verify(original,pose['coordinate_sha256']); coords=source_coords(original); assert len(coords)==pose['original_atoms']
        j=REPO/rec['job'];verify(j,rec['job_sha256']); proteins=json.loads(j.read_text())[0]['sequences']; sequences=[]
        for item in proteins:
            chain=item['proteinChain']; seq=chain['sequence']; assert chain['count']==len(chain['id'])
            for c in chain['id']:
                assert len(seq)==rec['model_chain_lengths'][c]
                assert hashlib.sha256(seq.encode()).hexdigest()==rec['model_chain_sequence_sha256'][c]
                m=rec['msa_unpaired'][c]; msa=REPO/m['path'];verify(msa,m['sha256'])
                sequences.append({'protein':{'id':c,'sequence':seq,'unpairedMsa':msa.read_text(),'pairedMsa':'','templates':[]}})
        job={'name':ident,'modelSeeds':[seed],'sequences':sequences,'dialect':'alphafold3','version':2}
        (dst/'job.json').write_text(json.dumps(job)+'\n')
        feature=dst/'cpu-features';t=time.monotonic()
        with (dst/'preflight.log').open('wb') as out:
            sp.run([str(D/'source/cpp/featurise/bioemu2-featurise'),str(feature),*flags(dst)],stdout=out,stderr=sp.STDOUT,check=True,timeout=150)
        native=json.loads((feature/'confidence.template.json').read_text()); atoms=native['atoms'];keys=[(a[1],a[2],a[4]) for a in atoms]
        assert len(keys)==len(set(keys))==rec['bioemu_atoms']; assert all(k in coords for k in keys)
        missing=set(coords)-set(keys);assert missing=={tuple(x) for x in pose['extra_terminal_atoms']},missing
        assert len(native['tokens'])==tokens
        row={'size':size,'input_id':ident,'tokens':tokens,'seed':seed,'sample':sample,'cohort_round':rnd,'cohort_group':g,'pose_type':p,'source_archive':pose['pose_archive'],'archive_sha256':pose['archive_sha256'],'coordinate_sha256':sha(original),'source_job_sha256':rec['job_sha256'],'staged_job_sha256':sha(dst/'job.json'),'msa_sha256':{c:m['sha256'] for c,m in rec['msa_unpaired'].items()},'chain_lengths':rec['model_chain_lengths'],'atom_count':len(keys),'omitted_terminal_atoms':sorted(missing),'cpu_preflight_wall_seconds':time.monotonic()-t}
        staged.append(row); print(json.dumps(row),flush=True)
        print('feature directory:',[p.name for p in feature.iterdir()],flush=True)
    result={'source_revision':sp.check_output(['git','-C',str(D/'source'),'rev-parse','HEAD'],text=True).strip(),'binary_sha256':sha(D/'source/cf-bioemu2'),'weight_sha256':sha(D/'weights/af3am-bioemu2/bioemu2.int8.bin.zst'),'inputs':staged}
    (D/'preflight.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
