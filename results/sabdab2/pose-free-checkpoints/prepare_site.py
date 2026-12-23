"""Stage the isolated experiment on Alderaan. This script never starts GPU jobs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
# From issue47-fixed15/ready47.json. Do not import or run switch47 or handoff47.
PINS={
    'patch47.py':'e9ba095ae24e5d529496afa2b0d28f97b42ff224f728ba0bb0c4ee9cf808b2c7',
    'fixed47.cuh':'4a72bdc4832136d924170f0e62ad2c30f66ddbc384791c72bd03c8e918d0539b',
    'pilot47.py':'99f65c443cc518a4645ec1b17ef90d9045c8b78d6c49d5272a9147c7ca412c49',
    'round_schedule.csv':'4baa59690ba0bb5a411748b36c8620b3750de52cad681e4f72a52f300a111377',
    'pilot_hashes.json':'c42cacb8a3fc9e413b5d7e5d981a38a4a3e76712c331a3e7454d978122d66ddf',
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_inputs(previous,site):
    bad=[]
    for name,expected in PINS.items():
        origin=previous/name
        if not origin.is_file() or digest(origin)!=expected:bad.append(str(origin))
        dest=site/name
        if name.endswith(('.csv','.json')) and (dest.is_symlink() or
              (dest.exists() and (not dest.is_file() or digest(dest)!=expected))):
            bad.append(str(dest))
    if bad:raise RuntimeError('Missing or changed #47 inputs: '+', '.join(bad))

def main():
    if not __debug__:raise RuntimeError('Do not run with optimized Python')
    if HERE!=(F/'training_ready/pose-free-checkpoints').resolve():
        raise RuntimeError('Stage this directory on Alderaan under training_ready/pose-free-checkpoints')
    previous=HERE.parent/'issue47-fixed15'
    check_inputs(previous,HERE)
    if (HERE/'backend').exists() or (HERE/'backend').is_symlink():
        raise RuntimeError('Backend already exists. Inspect the existing build before continuing.')
    for name in ('round_schedule.csv','pilot_hashes.json'):
        if not (HERE/name).exists():shutil.copyfile(previous/name,HERE/name)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(*args):
        subprocess.run([sys.executable,*args],cwd=HERE,env=env,check=True)
    run('-m','unittest','-v','test_protocol','test_handoff')
    run('run_checkpoints.py','--preflight')
    run('run_checkpoints.py','--feature-preflight')
    run('install.py',str(F/'train_pose15/backend'),str(HERE/'backend'))
    files=sorted([*HERE.glob('*.py'),HERE/'checkpoint.cuh',HERE/'backend/af3/src/af3.cu',
                  HERE/'backend/af3/src/checkpoint.cuh',HERE/'backend/af3/src/confidence.cuh'])
    record=dict(inputs=PINS,sources={str(p.relative_to(HERE)):digest(p) for p in files})
    (HERE/'prepared.json').write_text(json.dumps(record,indent=2)+'\n')
    print('CPU checks passed. Build backend/cf-af3 using the site recipe. No GPU jobs started.')

if __name__=='__main__':main()
