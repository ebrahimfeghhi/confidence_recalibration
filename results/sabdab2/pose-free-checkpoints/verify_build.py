"""Seal a prepared CPU build without executing it. Run once in a fresh directory."""
from pathlib import Path
import json
import os
import subprocess
from prepare_site import check_inputs, digest
D=Path(__file__).resolve().parent

def main():
    check_inputs(D.parent/'issue47-fixed15',D)
    prepared=json.loads((D/'prepared.json').read_text())
    for rel,previous in prepared['sources'].items():
        if (rel.startswith('backend/') or rel in ('checkpoint.cuh','install.py')) and digest(D/rel)!=previous:
            raise RuntimeError(f'Changed CUDA source or installer: {rel}')
    binary=D/'backend/cf-af3'
    if not os.access(binary,os.X_OK) or binary.is_symlink():raise RuntimeError('Expected isolated build')
    data=binary.read_bytes()
    for marker in (b'expected zero residual failed CUDA verification',b'different winning checkpoint',b'/verify.fifo'):
        if marker not in data:raise RuntimeError(f'Missing binary marker: {marker}')
    if b'pair10.bf16' in data or b'single10.f32' in data:raise RuntimeError('Unexpected trunk dump')
    if 'not found' in subprocess.check_output(['ldd',str(binary)],text=True):raise RuntimeError('Library missing')
    files=[*D.glob('*.py'),D/'checkpoint.cuh',D/'round_schedule.csv',D/'pilot_hashes.json',
           D/'backend/cf-af3.arch',binary,D/'backend/af3/src/af3.cu',
           D/'backend/af3/src/checkpoint.cuh',D/'backend/af3/src/confidence.cuh']
    manifest={str(p.relative_to(D)):digest(p) for p in files}
    with (D/'launch_manifest.json').open('x') as f:json.dump(manifest,f,indent=2,sort_keys=True)
    print('Verified build',manifest['backend/cf-af3'])
if __name__=='__main__':main()
