"""Download only the published AutoHMD starting-structure archives."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile

RECORDS = {
    '20707612': {'high-quality': 'high-quality_poses_pdbs.tar.xz', 'incorrect': 'incorrect_poses_pdbs.tar.xz'},
    '22750139': {'medium': 'medium_poses_pdbs.tar.xz'},
    '20722229': {'acceptable': 'acceptable_poses_pdbs.tar.xz', 'boltz2': 'boltz_poses.tar.xz'},
}


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(root):
    archives = root / 'archives'
    archives.mkdir(parents=True, exist_ok=True)
    sources = root / 'sources'
    sources.mkdir(exist_ok=True)
    records = []
    poses = []
    for record_id, selection in RECORDS.items():
        record = json.loads(subprocess.check_output(['curl','-fsSL','--retry','3','--connect-timeout','20','--max-time','90',f'https://zenodo.org/api/records/{record_id}']))
        files = {f['key']: f for f in record['files']}
        records.append(dict(record=record_id,title=record['metadata']['title'],doi=record['metadata'].get('doi'),files=[]))
        for label, name in selection.items():
            f = files[name]
            assert f['size'] < 10_000_000 and name.endswith('.tar.xz') and 'traj' not in name
            path = archives / name
            if not path.exists():
                part = path.with_suffix('.part')
                url = f['links'].get('self') or f'https://zenodo.org/records/{record_id}/files/{name}?download=1'
                subprocess.run(['curl','-fsSL','--retry','3','--connect-timeout','20','--max-time','180',url,'-o',str(part)],check=True)
                part.replace(path)
            assert path.stat().st_size == f['size']
            with path.open('rb') as stream:
                assert 'md5:'+hashlib.file_digest(stream,'md5').hexdigest() == f['checksum']
            records[-1]['files'].append(dict(label=label,name=name,size=f['size'],checksum=f['checksum'],sha256=sha256(path)))
            out = sources / label
            out.mkdir(exist_ok=True)
            with tarfile.open(path,'r:xz') as tar:
                for m in tar:
                    rel = PurePosixPath(m.name)
                    assert not rel.is_absolute() and '..' not in rel.parts, m.name
                    if not m.isfile() or rel.suffix.lower() != '.pdb':
                        continue
                    dest = out.joinpath(*rel.parts)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    with tar.extractfile(m) as source, dest.open('wb') as target:
                        shutil.copyfileobj(source,target)
                    poses.append(dict(label=label,record=record_id,member=m.name,path=str(dest.relative_to(root)),sha256=sha256(dest),bytes=dest.stat().st_size))
    assert len([x for x in poses if x['label']=='high-quality'])==32
    assert len([x for x in poses if x['label']=='incorrect'])==34
    by_label={label:{Path(p['member']).stem.rsplit('_',1)[0] for p in poses if p['label']==label} for label in ('high-quality','incorrect','medium','acceptable')}
    benchmark=set.intersection(*by_label.values()); assert len(benchmark)==30 and by_label['medium']==by_label['acceptable']==benchmark
    for p in poses:
        p['complex_id']=Path(p['member']).stem.rsplit('_',1)[0]
        p['primary_benchmark']=p['label'] in ('high-quality','incorrect') and p['complex_id'] in benchmark
    (root/'source_manifest.json').write_text(json.dumps(dict(records=records,poses=poses),indent=2)+'\n')
    for label in ('high-quality','incorrect','medium','acceptable','boltz2'):
        print(label,sum(p['label']==label for p in poses),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
