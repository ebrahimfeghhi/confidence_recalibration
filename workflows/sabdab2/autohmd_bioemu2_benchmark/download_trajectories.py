"""Resumable CPU-only downloads of the two approved trajectory archives."""
from pathlib import Path
import hashlib
import json
import os
import subprocess as sp
import sys
import time

FILES=('high_quality_packed_traj.tar.xz','incorrect_packed_traj.tar.xz')
RESERVE=100_000_000_000


def free_quota():
    out=sp.check_output(['quota','-w'],text=True)
    row=next(line.split() for line in out.splitlines() if '/dev/' in line)
    return (int(row[3])-int(row[1].rstrip('*')))*1024


def run(root):
    dest=root/'trajectory_archives';dest.mkdir(exist_ok=True)
    record=json.loads(sp.check_output(['curl','-fsSL','--connect-timeout','20','--max-time','90','https://zenodo.org/api/records/20707612']))
    files={x['key']:x for x in record['files']}
    for name in FILES:
        f=files[name];out=dest/name;part=out.with_suffix('.part')
        if not out.exists():
            have=part.stat().st_size if part.exists() else 0
            assert free_quota()>=RESERVE+f['size']-have,'Insufficient quota for the remaining archive plus reserve'
            url=f['links'].get('self') or f'https://zenodo.org/records/20707612/files/{name}?download=1'
            print(f'Downloading {name}: {have:,}/{f["size"]:,} bytes',flush=True)
            cmd=['curl','-fL','-sS','--retry','5','--retry-delay','5','--connect-timeout','30','--continue-at','-','--limit-rate','40M',url,'-o',str(part)]
            proc=sp.Popen(cmd)
            try:
                while proc.poll() is None:
                    if free_quota()<RESERVE:
                        raise RuntimeError('Quota reserve reached; partial file preserved')
                    time.sleep(20)
                assert proc.returncode==0,proc.returncode
            finally:
                if proc.poll() is None:proc.terminate();proc.wait(timeout=30)
            assert part.stat().st_size==f['size']
            part.replace(out)
        assert out.stat().st_size==f['size']
        with out.open('rb') as stream:md5=hashlib.file_digest(stream,'md5').hexdigest()
        assert 'md5:'+md5==f['checksum'],name
        manifest=dict(name=name,bytes=f['size'],checksum=f['checksum'],source_record=20707612,verified_at=time.time())
        (dest/(name+'.verified.json')).write_text(json.dumps(manifest,indent=2)+'\n')
        print(f'Verified {name}',flush=True)


if __name__=='__main__':run(Path(sys.argv[1]))
