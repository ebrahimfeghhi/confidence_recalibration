"""CPU-only preparation. Stream original npz archives; never unpack trunk files."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import struct
import ast
import zipfile

def digest_npz(fileobj,tokens=None):
    """Read in CUDA serialization order, skipping NumPy headers.

    `tokens` pins the declared shapes, so a layout change cannot produce a
    plausible digest from the same number of bytes.
    """
    h=hashlib.sha256()
    shapes={'z_trunk.npy':(tokens,tokens,256),'ci_s_trunk_f32.npy':(tokens,384)}
    with zipfile.ZipFile(fileobj) as z:
        for name,kind in [('z_trunk.npy','<u2'),('ci_s_trunk_f32.npy','<f4')]:
            with z.open(name) as f:
                if f.read(6)!=b'\x93NUMPY': raise ValueError(name)
                ver=f.read(2)[0]
                if ver not in (1,2,3):raise ValueError(ver)
                n=int.from_bytes(f.read(2 if ver==1 else 4),'little')
                if n>65536: raise ValueError(n)
                meta=ast.literal_eval(f.read(n).decode('latin1'))
                if meta['descr']!=kind or meta['fortran_order']: raise ValueError(meta)
                if tokens is not None and tuple(meta['shape'])!=shapes[name]: raise ValueError(meta['shape'])
                for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

class Replay:
    """A seekable reader using sequential replays on backward seeks."""
    def __init__(self, archive, decoder):
        self.archive,self.decoder=archive,decoder
        self.z=self.p=None
        self.offset=0
        self.size=None
    def tell(self):return self.offset
    def seekable(self):return True
    def close(self):
        if self.p is not None:
            self.p.stdout.close()
            for p in (self.p,self.z):
                if p.poll() is None:p.terminate()
                p.wait(timeout=30)
            self.p=self.z=None
        self.offset=0
    def read(self,n=-1):
        if self.p is None:
            self.z=subprocess.Popen(['zstd','-qdc',str(self.archive)],stdout=subprocess.PIPE)
            try:
                self.p=subprocess.Popen([str(self.decoder),'decode'],stdin=self.z.stdout,stdout=subprocess.PIPE)
            except BaseException:
                self.z.terminate();self.z.wait();raise
            finally:self.z.stdout.close()
        if n<0:
            if self.size is None: raise ValueError('unbounded read')
            n=self.size-self.offset
        if n>64*1024**2:raise ValueError('oversized archive read')
        b=self.p.stdout.read(n)
        self.offset+=len(b)
        return b
    def seek(self,at,whence=0):
        if whence==2 and self.size is None:
            while self.read(1048576):pass
            if self.p.wait() or self.z.wait(): raise IOError('trunk decompression failed')
            self.size=self.offset
        target=(0,self.offset,self.size)[whence]+at
        if target<0:raise OSError('invalid offset')
        if target<self.offset:self.close()
        while self.offset<target:
            if not self.read(min(1048576,target-self.offset)):raise EOFError()
        return self.offset

def main():
    import run47 as r
    from switch47 import digest
    d=r.D
    for name in ('workers','pilot','scores','scratch','final','handoff'):
        (d/name).mkdir(exist_ok=True)
    schedule=d/'round_schedule.csv'
    if not schedule.exists():shutil.copyfile(r.A/schedule.name,schedule)
    jobs=r.cohort()
    chosen=set(); hashes={}
    for size in (250,750,1500):
        g=min((x for x in jobs if x['input_id'] not in chosen),key=lambda x:abs(x['tokens']-size))
        chosen.add(g['input_id'])
        row=g['rows'][0]
        key=f"{g['input_id']}-s{row['seed']}"
        stream=Replay(Path(row['source_cache'])/'trunk.npz.shuffle.zst',r.F/'train_generation/trunk_archive_shuffle')
        try:hashes[key]=digest_npz(stream,g['tokens'])
        finally:stream.close()
        print(key,hashes[key],flush=True)
    r.atomic(d/'pilot_hashes.json',hashes)
    files=['backend/cf-af3','run47.py','score47.py','handoff47.py','fixed47.cuh','patch47.py',
           'round_schedule.csv','pilot_hashes.json','pilot47.py','switch47.py']
    info=dict(sha256={f:digest(d/f) for f in files},quota_checked=False,memory_checked=False,
              pilot_no_tensor_files=False,baseline_verified=False)
    r.atomic(d/'preflight.json',info)
    print('Review preflight.json before creating ready47.json. No GPU switch performed.')
if __name__=='__main__':main()
