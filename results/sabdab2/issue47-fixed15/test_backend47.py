import unittest, ast, shutil, tempfile, threading, io, zipfile, hashlib, time
from pathlib import Path
import patch47, pilot47, prepare47

def reference(name):
    """#46 files live beside us in the repo and on the server, under different names."""
    for candidate in (Path(name), Path('../issue46-adaptive-recycling')/name, Path('../issue46-adaptive')/name):
        if candidate.is_file(): return candidate
    raise FileNotFoundError(name)

class Backend(unittest.TestCase):
    def test_stream(self):
        import numpy as np
        x=np.arange(2000000,dtype='<u2');y=np.arange(100,dtype='<f4')
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t)
            sample=io.BytesIO()
            np.savez(sample,ci_s_trunk_f32=y,z_trunk=x)
            expected=prepare47.digest_npz(sample)
            with pilot47.pilot_stream(folder,True) as drain:
                def send():
                    with (folder/'verify.fifo').open('wb') as out:
                        out.write(x.tobytes());out.write(y.tobytes())
                th=threading.Thread(target=send);th.start()
                while th.is_alive():drain();th.join(.0001)
                self.assertEqual(drain(),expected)
            self.assertFalse(list(folder.iterdir()))
    def test_patch(self):
        import importlib.util
        base=reference('patch46.py')
        spec=importlib.util.spec_from_file_location('old',base)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/'train_pose15/backend';d=src/'af3/src'
            d.mkdir(parents=True)
            lines=[ast.literal_eval(x.args[1]) for x in ast.walk(ast.parse(base.read_text()))
                  if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='replace']
            for f in ['af3.cu','sampler.cuh']:
                (d/f).write_text('\n'.join(x for x in lines if ('std::isfinite(iptm)' in x)==(f=='sampler.cuh')))
            ref=root/'training_ready/issue46-adaptive';ref.mkdir(parents=True)
            shutil.copy(base,ref/'patch46.py')
            (ref/'adaptive46.cuh').touch()
            old.__file__=str(ref/'patch46.py')
            old.build(src,ref/'backend')
            dest=root/'fixed'
            patch47.build(src,dest)
            text=(dest/'af3/src/af3.cu').read_text()
            self.assertIn('fixedPilot?9:14',text)
            self.assertNotIn('adaptiveDir',text)
            self.assertIn('if (pass==lastPass)',text)
            with (d/'af3.cu').open('a') as f:f.write('drift')
            with self.assertRaises(ValueError):patch47.build(src,root/'bad')
            self.assertFalse((root/'bad').exists())
if __name__=='__main__':unittest.main()
