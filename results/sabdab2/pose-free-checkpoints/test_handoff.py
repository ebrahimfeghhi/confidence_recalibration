"""Offline handoff checks. No CUDA, live server imports, or native data required."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import importlib.util
import contextlib
import io
import numpy as np
from protocol import reservations, check_replay, folders
from prepare_site import check_inputs

def load_runner():
    # The real worker methods run here, with the Alderaan-only imports isolated.
    names=['pilot47','reference_free_agreement','run','prepare','baseline46','worker44','cuda_training_cache']
    spec=importlib.util.spec_from_file_location('test_runner',Path(__file__).with_name('run_checkpoints.py'))
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{k:MagicMock() for k in names}),patch.object(sys,'path',sys.path.copy()):
        spec.loader.exec_module(module)
    module.digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    module.atomic=lambda p,v:p.write_text(json.dumps(v))
    module.build_hash=lambda:'test-build'
    module.verify_pilot=lambda *args:dict(passed=True)
    module.pose_atoms=lambda path:(['atom'],np.array([[float(path.read_text()),0.,0.]]))
    return module

class TestHandoff(unittest.TestCase):
    def test_reservations(self):
        self.assertEqual(reservations([2,3,5],[11,12,13]),[(2,11),(3,12),(5,13)])
        self.assertEqual(reservations([0,1,2],[None]*3),[(0,None),(1,None),(2,None)])
        for cards,pids in [(None,None),([1,1,2],[2,3,4]),([1,2,3],[1,1,2]),([1,2,3],[0,1,2])]:
            with self.assertRaises(ValueError):reservations(cards,pids)

    def test_input_pins(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'prev').mkdir()
            (p/'prev/x.csv').write_bytes(b'expected')
            with patch('prepare_site.PINS',{'x.csv':hashlib.sha256(b'expected').hexdigest()}):
                check_inputs(p/'prev',p)
                (p/'x.csv').write_bytes(b'stale')
                with self.assertRaises(RuntimeError):check_inputs(p/'prev',p)

    def test_replay_rejections(self):
        for depth,rms,err in [(10,[0]*5,[0]*5),(1,[0]*4,[0]*5),(3,[.003]*5,[0]*5),
                              (6,[0]*5,[float('nan')]*5),(8,[0]*5,[1.01e-6]*5)]:
            with self.assertRaises(ValueError):check_replay(depth,rms,err)

    def test_worker(self):
        for pilot,winner in [(True,10),(True,1),(True,6),(False,10),(False,6)]:
            with self.subTest(pilot=pilot,winner=winner), tempfile.TemporaryDirectory() as tmp:
                m=load_runner();m.D=Path(tmp);m.STOP=m.D/'stop_requested'
                g=dict(input_id='sample',split='train',round=1,cluster='c')
                row=dict(seed=500000,tokens=250)
                worker=m.Server.__new__(m.Server)
                worker.preparation_pool=MagicMock()
                worker.preparation_pool.submit.return_value.result.return_value='features'
                calls=[]
                earlier=4 if winner==10 else winner
                def submit(name,text,raw,is_pilot=False):
                    calls.append(text)
                    self.assertIn('--seed=500000\n',text)
                    self.assertIn('--samples=5\n',text)
                    is_replay='--fixed-dir=' not in text
                    depth=earlier if is_replay else 10
                    self.assertIn(f'--recycles={depth-1}\n',text)
                    if is_replay:
                        self.assertNotIn('--fixed-pilot',text)
                        arms=('',)
                    else:
                        self.assertEqual(pilot,is_pilot)
                        vals=[.3]*10;vals[earlier-1]=.6;vals[winner-1]=.7
                        with (raw/'trajectory.csv').open('w') as f:
                            f.write('pass,iptm,reference,trunk_s,score_s,copy_s\n')
                            for i,x in enumerate(vals):
                                f.write(f'{i+1},{x},{x if pilot else -1},1,.04,.001\n')
                        arms=folders(winner,pilot)
                    for arm in arms:
                        for i in range(5):
                            stem=raw/arm/f'pose_sample{i}'
                            stem.with_suffix('.cif').write_text(str(i+(earlier if is_replay or arm else 10)))
                            stem.with_name(stem.name+'_summary_confidences.json').write_text(
                                json.dumps(dict(iptm_raw=.7654321,iptm=.7654)))
                    log=m.D/(name+'.log')
                    log.write_text(f'fold 1: trunk 100 ms ({depth} passes), diffusion 10 ms (200 steps x 5), confidence 1 ms, total 111 ms\n'*len(arms))
                    return log,.111,'sha',42
                worker.submit_job=submit
                with contextlib.redirect_stdout(io.StringIO()):
                    result=worker.run(g,row,pilot)
                    self.assertEqual(result,worker.run(g,row,pilot))
                self.assertEqual(len(calls),2 if pilot else 1)
                self.assertEqual(result['best_pass'],winner)
                self.assertEqual(result['shared_decode'],winner==10 and not pilot)
                if pilot:self.assertEqual(result['verification']['replay']['depth'],earlier)
                dest=m.D/('pilot' if pilot else 'final')/'sample-s500000'
                (dest/'pose_sample1.cif').write_text('changed')
                with self.assertRaises(AssertionError):worker.run(g,row,pilot)

if __name__=='__main__':unittest.main()
