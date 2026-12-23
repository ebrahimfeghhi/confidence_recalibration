import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from protocol import trajectory, validate_schedule, folders
from report import poses, select

class TestSelection(unittest.TestCase):
    def test_cuda_schedule(self):
        # Independent block-by-block fixture from workflows/sabdab2/dead_ops.py.
        header=Path(__file__).with_name('checkpoint.cuh').read_text()
        masks=re.findall(r'\{PairUpdate::(\w+),\s+(0b[01]+),',header)
        self.assertEqual([op for op,_ in masks],
                         ['TriOut','TriIn','GridRow','GridCol','Transition'])
        live=[[op for op,bits in masks if not int(bits,2)&(1<<k)] for k in range(4)]
        self.assertEqual(live,[['Transition'],['TriOut','TriIn'],
                               ['TriOut','TriIn','Transition'],
                               ['TriOut','TriIn','GridRow','Transition']])

    def test_global_interchain_rows(self):
        # Compile the actual host iterator without needing CUDA or a linker.
        h=Path(__file__).with_name('checkpoint.cuh').read_text()
        start=h.index('template<class Emit>')
        code=h[start:h.index('// PF_INDEXED_NORM',start)]+r"""
constexpr bool check() {
  // Non-contiguous IDs, unequal chains, one padding token, a frameless
  // partner, and two residues of the first chain in nonadjacent positions.
  constexpr int n=7;
  constexpr float seq[n]={1,1,1,1,0,1,1};
  constexpr int asym[n]={10,20,10,30,30,30,30};
  constexpr char frame[n]={1,0,1,1,1,1,1};
  int ids[n*n]={}, count=0;
  pfVisitPairs(n,seq,asym,frame,[&](int i,int j){ ids[count++]=i*n+j; });
  int pos=0;
  for(int i=0;i<n;++i) {
    for(int j=0;j<n;++j) {
      if(!frame[i] || !seq[i] || !seq[j] || asym[i]==asym[j]) continue;
      if(pos>=count || ids[pos++]!=i*n+j) return false;
    }
  }
  int mono[n]={}, empty=0;
  pfVisitPairs(n,seq,mono,frame,[&](int,int){ ++empty; });
  return count==17 && pos==count && empty==0;
}
static_assert(check(),"global iPTM eligibility changed");
"""
        subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-x','c++',
                        '-fsyntax-only','-'],input=code,text=True,check=True)

    def read(self, scores, refs=None):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'trajectory.csv'
            p.write_text('pass,iptm,reference,trunk_s,score_s,copy_s\n'+''.join(
                f'{i+1},{v},{refs[i] if refs else -1},1,.1,.01\n' for i,v in enumerate(scores)))
            return trajectory(p,refs is not None)
    def test_shared(self):
        winner,t=self.read([.2]*9+[.3])
        self.assertEqual(folders(winner),('',))
        self.assertAlmostEqual(t['score_s'],1)
    def test_earliest(self):
        v=[.1,.8,.8]+[.2]*7
        self.assertEqual(self.read(v,v)[0],2)
        self.assertEqual(folders(2),('','best'))
    def test_fail_closed(self):
        for v in ([.3]*9,[.3]*9+[float('nan')],[1.01]*10):
            with self.assertRaises(ValueError):self.read(v)
        with self.assertRaises(ValueError):self.read([.2]*10,[.2]*9+[.2000001])
        with self.assertRaises(ValueError):self.read([.2]*10,[.1]*10)
    def test_schedule(self):
        rows=[dict(input_id=str(i),merged_group=str(i%304),round=i//304+1) for i in range(2498)]
        validate_schedule(rows)
        rows[303]['merged_group']='0'
        with self.assertRaises(ValueError):validate_schedule(rows)
    def test_rank(self):
        pool=[(.3,s,i,1.) for s in range(5) for i in range(5)]
        pool[-1]=(.300001,4,4,0.)
        self.assertEqual(select(pool),pool[-1])
        with self.assertRaises(ValueError):select(pool[:-1])
    def test_weighting(self):
        rows=[dict(sample_id=i,seed=1,input_id='x',status='scored',dockq=q,instance=k,global_iptm_raw=.9)
              for i in range(5) for k,q in [('a',0.),('a',0.),('b',1.)]]
        self.assertEqual(poses(rows,'x',1)[0][-1],.5)
        with self.assertRaises(ValueError):poses(rows[:-3],'x',1)
if __name__=='__main__':unittest.main()
