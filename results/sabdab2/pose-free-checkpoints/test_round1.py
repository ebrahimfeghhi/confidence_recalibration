"""Optional CPU integration test on synthetic files. No site imports or real scores."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
from protocol import folders, sha256
from report import report

def fake_reference(root,name,index,output):
    output.mkdir()
    seed=json.loads(index.read_text())['seed']
    with (output/'interface_scores.csv').open('w') as f:
        f.write('sample_id,ref_chain1,ref_chain2,model_chain1,model_chain2,instance,seed,status,dockq,iptm\n')
        for i in range(5):
            q=0.5 if index.parent.name=='best' else 0.25
            f.write(f'{i},A,B,A,B,{name},{seed},scored,{q},0.6\n')

class TestRoundOne(unittest.TestCase):
    def test_matched_report_and_corruption(self):
        with patch.dict(sys.modules,{'score44_native':MagicMock()}),patch.object(sys,'path',sys.path.copy()):
            import score_checkpoints as sc
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);sc.D=d;(d/'scratch').mkdir()
            sc.score_reference=fake_reference
            plan=dict(instances=['ref'],equivalent_chains=False,allowed_chains={'ref':{'A':['A'],'B':['B']}})
            sc.INVENTORY=dict(inputs={},native={'ref':[['A','B']]},chains={'ref':[['A','B']]})
            with (d/'round_schedule.csv').open('w') as f:
                f.write('input_id,split,merged_group,round\n')
                for i in range(2498):
                    f.write(f"id{i},{'train' if i%304<222 else 'val'},c{i%304},{1+i//304}\n")
            for i in range(304):
                ident=f'id{i}';sc.INVENTORY['inputs'][ident]=plan
                for seed in range(500000,500005):
                    key=f'{ident}-s{seed}'
                    base=d/'final'/key;base.mkdir(parents=True)
                    win=6 if seed==500004 and i%2==0 else 10
                    path=base/'trajectory.csv'
                    path.write_text('pass,iptm,reference,trunk_s,score_s,copy_s\n'+''.join(
                        f'{k},{.8 if k==win else .2},-1,1,.04,.001\n' for k in range(1,11)))
                    indices={}
                    for arm in folders(win):
                        dest=base/arm;dest.mkdir(exist_ok=True)
                        poses=[]
                        for j in range(5):
                            cif=dest/f'pose_sample{j}.cif';cif.write_text(f'{key} {arm} {j}')
                            raw=.5+(seed-500000)*1e-6+j*1e-7
                            poses.append(dict(sample_id=j,pose_cif=str(cif),coordinate_sha256=sha256(cif),
                                              global_iptm_raw=raw,global_iptm_2dp=.5,global_iptm=.5))
                        idx=dest/'pose-index.json';sc.atomic(idx,dict(seed=seed,poses=poses))
                        indices[arm or 'final']=sha256(idx)
                    sc.atomic(base/'complete.json',dict(input_id=ident,seed=seed,best_pass=win,
                        split='train' if i<222 else 'val',round=1,cluster=f'c{i}',shared_decode=win==10,
                        build_sha256='synthetic',trajectory_sha256=sha256(path),index_hash=indices))
                    sc.score_one(base)
            with contextlib.redirect_stdout(io.StringIO()):report(d,False)
            summary=json.loads((d/'summary_round1.json').read_text())
            self.assertEqual(summary['passes'],{'6':152,'10':1368})
            self.assertEqual([summary[k]['inputs'] for k in ('train','val','pooled')],[222,82,304])
            self.assertEqual(summary['pooled']['delta'],.125)
            with (d/'paired_round1.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),304)
            self.assertTrue(all(r['peak_seed']=='500004' and r['fixed10_sample']=='4' for r in rows))
            key='id0-s500004'
            bad=d/'scores_best'/key/'interface_scores.csv'
            bad.write_text(bad.read_text().replace('0.5,','0.1,'))
            with self.assertRaisesRegex(ValueError,'mismatched scores'):report(d,False)
            with self.assertRaisesRegex(ValueError,'mismatched scores'):sc.score_one(d/'final'/key)

if __name__=='__main__':unittest.main()
