import unittest
from collections import Counter
import pandas as pd
from select_pairs import candidate_for_input


class Selection(unittest.TestCase):
    def test_gap_boundary_and_iptm_tie(self):
        rows=[]
        for sample,dq,iptm in [(0,'0.500','0.3'),(1,'0.200','0.6'),(2,'0.201','0.6'),(3,'0.100','0.3')]:
            rows.append(dict(instance='ref',seed=1,sample_id=sample,ref_chain1='A',ref_chain2='B',
                             model_chain1='X',model_chain2='Y',dockq=dq,iptm=iptm,status='scored',
                             mapping_method='ost_global',pose_archive='safe.tar.zst',pose_member=f'{sample}.cif'))
        entry={'signature':'s','tokens':2,'job':'job.json','job_sha256':'h','input_sha256':'i'}
        stats=Counter(); result=candidate_for_input('test',entry,pd.DataFrame(rows),{'ref':{'A':['X'],'B':['Y']}},stats)
        self.assertEqual(set(result),{'A'});self.assertEqual(result['A']['gap_milli'],300)
        self.assertEqual(result['A']['incorrect']['sample_id'],1)
        self.assertEqual(result['A']['input_qualifying_pairs'],1);self.assertEqual(stats['exact_iptm_ties_meeting_gap'],1)


if __name__=='__main__':unittest.main()
