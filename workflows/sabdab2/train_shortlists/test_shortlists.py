import unittest
import pandas as pd
from analyze_shortlists import ranked_metrics,weight


class Shortlists(unittest.TestCase):
    def test_rank_prefix_and_inclusive_threshold(self):
        rows=[{'seed':1,'sample_id':i,'iptm_num':1 if i<2 else 0.5-i/1000,'dockq_num':.1} for i in range(450)]
        rows[0]['dockq_num']=.23;rows[1]['dockq_num']=.49;rows[5]['dockq_num']=.8;rows[449]['dockq_num']=.95
        m=ranked_metrics(pd.DataFrame(rows));self.assertEqual(m['best_1'],.23);self.assertEqual(m['best_5'],.49);self.assertEqual(m['best_10'],.8);self.assertEqual(m['best_oracle'],.95)
        self.assertEqual(m['success_0.23_1'],1);self.assertEqual(m['success_0.49_1'],0);self.assertEqual(m['success_0.80_10'],1)

    def test_reference_then_input_weights(self):
        rows=[dict(input_id='one',instance='r1',ref_chain1='A',ref_chain2='B',metric=0),
              dict(input_id='one',instance='r1',ref_chain1='A',ref_chain2='C',metric=0),
              dict(input_id='one',instance='r2',ref_chain1='A',ref_chain2='B',metric=1),
              dict(input_id='two',instance='r3',ref_chain1='A',ref_chain2='B',metric=1)]
        macro,interface,ninputs,nrefs=weight(pd.DataFrame(rows))
        self.assertEqual(macro['metric'],.75);self.assertEqual(interface['metric'],.5);self.assertEqual((ninputs,nrefs),(2,3))


if __name__=='__main__':unittest.main()
