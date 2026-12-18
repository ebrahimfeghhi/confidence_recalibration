import unittest
from match_rounds import match


def option(key,g,gap):return {'complex_signature':key,'group':g,'gap_milli':gap}


class Matching(unittest.TestCase):
    def test_exact_disjoint(self):
        inputs={str(i):{g:option(str(i),g,300) for g in ('A','B')} for i in range(6)}
        a,meta=match(inputs,set(),12);b,_=match(inputs,set(),12)
        self.assertEqual(a,b);self.assertEqual(meta['objective_milli'],0)
        self.assertEqual(len({p['complex_signature'] for round_ in a for p in round_}),6)

    def test_nonzero_optimum(self):
        inputs={'a':{'A':option('a','A',300)},'b':{'A':option('b','A',400)},
                'c':{'B':option('c','B',305)},'d':{'B':option('d','B',420)}}
        a,meta=match(inputs,set(),12)
        self.assertEqual(len(a),2);self.assertEqual(meta['objective_milli'],25)

    def test_excluded_option(self):
        inputs={'a':{'A':option('a','A',300)},'b':{'B':option('b','B',300)}}
        a,_=match(inputs,{('a','A')},12);self.assertEqual(a,[])


if __name__=='__main__':unittest.main()
