import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import continuous as c

class TestContinuous(unittest.TestCase):
    def test_pipeline(self):
        for fail in ('pilot','round1','round1_report',None):
            with self.subTest(fail=fail),TemporaryDirectory() as td,patch.object(c,'D',Path(td)),contextlib.redirect_stdout(io.StringIO()):
                (c.D/'backend').mkdir()
                binary=c.D/'backend/cf-af3';binary.write_bytes(b'mock')
                digest=c.sha256(binary)
                replay=dict(passed=True,depth=5,coordinate_rmsd=[0]*5,iptm_abs_error=[0]*5)
                calls=[]
                def stage(name,cmds):
                    calls.append(name)
                    if name=='pilot':
                        pilots=[dict(input_id=i,build_sha256=digest,verification=dict(passed=fail!='pilot',replay=replay)) for i in range(3)]
                        (c.D/'pilot_verified.json').write_text(json.dumps(dict(backend_sha256=digest,pilots=pilots)))
                    elif name.endswith('_report'):
                        tag=name.split('_')[0];count=304 if tag=='round1' else 2498
                        summary=dict(build=digest,pooled=dict(inputs=count,delta=-.01),passes={10:count*5-(fail==name)})
                        (c.D/f'summary_{tag}.json').write_text(json.dumps(summary))
                    else:
                        self.assertEqual(len(cmds),2)
                        if name==fail:raise RuntimeError('scorer failed')
                with patch.object(c,'run_stage',stage):
                    if fail:
                        with self.assertRaises(RuntimeError):c.pipeline([],1)
                        self.assertEqual(calls[-1],fail)
                    else:
                        c.pipeline([],1)
                        self.assertEqual(calls,['pilot','round1','round1_report','all','all_report'])
                        self.assertEqual(json.loads((c.D/'continuous.json').read_text())['stage'],'complete')
