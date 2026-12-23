from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch, Mock
import switch47 as s
import handoff47 as h

class TestSwitch(TestCase):
    def setUp(self):
        self.root=TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        a,b=[Path(self.root.name)/n for n in ('old','new')]
        for p in (a,b): p.mkdir()
        self.cards={'GPU-3':[10],'GPU-4':[11],'GPU-7':[12]}
        self.info=dict(invocation='a',cards=self.cards,committed=0)
        self.start=Mock()
        self.resume=Mock()
        self.ctx=patch.multiple(s,A=a,B=b,snapshot=Mock(return_value=self.info),
            verify_ready=Mock(),unit=Mock(return_value={}),check_restored=Mock(),holder_map=Mock(),processes=Mock(return_value=self.cards),
            previous_chain=Mock(return_value=True),idle=Mock(return_value=True),
            start_service=self.start,resume=self.resume)
        self.ctx.start()
        self.addCleanup(self.ctx.stop)
    def test_success(self):
        def launch(*args):
            self.assertTrue((s.A/'stop_requested').exists())
            s.write(s.B/'finished.json',dict(seeds=12490))
        self.start.side_effect=launch
        s.switch()
        self.start.assert_called_once_with(s.NEW,s.B,'handoff47.py')
        self.resume.assert_called_once_with('a')
    def test_bad_preflight(self):
        s.verify_ready.side_effect=RuntimeError('quota')
        with self.assertRaises(RuntimeError): s.switch()
        self.assertFalse((s.A/'stop_requested').exists())
        self.start.assert_not_called()
    def test_race(self):
        s.snapshot.side_effect=[self.info,dict(self.info,invocation='b')]
        with self.assertRaises(RuntimeError): s.switch()
        self.assertFalse((s.A/'stop_requested').exists())
    def test_failed_start(self):
        self.start.side_effect=RuntimeError('failed')
        with self.assertRaises(RuntimeError): s.switch()
        self.resume.assert_called_once_with('a')
    def test_incomplete(self):
        with self.assertRaisesRegex(RuntimeError,'incomplete'): s.switch()
        self.resume.assert_called_once_with('a')
    def test_busy(self):
        self.start.side_effect=RuntimeError('raced')
        s.idle.side_effect=lambda name:name==s.OLD
        with self.assertRaises(RuntimeError): s.switch()
        self.resume.assert_not_called()
    def test_foreign_holder(self):
        with self.assertRaisesRegex(RuntimeError,'holder'):
            s.check_owners(self.cards,'/test',[42,11,12])
    def test_existing_stop(self):
        (s.A/'stop_requested').touch()
        with self.assertRaises(FileExistsError): s.switch()
        self.start.assert_not_called()
    def test_lost_receipts(self):
        self.info['committed']=1
        with self.assertRaisesRegex(RuntimeError,'lost'): s.switch()
        self.start.assert_not_called()
    def test_post_release_conflict(self):
        s.check_restored.side_effect=RuntimeError('foreign')
        with self.assertRaisesRegex(RuntimeError,'foreign'): s.switch()
        self.start.assert_not_called()
        self.resume.assert_not_called()
    def test_isolation(self):
        self.assertEqual(h.D.name,'issue47-fixed15')
        self.assertEqual(h.UNIT,s.NEW)
        self.assertEqual(h.STATE,h.D/'handoff/state.json')
        self.assertEqual(s.wrapper_digest(Path('handoff46.py') if Path('handoff46.py').exists() else Path('../issue46-adaptive-recycling/handoff46.py')),s.WRAPPER_SHA)
if __name__=='__main__': main()
