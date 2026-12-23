"""Receipt integrity, repeat attribution, and bounded replay on local audio only."""
from pathlib import Path
import json,wave,unittest,tempfile,copy,sys
from passage_records import identity,snapshot,store,read_back,replay,comparison,word_window,report
from frames import OUT,LOCAL,sha
def sample(k='R01'):
    v=json.loads((OUT/'passage34/local_cuda.json').read_text('utf8'))[k]
    folder=LOCAL/'reports/pronunciada/independent-input'
    src=next(x for x in json.loads((folder/'cases.json').read_text('utf8'))['recordings'] if x['id']==k)
    return v,(folder/src['wav']).resolve(),src['reference']
class Test(unittest.TestCase):
    def setUp(self):
        self.dir=tempfile.TemporaryDirectory(dir=OUT/'passage34')
        self.root=Path(self.dir.name)
        self.row,self.file,self.text=sample()
        self.a=snapshot(self.row,self.text,'v1')
    def tearDown(self):self.dir.cleanup()
    def test_storage(self):
        path=store(self.a,self.root)
        self.assertEqual(read_back(path)['recording_id'],self.a['recording_id'])
        self.assertIn('整篇',report(self.a))
        with self.assertRaises(FileExistsError):store(self.a,self.root)
        path.write_text(path.read_text('utf8').replace('v1','v2'),'utf8')
        with self.assertRaises(ValueError):read_back(path)
    def test_repeat(self):
        v=snapshot(self.row,self.text,'v1',self.a)
        self.assertNotEqual(self.a['recording_id'],v['recording_id'])
        self.assertEqual(v['first_recording_id'],self.a['recording_id'])
        self.assertEqual(comparison(self.a,v)['kind'],'same_audio')
        r,p,t=sample('R02')
        w=snapshot(r,t,'v1',v)
        self.assertEqual(w['first_recording_id'],self.a['recording_id'])
        self.assertEqual(w['previous_recording_id'],v['recording_id'])
        self.assertEqual(comparison(self.a,w)['kind'],'separate_files_without_progress_labels')
        with self.assertRaises(ValueError):snapshot(self.row,self.text,'v3',self.a)
        with self.assertRaises(ValueError):snapshot(self.row,self.text+' text','v1')
    def test_clips(self):
        r,p,t=sample('R02');v=snapshot(r,t,'v1')
        path=store(v,self.root)
        f=replay(path,p,'issue-0001')
        with wave.open(str(f),'rb') as clip:
            seconds=clip.getnframes()/clip.getframerate()
        self.assertGreater(seconds,.40)
        with self.assertRaises(ValueError):replay(path,self.file,'issue-0001')
        with self.assertRaises(ValueError):replay(path,p,'../outside')
        with self.assertRaises(ValueError):replay(path,p,'word-4')
        self.assertTrue(replay(path,p,'word-5').exists())
        self.assertTrue(replay(path,p,'transition-1').exists())
        self.assertTrue(replay(path,p,'sentence-2').exists())
    def test_do_not_leak_grade(self):
        r=copy.deepcopy(self.row);r['official_score']=82.
        with self.assertRaises(ValueError):snapshot(r,self.text,'v1')
        r=copy.deepcopy(self.row);r['sentences'][0]['official_score']=81.
        with self.assertRaises(ValueError):snapshot(r,self.text,'v1')
if __name__=='__main__':unittest.main()
