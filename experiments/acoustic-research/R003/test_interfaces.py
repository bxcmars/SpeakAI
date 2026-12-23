"""Offline WAV input invariants. No grading labels are generated."""
from pathlib import Path
import sys,tempfile,unittest,os,wave
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'SpeakAI-Score'))
from score import load_file,reference_check,quality
class IO(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory(dir=HERE)
        self.p=Path(self.d.name)/'离线 sample.wav'
    def tearDown(self):self.d.cleanup()
    def audio(self,f=16000,c=1,n=2):
        t=np.arange(f*n)/f
        raw=np.round(13000*np.sin(2*np.pi*440*t)).astype('<i2')
        with wave.open(str(self.p),'wb') as w:
            w.setparams((c,2,f,0,'NONE','NONE'))
            w.writeframes(np.repeat(raw,c).tobytes())
        return raw
    def test_original_exact(self):
        r=self.audio()
        x,reason=load_file(self.p)
        self.assertIsNone(reason)
        np.testing.assert_array_equal(x,r.astype(np.float32)/32768)
    def test_stereo(self):
        for f in [16000,22050,44100,48000,96000]:
            self.audio(f,2)
            x,reason=load_file(self.p)
            self.assertIsNone(reason)
            self.assertEqual((x.dtype,len(x)),(np.float32,32000))
            ref=13000/32768*np.sin(2*np.pi*440*np.arange(len(x))/16000)
            self.assertLess(float(abs(x[80:-80]-ref[80:-80]).max()),.003)
    def test_truncation(self):
        self.audio()
        self.p.write_bytes(self.p.read_bytes()[:-8])
        self.assertEqual(load_file(self.p)[1],'truncated_wav')
    def test_bounded_segments(self):
        r=self.audio(16000,1,18)
        self.assertIsNone(load_file(self.p)[0])
        x,err=load_file(self.p,start=2.5,end=5.5)
        self.assertIsNone(err)
        np.testing.assert_array_equal(x,r[40000:88000].astype('float32')/32768)
        for s,e in [(-1,1),(0,20),(2,2.5),(1,None),(0,float('nan')),(2,1),('1',4),(False,4)]:
            self.assertIsNone(load_file(self.p,start=s,end=e)[0])
    def test_scope(self):
        for s in ['','a','a cat','I saw 2 dogs','Do not. Go now','I am here。','你好 Jim Bob']:
            self.assertIsNotNone(reference_check(s))
        self.assertIsNone(reference_check("I'll go to the store now."))
if __name__=='__main__':unittest.main()
