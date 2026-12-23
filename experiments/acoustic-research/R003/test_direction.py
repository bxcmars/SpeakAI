import numpy as np, unittest
from pathlib import Path
from direction import reverse_evidence
OUT=Path(__file__).resolve().parent
class Playback(unittest.TestCase):
    def test_replay_change(self):
        rows=(OUT/'dir_probe.log').read_text('utf-8-sig').splitlines()[1:]
        self.assertGreater(len(rows),10)
        for line in rows:
            name,t,a,b,*_=line.split()
            self.assertFalse(reverse_evidence(float(a),float(b)),name)
            self.assertTrue(reverse_evidence(float(b),float(a)),name)
    def test_ambiguous(self):
        self.assertFalse(reverse_evidence(-4.,-3.4))
        self.assertFalse(reverse_evidence(.1,.5))
    def test_dev(self):
        a=np.load(OUT/'ori.npz')
        p=np.load(OUT/'direction.npz')
        x=a['x'][a['dev']]
        s=((x-p['avg'])/p['std']).clip(-6,6)@p['w']+p['bias']
        self.assertTrue(all(not reverse_evidence(u,v) and reverse_evidence(v,u) for u,v in s))
if __name__=='__main__':unittest.main()
