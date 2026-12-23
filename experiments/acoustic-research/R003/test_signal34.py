"""Waveform controls exercise timing and pitch only. They have no human grade."""
import numpy as np,unittest,math
from article_signal34 import Tracks,plan,crop,prosody,boundary,word_pace,join_words,acoustic_time
def wav(hz=165):
    t=np.arange(16000,dtype=float)/16000
    return (.25*np.sin(2*np.pi*hz*t)).astype('float32')
def word(label,t):return dict(text=label,start=t,end=t+.32)
class Audio(unittest.TestCase):
    def test_tone(self):
        x=np.concatenate([wav(),np.zeros(8000,'float32'),wav(220)])
        r=Tracks(x)
        row=prosody(r,0,1)
        self.assertAlmostEqual(row['median_hz'],165,delta=.9)
        b=boundary(r,.92,1.58)
        self.assertAlmostEqual(b['quiet_seconds'],.5,delta=.03)
        self.assertAlmostEqual(b['pitch_reset_st'],12*math.log2(220/165),delta=.25)
        self.assertLessEqual(b['replay_seconds'][0],.92)
        self.assertGreaterEqual(b['replay_seconds'][1],1.58)
        self.assertEqual(prosody(r,1.1,1.4)['median_hz'],None)
    def test_layout(self):
        for n in (7,21,24,25,37,46,60,65,96,184):
            x=np.tile(wav(),n);r=Tracks(x,pitch=False)
            lay=plan(r)
            self.assertEqual(lay[0][0],0)
            self.assertEqual(lay[-1][1],len(x))
            for i,(a,b,c,d) in enumerate(lay):
                self.assertTrue(0<=a<=c<d<=b<=len(x))
                self.assertLessEqual(b-a,27*16000)
                self.assertEqual(a%320,0)
                if i:self.assertEqual(lay[i-1][3],c)
    def test_repeated_word_survives(self):
        a=[word('A',1),word('boat',1.4),word('boat',1.8),word('sails',2.3)]
        b=[word('boat',1.46),word('boat',1.88),word('sails',2.33),word('away',2.8)]
        z,note=join_words(a,b,1.71)
        self.assertEqual([w['text'] for w in z],['A','boat','boat','sails','away'])
        self.assertTrue(note['anchored'])
    def test_no_speech(self):
        r=Tracks(np.zeros(32000,'float32'))
        self.assertIsNone(prosody(r,0,2)['median_hz'])
        self.assertIsNone(word_pace(r,0,2,0,[])['words_per_minute'])
if __name__=='__main__':unittest.main()
