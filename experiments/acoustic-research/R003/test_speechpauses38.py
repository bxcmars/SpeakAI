"""Gap arithmetic and attribution. The two real manual pause times are not used as parameters."""
import unittest,numpy as np
from speechpauses38 import intervals,extend

class PauseTests(unittest.TestCase):
    def test_inside_only(self):
        x=np.r_[np.zeros(9),np.ones(6),np.zeros(9),np.ones(6),np.zeros(9)]
        self.assertEqual(intervals(x),[(.48,.768)])
        self.assertFalse(intervals(np.zeros(99)))
        self.assertFalse(intervals(np.r_[np.ones(5),np.zeros(7),np.ones(9)]))
    def test_hysteresis(self):
        self.assertEqual(intervals(np.r_[np.ones(6),.3,np.full(7,.47),np.ones(7)]),[(.192,.448)])
        self.assertEqual(intervals(np.r_[np.ones(6),np.full(8,.47),np.ones(7)]),[])
        with self.assertRaises(ValueError):intervals(np.r_[np.nan,0.])
    def test_no_double_credit(self):
        e={'kind':'sentence','quiet_seconds':.18,'quiet_range_seconds':[.42,.60],'replay_seconds':[.15,.97]}
        row={'audio':{'seconds':1.12},'transitions':[e.copy(),e.copy()],
             'overview':{'pace':{'active_span_seconds':.95}},'segments':[{'research_score':56}]}
        extend(row,np.r_[np.ones(12),np.zeros(10),np.ones(13)])
        self.assertEqual(sum(t.get('speech_break_seconds') is not None for t in row['transitions']),1)
        self.assertEqual(row['transitions'][0]['quiet_range_seconds'],[.42,.60])
        self.assertEqual(row['segments'][0]['research_score'],56)
        self.assertEqual(row['speech_breaks'][0]['range_seconds'],[.384,.704])
        self.assertEqual(row['speech_breaks'][0]['seconds'],.32)
    def test_no_unstable_vocal_edge(self):
        self.assertEqual(intervals(np.r_[np.ones(2),np.zeros(11),np.ones(8)]),[])
        self.assertEqual(intervals(np.r_[np.ones(11),np.zeros(12),np.ones(2)]),[])
if __name__=='__main__':unittest.main()
