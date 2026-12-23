import unittest,copy
from recovery39 import candidate,attach
def mock():
    sent=dict(index=0,first=0,stop=3,state='not_located',source_range_seconds=None,reason='no_reliable_anchor',acoustic_words=0)
    return dict(audio=dict(seconds=2.),sentences=[sent],segments=[],whole_score=None,official_score=None,
        observed=[dict(start=.1,end=.42),dict(start=.5,end=.83),dict(start=.9,end=1.3)],
        content={'links':[dict(observed=i,mode='substituted') for i in range(3)]},
        phonetic_coverage=dict(status='measured',words=[dict(expected=4,support=2,range_seconds=[.2,.31]),
            dict(expected=3,support=2,range_seconds=[.61,.78]),dict(expected=5,support=3,range_seconds=[1.02,1.14])]))
class Recovery(unittest.TestCase):
    def test_local_with_no_credit(self):
        q=mock();z=copy.deepcopy(q)
        self.assertEqual(attach(q),[0])
        self.assertEqual(q['sentences'][0]['review_only_seconds'],[0.,1.5])
        self.assertIsNone(q['sentences'][0]['source_range_seconds'])
        for k in ('segments','content','whole_score','official_score'):self.assertEqual(q[k],z[k])
    def test_not_a_skip_guess(self):
        q=mock()
        for t in q['content']['links']:t['observed']=None;t['mode']='omitted'
        self.assertEqual(attach(q),[])
    def test_misaligned_and_wrong_phone(self):
        q=mock();q['phonetic_coverage']['words'][2]['range_seconds']=[1.85,1.93]
        self.assertEqual(attach(q),[])
        q=mock();q['phonetic_coverage']['words'][0].update(support=0,range_seconds=None)
        self.assertEqual(attach(q),[])
        q=mock();q['sentences'][0]['reason']='no_corresponding_speech'
        self.assertEqual(attach(q),[])
    def test_no_proof_from_asr_alone(self):
        z=mock();del z['phonetic_coverage']
        self.assertEqual(attach(z),[])
        z=mock();z['phonetic_coverage']['words'][0]['expected']=0
        self.assertEqual(attach(z),[])
if __name__=='__main__':unittest.main()
