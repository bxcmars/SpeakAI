import copy,unittest
from whole37 import features, support_notes
def sample():
    return dict(official_score=None,whole_score=None,research_score=None,
        document={'sentences':[dict(first=0,stop=3,index=0),dict(first=3,stop=5,index=1)]},
        content={'events':[dict(id='issue-0001',kind='possible_sentence_skip',reference_indices=[3,4])]},
        overview=dict(matched_words=2,unlocated_words=3,reference_words=5,
            pace=dict(active_span_seconds=3.2,ctc_vowel_peaks=5,internal_pause_seconds=.2,pause_share=.0625,inter_vowel_npvi=35),
            prosody=dict(span_st=3.77)),
        segments=[dict(research_score=81.4),dict(research_score=57.4)],sentences=[],
        transitions=[dict(quiet_seconds=.2,pitch_reset_st=-3,kind='sentence')],
        phonetic_coverage={'status':'measured','matched':6,'expected':15,'observed':7,'unknown_words':0,
          'unsupported_sentences':[1],'longest_unsupported_words':2,
          'sentences':[dict(index=0,support=6,expected=7,sparse=False),dict(index=1,support=0,expected=8,sparse=True)],
          'words':[dict(support=n,expected=m) for n,m in [(2,2),(1,2),(3,3),(0,4),(0,4)]]})
class Whole(unittest.TestCase):
    def test_no_asr_points(self):
        r=sample();q=copy.deepcopy(r)
        q['overview'].update(matched_words=5,unlocated_words=0)
        q['content'].update(counts={'match':1},events=[],confidence=1.)
        q['overview']['pace'].update(words_per_minute=892,observed_tokens=344)
        q['word_error_rate']=.99
        f=features(r)
        self.assertEqual(f,features(q))
        self.assertEqual(f['ctc_supported_share'],.4)
        self.assertEqual(f['longest_gap_share'],.4)
        self.assertAlmostEqual(f['vowel_events_per_active_s'],5/3)
        self.assertNotIn('score',f)
    def test_independent_windows(self):
        r=sample()
        self.assertEqual(support_notes(r)[0]['cue'],'phones_sparse')
        a=r['phonetic_coverage']['sentences'][1]
        a.update(support=7,sparse=False)
        self.assertEqual(support_notes(r)[0]['cue'],'conflicting_phones')
        a.update(support=2,sparse=False)
        self.assertEqual(support_notes(r)[0]['cue'],'unresolved')
    def test_missing_not_zero(self):
        r=sample();r['phonetic_coverage']['status']='sequence_too_long';r['segments']=[];r['transitions']=[]
        a=features(r)
        for key in ['ctc_supported_share','local_p10','transition_p90_s','pitch_reset_abs_p50_st']:
            self.assertIsNone(a[key])
        self.assertEqual(support_notes(r),[])
        self.assertIsNone(features(dict(state='withheld')))
    def test_preserve_tail(self):
        r=sample();q=copy.deepcopy(r)
        q['segments']=[dict(research_score=69.4)]*2
        self.assertLess(features(r)['local_p10'],features(q)['local_p10'])
        self.assertEqual(features(r)['local_p50'],features(q)['local_p50'])
        self.assertEqual(features(r)['pitch_reset_abs_p50_st'],3)
if __name__=='__main__':unittest.main()
