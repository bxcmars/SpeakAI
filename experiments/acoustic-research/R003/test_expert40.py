"""No fabricated grade manifests. Exercise exclusion with existing, ungraded assets."""
import unittest,json
from overlap40 import OUT,A
from expert40 import inventory,guard,foreign,eligible_audio,check_pairs,card
class Checks(unittest.TestCase):
    def test_existing_indices(self):
        x=inventory()
        self.assertEqual(x['known_records'],10023)
        self.assertEqual(x['available_passage_panels_in_audited_sets'],0)
        self.assertFalse(x['whole_scoring_enabled'])
        self.assertEqual(x['short_scope_only'],5000)
    def test_do_not_recycle(self):
        path=json.loads((OUT/'cli40-n210.json').read_text('utf-8-sig'))['receipt']
        with self.assertRaisesRegex(ValueError,'prior_waveform'):eligible_audio(path,guard())
        self.assertEqual(len(foreign(guard())),2)
    def test_provenance_guards(self):
        for domain in ('spontaneous','short_sentence','nativeness','derived_mean','constructed_passage'):
            with self.assertRaises(ValueError):card({'task':domain})
        with self.assertRaises(ValueError):card({'task':'whole_reading','score':'prosody'})
    def test_independent_pairing(self):
        a=dict(id='one',pcm='x',wave='xy',speaker='a',text='test',version='a')
        b=a|dict(id='two',pcm='z',wave='yz')
        pairs=[['one','two']]
        self.assertEqual(check_pairs([a,b],pairs),[(0,1)])
        for key in ('text','version','speaker'):
            with self.assertRaises(ValueError):check_pairs([a,b|{key:'changed'}],pairs)
        for key in ('pcm','wave'):
            with self.assertRaises(ValueError):check_pairs([a,b|{key:a[key]}],pairs)
        with self.assertRaises(ValueError):check_pairs([a,b],pairs+[['two','one']])
if __name__=='__main__':unittest.main()
