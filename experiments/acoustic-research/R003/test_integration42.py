"""Source, replay and absence-of-release checks based exclusively on local evidence."""
import json,unittest,copy
from pathlib import Path
from expert40 import inventory,guarded_sources,eligible_audio,compatible_measurement,read_json,versions
from passage_records import read_back,identity,digest
from scope41 import scope
from inspect42 import inspect,metadata
D=Path(__file__).resolve().parent/'passage34'
class Evidence(unittest.TestCase):
    def test_extension_cannot_become_new_human_data(self):
        k=guarded_sources();inv=inventory()
        self.assertEqual(inv['screened_records_including_addendum'],10024)
        self.assertEqual(inv['distinct_pcm_including_addendum'],10019)
        self.assertEqual(inv['available_passage_panels_in_audited_sets'],0)
        self.assertFalse(inv['whole_scoring_enabled'])
        self.assertIn('panel41.py',versions())
        for f in ['long42/cuda.json','long42/expanded-cuda.json']:
            ref=read_json(D/f)['receipt']
            with self.assertRaisesRegex(ValueError,'prior_waveform'):eligible_audio(ref,k)
            m=read_back(ref)['measurement']
            self.assertTrue(compatible_measurement(m,read_json(D/'protocol40.json')))
            bad=m|{'code':m['code']|{'reading40.py':'changed'}}
            self.assertFalse(compatible_measurement(bad,read_json(D/'protocol40.json')))
            self.assertFalse(compatible_measurement(m|{'model':'other'},read_json(D/'protocol40.json')))
    def test_no_original_clip_or_local_score_changes(self):
        target=metadata()
        base,a=inspect('cuda',target);fresh,b=inspect('expanded-cuda',target)
        for k in ('segments','sentences','content','speech_breaks','transitions','observed'):
            self.assertEqual(a[k],b[k])
        self.assertFalse(base['phonetic_checks'])
        self.assertTrue(fresh['phonetic_checks'] and fresh['content_checks'])
        self.assertEqual(fresh['center_inside']['n'],302)
        self.assertEqual(fresh['sparse_sentences'],[61,62,63,64,65,233])
        self.assertEqual(fresh['skips_with_credit'],[])
        self.assertEqual(len(fresh['clips']),12)
        self.assertFalse(fresh['coverage_warning'])
        self.assertIsNone(fresh['article_grade'])
    def test_intermediate_experiments_stay_off(self):
        folder=D/'scope41'
        self.assertFalse(read_json(folder/'word_review.json')['apply_order'])
        self.assertFalse(read_json(folder/'cue_results.json')['continue_research'])
        for grp,x in read_json(folder/'results.json')['groups'].items():
            for r in x['rows'].values():
                self.assertFalse(r['article_grade_enabled']);self.assertIsNone(r['whole_score'])
                self.assertEqual(r['reference'],sum(r[k] for k in ('acoustic','no_reference_alignment','observed_without_evidence','unassessable')))
    def test_original_lock(self):
        cfg=read_json(D/'protocol40.json')
        for f,h in (cfg['program']|cfg['config']['versions']).items():self.assertEqual(digest(D.parent/f),h)
        self.assertTrue(cfg['no_article_grades'])
if __name__=='__main__':unittest.main()
