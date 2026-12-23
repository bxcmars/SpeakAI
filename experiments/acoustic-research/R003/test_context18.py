import unittest
from context18 import contextual_quality,qualified,follow
def supports(n,m,extra=0,miss=0,sub=0,outside=0,block=None):
    return dict(n=n,match=m,extra=extra,miss=miss,sub=sub,outside=outside,block=block)
class Crop(unittest.TestCase):
    def test_not_relaxing_original_blocked(self):
        for r in ['silence','clipping','unreliable_speech_spectrum','attenuated_clipping','insufficient_speech',
                 'level_too_low','alignment_not_supported','unusual_playback_direction','wrong_text']:
            self.assertEqual(contextual_quality(r,True),r)
            self.assertFalse(follow(r,False))
        self.assertEqual(contextual_quality('insufficient_level_contrast',False),'insufficient_level_contrast')
        self.assertIsNone(contextual_quality('insufficient_level_contrast',True))
    def test_corroboration(self):
        for x in [supports(4,3,miss=1),supports(3,3),supports(5,5,extra=1)]:self.assertTrue(qualified(x))
        for x in [supports(3,2,miss=1), supports(4,3,sub=1,extra=1),supports(4,4,outside=1),supports(4,4,extra=2),
                  supports(4,2,miss=2),supports(5,5,block='any'),supports(3,0),supports(0,0)]:self.assertFalse(qualified(x))
    def test_scope(self):
        self.assertFalse(follow(None,False))
        self.assertTrue(follow('possible_incomplete_reading',False))
        self.assertTrue(follow('no_spoken_words',False))
        self.assertTrue(follow('insufficient_level_contrast',True))
        self.assertFalse(follow('insufficient_level_contrast',False))
        self.assertFalse(follow('reading_needs_reference_check',True))
if __name__=='__main__':unittest.main()
