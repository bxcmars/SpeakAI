import unittest

from experiments.pronunciation.pronunciada_l2arctic import parse_phone_label


class ManualPhoneLabelTests(unittest.TestCase):
    def test_normalizes_spaces_stress_and_letter_case(self):
        self.assertEqual(parse_phone_label(' IH1, IY1,S '), ('IH', 's'))
        self.assertEqual(parse_phone_label('D, sil, d'), ('D', 'd'))
        self.assertEqual(parse_phone_label('AH0'), ('AH', 'correct'))

    def test_additions_and_silence_have_no_canonical_target(self):
        self.assertEqual(parse_phone_label('sil, D, a'), (None, 'a'))
        self.assertEqual(parse_phone_label('sil'), (None, 'correct'))
