import unittest
from article_text34 import parse,align
from contextual36 import proposals,attach

def heard(txt):
    return [dict(text=h,start=round(.3*j,3),end=round(.3*j+.27,3),window=0) for j,h in enumerate(txt.lower().split())]
class ContextCases(unittest.TestCase):
    def test_skip_and_kept_word(self):
        d=parse("Bring the key.\n\nThis was only true yesterday. Tim went home.\n\nOnly it is very late tonight.")
        h=heard("bring the key only it's very late tonight")
        u,z=proposals(d,h)
        self.assertEqual([v['text'] for v in u],"bring the key only it is very late tonight".split())
        self.assertEqual(z[0]['original'],["it's"])
        self.assertEqual(h[4]['text'],"it's")
        self.assertEqual([e['kind'] for e in align(d,u,4)['events']],['possible_paragraph_skip'])
        self.assertTrue(all(v.get('interpolated') for v in u[4:6]))
        self.assertFalse(any(v.get('first_peak_s') for v in u[4:6]))
    def test_ambiguity(self):
        for text,spoken in [
            ("It has just rained. It is just rained.","it's just rained"),
            ("It is this year. It's this year.","it's this year"),
            ("It is ordinary.","it's ordinary"),
            ("Jim is always late.","jim's always late"),
            ("It is fairly cold.","it's not warm"),
            ("She. Is very happy.","she's very happy"),
            ("He had bought bread.","he's bought bread")]:
            with self.subTest(text=text):self.assertEqual(proposals(parse(text),heard(spoken))[1],[])
    def test_time_and_context(self):
        d=parse("It has just snowed. It is still cold. She would like it.")
        h=heard("it's just snowed it's still cold she'd like it")
        out,z=proposals(d,h)
        self.assertEqual([w['text'] for w in out],"it has just snowed it is still cold she would like it".split())
        self.assertEqual(len(z),3)
        h[0]['end']=.001
        self.assertEqual(proposals(d,h)[0][0]['text'],"it's")
        h[0]['end']=.25;h[1]['start']=.04
        self.assertEqual(proposals(d,h)[0][0]['text'],"it's")
    def test_no_artificial_join(self):
        d=parse("My sister's red book is here.")
        h=heard("my sister is red book is here")
        self.assertEqual(proposals(d,h),(h,[]))
    def test_old_forms_and_real_errors(self):
        d=parse("I will come later. He has changed his coat.")
        h=heard("I'll come later he's changed his hat")
        r={'document':d,'observed':h,'spoken_forms':[]}
        self.assertTrue(attach(r,5.0))
        self.assertEqual(len(r['spoken_forms']),2)
        self.assertEqual(r['raw_asr_words'],h)
        self.assertEqual([e['kind'] for e in r['content']['events']],['possible_substitution'])
        self.assertEqual(r['content']['events'][0]['heard'],['hat'])
        self.assertEqual(r['spoken_forms'][1]['raw_first'],3)
        self.assertEqual(r['spoken_forms'][1]['first'],4)
if __name__=='__main__':unittest.main()
