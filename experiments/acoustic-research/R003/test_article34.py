"""Behavioral tests for offline article evidence. All offsets use the original file clock."""
import unittest,math,random
from article_text34 import parse,align,paired,partition,normalize,spoken_forms
def timed(text):
    return [dict(text=w,start=round(.4*i+.1,3),end=round(.4*i+.39,3)) for i,w in enumerate(text.split())]
def case(text,heard):
    doc=parse(text);sounds=timed(heard)
    return doc,align(doc,sounds,len(sounds)*.4+.4)
class ReferenceTest(unittest.TestCase):
    def test_source(self):
        text="Dr. Green can't go. The train left!\n\nI’m twenty-one today."
        d=parse(text)
        self.assertEqual(len(d['sentences']),3)
        self.assertEqual(len(d['paragraphs']),2)
        self.assertEqual([w['index'] for w in d['words']],list(range(11)))
        self.assertEqual([text[w['start_char']:w['end_char']] for w in d['words']][-4:],['I’m','twenty','one','today'])
        self.assertEqual(d['words'][7]['text'],"i'm")
        self.assertEqual(d['words'][7]['paragraph'],1)
    def test_soft_wrap(self):
        text="We will come\r\nback tomorrow.\r\nThe store is open."
        d=parse(text)
        self.assertEqual([(r['first'],r['stop']) for r in d['paragraphs']],[(0,5),(5,9)])
        self.assertEqual(len(d['sentences']),2)
    def test_empty(self):
        for text in ('   ','..','没有英语'):
            with self.assertRaises(ValueError):parse(text)
    def test_identical(self):
        d,r=case("Follow the old road. Turn right at the school.","follow the old road turn right at the school")
        self.assertEqual(r['events'],[])
        self.assertEqual(r['counts']['matched'],9)
    def test_no_false_fill(self):
        text="She spoke softly. The light went out. We'll try again."
        d=parse(text);obs=timed("she spoke softly we will try again")
        words,changes=spoken_forms(d,obs)
        r=align(d,words,3.)
        self.assertEqual([q['kind'] for q in r['events']],['possible_sentence_skip'])
        self.assertEqual(changes[0]['original'],['we','will'])
        self.assertEqual(changes[0]['aligned'],["we'll"])
        self.assertEqual(words[3]['end'],obs[4]['end'])
        self.assertEqual(obs[3]['text'],'we')
    def test_spelling_both_forms(self):
        r=parse("We will try. We’ll try.")
        obs=timed("we will try we'll try")
        out,changes=spoken_forms(r,obs)
        self.assertEqual(changes,[])
        self.assertEqual([u['text'] for u in out],[u['text'] for u in obs])
    def test_joined_spelling(self):
        d=parse("We will try again.")
        obs=timed("we'll try again")
        words,changes=spoken_forms(d,obs)
        self.assertEqual(len(words),4)
        self.assertTrue(words[0]['interpolated'])
        self.assertEqual(words[1]['end'],obs[0]['end'])
        self.assertEqual(align(d,words,1.3)['counts']['matched'],4)
    def test_skip(self):
        txt="A small house stood there.\nA red bus went past. No one got off.\nThe next bus was ours."
        d,r=case(txt,"a small house stood there the next bus was ours")
        self.assertEqual([q['kind'] for q in r['events']],['possible_paragraph_skip'])
        p=r['events'][0]
        self.assertEqual(p['reference_indices'],list(range(5,14)))
        self.assertLess(p['replay_seconds'][0],2.)
        self.assertGreater(p['replay_seconds'][1],2.2)
        self.assertEqual(r['counts']['matched'],10)
        self.assertEqual(r['counts']['omitted'],9)
        self.assertEqual(r['counts']['reference'],19)
    def test_first_and_last(self):
        txt="Time moves on. We know this. Birds fly south."
        d,r=case(txt,"we know this")
        self.assertEqual([e['kind'] for e in r['events']],['possible_sentence_skip']*2)
        self.assertEqual(r['events'][0]['replay_seconds'][0],0.)
        self.assertEqual(r['events'][-1]['replay_seconds'][1],1.6)
    def test_phrase(self):
        _,r=case("A bright blue boat sailed away.","a bright blue bright blue boat sailed away")
        self.assertEqual([e['kind'] for e in r['events']],['possible_repetition'])
        self.assertEqual(r['events'][0]['heard'],['bright','blue'])
        self.assertEqual(r['links'][1]['observed'],3)
    def test_restart_after_substitution(self):
        _,r=case("Death came with suddenness. We will watch our chances.",
            "death came with sadness we will she turned we will watch our chances")
        e=r['events']
        self.assertEqual([(x['kind'],x['before_index']) for x in e],[('possible_substitution',3),('possible_self_correction',4)])
        self.assertEqual(e[0]['heard'],['sadness'])
        self.assertEqual(e[1]['heard'],['we','will','she','turned'])
    def test_noisy_repeat(self):
        _,r=case("She turned in at the hotel. The next bus was ours.",
          "she turned in and at a hotel she turned in and at a hotel the next bus was ours")
        rep=[e for e in r['events'] if e['kind']=='possible_repetition']
        self.assertEqual(len(rep),1)
        self.assertEqual(rep[0]['observed_indices'],list(range(7)))
        self.assertEqual(rep[0]['before_index'],0)
    def test_deliberate_phrase(self):
        _,r=case("By and by, we will, we will go home.","by and by we will we will go home")
        self.assertEqual(r['events'],[])
    def test_restart(self):
        _,r=case("A bright blue boat sailed away.","a bright red i mean bright blue boat sailed away")
        self.assertEqual([e['kind'] for e in r['events']],['possible_self_correction'])
        self.assertEqual(r['counts']['matched'],6)
    def test_unremarkable_addition(self):
        _,r=case("We read after class.","we read quickly after class")
        self.assertEqual([e['kind'] for e in r['events']],['possible_addition'])
    def test_mixed(self):
        _,r=case("We read aloud after class. I can see the trees.","we read after class i can hear the trees")
        self.assertEqual([e['kind'] for e in r['events']],['possible_omission','possible_substitution'])
        self.assertEqual([e['reference_indices'] for e in r['events']],[[2],[7]])
    def test_invalid(self):
        for heard in ('','into a field where nobody lived'):
            d,r=case('John noticed nothing particular.',heard)
            self.assertFalse(r['supported'])
    def test_walk(self):
        rng=random.Random(68439)
        for _ in range(70):
            a=rng.choices('abcoa',k=rng.randrange(1,50));b=rng.choices('abopa',k=rng.randrange(0,50))
            p=paired(a,b,set())
            self.assertEqual([i for i,j in p if i is not None],list(range(len(a))))
            self.assertEqual([j for i,j in p if j is not None],list(range(len(b))))
            self.assertTrue(all(i is not None or j is not None for i,j in p))
    def test_expected_repetition(self):
        _,r=case("The cat that that boy likes is here.","the cat that that boy likes is here")
        self.assertEqual(r['events'],[])
    def test_compound(self):
        _,r=case("I can't stay. One more hour.","i can’t stay 1 more hour")
        self.assertEqual(r['counts']['matched'],6)
        self.assertEqual(r['events'],[])
    def test_windows(self):
        for n in range(3,155):
            d=parse(' '.join(['there']*n)+'.')
            parts=partition(d,0,n,{})
            self.assertEqual([i for a,b in parts for i in range(a,b)],list(range(n)))
            self.assertTrue(all(3<=b-a<=10 for a,b in parts))
    def test_clause(self):
        d=parse("If it rains very hard today, we can stay in the house tonight.")
        self.assertEqual(partition(d,0,13,{}),[(0,6),(6,13)])
if __name__=='__main__':unittest.main()
