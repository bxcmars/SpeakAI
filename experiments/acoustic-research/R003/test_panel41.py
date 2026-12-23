"""Offline parser tests reuse two real short recordings in memory only. They never enter passage training."""
import unittest,csv,io,json
from copy import deepcopy
from pathlib import Path
from frames import MAN,sha
from panel41 import table,align_panel,check_source_id,parse_json
from passage_records import identity
class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d=json.loads(MAN.read_text('utf-8-sig'))
        cls.real=d['recordings'][:2]
    def setUp(self):
        self.schema=dict(format='csv',row='id',speaker='speaker',audio='wav',reference='reference',
                      ratings={q['rater']:q['rater'] for q in self.real[0]['ratings']})
        self.rows=[];self.entries=[]
        for p in self.real:
            panel={q['rater']:q['overall'] for q in p['ratings']}
            self.rows.append(dict(id=p['id'],speaker=p['speaker'],wav=p['wav'],reference=p['reference'],**panel))
            self.entries.append(dict(source_row=p['id'],speaker=p['speaker'],audio=p['wav'],
                       text_sha256=identity(p['reference']),ratings=panel))
    def make(self,rows=None,schema=None):
        rows=self.rows if rows is None else rows
        schema=schema or self.schema
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        return table(buf.getvalue(),schema)
    def test_value_from_source_only(self):
        e=deepcopy(self.entries);expected=e[0].pop('ratings')
        z=align_panel(self.make(),self.schema,e,[0,100])
        self.assertEqual(z[0],expected)
        self.assertEqual(z[1],self.entries[1]['ratings'])
        e[0]['ratings']=e[1]['ratings']
        with self.assertRaisesRegex(ValueError,'ratings_disagree'):align_panel(self.make(),self.schema,e,[0,100])
    def test_duplicate_key_and_missing_row(self):
        with self.assertRaisesRegex(ValueError,'duplicate_json_key'):parse_json('{"a":0,"a":2}')
        with self.assertRaisesRegex(ValueError,'source_exhaustiveness'):align_panel(self.make(),self.schema,self.entries[1:],[0,100])
        with self.assertRaisesRegex(ValueError,'duplicate_source'):align_panel(self.make(self.rows*2),self.schema,self.entries,[0,100])
        with self.assertRaises(ValueError):table('a,a,c\n1,2,3\n',self.schema)
    def test_paired_provenance(self):
        for k in ('audio','text_sha256','speaker'):
            e=deepcopy(self.entries);e[0][k]+='unpaired'
            with self.assertRaisesRegex(ValueError,'source_identity'):align_panel(self.make(),self.schema,e,[0,100])
        s=deepcopy(self.schema)
        raters=list(s['ratings']);s['ratings'][raters[1]]=s['ratings'][raters[0]]
        with self.assertRaisesRegex(ValueError,'reused_column'):align_panel(self.make(),s,self.entries,[0,100])
    def test_long_table_changes_by_identity(self):
        s=deepcopy(self.schema);ids=list(s.pop('ratings'));s.update(rater='who',score='total')
        rows=[{k:v for k,v in row.items() if k not in ids}|dict(who=i,total=row[i]) for row in self.rows for i in reversed(ids)]
        self.assertEqual(align_panel(self.make(rows,s),s,self.entries,[0,100]),[x['ratings'] for x in self.entries])
        with self.assertRaisesRegex(ValueError,'duplicate_source'):align_panel(rows+rows[:1],s,self.entries,[0,100])
        incomplete=rows[:-1]
        with self.assertRaisesRegex(ValueError,'ratings_disagree'):align_panel(incomplete,s,self.entries,[0,100])
    def test_split_and_no_nonfinite(self):
        raw=[x|dict(part='a' if i==0 else 'b') for i,x in enumerate(self.rows)]
        s=self.schema|dict(format='json',rows_key='items',partition='part',partition_value='a')
        data=table(json.dumps(dict(items=raw)),s)
        self.assertEqual(len(align_panel(data,s,self.entries[:1],[0,100])),1)
        raw[0][next(iter(s['ratings']))]='nan'
        with self.assertRaises(ValueError):align_panel(table(json.dumps(dict(items=raw)),s),s,self.entries[:1],[0,100])
        with self.assertRaises(ValueError):parse_json('{"total":NaN}')
        with self.assertRaises(ValueError):align_panel(self.make(),self.schema,self.entries,[True,100])
if __name__=='__main__':unittest.main()
