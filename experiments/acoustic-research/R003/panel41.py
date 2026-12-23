"""Bind the study manifest to the actual original unaggregated rating table."""
from pathlib import Path
import csv,io,json,math,re
from passage_records import identity
from rated40 import check_matrix

def ensure(ok,name):
    if not ok:raise ValueError(name)
def parse_json(text):
    def unique(pairs):
        d={}
        for k,v in pairs:
            ensure(k not in d,'duplicate_json_key')
            d[k]=v
        return d
    def reject(k):raise ValueError('invalid_json_constant')
    return json.loads(text,object_pairs_hook=unique,parse_constant=reject)
def table(text,schema):
    fmt=schema.get('format')
    if fmt in ('csv','tsv'):
        c=csv.reader(io.StringIO(text,newline=''),delimiter=',' if fmt=='csv' else '\t',strict=True)
        header=next(c,[])
        ensure(header and len(header)==len(set(header)) and all(s.strip() for s in header),'duplicate_or_empty_header')
        rows=[dict(zip(header,line,strict=True)) for line in c if line]
    elif fmt=='json':
        rows=parse_json(text)
        if schema.get('rows_key'):
            ensure(isinstance(rows,dict),'missing_json_collection')
            rows=rows.get(schema['rows_key'])
    elif fmt=='jsonl':
        rows=[parse_json(line) for line in text.splitlines() if line.strip()]
    else:raise ValueError('unsupported_source_table')
    ensure(isinstance(rows,list) and rows and all(isinstance(r,dict) for r in rows),'invalid_ratings_table')
    ensure(('partition' in schema)==('partition_value' in schema),'incomplete_partition')
    if 'partition' in schema:
        col=schema['partition']
        ensure(all(col in r and r[col] is not None for r in rows),'missing_source_partition')
        rows=[r for r in rows if token(r[col])==token(schema['partition_value'])]
        ensure(rows,'empty_partition')
    return rows
def token(v):
    ensure(type(v) in (str,int) and str(v)==str(v).strip() and str(v) and not any(ord(c)<32 for c in str(v)),'missing_source_key')
    return str(v)
def number(v):
    if isinstance(v,str):
        ensure(re.fullmatch(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?',v.strip()) is not None,'non_numeric_rating')
        v=float(v)
    ensure(type(v) in (float,int) and math.isfinite(v),'non_numeric_rating')
    return float(v)
def check_source_id(src,sch,rec):
    ensure(token(src.get(sch['row']))==rec['source_row'] and token(src.get(sch['speaker']))==rec['speaker'],'source_identity_mismatch')
    if 'audio' in sch:
        original=token(src.get(sch['audio']))
        ensure(original.replace(chr(92),'/')==rec['audio'].replace(chr(92),'/'),'source_identity_mismatch')
    if 'wave_sha256' in sch:ensure(src.get(sch['wave_sha256'])==rec['wave_sha256'],'source_identity_mismatch')
    if 'reference' in sch:
        value=src.get(sch['reference'])
        ensure(isinstance(value,str) and value.strip() and identity(value)==rec['text_sha256'],'source_identity_mismatch')
    if 'text_sha256' in sch:ensure(src.get(sch['text_sha256'])==rec['text_sha256'],'source_identity_mismatch')
def align_panel(rows,sch,entries,scale):
    ensure(isinstance(scale,list) and len(scale)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in scale)
           and scale[0]<scale[1],'unknown_original_scale')
    ensure(isinstance(sch,dict) and {'speaker','row'}<=sch.keys() and ('audio' in sch or 'wave_sha256' in sch)
           and ('reference' in sch or 'text_sha256' in sch),'missing_source_binding')
    wide='ratings' in sch
    meta=[token(sch[k]) for k in ('row','speaker','audio','wave_sha256','reference','text_sha256','partition') if k in sch]
    if wide:
        mapping=sch['ratings']
        ensure(isinstance(mapping,dict) and mapping and all(isinstance(q,str) and q.strip() for q in mapping)
                  and 'rater' not in sch and 'score' not in sch,'bad_rater_mapping')
        cols=meta+[token(f) for f in mapping.values()]
    else:
        cols=meta+[token(sch.get(k)) for k in ('rater','score')]
    ensure(len(cols)==len(set(cols)),'reused_column')
    idx={token(e.get('source_row')):e for e in entries}
    ensure(idx and len(idx)==len(entries),'duplicate_source_assignment')
    observed={}
    for r in rows:
        name=token(r.get(sch['row']))
        ensure(name in idx,'source_exhaustiveness')
        check_source_id(r,sch,idx[name])
        raw=observed.setdefault(name,{})
        pairs=mapping.items() if wide else [(token(r.get(sch['rater'])),sch['score'])]
        for person,key in pairs:
            ensure(person not in raw,'duplicate_source_rating')
            raw[person]=number(r.get(key))
    ensure(set(idx)==set(observed),'source_exhaustiveness')
    panels=[]
    for rec in entries:
        raw=observed[rec['source_row']]
        check_matrix([raw],*scale)
        if 'ratings' in rec:
            witness=rec['ratings']
            ensure(isinstance(witness,dict) and all(type(v) in (int,float) for v in witness.values())
                     and witness==raw,'ratings_disagree_with_origin')
        panels.append(raw)
    return panels
def original_panel(path,d):
    sch=d.get('source_schema')
    ensure(isinstance(sch,dict),'missing_source_schema')
    return align_panel(table(Path(path).read_text('utf-8-sig'),sch),sch,d['records'],d['scale'])

