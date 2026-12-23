from r002 import *
h=dict(json.loads(line) for line in (out/'r002allhub.jsonl').read_text().splitlines())
assert set(h)=={z['id'] for rows in sets for z in rows}
compare(h)
