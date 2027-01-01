import test from 'node:test';
import assert from 'node:assert/strict';
import {matches, reviewNote, reviewSummary} from '../web/app/integrity.mjs';

const finding = {kind:'suspected_omission',start_offset:10,end_offset:15,context:{start_seconds:1,end_seconds:2}};
const event = {kind:'omission',start:10,end:15,seconds:[1.1,2.2]};

test('joint review requires the same word occurrence and time', () => {
  assert.ok(matches(finding,event));
  assert.ok(!matches(finding,{...event,start:16,end:21}));
  assert.ok(!matches(finding,{...event,seconds:[3,4]}));
  assert.match(reviewNote(finding,event,[]), /尚无独立/);
  assert.match(reviewNote(finding,{...event,phone:'conflicting_phones'},[]), /识别偏差/);
  assert.match(reviewNote(finding,{...event,phone:'phones_sparse'},[]), /很少/);
  assert.match(reviewNote(finding,null,[[10,15,[1.2,1.6]]]), /出入/);
  assert.match(reviewNote(finding,null,[]), /不足/);
});

for (const kind of ['addition','repetition','substitution']) {
  test('match spoken text for ' + kind, () => {
    const f = {...finding,kind:'suspected_'+kind,spoken:'read'};
    assert.ok(matches(f,{...event,kind,heard:'Read'}));
    assert.ok(!matches(f,{...event,kind,heard:'bread'}));
  });
}

test('reading summary considers both transcript and acoustic findings', () => {
  assert.equal(reviewSummary([], []), '本次朗读未发现漏读、读错词、多读或重复。');
  for (const [asr, acoustic] of [[[finding], []], [[], [event]], [[finding], [event]]]) {
    assert.match(reviewSummary(asr, acoustic), /回听/);
    assert.doesNotMatch(reviewSummary(asr, acoustic), /未发现/);
  }
});
