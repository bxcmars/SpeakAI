"""Diagnose discrepancies in stored article word decisions on two matching clips."""
from article_engine34 import HERE,sys
from score import Scorer,load_file
from passage_records import read_back
from inspect42 import S,metadata,read
import numpy as np
class Probe(Scorer):
    def estimate(self,z,*a):
        ans=super().estimate(z,*a)
        self.cues=ans[1];self.corroboration=z['risk'][:,1]
        return ans
def run():
    metadata();signal,bad=load_file(S/'trial.wav',maximum=1200.)
    assert not bad
    data=[read_back(read(S/('expanded-'+dev+'.json'))['receipt'])['measurement'] for dev in ('cpu','cuda')]
    for dev,r in zip(('cpu','cuda'),data):
        api=Probe(dev)
        for i,j in ((141,1090),(289,2197)):
            g=r['segments'][i];a,b=g['source_range_seconds']
            assert data[0]['segments'][i]['source_range_seconds']==data[1]['segments'][i]['source_range_seconds']
            v=api.score_signal(signal[round(a*16000):round(b*16000)],g['reference'],a)
            assert g['research_score']==v['research_score']
            z=j-g['first']
            print(dev,j+1,'range',a,b,'review_threshold',api.config['review_cut'],'observed',round(api.cues[z],8),
                'auxiliary_threshold',.50,'observed',round(float(api.corroboration[z]),8),'score',v['research_score'],flush=True)
        del api
if __name__=='__main__':run()
