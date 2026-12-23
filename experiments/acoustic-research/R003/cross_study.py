"""Compare unseen-speaker training predictions only, including domain-diverse heads."""
from fit5 import *
import sys
def go(key):
    options=['X0 X1','X0 X2','X0 X1 X2 X3','L0 L2 X0 X2','L0 L1 X0 X1','L0 O0 X0 X1','L0 O2 X0 X2','L0 L2 O0 O2 X0 X2']
    study([s.replace('X',key) for s in options],key+'_study.json')
if __name__=='__main__':go(sys.argv[1])
