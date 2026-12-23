"""Fetch public self-supervised alternatives to the same previously chosen offline folder."""
from acquire import *
CAT.update(xls='facebook/wav2vec2-xls-r-300m',xls53='facebook/wav2vec2-large-xlsr-53',mms='facebook/mms-300m')
if __name__=='__main__':
    if sys.argv[1]=='inventory':
        with ThreadPoolExecutor(3) as p:list(p.map(inventory,sys.argv[2:]))
    else:
        for name in sys.argv[2:]:download(sys.argv[1],name)

