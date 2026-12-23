"""Experimental speech-presence and frequency-concentration tests. Not score inputs."""
from corpus import *
VAD=OUT/'external/silero-6.3/silero_vad.onnx'
class Voice:
    def __init__(self,path=VAD):
        import onnxruntime as ort
        o=ort.SessionOptions()
        o.intra_op_num_threads=1
        o.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(path),sess_options=o,providers=['CPUExecutionProvider'])
    def frames(self,x):
        inp=np.pad(x.astype('float32'),(64,(-len(x))%512))
        sr=np.array(16000,dtype='int64')
        state=np.zeros((2,1,128),'float32')
        values=[]
        for i in range(0,len(x),512):
            y,state=self.net.run(None,{'input':inp[i:i+576][None,:],'sr':sr,'state':state})
            values.append(float(y[0,0]))
        return np.array(values)
    def describe(self,x):
        values=self.frames(x)
        # Spectral concentration of the highest-power 4-bin band on high energy windows.
        t=x[:len(x)//512*512].reshape(-1,512)
        e=(t*t).mean(1)
        t=t[e>=np.percentile(e,70)]
        a=abs(np.fft.rfft(t*np.hanning(512),axis=-1))**2
        sums=a.sum(1)+1e-14
        band=np.lib.stride_tricks.sliding_window_view(a,4,axis=1).sum(2)
        tonal=band.mean(0).max()/sums.mean()
        white=np.median(np.exp(np.mean(np.log(a+1e-15),axis=1))/(a.mean(1)+1e-15))
        return np.array([sum(values>=.5)*.032,np.mean(values>=.5),sum(values>=.2)*.032,np.mean(values),values.max(),tonal,white],float)
def collect():
    import sys
    sys.path.insert(0,str(OUT/'SpeakAI-Score'))
    from stress import cases,choose
    voice=Voice()
    rows=[r for r in load_rows() if r['part']=='dev']
    x=np.array([voice.describe(read(DATA/r['wav'])) for r in rows])
    print('dev q0,1,5,50,95,99,100');print(np.percentile(x,[0,1,5,50,95,99,100],axis=0).round(3),flush=True)
    d={}
    for r in choose('dev',2):
        for case,signal in cases(r):
            signal=np.clip(np.rint(signal*32768),-32768,32767).astype('float32')/32768
            d.setdefault(case,[]).append(voice.describe(signal))
    np.savez(OUT/'voice_dev.npz',dev=x,**d)
    for k,arr in d.items():
        a=np.array(arr)
        print(k,'med',np.round(np.median(a,0),3),'allow',np.sum((a[:,0]>=.24)&(a[:,5]<.90)&(a[:,6]<.30)),len(a),flush=True)
if __name__=='__main__':collect()
