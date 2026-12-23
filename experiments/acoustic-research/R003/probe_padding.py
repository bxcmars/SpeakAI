"""A's score cannot depend on the amount of right padding determined by B's length."""
import unittest
from unitnet import *
class Invariance(unittest.TestCase):
    @torch.no_grad()
    def test_padding_does_not_change_real_phones(self):
        with np.load(OUT/'neutral/030120029.npz') as z:
            nv=[torch.tensor(z[k]).unsqueeze(0) for k in ['tar','wi','num','h','cov']]
        length=nv[0].shape[1]
        nv[3]=nv[3].float()
        changes=[]
        for j in [0,1]:
            state=torch.load(OUT/f'newfolds/net{j}_0.pt',map_location='cpu',weights_only=True)
            model=UnitNet(**state['cfg'])
            model.load_state_dict(state['net'])
            model.eval()
            def hold(layer,inputs,values):
                print('padded max',float(values[:,:,length:].abs().max()) if values.size(-1)>length else 0)
                return values.masked_fill(torch.arange(values.size(-1))[None,None,:]>=length,0.)
            model.conv[0].register_forward_hook(hold)
            estimates=[]
            for n in (0,1,17):
                i=torch.arange(length+n).clamp_max(length-1)
                inputs=[x[:,i] for x in nv[:4]]+[nv[4],torch.arange(length+n)[None,:]<length]
                estimates.append(model(*inputs)[0][0].numpy()*YS+Y0)
            changes.append(np.max(abs(np.array(estimates)-estimates[0])))
        self.assertLess(float(max(changes)),.001,msg=str(changes))
if __name__=='__main__':unittest.main()


