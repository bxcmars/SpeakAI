from encoder32 import *
d=load_data('train')
top=LastFour('thaw').cuda()
stage=heads(0)
print('position',top.position.shape)
@torch.no_grad()
def check(a,masked=True):
    x,l,ix,u,_=tensors(d,a)
    v=top(x,l,ix)
    old=u[3][:,:,3:5]
    diff=abs(v.float()-old.float())
    with torch.autocast('cuda',dtype=torch.bfloat16):
        orig=stage[0](*u)[0];h=stage[0](*form(u,v))[0]
    print(a,l.tolist(),[(diff[:,:,j][u[5]].mean().item(),diff[:,:,j][u[5]].max().item()) for j in (0,1)],(20*(orig[:,0]-h[:,0])).tolist(),flush=True)
for a in [[0],[17],[23],[0,0],[0,17],[0,17,23,44,170,28]]:check(np.array(a))
