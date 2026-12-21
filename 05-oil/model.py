"""Each array axis 0 is a separate record. No cross-record temporal operations."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import platform, json, time, csv, hashlib, sys
import numpy as np
import torch
from torch import nn

SEED=2026
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'验证结果'
DATA=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT.parent/'data'
def split():
    order=np.random.default_rng(SEED).permutation(13673)
    return order[2735:],order[:2735]

def features(x):
    assert x.shape[1:]==(168,6)
    x=x.copy()
    m=x[:,:,4]
    assert (abs(m[:,0])==1).all()
    for t in range(1,168):
        m[:,t]=np.where(m[:,t]!=0,m[:,t],m[:,t-1])
    # Causal summaries initialized at zero, within each record only.
    def smooth(a):
        h=np.empty_like(x)
        h[:,0]=(1-a)*x[:,0]
        for t in range(1,168):
            h[:,t]=a*h[:,t-1]+(1-a)*x[:,t]
        return h
    def lag(d):
        return np.pad(x[:,:-d,0:1],((0,0),(d,0),(0,0)))
    return np.concatenate([x,smooth(.84),smooth(.97),lag(4),lag(16)],axis=2)

def design(f,v):
    if v=='V1':
        z=f[:,72:,:6]
    else:
        z=f[:,72:]
    return np.c_[np.ones(len(z)*96),z.reshape(-1,z.shape[2])]

def ridge(f,y,v):
    # Each time point is one supervised observation with common coefficients.
    X=design(f,v)
    G=X.T@X
    G[1:,1:]+=np.eye(G.shape[0]-1)
    return np.linalg.solve(G,X.T@y.reshape(-1).astype(float))

class Thermal(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,4))
        self.register_buffer('lag', torch.arange(72,168)[:,None]-torch.arange(168)[None,:])
        self.decay=nn.Parameter(torch.logit(torch.tensor([.84,.83,.97,.99])))
        self.bias=nn.Parameter(torch.zeros(()))
    def forward(self,f):
        x,c,m=f[:,:,0],f[:,:,1],f[:,:,4]
        z=torch.cat([f,torch.stack((x*x-1,x*c,x*m,c*f[:,:,6]),-1)],-1)
        u=self.net(z).permute(2,0,1)
        a=self.decay.sigmoid()[:,None,None]
        w=(1-a)*a**self.lag.clamp_min(0)*(self.lag>=0)
        return 37+5*(self.bias+torch.bmm(u,w.transpose(1,2)).sum(0))

@torch.no_grad()
def predict(model,f):
    model.eval()
    return np.concatenate([model(b).numpy() for b in torch.from_numpy(f).split(256)])

class Gated(Thermal):
    def __init__(self):
        super().__init__()
        self.gate=nn.Linear(6,4,bias=False)
        nn.init.zeros_(self.gate.weight)
    def forward(self,f):
        x,c,m=f[:,:,0],f[:,:,1],f[:,:,4]
        z=torch.cat([f,torch.stack((x*x-1,x*c,x*m,c*f[:,:,6]),-1)],-1)
        u=self.net(z)
        a=(self.decay+self.gate(f[:,:,:6])).sigmoid().clamp(.66,.999)
        # Parallel form of h[t] = a[t]*h[t-1] + (1-a[t])*u[t], h[-1]=0.
        parts=[]
        last=0
        for aa,uu in zip(a.split(42,1),u.split(42,1)):
            prod=torch.cumprod(aa,dim=1)
            segment=prod*(last+torch.cumsum((1-aa)*uu/prod,dim=1))
            parts.append(segment)
            last=segment[:,-1:]
        h=torch.cat(parts,dim=1)
        return 37+5*(self.bias+h[:,72:].sum(-1))

def fit(f,y,name,epochs=36):
    torch.manual_seed(SEED)
    model=Gated() if name.startswith('V4') else Thermal()
    opt=torch.optim.Adam(model.parameters(),lr=.008)
    x,t=map(torch.from_numpy,(f,y))
    start=time.time()
    with (RES/(name+'_training.csv')).open('w') as file:
        print('epoch,lr,train_rmse',file=file)
        for epoch in range(epochs):
            lr=.008*(.02+.98*np.cos(np.pi*.5*epoch/epochs)**2)
            for g in opt.param_groups: g['lr']=lr
            total=0
            for ix in torch.randperm(len(x)).split(128):
                opt.zero_grad()
                loss=(model(x[ix])-t[ix]).square().mean()
                loss.backward()
                opt.step()
                total+=loss.item()*len(ix)
            rmse=(total/len(x))**.5
            print(epoch+1,lr,rmse,file=file,sep=',',flush=True)
            print(name,epoch+1,'RMSE',round(rmse,5),'elapsed',round(time.time()-start,1),flush=True)
    torch.save(model.state_dict(),RES/(name+'.pt'))
    return model

def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def score(v,p,y):
    assert p.shape==y.shape==(2735,96) and np.isfinite(p).all()
    np.save(RES/(v+'_val.npy'),p)
    e=np.abs(p.astype(float)-y)
    stats=dict(mae=e.mean(),hour=e.mean(0).tolist(),day=e.reshape(-1,4,24).mean((0,2)).tolist())
    write_json(RES/(v+'.json'),stats)
    print(v,stats['mae'],stats['day'],flush=True)

def train_data():
    x,y=[np.load(DATA/('train_'+s+'.npy'),allow_pickle=False) for s in 'xy']
    assert x.shape==(13673,168,6) and y.shape==(13673,96)
    return features(x),y

def validate():
    tr,va=split()
    np.savez(RES/'split.npz',train=tr,valid=va)
    write_json(RES/'environment.json',dict(seed=SEED,python=platform.python_version(),os=platform.platform(),
        numpy=np.__version__,torch=torch.__version__,threads=torch.get_num_threads(),device='cpu',
        train=len(tr),valid=len(va),steps=96))
    f,y=train_data()
    ft,fv,yt,yv=f[tr],f[va],y[tr],y[va]
    for v in ('V1','V2'):
        coef=ridge(ft,yt,v)
        np.save(RES/(v+'_coef.npy'),coef)
        score(v,(design(fv,v)@coef).reshape(-1,96),yv)
    score('V3',predict(fit(ft,yt,'V3'),fv),yv)



def validate_v4():
    tr,va=split()
    f,y=train_data()
    score('V4',predict(fit(f[tr],y[tr],'V4'),f[va]),y[va])


def template(path):
    with path.open(encoding='utf-8',newline='') as stream:
        rows=list(csv.reader(stream))
    head=rows[0]
    ids=[r[0] for r in rows[1:]]
    assert head==['sample_id']+['y_step_'+str(i) for i in range(1,97)]
    assert ids==list(map(str,range(3389)))
    return head,ids

def verify():
    path=ROOT/'提交区'/'submission.csv'
    assert list(path.parent.iterdir())==[path]
    head,ids=template(DATA/'sample_submission.csv')
    with path.open(encoding='utf-8',newline='') as stream:
        rows=csv.reader(stream)
        assert next(rows)==head
        for idx in ids:
            row=next(rows)
            assert len(row)==97 and row[0]==idx
            assert np.isfinite(np.array(row[1:],dtype=np.float64)).all()
        assert next(rows,None) is None
    info=dict(file=path.name,encoding='UTF-8',header_matches=True,ids_match=True,
              rows=len(ids),steps=len(head)-1,finite_values=len(ids)*(len(head)-1),
              sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    write_json(RES/'submission_check.json',info)
    print(info)

def final():
    scores={v:json.loads((RES/(v+'.json')).read_text())['mae'] for v in ['V1','V2','V3','V4']}
    best=min(scores,key=scores.get)
    assert best in ('V3','V4')
    f,y=train_data()
    net=fit(f,y,best+'_full')
    write_json(RES/'selection.json',dict(selected=best,validation_mae=scores,refit_rows=len(y),epochs=36))
    head,ids=template(DATA/'sample_submission.csv')
    test=np.load(DATA/'test_x.npy',mmap_mode='r',allow_pickle=False)
    assert test.shape==(3389,168,6)
    # Vector operations along the time axis only. Inference uses batch size 1.
    with (ROOT/'提交区'/'submission.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(head)
        for start in range(0,len(ids),128):
            block=features(test[start:start+128])
            for idx,record in zip(ids[start:start+128],block):
                pred=predict(net,record[None])[0]
                writer.writerow([idx]+[format(float(p),'.8f') for p in pred])
    verify()

if __name__=='__main__':
    actions={'validate':validate,'gated':validate_v4,'final':final,'verify':verify}
    if len(sys.argv)!=3 or sys.argv[1] not in actions or not __debug__:
        raise SystemExit('python3 model.py {validate|gated|final|verify} DATA_DIR (without -O)')
    actions[sys.argv[1]]()
