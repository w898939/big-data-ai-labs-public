from pathlib import Path
import sys,json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

root=Path(__file__).resolve().parents[1]
res=root/'验证结果'
data=Path(sys.argv[1])
fonts={f.name for f in fm.fontManager.ttflist}
font=next(f for f in ['Arial Unicode MS','PingFang SC','Microsoft YaHei','Noto Sans CJK SC','SimHei','Songti SC'] if f in fonts)
mpl.rcParams.update({'font.family':font,'font.size':12,'text.color':'#1F3864',
    'axes.labelcolor':'#1F3864','axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#B6C7D5','xtick.color':'#374D64','ytick.color':'#374D64'})
tr,va=[np.load(res/'split.npz')[k] for k in ['train','valid']]
assert np.array_equal(np.sort(np.r_[tr,va]),np.arange(13673))
y=np.load(data/'train_y.npy')[va].astype(float)
pred={v:np.load(res/(v+'_val.npy')) for v in ['V1','V2','V3','V4']}
h=np.arange(1,97)
for v,p in pred.items():
    e=np.abs(y-p)
    s=json.loads((res/(v+'.json')).read_text())
    np.testing.assert_allclose([s['mae'],*s['day'],*s['hour']],
        [e.mean(),*e.reshape(-1,4,24).mean((0,2)),*e.mean(0)],rtol=1e-10)
    print(v,round(e.mean(),6),e.mean(0).min(),e.mean(0).max())
def axes(label):
    fig,ax=plt.subplots(figsize=(8.1,3.18))
    fig.subplots_adjust(left=.108,right=.974,bottom=.225,top=.84)
    ax.set_xticks([1,12,24,36,48,60,72,84,96])
    ax.set_xlim(1,96)
    ax.set_xlabel('预测小时')
    ax.set_ylabel(label)
    ax.grid(axis='y',color='#DCE5EF',lw=.7)
    return fig,ax
def save(fig,ax,name):
    ax.legend(frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,1),borderaxespad=0)
    fig.savefig(root/'图表'/name,dpi=200)
    plt.close(fig)
fig,ax=axes('逐小时 MAE')
for v,c,desc in [('V3','#BD591F','固定衰减'),('V4','#126A88','动态衰减')]:
    ax.plot(h,np.abs(y-pred[v]).mean(0),color=c,label=v+'  '+desc,lw=1.9)
save(fig,ax,'图5-1_逐小时误差.png')
mae=np.abs(y-pred['V4']).mean(1)
k=int(np.argsort(mae)[len(va)//2])
fig,ax=axes('仿真油温')
ax.plot(h,y[k],color='#183C64',lw=2.2,label='验证真值')
ax.plot(h,pred['V4'][k],color='#B94818',lw=2,ls='--',label='V4 预测')
save(fig,ax,'图5-2_验证样本.png')
info=dict(validation_position=k,train_index=int(va[k]),mae=mae[k],largest_error_hour=int(np.argmax(np.abs(y[k]-pred['V4'][k]))+1),
         peak_value=float(y[k].max()),peak_hour=int(y[k].argmax()+1),prediction_at_peak=float(pred['V4'][k,y[k].argmax()]),font=font,matplotlib=mpl.__version__)
print(info)
(res/'example.json').write_text(json.dumps(info,indent=2)+'\n')
