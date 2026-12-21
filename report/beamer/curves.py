"""Regenerate the defence plots from the bundled aggregate CSV only."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
D=Path(__file__).resolve().parent
out=D/'figures';out.mkdir(exist_ok=True)
rows=list(csv.DictReader((D/'metrics.csv').open(encoding='utf8')))
models=list(dict.fromkeys(r['method'] for r in rows))
sites=['RockYou','000webhost','Taobao','Libero']
by={(r['method'],r['train'],r['test'],int(r['budget'])):float(r['percent']) for r in rows}
assert len(by)==len(rows)==168
v=np.array([[[[by[m,a,b,n] for n in (10**6,10**7,10**8)] for b in sites] for a in sites[:2]] for m in models])
avg=v.mean(axis=(1,2))
assert np.allclose(avg[:,1],[6.900,7.282,7.556,8.246,10.450,15.148,17.205],atol=.00051)
colors=['#008679','#D47400','#8462BD','#626F82','#D54450','#0964B4','#81045F']
markers='os^vDPo'
ink='#202D42'
mpl.rcParams.update({'font.size':14,'pdf.fonttype':42,'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
def save(key):
    plt.savefig(out/(key+'.pdf'),bbox_inches='tight',pad_inches=.06)
    plt.close()
def curve(ax,y,limit,tick,small=False):
    ax.set(xlim=(-.09,2.09),ylim=(0,limit))
    ax.set_xticks(range(3),['1M','10M','100M'])
    ax.set_yticks(np.arange(0,limit+.01,tick))
    ax.yaxis.set_major_formatter(PercentFormatter(100,0))
    ax.grid(axis='y',color='#D9E3EE')
    ax.axvline(1,c='#DBE5F1',lw=1.2)
    for k,z in enumerate(y):
        ax.plot(z,label=models[k],marker=markers[k],color=colors[k],ls='--' if k<4 else '-',ms=(5 if small else 8),lw=(1.7 if small else 2.5)+.7*(k==6),mec='white',mew=.45)
fig,ax=plt.subplots(figsize=(10.8,4.4))
curve(ax,avg,31,10)
ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),frameon=False,fontsize=15,labelspacing=.7)
for i,n in enumerate(avg[-1]):ax.annotate(f'{n:.3f}%',(i,n),xytext=(0,9),textcoords='offset points',ha='center',color=colors[-1],weight='bold')
save('overview')
for a in [None,0,1]:
    big=a is None
    fig,axs=plt.subplots(2,4 if big else 2,figsize=(17,6.05) if big else (10.4,6.1))
    fig.subplots_adjust(hspace=.62,wspace=.30)
    for k,ax in enumerate(axs.flat):
        i,j=(k//4,k%4) if big else (a,k)
        lim=50 if big else [50,30,20,40][j]
        curve(ax,v[:,i,j,:],lim,25 if big else 10,True)
        ax.tick_params(labelsize=13 if big else 11)
        ax.set_title((sites[i]+' → ' if big else '')+sites[j],fontsize=15 if big else 13,weight='bold',pad=5)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.98),ncol=7 if big else 4,frameon=False,fontsize=14 if big else 12,columnspacing=1.2,handlelength=1.9,handletextpad=.35)
    save('eight' if big else 'train'+str(a))
for k in range(7):
    fig,ax=plt.subplots(figsize=(6.6,3.55))
    col=colors[k]
    if k in (0,2,5):
        for i in range(2):
            y=v[k,i,:,1]
            x=np.arange(4)+.17*(2*i-1)
            bars=ax.barh(x,y,.295,color=col,alpha=.48 if i==0 else 1,label=sites[i])
            ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=12,color=ink)
        ax.set_yticks(range(4),sites)
        ax.set_ylim(3.5,-.5);ax.set_xticks([])
        ax.set_xlim(0,v[k,:,:,1].max()*1.27)
        ax.legend(loc='lower left',bbox_to_anchor=(0,.98),ncol=2,frameon=False,fontsize=12)
    elif k==6:
        diff=(v[6,:,:,1]-v[5,:,:,1]).T
        for i in range(2):
            x=np.arange(4)+.18*(2*i-1)
            b=ax.bar(x,diff[:,i],.33,color=col,alpha=.48 if i==0 else 1,label=sites[i])
            ax.bar_label(b,fmt='+%.2f',padding=3,fontsize=11)
        ax.set_ylim(0,3.85);ax.set_yticks([]);ax.set_xticks(range(4),sites,fontsize=12)
        ax.legend(loc='lower left',bbox_to_anchor=(0,.98),ncol=2,frameon=False,fontsize=12)
    else:
        other={1:0,3:2,4:3}[k]
        for t in [other,k]:
            y=avg[t]
            ax.plot(y,lw=3,marker=markers[t],ms=9,label=models[t],color=colors[t])
            for i,val in enumerate(y):
                ax.annotate(f'{val:.2f}%',(i,val),xytext=(0,12 if val>avg[other if t==k else k,i] else -19),textcoords='offset points',ha='center',fontsize=13,color=colors[t],weight='bold')
        ax.set_xticks(range(3),['1M','10M','100M']);ax.set_yticks([])
        ax.set(xlim=(-.21,2.21),ylim=(-1,avg[[k,other]].max()+4))
        ax.grid(axis='x',color='#DCE7F2')
        ax.legend(loc='lower center',bbox_to_anchor=(.5,.98),ncol=2,frameon=False,fontsize=12)
    save('method'+str(k))
