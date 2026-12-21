"""Run with Python 3 + matplotlib. All figures are vector PDFs."""
from pathlib import Path
import re
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from statistics import mean
root=Path(__file__).resolve().parent
out=root/'figures'
out.mkdir(exist_ok=True)
story=(root.parent/'story.md').read_text(encoding='utf-8-sig')
rows=[line.split('|')[1:-1] for line in story.splitlines() if line.startswith('|') and '→' in line and '%' in line]
names=['RockYou','000webhost','Taobao','Libero']
assert [r[0].strip() for r in rows]==[a+' → '+b for a in names[:2] for b in names]
data=[[float(v.strip(' *%')) for v in r[-3:]] for r in rows]
avg=list(map(mean,zip(*data)))
assert [round(v,6) for v in avg]==[8.444875,17.204875,28.508750]
blue,ink,purple,grey='#1059A8','#202938','#7E0C6E','#657C97'
mpl.rcParams.update({'font.size':15,'pdf.fonttype':42,'text.color':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':grey,'ytick.color':ink})
def canvas(w,h):
    fig,ax=plt.subplots(figsize=(w,h))
    ax.tick_params(length=0,pad=9)
    ax.set_axisbelow(True)
    return fig,ax
def save(name):
    plt.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.08)
    plt.close()
def rate(name):
    line=next(l for l in story.splitlines() if l.startswith('| **'+name))
    return float(re.search(r'(\d+\.\d+)%',line)[1])
def bars(labels,vals,key):
    fig,ax=canvas(9,3.4)
    colors=[grey]*(len(vals)-1)+[purple if key=='models' else blue]
    ax.barh(range(len(vals)),vals,height=.48,color=colors)
    ax.set_yticks(range(len(vals)),labels)
    ax.invert_yaxis()
    ax.set_xlim(0,max(vals)*1.24)
    ax.set_xticks([])
    for i,v in enumerate(vals):
        ax.text(v+.02*max(vals),i,f'{v:.3f}%',va='center',weight='bold',color=colors[i])
    save(key)
traditional=['Improved Markov','PCFG Structure10','Open-Vocab Markov-PCFG','FusionEqual3']
bars(traditional,list(map(rate,traditional)),'traditional')
assert '10.450%' in story and '15.148%' in story
bars(['FusionEqual3','PassLLM','RFGuess','M12'],[rate('FusionEqual3'),10.450,15.148,avg[1]],'models')
fig,ax=canvas(11,3.3)
ax.set_xticks(range(4),names)
ax.xaxis.tick_top()
ax.set_yticks(range(2),names[:2])
for i,row in enumerate(data):
    v=row[1]; x=i%4; y=i//4
    ax.add_patch(plt.Rectangle((x-.49,y-.48),.98,.96,color=plt.cm.Blues(v/31)))
    ax.text(x,y,f'{v:.3f}%',ha='center',va='center',color='white' if v>16 else ink,fontsize=19,weight='bold')
ax.set(xlim=(-.5,3.5),ylim=(1.5,-.5))
save('sites')
fig,ax=canvas(9,3.6)
ax.plot(range(3),avg,color=blue,linewidth=3,marker='o',ms=11)
ax.set(xlim=(-.25,2.25),ylim=(0,35))
ax.set_xticks(range(3),['1M','10M','100M'])
ax.set_yticks([0,10,20,30],['0','10%','20%','30%'])
ax.grid(axis='y',color='#D5E2F1')
for i,v in enumerate(avg):
    ax.text(i,v+2.4,f'{v:.3f}%',ha='center',color=purple if i==1 else blue,weight='bold')
save('budgets')
for indices in ([0,5],[1,2,3,4,6,7]):
    print(mean(data[i][1] for i in indices))
