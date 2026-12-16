"""All manuscript figures. No computations on individual target labels."""
import json,csv,os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from pathlib import Path
import numpy as np
import fig34
V=Path(__file__).resolve().parents[1];O=V/'figures'
def load(s):return json.loads((V/'results'/(s+'.json')).read_text(encoding='utf8'))
D=load('d_confirmatory');Z=load('readout');M=load('marginal')
blue,teal,red,ink,gray,grid='#174563','#008276','#C35428','#112D40','#426077','#D7E1E7'
plt.rcParams.update({'font.family':'Arial','font.size':8.5,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':grid,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'mathtext.fontset':'stixsans'})
def save(f,k):
    for ext in ['pdf','png']: f.savefig(O/(k+'.'+ext),dpi=600,facecolor='white')
    f.savefig(V/'logs'/(k+'_proof.png'),dpi=128,facecolor='white')
    plt.close(f)
def fig1():
    f=plt.figure(figsize=(7.1,5.36))
    st=D['studies']
    keys=sorted(st,key=lambda s:st[s]['mse']['linear']-st[s]['mse']['B1b'])
    ids={k:'S%02d'%(i+1) for i,k in enumerate(sorted(st))}
    rep={r['doi'] for r in csv.DictReader((V/'data/holdout_inventory.csv').open(encoding='utf8')) if r['batch']=='data'}
    for j,(k,title) in enumerate([('B0','a   Versus no update'),('B1b','b   Versus proportional calibration')]):
        ax=f.add_axes([.145+.448*j,.118,.39,.76])
        ax.set_title(title,loc='left',fontweight='bold',fontsize=10.2,pad=26)
        ax.text(0,1.026,'Lower loss for linear',color=teal,transform=ax.transAxes,fontsize=8)
        ax.text(1,1.026,'Higher loss',ha='right',color=red,transform=ax.transAxes,fontsize=8)
        ax.set_xlim((-830,135) if j==0 else (-102,110))
        for i,s in enumerate(keys):
            r=st[s]['mse'];x=r['linear']-r[k]
            col=teal if x<0 else red
            ax.axhline(i,color=grid,lw=.4,zorder=0)
            ax.hlines(i,0,x,color=col,lw=1.25)
            ax.scatter([x],[i],marker='s' if s in rep else 'o',s=22,color=col,zorder=3,edgecolors='white',linewidths=.5)
        ax.axvline(0,color=gray,lw=.8)
        a=D['endpoints'][k]
        ax.axhspan(21.2,22.8,color='#e8f1f4',zorder=-1)
        ax.plot(a['ci95'],[22]*2,color=blue,lw=1.6)
        ax.plot(a['delta'],22,'D',color=blue,ms=5)
        ax.set_ylim(22.9,-.65)
        ax.set_yticks(list(range(len(keys)))+[22],[(ids[q]+'   '+str(st[q]['n_mixes']).rjust(2)) for q in keys]+['Mean'] if not j else [],fontsize=8)
        if not j:ax.text(-.04,1.026,'ID     m',ha='right',color=gray,transform=ax.transAxes,fontsize=8)
        ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
        ax.set_xticks([-800,-600,-400,-200,0] if j==0 else [-100,-50,0,50,100])
        ax.set_xlabel('Difference in MSE (MPa²)',labelpad=2)
    f.legend(handles=[Line2D([],[],marker=m,color=blue,linestyle=ls,label=l,ms=4) for m,ls,l in [('o','None','Journal article'),('s','None','Data release'),('D','-','Mean and 95% interval')]],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.53,-.009))
    save(f,'Fig1')
def fig2():
    f=plt.figure(figsize=(7.1,6.62));a=f.add_axes([.14,.785,.82,.135])
    col=[teal,blue,'#DAA44A',red]
    labels=['Improves by 3','Improves later','Budget too small','No gain even as 1/k vanishes']
    kinds=['by_three','later','limited','nonnegative']
    a.set_title('a   When does the proportional update first reduce expected loss?',loc='left',fontsize=10.3,fontweight='bold',pad=9)
    for i,n in enumerate(('BCCD','D')):
        s=Z[n];x=0
        for c,kind in zip(col,kinds):
            w=s[kind]/s['n']
            if w:
                a.barh(1-i,w,left=x,height=.67,color=c,edgecolor='white',lw=.65)
                a.text(x+w/2,1-i,str(s[kind]),color='white' if c!=col[2] else ink,ha='center',va='center',weight='bold')
                x+=w
    a.set_yticks([0,1],['Holdout','BCCD']);a.set_xticks([]);a.set_xlim(0,1)
    a.spines[:].set_visible(False);a.tick_params(length=0)
    f.legend(handles=[Rectangle((0,0),1,1,facecolor=c,label=l) for c,l in zip(col,labels)],loc='center',bbox_to_anchor=(.51,.741),frameon=False,ncol=4,columnspacing=1.2,handlelength=1,handletextpad=.4,fontsize=8)
    a=f.add_axes([.14,.39,.82,.245])
    a.set_title('b   Estimating the gain from a fourth test using three early strengths',fontsize=10.3,loc='left',fontweight='bold',pad=13)
    order=sorted(M['studies'],key=lambda key:M['studies'][key]['saving']);s=[M['studies'][key] for key in order];xx=np.arange(len(s))+1
    a.axhline(1,color=red,lw=1.15,ls='--',label='Design mean')
    a.vlines(xx,[r['p10_ratio'] for r in s],[r['p90_ratio'] for r in s],color='#82b7b8',lw=1.7,label='10th–90th percentile')
    a.scatter(xx,[r['median_ratio'] for r in s],s=10,color=blue,label='Median',zorder=4)
    a.set_ylim(0,3.55);a.set_yticks([0,1,2,3]);a.set_xticks([1,10,20,30,40,50,63]);a.set_xlim(0,64)
    a.set_ylabel('Estimate / mean gain');a.set_xticklabels([])
    a.legend(frameon=False,loc='upper center',ncol=3,fontsize=8.1)
    a=f.add_axes([.14,.092,.82,.185])
    a.set_title('c   How often does the fourth trial raise expected loss, given the first three?',fontsize=10.1,loc='left',fontweight='bold',pad=9)
    cond=load('audit_core')['conditional']
    vals=np.array([cond['study_means'][k]['p_negative']*100 for k in order])
    a.axhline(50,color=gray,ls='--',lw=1)
    a.vlines(xx,50,vals,color=np.where(vals>50,red,blue),lw=1.1)
    a.scatter(xx,vals,c=np.where(vals>50,red,blue),s=10,zorder=4)
    a.set_xticks([1,10,20,30,40,50,63]);a.set_xlim(0,64)
    a.set_ylim(0,100);a.set_yticks([0,25,50,75,100])
    a.set_ylabel('Triplets (%)')
    a.set_xlabel('BCCD studies ordered by mean gain from a fourth test')
    save(f,'Fig3')
def ga():
    f=plt.figure(figsize=(8.4,3.62));a=f.add_axes([0,0,1,1]);a.set_xlim(0,840);a.set_ylim(0,362);a.axis('off')
    def txt(x,y,s,size=10,c=ink,w='normal',h='left'):a.text(x,y,s,fontsize=size,weight=w,color=c,va='center',ha=h)
    txt(26,329,'Can three 7-day tests improve 28-day forecasts for other mixes?',16.3,blue,'bold')
    a.hlines(298,26,814,color=grid)
    txt(26,268,'Measure three mixtures',11,blue,'bold')
    txt(26,244,'Day 7',9.6,gray)
    for j in range(7):
        x=38+28*j
        a.add_patch(Circle((x,207),10,color=teal if j<3 else grid))
        if j<3:a.plot([x-4,x-1,x+5],[207,203,211],color='white',lw=1.6)
    a.add_patch(FancyArrowPatch((116,184),(116,147),arrowstyle='-|>',mutation_scale=12,color=gray))
    for j in range(7):
        x=38+28*j
        a.add_patch(Circle((x,130),10,edgecolor=grid if j<3 else blue,facecolor='white' if j<3 else blue))
    txt(26,95,'Forecast the remaining mixes',10,blue,'bold');txt(26,73,'Day 28',9.6,gray)
    txt(273,268,'Mean loss across %d new studies'%D['n_studies'],11,blue,'bold')
    for i,(m,l,c) in enumerate([('B0','No update',gray),('B1b','Code-based factor',blue),('linear','Linear update',teal)]):
        y=219-62*i;w=D['mse'][m]
        txt(273,y+18,l,9.6)
        a.barh(y,w*1.26,left=273,height=11,color=c)
        txt(283+w*1.26,y,'%.2f'%w,10,c,'bold')
    txt(273,58,'Mean squared error (MPa²)',9,gray)
    a.vlines(564,59,272,color=grid)
    txt(589,267,'Can more trials help?',11,blue,'bold')
    txt(589,230,'Proportional calibration',10)
    txt(589,207,'failed to improve on the base',10)
    txt(589,184,'in %d of %d studies at three tests.'%(Z['D']['n_fail'],Z['D']['n']),10)
    txt(589,137,'Only %d of those %d'% (Z['D']['later'],Z['D']['n_fail']),14,red,'bold')
    txt(589,108,'could beat the base with more',10)
    txt(589,86,'mixes under the same rule.',10)
    a.hlines(42,26,814,color=grid)
    txt(26,19,'The linear update improved on no calibration. Its advantage over the code-based factor remains uncertain.',10,blue,'bold')
    save(f,'graphical_abstract_v11_2')
if __name__=='__main__':
    fig1();fig2();fig34.run()
