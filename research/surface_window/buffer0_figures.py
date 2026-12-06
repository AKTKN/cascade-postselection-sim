"""Write the paired numerical summary before rendering its RSMF figures."""
import csv
import json
from pathlib import Path
import numpy as np
from buffer0_data import DEST
from data import POINTS
from metrics import Policy
from abort_plot_data import curve, PERCENT
from select_model import write_csv
from cascade_postselection.plot_config import load_style
from cascade_postselection.plotting import PublicationRenderer

OUTPUT = Path('docs/research/surface_buffer0')
STYLES = {
    'wall_multi':('Frozen model','#006782','-','o'),
    'virtual':('Virtual gap','#51545B',(0,(4,2)),'s'),
    'open_class_gap':('Open class gap','#137643',(0,(5,2,1,2)),'D'),
    'closed_abs':('Closed gap (absolute)','#AA4815',(0,(2,1)),'^'),
    'closed_for_open':('Closed gap (signed)','#8E5784',(0,(7,2)),'v'),
}
METHODS = dict(visible=list(STYLES), closed=['wall_multi','virtual','closed_abs'])


def summarize(d,L,registered_z=False,*,extra=None,methods=METHODS):
    root = DEST/'registered_z' if registered_z else DEST
    path = root/f'd{d}_L{L}'
    audit = json.loads((path/'audit.json').read_text())
    with np.load(path/'shots.npz') as f:
        y = {k:f['obs']^f[k+'_prediction'] for k in METHODS}
        w = f['weight']
    with np.load(path/'scores.npz') as f:
        ranks = {k:Policy(f[k]) for k in STYLES}
    if extra:
        ranks.update({name:Policy(values) for name,values in extra.items()})
    lookup = 2*y['visible']+y['closed']
    groups = [np.flatnonzero(lookup==j) for j in range(4)]
    counts = np.array(audit['counts'])
    n = int(counts.sum())
    assert np.isclose(w.sum(),n)
    rng = np.random.default_rng([912031,d,L])
    comparison = {'visible':['wall_multi','virtual','closed_abs']} if registered_z else methods
    estimates = {(t,m):[] for t in comparison for m in comparison[t]}
    for _ in range(500):
        physical = rng.multinomial(n,counts/n)
        weights = np.zeros_like(w)
        for j,group in enumerate(groups):
            if len(group):
                draws = rng.integers(len(group),size=len(group))
                weights[group] = np.bincount(draws,minlength=len(group))*physical[j]/len(group)
        for (t,m),values in estimates.items():
            values.append(curve(ranks[m],weights,weights*y[t])[0])
    rows = []
    for (t,m),values in estimates.items():
        rates,failures = curve(ranks[m],w,w*y[t])
        policy = ranks[m]
        mass = np.cumsum(w[policy.order])[policy.last]
        retained = np.cumsum(y[t][policy.order],dtype=int)[policy.last]
        raw = np.interp(n*(1-PERCENT/100),np.r_[0,mass],np.r_[0,retained])
        lo,hi = np.quantile(values,[.025,.975],axis=0)
        assert np.isclose(rates[0],sum(counts[j] for j in range(4) if j & (2 if t=='visible' else 1))/n)
        for k in PERCENT:
            rows.append(dict(d=d,L=L,target=t,method=m,physical_shots=n,retained_rows=len(w),
                abort_rate=k/100,post_selected_ler=rates[k],estimated_accepted_failures=failures[k],
                retained_accepted_failures=raw[k],lo95=lo[k] if raw[k]>=20 else '',
                hi95=hi[k] if raw[k]>=20 else ''))
    return rows


def render(path,d,*,styles=STYLES,methods=METHODS):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator,LogFormatterMathtext,NullLocator
    with (path/'curves.csv').open() as file:
        rows = [r for r in csv.DictReader(file) if int(r['d'])==d]
    style = load_style()
    style['dpi'] = 320
    renderer = PublicationRenderer(path,style)
    fig = renderer.formatter.figure(wide=True,aspect_ratio=.72)
    fig.subplots_adjust(left=.095,right=.989,top=.806,bottom=.18,wspace=.12,hspace=.57)
    axgrid = fig.subplots(2,3,squeeze=False)
    labels = ['Visible-decoder failure','Closed-decoder failure']
    fig.text(.096,.977,rf'\textbf{{Zero-buffer window}}\quad $d={d}$',va='top',fontsize=12)
    fig.text(.988,.971,r'$Z$ memory\quad $p=0.005$\quad 200,000 shots per panel',
             ha='right',va='top',fontsize=8.2)
    handles = [Line2D([],[],label=name,color=color,ls=ls,marker=mk,mfc='white',ms=3.2,lw=1.1)
               for name,color,ls,mk in styles.values()]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.09,.928),ncol=3,frameon=False,
               fontsize=7.3,columnspacing=1.3,handletextpad=.4,borderaxespad=0)
    for j,t in enumerate(methods):
        for i,L in enumerate(sorted(set(int(r['L']) for r in rows))):
            ax = axgrid[j,i]
            ax.set(yscale='log',xlim=(-1,100),ylim=(1e-7,.6))
            ax.yaxis.set_major_locator(FixedLocator([1e-6,1e-4,1e-2,.1]))
            ax.set_ylim(1e-7,.6)
            ax.yaxis.set_major_formatter(LogFormatterMathtext())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_locator(FixedLocator([0,25,50,75,100]))
            ax.tick_params(labelsize=7.7,labelleft=i==0,labelbottom=j==1,pad=2,length=2.6)
            if j==1:
                ax.tick_params(axis='x',pad=13)
            ax.grid(axis='y',lw=.4,color='#D6DADD')
            ax.set_title(rf'$L={L}$',loc='right',fontsize=9,pad=3)
            if i==0:
                ax.set_title(labels[j],loc='left',fontsize=7.8,pad=3)
            for lane,m in enumerate(methods[t]):
                s = [r for r in rows if r['target']==t and r['method']==m and int(r['L'])==L]
                x = np.array([100*float(r['abort_rate']) for r in s])
                y = np.array([float(r['post_selected_ler']) for r in s])
                lo = np.array([float(r['lo95'] or 'nan') for r in s])
                hi = np.array([float(r['hi95'] or 'nan') for r in s])
                _,color,ls,mk = styles[m]
                ax.fill_between(x,np.where(lo>0,lo,np.nan),hi,lw=0,color=color,alpha=.1)
                ax.plot(x,np.where(y>0,y,np.nan),color=color,ls=ls,marker=mk,markevery=17,
                        lw=1.05,ms=2.7,mfc='white',mew=.6)
                zero = x[y==0]
                if len(zero):
                    ypos = -.037-.022*lane
                    ax.plot([zero[0],zero[-1]],[ypos,ypos],transform=ax.get_xaxis_transform(),
                            color=color,ls=ls,lw=.75,clip_on=False)
    fig.text(.011,.505,'Post-selected LER',rotation=90,va='center',fontsize=9.5)
    fig.text(.54,.089,r'Abort rate (\%)',ha='center',fontsize=9)
    fig.text(.095,.037,r'Bands show pointwise 95\% intervals with at least 20 retained failures. '
             'Strips below each panel indicate zero observed failures.',fontsize=7)
    renderer.export(fig,f'd{d}_abort_ler')
    plt.close(fig)


def render_registered(path,d):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator,LogFormatterMathtext,NullLocator
    with (path/'curves.csv').open() as file:
        rows = [r for r in csv.DictReader(file) if int(r['d'])==d]
    style = load_style()
    style['dpi'] = 320
    renderer = PublicationRenderer(path,style)
    fig = renderer.formatter.figure(wide=True,aspect_ratio=.44)
    fig.subplots_adjust(left=.095,right=.979,top=.74,bottom=.29,wspace=.13)
    axes = fig.subplots(1,3)
    fig.text(.095,.976,rf'\textbf{{Registered terminal Z checks}}\quad $d={d}$',va='top',fontsize=11)
    fig.text(.981,.96,r'$Z$ memory\quad $p=0.005$\quad buffer $=0$',ha='right',va='top',fontsize=8.1)
    styles = [('wall_multi','Frozen model','#006782','-','o'),
              ('virtual','Virtual / closed gap','#A34819','--','s')]
    handles = [Line2D([],[],label=title,color=color,ls=ls,marker=mk,ms=3.2,mfc='white')
               for _,title,color,ls,mk in styles]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.095,.879),borderaxespad=0,ncol=2,fontsize=8)
    for i,(L,ax) in enumerate(zip(sorted({int(r['L']) for r in rows}),axes)):
        ax.set(yscale='log',xlim=(-1,101),ylim=(1e-6,1e-2))
        ax.set_title(rf'$L={L}$',loc='left',fontsize=9.5,pad=3.)
        ax.set_title('200,000 shots',loc='right',fontsize=7.2,pad=3.)
        ax.xaxis.set_major_locator(FixedLocator([0,25,50,75,100]))
        ax.yaxis.set_major_locator(FixedLocator([1e-6,1e-5,1e-4,1e-3,1e-2]))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=7.8,pad=2,labelleft=i==0,length=2.5)
        ax.tick_params(axis='x',pad=11)
        ax.grid(axis='y',lw=.4,color='#D6DADD')
        for j,(method,_,color,ls,mk) in enumerate(styles):
            data = [r for r in rows if int(r['L'])==L and r['method']==method]
            x = np.array([100*float(r['abort_rate']) for r in data])
            y = np.array([float(r['post_selected_ler']) for r in data])
            lo = np.array([float(r['lo95'] or 'nan') for r in data])
            hi = np.array([float(r['hi95'] or 'nan') for r in data])
            ax.fill_between(x,np.where(lo>0,lo,np.nan),hi,color=color,alpha=.15,lw=0)
            ax.plot(x,np.where(y>0,y,np.nan),color=color,ls=ls,marker=mk,markevery=13,
                    lw=1.2,ms=3,mfc='white',mew=.6)
            zero = x[y==0]
            if len(zero):
                level = -.037-.027*j
                ax.plot([zero[0],zero[-1]],[level,level],color=color,ls=ls,clip_on=False,
                        transform=ax.get_xaxis_transform(),lw=.9)
    fig.text(.01,.53,'Post-selected LER',rotation=90,va='center',fontsize=9.2)
    fig.text(.54,.113,r'Abort rate (\%)',ha='center',fontsize=9)
    fig.text(.095,.033,r'Bands show pointwise 95\% intervals with at least 20 retained failures. '
             'Strips mark zero observed failures.',fontsize=7)
    renderer.export(fig,f'd{d}_abort_ler')
    plt.close(fig)


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True,exist_ok=True)
    rows = [r for d,L in POINTS for r in summarize(d,L)]
    write_csv(OUTPUT/'curves.csv',rows)
    for d in (11,15):
        render(OUTPUT,d)
    registered = OUTPUT/'registered_z'
    registered.mkdir(exist_ok=True)
    rows = [r for d,L in POINTS for r in summarize(d,L,registered_z=True)]
    write_csv(registered/'curves.csv',rows)
    for d in (11,15):
        render_registered(registered,d)
