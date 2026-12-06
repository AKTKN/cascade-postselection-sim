"""Relate numerical gap agreement to accepted failures in the original paired campaign."""
import json

import numpy as np
from matplotlib.colors import LogNorm

from cascade_postselection.plot_config import load_style
from cascade_postselection.plotting import PublicationRenderer
from check_virtual_gap import RESULT,TMP,disagree
from data import POINTS,point_dir
from metrics import Policy


def acceptance(g,w):
    _,_,threshold,tie = Policy(-g).ranked(w,np.zeros_like(w))
    z = np.round(-g,6)
    a = (z<threshold[3]) + tie[3]*(z==threshold[3])
    np.testing.assert_allclose(a @ w, .8*w.sum(),rtol=1e-10)
    return a,-threshold[3]


def tail(d,L):
    parts=[]
    for split in ('audit','confirm'):
        parent = point_dir(d,L)
        with np.load(parent/f'{split}.npz') as a,np.load(parent/f'{split}_features.npz') as b:
            parts.append(np.column_stack([a['weight'],a['y'],b['X'][:,0],
                                          abs(b['costs'][:,1]-b['costs'][:,0]),b['mismatch']]))
    w,y,v,c,mismatch=np.concatenate(parts).T
    va,vth=acceptance(v,w)
    ca,cth=acceptance(c,w)
    cases=w*y
    # Independent randomization within score ties for these two overlap counts.
    denom=float(cases @ va)
    stats=dict(failures_accepted_virtual=denom,failures_accepted_closed=float(cases @ ca),
        virtual_accepted_failures_rejected_closed=float(cases @ (va*(1-ca))),
        virtual_accepted_failures_with_hidden_mismatch=float(cases @ (va*mismatch)),
        fraction_disagree_among_failures=float(cases @ disagree(v,c) / cases.sum()),
        fraction_disagree_among_virtual_accepted_failures=float(cases @ (va*disagree(v,c))/denom))
    return stats,(w,c,v,cth,vth)


def render(panels):
    from matplotlib import pyplot as plt
    renderer=PublicationRenderer(RESULT,load_style())
    fig=renderer.formatter.figure(wide=True,aspect_ratio=.54)
    axes=fig.subplots(1,len(panels),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.85,bottom=.19,top=.80,wspace=.13)
    high=5*np.ceil(max(max(c.max(),v.max()) for w,c,v,cth,vth in panels.values())/5)
    bins=np.linspace(0,high,73)
    images=[]
    for ax,(d,(w,c,v,cth,vth)) in zip(axes,panels.items()):
        mass=np.histogram2d(c,v,bins=(bins,bins),weights=w/w.sum())[0]
        images.append(ax.pcolormesh(bins,bins,np.ma.masked_less_equal(mass.T,0),cmap='viridis',
                                    norm=LogNorm(vmin=1e-6,vmax=.1),rasterized=True))
        ax.plot([0,high],[0,high],color='#70757A',lw=.7,ls=':')
        ax.axvline(cth,color='#AD443D',lw=.9,ls='--')
        ax.axhline(vth,color='#AD443D',lw=.9,ls='--')
        ax.set(xlim=(0,high),ylim=(0,high),aspect='equal',xlabel='Closed gap')
        ax.set_title(rf'$d=L={d}$',fontsize=9)
    axes[0].set_ylabel('Virtual gap')
    bar=fig.colorbar(images[-1],cax=fig.add_axes([.88,.25,.017,.48]))
    bar.set_label('Shot probability per bin',fontsize=8)
    fig.text(.085,.95,r'\textbf{Paired gaps on the original zero-buffer window}',fontsize=11)
    fig.text(.085,.075,r'Dashed lines mark 20\% abort. Above the horizontal line and left of the vertical line,'
             ' only the virtual rule accepts.',fontsize=7.4)
    renderer.export(fig,'paired_gaps')
    plt.close(fig)


def example():
    d=L=11
    path=point_dir(d,L)
    with np.load(path/'confirm.npz') as raw,np.load(path/'confirm_features.npz') as feat:
        row,=np.flatnonzero(raw['ids']==247)
        cost=feat['costs'][row]
        point=json.loads((path/'point/point.json').read_text())
        hidden=point['hidden_detectors']
        measured=np.unpackbits(raw['packed'][row],bitorder='little')[hidden]
        estimated=np.unpackbits(feat['root'][row],bitorder='little',count=len(hidden))
        return dict(d=d,L=L,split='confirm',shot_id=247,measured_logical=int(raw['obs'][row]),
                    closed_prediction=int(raw['pred'][row]),virtual_gap=float(feat['X'][row,0]),
                    closed_gap=float(abs(cost[0]-cost[1])),closed_class_costs=cost.tolist(),
                    mismatching_hidden_detector_ids=np.array(hidden)[measured!=estimated].tolist())


if __name__=='__main__':
    RESULT.mkdir(parents=True,exist_ok=True)
    rows=[]
    panels={}
    for d,L in POINTS:
        rec=json.loads((TMP/f'd{d}_L{L}.json').read_text())
        rec['failure_overlap'],panel=tail(d,L)
        np.testing.assert_allclose(rec['failure_overlap']['failures_accepted_virtual'],
                                   rec['methods']['archived_virtual']['accepted_failures20'])
        if d==L and d in (11,15):
            panels[d]=panel
        rows.append(rec)
    slide=[r for p in (.001,.005) for r in json.loads((TMP/f'sliding_{p}.json').read_text())]
    (RESULT/'results.json').write_text(json.dumps(dict(single_window=rows,sliding_control=slide,example=example()),indent=2)+'\n')
    render(panels)
