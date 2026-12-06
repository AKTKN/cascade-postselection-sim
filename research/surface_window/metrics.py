"""Weighted, tie-randomized ranking and calibration-threshold evaluation."""
import numpy as np

GRID=np.array([.50,.70,.75,.80,.85,.90,.95,.99,1.])
MID=np.arange(1,7)


class Policy:
    def __init__(self,score):
        score=np.round(np.asarray(score,float),6)
        if not np.isfinite(score).all():
            raise ValueError("non-finite risk score")
        self.order=np.argsort(score,kind="stable")
        self.score=score[self.order]
        self.last=np.r_[np.flatnonzero(np.diff(self.score)!=0),len(score)-1]
        self.values=self.score[self.last]

    def ranked(self,w,fy):
        cw=np.r_[0.,np.cumsum(w[self.order])[self.last]]
        cf=np.r_[0.,np.cumsum(fy[self.order])[self.last]]
        targets=GRID*cw[-1]
        group=np.minimum(np.searchsorted(cw[1:],targets,side="left"),len(self.last)-1)
        frac=np.divide(targets-cw[group],cw[group+1]-cw[group],out=np.ones(len(group)),where=cw[group+1]>cw[group])
        counts=cf[group]+frac*(cf[group+1]-cf[group])
        return counts/targets,counts,self.values[group],np.clip(frac,0,1)

    def frozen(self,thresholds,ties,w,fy):
        cw=np.r_[0.,np.cumsum(w[self.order])[self.last]]
        cf=np.r_[0.,np.cumsum(fy[self.order])[self.last]]
        lo=self.values.searchsorted(thresholds,"left")
        hi=self.values.searchsorted(thresholds,"right")
        accept=cw[lo]+ties*(cw[hi]-cw[lo])
        fail=cf[lo]+ties*(cf[hi]-cf[lo])
        return accept/w.sum(),fail/accept,fail


def area(risk,prior):
    return np.trapezoid(risk[MID],GRID[MID])/.25/prior


def summaries(scores,w,y):
    result={}
    for name,z in scores.items():
        r,k,*_=Policy(z).ranked(w,w*y)
        result[name]=dict(risk80=r[3],counts80=k[3],nAURC=area(r,np.dot(w,y)/w.sum()))
    return result
