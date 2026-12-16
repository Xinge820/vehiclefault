"""B14: keep half distillation, restore the spread of the reference logit."""
import sys
from fit14 import np,step,run,estimates,SEEDS
from transfer14 import estimate

CANDIDATE='Balanced'
ARMS=['Mean','Shared','Joint','Tied',CANDIDATE]


def final(tr):
    mats=estimate(tr)
    mean=tr['orig'].mean(0)
    x,w=tr['x'],tr['w']
    old=(w+mean).mean(1)
    shared=mats['Shared'][0]
    new=(w+shared).mean(1)
    ref=x@old
    score=x@new
    ratio=ref.std()/score.std()
    const=step(x,np.ones(len(x)),np.ones(len(x)),df=1024)
    adjust=(ratio-1)*new+(ref.mean()-ratio*score.mean())*const
    tied=shared+adjust[:,None]
    return dict(Mean=np.stack([mean]*3),Shared=mats['Shared'],Joint=mats['Joint'],
                Tied=np.stack([tied]*3),Balanced=tied+ratio*(mats['Joint']-shared))


if __name__=='__main__':run([int(i) for i in sys.argv[1:]] or SEEDS,ARMS,final)
