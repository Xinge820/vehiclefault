"""Exploratory specialization by risk level versus event timing."""
from switch15 import estimate_pair
from fit15 import *


def within_shuffle(ids,r,rng):
    result=r.copy()
    active=np.flatnonzero(r!=0)
    ordered=active[np.argsort(ids[active],kind='stable')]
    for ix in np.split(ordered,np.flatnonzero(np.diff(ids[ordered]))+1):
        if len(ix)>1:
            result[ix]=rng.permutation(r[ix])
    return result


def roles(tr):
    fitted=estimate_pair(tr)
    t,y=fitted['Clock'],fitted['Switch']
    base=t[0]
    np.testing.assert_array_equal(y[0],base)
    r=within_shuffle(tr['ids'],tr['r'],np.random.default_rng(7719+tr['seed']))
    shuffled=estimate_pair(dict(tr,r=r))
    return dict(Roles=np.stack([base,t[1],y[2]]),ReverseRoles=np.stack([base,y[1],t[2]]),
                Both=t+y-base,Shuffle=np.stack([base,shuffled['Clock'][1],shuffled['Switch'][2]]))


if __name__=='__main__':run(SEEDS,roles)
