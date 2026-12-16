"""Scania residual-time evaluation, conditional on being at risk at inspection.
Survival columns are RIGHT endpoints. Time zero is the inspection, not first use.
"""
import numpy as np

HORIZON = 120.
END = np.arange(12., HORIZON+1, 12.)


def _grid(S, endpoints):
    S = np.asarray(S, dtype=np.float64)
    t = np.asarray(endpoints, dtype=np.float64)
    if (S.ndim != 2 or t.ndim != 1 or not len(t) or S.shape[1] != len(t)
            or not np.isfinite(t).all() or t[0] <= 0 or (np.diff(t) <= 0).any()
            or not np.isfinite(S).all() or (S < 0).any() or (S > 1).any()
            or (np.diff(S,axis=1) > 0).any()):
        raise ValueError('Need increasing positive endpoints and nonincreasing survival in [0,1]')
    return np.column_stack((np.ones(len(S)), S)), np.r_[0.,t]


def _area(prev, current, widths):
    # Same operation and order for NumPy evaluation and differentiable training.
    return ((prev + current) * widths * .5).sum(1)


def restricted_mean(S, endpoints=END, horizon=HORIZON):
    """RMST, using linear survival interpolation inside bins, never extrapolating."""
    curve, grid = _grid(S, endpoints)
    if not (0 < horizon <= grid[-1]):
        raise ValueError('Horizon must be positive and covered by the survival grid')
    k = grid.searchsorted(horizon)
    if grid[k] != horizon:
        fraction = (horizon-grid[k-1])/(grid[k]-grid[k-1])
        curve[:,k] = curve[:,k-1]*(1-fraction) + curve[:,k]*fraction
        grid[k] = horizon
    return _area(curve[:,:k],curve[:,1:k+1],np.diff(grid[:k+1]))


def normalized_mean_torch(survival, endpoints):
    """Training kernel for an already validated grid. Preserve the original loss scale."""
    import torch
    prev=torch.cat([torch.ones_like(survival[:,:1]),survival[:,:-1]],1)
    widths=torch.diff(endpoints,prepend=endpoints.new_zeros(1))/endpoints[-1]
    return _area(prev,survival,widths)


def event_mask(elapsed, event):
    """Only exact, observed repairs within (0,120] have an event-time error."""
    u, e = np.asarray(elapsed), np.asarray(event)
    if (u.ndim!=1 or e.shape!=u.shape or not np.isfinite(u).all() or (u<=0).any()
            or not np.isin(e,[0,1]).all()):
        raise ValueError('Need positive residual follow-up and one binary event flag per row')
    return e.astype(bool) & (u<=HORIZON)


def residual_curve(S, endpoints, ages):
    """Adapt absolute-time curves to the same residual bins at supplied inspection ages.

    S(a+u)/S(a) conditions on being alive at a. Do not use this on residual predictions.
    """
    curve, grid = _grid(S,endpoints)
    a = np.asarray(ages,dtype=np.float64)
    if (a.shape!=(len(curve),) or not np.isfinite(a).all() or (a<0).any()
            or (a+HORIZON>grid[-1]).any()):
        raise ValueError('Absolute survival must cover each inspection plus 120 units')
    q = a[:,None]+np.r_[0.,END]
    values = np.stack([np.interp(times,grid,row) for times,row in zip(q,curve)])
    if (values[:,0]<=0).any():
        raise ValueError('Cannot condition on zero survival at inspection')
    return values[:,1:]/values[:,:1]
