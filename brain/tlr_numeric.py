"""FP64 residual/channel/frontier kernels with bounded per-call residual scratch.

No Gram expansion, weighting, truncation or new decision feature.
"""
import numpy as np
RANGE_LIMIT = np.sqrt(np.finfo(float).max) / (64*17*24)

def direct_costs(queries, atoms, indices, block=16):
    x=np.asarray(queries); t=np.asarray(atoms); ids=np.asarray(indices)
    if (x.dtype!=np.float64 or t.dtype!=np.float64 or x.ndim!=2 or t.ndim!=2
            or x.shape[1]!=t.shape[1] or not x.size or not t.size
            or not np.isfinite(x).all() or not np.isfinite(t).all()
            or ids.dtype.kind not in 'iu' or ids.ndim!=2 or ids.shape[1]!=2
            or not len(ids) or np.any(ids<0) or np.any(ids>=len(t))
            or type(block) is not int or not 1<=block<=32):
        raise ValueError('Finite same-coordinate queries/templates and bounded candidate blocks required')
    # Bound temporary residual arrays even for larger caller batches. Do not use
    # the cancellation-prone norm+Gram expansion to select the frontier.
    costs=np.empty((len(x),len(ids)))
    scratch=None
    for begin in range(0,len(ids),block):
        left,right=ids[begin:begin+block].T; candidate=t[left]+t[right]
        if scratch is None:scratch=np.empty_like(candidate,order='C')
        delta=scratch[:len(left)]
        for q in range(len(x)):
            np.subtract(x[q],candidate,out=delta)
            np.multiply(delta,delta,out=delta)
            costs[q,begin:begin+len(left)]=np.sum(delta,axis=1)
        # Release this candidate before the next advanced-index temporaries.
        del candidate,delta
    if not np.isfinite(costs).all(): raise FloatingPointError('Diagnostic cost overflow')
    return costs


def channel_variables(episodes):
    """Preserve ordered node addresses; split channels, include all three scales."""
    x = np.asarray(episodes)
    if (x.dtype != np.float64 or x.ndim != 3 or not len(x)
            or x.shape[1] != 17 or not x.shape[2] or x.shape[2] % 6
            or not np.isfinite(x).all() or np.max(np.abs(x)) > RANGE_LIMIT):
        raise ValueError('FP64 receiver endpoints0..16 with three scales/two channels required')
    nodes = x.shape[2]//6
    shaped = x.reshape(len(x), 17, 3, 2, nodes)
    return tuple(shaped[:, :, :, channel, :].reshape(len(x), -1) for channel in (0, 1))


def pareto_indices(coordinates):
    """Keep nondominated FP64 pairs, including all exactly equal pairs."""
    xy = np.asarray(coordinates)
    if (xy.dtype != np.float64 or xy.ndim != 2 or xy.shape[1] != 2
            or not len(xy) or not np.isfinite(xy).all()):
        raise ValueError('Nonempty finite candidate-by-two FP64 costs required')
    order = np.argsort(xy[:, 0], kind='stable')
    x, y = xy[order, 0], xy[order, 1]
    # Equal-x groups require their own minimum before prefix comparison: a
    # strict improvement in y is needed against every strictly smaller x.
    starts = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(order)])
    group_minimum = np.minimum.reduceat(y, starts)
    previous_minimum = np.r_[np.inf, np.minimum.accumulate(group_minimum)[:-1]]
    eligible = np.repeat(group_minimum < previous_minimum, sizes)
    keep = eligible & (y == np.repeat(group_minimum, sizes))
    return np.sort(order[keep])
