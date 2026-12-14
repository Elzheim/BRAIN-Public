"""Certified TLR reader: the same Pareto frontier from far fewer coordinate visits.

cost(a, b) = |x|^2 - 2 x.a - 2 x.b + |a|^2 + |b|^2 + 2 a.b

Only the 65 atom inner products depend on the query, and real templates concentrate 99% of
their energy in about 60 of 3264 coordinates. So each atom keeps its largest coordinates and
Cauchy-Schwarz bounds the rest: |x.a - kept part| <= |x_rest||a_rest|. That interval never
selects a candidate. It only discards those proven strictly worse than another in both
channels, so the true frontier always survives. One survivor is the frontier; several get
the original direct FP64 residual, whose frontier is therefore unchanged.

With u=2^-53, D coordinates and S=|x|+|a|+|b|: dot products lose at most (D+8)uS^2 and the
direct path at most 38uS^2, so (2D+128)uS^2 is a conservative rounding half-width.
"""
import numpy as np

from .model import reference_specs, selected_indices
from .tokens import ATOMS, CANDIDATES
from .validation import in_range, mark, matrix, pairs, residual_limit
from .workers import thread_map

UNIT_ROUNDOFF = 2.0**-53
KEPT_COORDINATES = 256
CHANNEL_CHUNK = 32


def templates_from_references(references, budget):
    """The reference's 65x17x384 template bank: nearest earlier onset, shifted in time."""
    x = np.asarray(references)
    indices = selected_indices(budget)
    if x.dtype != np.float64 or x.shape != (budget, 18, 384) or not np.isfinite(x).all() or np.any(x[:, 0]):
        raise ValueError('Complete FP64 references with zero clock 0 required')
    specs = reference_specs()
    group = {}
    for i, y in zip(indices, x):
        f, a, t, amp, _ = specs[i]
        group.setdefault((f, a, t, amp), []).append(y)
    ref = {k: np.mean(v, axis=0) for k, v in group.items()}
    templates = np.zeros((65, 17, 384), dtype=np.float64)
    for i, (f, a, t, amp) in enumerate(ATOMS, 1):
        start = max(k[2] for k in ref if k[0] == f and k[1] == a and k[3] == amp and k[2] <= t)
        shift = t-start
        for clock in range(t+1, 17):
            templates[i, clock] = ref[(f, a, start, amp)][clock-shift]
    return templates


def reference_peaks(references, budget=96):
    """Largest absolute calibration response of each address. Zero means that events there never reached the source."""
    x = np.asarray(references)
    indices = selected_indices(budget)
    if x.ndim != 3 or len(x) != len(indices):
        raise ValueError('One calibration episode per selected reference required')
    specs = reference_specs()
    peaks = np.zeros(4)
    for i, y in zip(indices, x):
        address = specs[i][1]
        peaks[address] = max(peaks[address], float(np.max(np.abs(y))))
    return peaks


def channel_variables(episodes, threads=None):
    """Split the two channels. Each row is checked and copied once, on as many threads as allowed.

    The result is sealed: a reader takes it without a second copy or a second look.
    """
    x = np.asarray(episodes)
    message = 'FP64 receiver endpoints 0..16 with three scales and two channels required'
    if x.dtype != np.float64 or x.ndim != 3 or x.shape[1] != 17 or x.shape[2] % 6:
        raise ValueError(message)
    count, width = len(x), x.shape[2]//6
    shaped = x.reshape(count, 17, 3, 2, width)
    out = np.empty((count, 17*3*width)), np.empty((count, 17*3*width))
    target = out[0].reshape(count, 17, 3, width), out[1].reshape(count, 17, 3, width)
    limit = residual_limit(17*3*width) if width else 0.

    def split(row):
        stop = row+CHANNEL_CHUNK
        if not in_range(x[row:stop], limit):
            return False
        target[0][row:stop] = shaped[row:stop, :, :, 0]
        target[1][row:stop] = shaped[row:stop, :, :, 1]
        return True

    if not all(thread_map(split, range(0, count, CHANNEL_CHUNK), threads)):
        raise ValueError(message)
    return mark(out[0]), mark(out[1])


def direct_costs(queries, atoms, ids, block=16):
    """Original residual arithmetic: x-(a+b), squared, then NumPy's pairwise sum."""
    costs = np.empty((len(queries), len(ids)))
    for begin in range(0, len(ids), block):
        left, right = ids[begin:begin+block].T
        candidate = atoms[left]+atoms[right]
        for q, x in enumerate(queries):
            delta = x-candidate
            delta *= delta
            costs[q, begin:begin+len(left)] = np.sum(delta, axis=1)
    return costs


def pareto_indices(coordinates):
    """Nondominated FP64 pairs, keeping every exactly equal pair."""
    xy = np.asarray(coordinates)
    order = np.argsort(xy[:, 0], kind='stable')
    x, y = xy[order, 0], xy[order, 1]
    starts = np.r_[0, np.flatnonzero(x[1:] != x[:-1])+1]
    sizes = np.diff(np.r_[starts, len(order)])
    group_minimum = np.minimum.reduceat(y, starts)
    previous_minimum = np.r_[np.inf, np.minimum.accumulate(group_minimum)[:-1]]
    eligible = np.repeat(group_minimum < previous_minimum, sizes)
    keep = eligible & (y == np.repeat(group_minimum, sizes))
    return np.sort(order[keep])


def certified_survivors(center0, error0, center1, error1):
    """Drop only candidates whose interval lies strictly behind another's in both channels."""
    low0, high0 = center0-error0, center0+error0
    low1, high1 = center1-error1, center1+error1
    order = np.argsort(high0, kind='stable')
    best_high1 = np.minimum.accumulate(high1[order])
    ahead = np.searchsorted(high0[order], low0, side='left')
    dominated = np.zeros(len(center0), dtype=bool)
    some = ahead > 0
    dominated[some] = best_high1[ahead[some]-1] < low1[some]
    return ~dominated


class ChannelTable:
    """Per-channel values that depend only on the calibration."""

    def __init__(self, atoms, ids, kept=KEPT_COORDINATES):
        self.atoms = matrix(atoms, 'template atoms')
        self.ids = pairs(ids, len(self.atoms))
        self.coordinates = self.atoms.shape[1]
        self.kept = min(kept, self.coordinates)
        left, right = np.asarray(self.ids).T
        atoms = np.asarray(self.atoms)
        gram = atoms@atoms.T
        self.base = gram[left, left]+gram[right, right]+2*gram[left, right]
        norm = np.sqrt(np.sum(atoms*atoms, axis=1))
        self.scale = norm[left]+norm[right]
        # Ascending address order within each atom keeps the query reads cache friendly.
        largest = np.argpartition(-np.abs(atoms), self.kept-1, axis=1)[:, :self.kept]
        self.kept_index = np.ascontiguousarray(np.sort(largest, axis=1).reshape(-1), dtype=np.int64)
        index = self.kept_index.reshape(-1, self.kept)
        self.kept_value = np.take_along_axis(atoms, index, axis=1).reshape(-1)
        remaining = atoms.copy()
        np.put_along_axis(remaining, index, 0., axis=1)
        # Summed directly, not as total minus kept: no cancellation in this bound.
        self.rest = np.sqrt(np.sum(remaining*remaining, axis=1))*(1+1e-12)
        # residual_limit keeps each squared norm under max/256, so all of these are finite. Nothing here changes after this.
        for name in ('base', 'scale', 'kept_index', 'kept_value', 'rest'):
            setattr(self, name, mark(np.ascontiguousarray(getattr(self, name))))
        self.visits_per_query = self.coordinates+len(atoms)*self.kept


def query_channels(observations, threads=None):
    """Observations (Q, 17, 384) as channel arrays. Readers with other templates can share the result."""
    y = np.asarray(observations)
    if y.dtype != np.float64 or y.ndim != 3 or y.shape[1:] != (17, 384) or np.any(y[:, 0]):
        raise ValueError('Complete FP64 observations with zero clock 0 required')
    return channel_variables(y, threads)


class CertifiedReader:
    def __init__(self, templates, backend, kept=KEPT_COORDINATES):
        self.backend = backend
        self.tables = tuple(thread_map(lambda c: ChannelTable(c, CANDIDATES, kept), channel_variables(templates)))
        dims = self.tables[0].coordinates
        self.error_coefficient = (2*dims+128)*UNIT_ROUNDOFF
        self.residual_slack = (2*dims+64)*UNIT_ROUNDOFF
        self.last_stats = {}

    def read(self, observations):
        """observations (Q, 17, 384) -> one sorted candidate-id array per query."""
        return self.read_channels(query_channels(observations))

    def read_channels(self, queries):
        """The same read from query_channels' result."""
        count = len(queries[0])
        counts, frontier, survivors, direct = self.backend.frontier(self.tables, queries, self.error_coefficient, self.residual_slack)
        dims = self.tables[0].coordinates
        self.last_stats = dict(queries=count, mean_survivors=survivors/count, direct_candidates=direct,
                               coordinates_visited=count*sum(t.visits_per_query for t in self.tables)+direct*2*dims,
                               coordinates_direct=count*2*len(CANDIDATES)*dims)
        return [frontier[q, :counts[q]] for q in range(count)]
