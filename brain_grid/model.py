"""NumPy ports of the fixed BRAIN recipes: graph, mask, receiver wiring, inputs and panels.

Random draws use the same generators, seeds and order as the reference code, so
`python -m brain_engine verify` can compare every array against the real repository.
"""
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
import warnings

import numpy as np

from . import validation

GAIN = .5
NOISE_L2 = .01
GRID = 2
LENGTH = 1
SOURCE_DT = .0625
MASK_SEED_OFFSET = 300000
MASK_PROBABILITY = .35
SWAP_SEED_OFFSET = 900000
AREAS = 2
TYPE_SEED = 42
INHIBITORY_FRACTION = .25

KAPPA = .01
GAMMA = .5
ETA = .1
LOCAL_BUDGET = .9
RESOURCE_REFERENCE = .4
GLOBAL_BUDGET = .6
RECOVERY = .8
SUPPLY_RATE = .6
OMEGA_FAST = .53
OMEGA_SLOW = .5/(8*np.sqrt(2))
MU_CELL = .06
MU_META = .02
META_FRACTION = .005
SPRING = .5
MAINTENANCE_COST = .0002
DISTANCE_COST = .0003

RECEIVER_SEED = 2026
RECEIVER_DT = .125
RECEIVER_TAUS = (.5, 2., 8.)
RECEIVER_RECURRENCE = .15
RECEIVER_BRIDGE = .1
RECEIVER_DELAYS = (0., .125, .25, .375)
RECEIVER_RESOURCE = 2.
RECEIVER_LOCAL_BUDGET = .9
RECEIVER_MAINTENANCE = .0002
RECEIVER_SUPPLY = .6
RECEIVER_GLOBAL = 3.

CARRIERS = np.array([[1., .5, .25], [.25, .5, 1.]], dtype=np.float64)
PORT_GAINS = np.array([[1., .5, .4], [1., 1., .7], [1., .8, .5], [.6, 1., 1.]])
MODES = ('softsign', 'tanh')
QUERY_HORIZON = 16
REFERENCE_HORIZON = 17

GRAPH_ARRAYS = ('area', 'role', 'group', 'local', 'sign', 'input_active', 'source', 'target', 'port', 'tag',
                'multiplicity', 'weight', 'distance')

# Development block 1 of the reference cohort, the one its D0/N16 measurements use.
DEFAULT_BLOCK = dict(block=1, graphs=[1795676204, 7324855], reference_seed=9000004, check_seed=9000005,
                     background_seeds=[9000006, 9000007])


@dataclass
class Graph:
    area: np.ndarray
    role: np.ndarray
    group: np.ndarray
    local: np.ndarray
    sign: np.ndarray
    input_active: np.ndarray
    source: np.ndarray
    target: np.ndarray
    port: np.ndarray
    tag: np.ndarray
    multiplicity: np.ndarray
    weight: np.ndarray
    distance: np.ndarray
    config: dict = field(default_factory=dict)

    @property
    def nodes(self):
        return len(self.area)

    @property
    def edges(self):
        return len(self.source)


def graph_config():
    return dict(areas=AREAS, lengths=(LENGTH,)*(GRID*GRID), seed=42, inhibitory_fraction=INHIBITORY_FRACTION,
                policy='role_compartment')


def potential_graph(seed, candidates_per_route=4):
    config = graph_config()
    lengths, positions = config['lengths'], np.indices((GRID, GRID)).reshape(2, -1).T.astype(float)
    addresses = [(a, r, g, j) for a in range(AREAS) for r in range(4)
                 for g, l in enumerate(lengths) for j in range(l+(l+1)//2)]
    area, role, group, local = np.asarray(addresses, dtype=np.int64).T
    sign = np.where(np.random.default_rng(TYPE_SEED).random(len(area)) < INHIBITORY_FRACTION, -1., 1.)
    rng = np.random.default_rng(seed)
    active = local < np.asarray(lengths)[group]
    pools = {(a, r): np.flatnonzero((area == a) & (role == r)) for a in range(AREAS) for r in range(4)}
    geometry = np.linalg.norm(positions[:, None]-positions[None, :], axis=2)
    rows = []
    for u in range(len(area)):
        a, r = int(area[u]), int(role[u])
        routes = {0: [(a, 1, 0, 0), (a, 0, 1, 1)], 1: [(a, 1, 1, 1), (a, 2, 0, 0)],
                  2: [(a, 3, 1, 2)], 3: [(a, 0, 2, 4), (a, 1, 2, 3)]}[r]
        for other in range(AREAS):
            if other != a and r in (1, 2):
                routes.append((other, 0 if r == 1 else 1, 0 if r == 1 else 2, 0 if r == 1 else 3))
        for ta, tr, port, tag in routes:
            pool = pools[ta, tr]
            pool = pool[pool != u]
            probability = np.exp(-geometry[group[u], group[pool]]/1.5)+.03
            probability /= probability.sum()
            targets = rng.choice(pool, min(candidates_per_route, len(pool)), replace=False, p=probability)
            for v in sorted(targets):
                rows.append((u, int(v), port, tag, float(geometry[group[u], group[v]]+2*(a != ta))))
    data = np.asarray(rows)
    source, target, port, tag = data[:, :4].astype(np.int64).T
    strength = rng.uniform(.2, 1, len(source))
    den = np.bincount(source, weights=strength, minlength=len(area))
    return Graph(area, role, group, local, sign, active, source, target, port, tag,
                 np.ones(len(source), dtype=np.int64), sign[source]*strength/den[source], data[:, 4], config)


def shuffle_within_roles(graph, mask, seed):
    arrays = {name: np.asarray(getattr(graph, name)).copy() for name in GRAPH_ARRAYS}
    source, target = arrays['source'], arrays['target']
    buckets = {}
    for e, v in enumerate(target):
        key = (int(graph.area[v]), int(graph.group[v]), bool(mask[e]), int(graph.role[v]))
        buckets.setdefault(key, []).append(e)
    edge_keys = {(int(u), int(v)) for u, v in zip(source, target)}
    rng = np.random.default_rng(seed)
    for e in rng.permutation(graph.edges):
        u, v = int(source[e]), int(target[e])
        pool = buckets[int(graph.area[v]), int(graph.group[v]), bool(mask[e]), int(graph.role[v])]
        f = int(pool[int(rng.integers(len(pool)))])
        s, t = int(source[f]), int(target[f])
        if u == s or v == t or u == t or s == v or (u, t) in edge_keys or (s, v) in edge_keys:
            continue
        edge_keys.remove((u, v))
        edge_keys.remove((s, t))
        edge_keys.add((u, t))
        edge_keys.add((s, v))
        target[e], target[f] = t, v
    return Graph(**arrays, config=graph.config)


MASK_RULES = ('legacy', 'guarded')
MASK_MAX_DRAWS = 64
INPUT_POLICIES = ('warn', 'error', 'ignore')


class InputReachabilityWarning(UserWarning):
    """An external address keeps no retained edge into its input nodes."""


def input_edge_counts(graph, mask):
    """Retained edges that enter the input-receiving nodes of each address, as an array [address, area].

    External input acts on the edges that enter the nodes with role 0 and input_active. An address whose
    count is zero in every area cannot be driven: events there leave the source untouched.
    """
    mask = np.asarray(mask, dtype=bool)
    target = np.asarray(graph.target)
    if mask.shape != target.shape:
        raise ValueError('One mask entry per potential edge required')
    per_node = np.bincount(target[mask], minlength=graph.nodes)
    sensory = (np.asarray(graph.role) == 0) & np.asarray(graph.input_active, dtype=bool)
    out = np.zeros((int(np.max(graph.group))+1, int(np.max(graph.area))+1), dtype=np.int64)
    np.add.at(out, (np.asarray(graph.group)[sensory], np.asarray(graph.area)[sensory]), per_node[sensory])
    return out


def cut_off_addresses(graph, mask):
    """Addresses without any retained input edge, in ascending order."""
    return tuple(int(a) for a in np.flatnonzero(input_edge_counts(graph, mask).sum(1) == 0))


def input_channel_factors(graph, mask):
    """How strongly each input node shows an event in the two output channels before any transmission.

    Every retained edge into an input node carries the same external drive, and a port mean divides the sum
    over the retained edges of a port by its number of potential edges. With f_p = retained/potential edges
    of port p and the port gains g of the input role, the node publishes an event in proportion to
        channel 1: g0*f0 - g1*f1        channel 2: g0*f0 + g1*f1 - 2*g2*f2.
    Returns {address: ((node, factor 1, factor 2), ...)} with exact fractions.
    """
    mask = np.asarray(mask, dtype=bool)
    target, port = np.asarray(graph.target), np.asarray(graph.port)
    if mask.shape != target.shape:
        raise ValueError('One mask entry per potential edge required')
    gains = [Fraction(float(g)).limit_denominator(1000) for g in PORT_GAINS[0]]
    potential = np.bincount(target*3+port, minlength=3*graph.nodes).reshape(-1, 3)
    retained = np.bincount((target*3+port)[mask], minlength=3*graph.nodes).reshape(-1, 3)
    sensory = np.flatnonzero((np.asarray(graph.role) == 0) & np.asarray(graph.input_active, dtype=bool))
    out = {int(a): [] for a in range(int(np.max(graph.group))+1)}
    for n in sensory:
        f = [Fraction(int(r), max(1, int(p))) for r, p in zip(retained[n], potential[n])]
        out[int(graph.group[n])].append((int(n), gains[0]*f[0]-gains[1]*f[1], gains[0]*f[0]+gains[1]*f[1]-2*gains[2]*f[2]))
    return {a: tuple(rows) for a, rows in out.items()}


def silent_channels(graph, mask):
    """(address, channel) pairs, channels numbered 1 and 2, in which an address is silent before transmission.

    That is the case when the channel factor vanishes at every input node of the address that keeps a retained
    edge. Events there reach the channel only through the coupling between nodes, about a hundred times weaker
    in amplitude, so one channel alone can no longer tell the contents at that address apart. Cut-off addresses
    are reported by cut_off_addresses, not here.
    """
    mask = np.asarray(mask, dtype=bool)
    factors = input_channel_factors(graph, mask)          # checks the mask
    live = np.bincount(np.asarray(graph.target)[mask], minlength=graph.nodes)
    found = []
    for address, rows in factors.items():
        rows = [row for row in rows if live[row[0]]]
        found += [(address, channel) for channel in (1, 2) if rows and all(row[channel] == 0 for row in rows)]
    return tuple(found)


def edge_mask(graph, seed, rule='legacy'):
    """The edge mask of one graph seed and the number of draws it took.

    legacy is the frozen recipe: every potential edge is kept with probability 0.35, whatever that does
    to the input addresses. guarded draws that same mask first and draws again, from the same stream,
    only while an address keeps no input edge; a seed whose first draw is admissible gets the legacy
    mask bit for bit.
    """
    if rule not in MASK_RULES:
        raise ValueError('Mask rule must be legacy or guarded')
    rng = np.random.default_rng(seed+MASK_SEED_OFFSET)
    for draw in range(1, MASK_MAX_DRAWS+1):
        mask = rng.random(graph.edges) < MASK_PROBABILITY
        if rule == 'legacy' or not cut_off_addresses(graph, mask):
            return mask, draw
    raise RuntimeError(f'No admissible mask in {MASK_MAX_DRAWS} draws')


@lru_cache(maxsize=32)
def within_role_graph(seed, mask_rule='legacy'):
    """The reference's variants(p, seed)[0]['within_role'] without its role-relaxed sibling. Read-only and cached.

    The swap keeps the number of retained edges into every node, so a guarded mask stays guarded.
    """
    base = potential_graph(seed)
    mask, _ = edge_mask(base, seed, mask_rule)
    graph = shuffle_within_roles(base, mask, seed+SWAP_SEED_OFFSET)
    for name in GRAPH_ARRAYS:
        setattr(graph, name, validation.seal(getattr(graph, name)))
    return graph, validation.seal(mask)


def receiver_layout(graph):
    groups = GRID*GRID
    cells = LENGTH+(LENGTH+1)//2
    side = GRID
    n = graph.nodes
    area, role, group, local = graph.area, graph.role, graph.group, graph.local
    rank = ((area*4+role)*groups+group)*cells+local
    inverse = np.argsort(rank)
    a, r, g, j = (values[inverse] for values in (area, role, group, local))
    rng = np.random.default_rng(RECEIVER_SEED)
    neighbors = []
    for _ in range(3):
        same = ((a*4+r)*groups+g)*cells+(j+1) % cells
        axis = rng.integers(0, 2, n)
        direction = rng.choice([-1, 1], n)
        row = np.clip(g//side+direction*(axis == 0), 0, side-1)
        col = np.clip(g % side+direction*(axis == 1), 0, side-1)
        adjacent = ((a*4+r)*groups+row*side+col)*cells+j
        neighbors.append(tuple(np.r_[inverse[v[rank]], inverse[v[rank]]+n] for v in (same, adjacent)))
    channel_rank = np.r_[rank, rank+n]
    delay = np.rint(rng.choice(np.asarray(RECEIVER_DELAYS), 2*n)/RECEIVER_DT).astype(np.int64)[channel_rank]
    cr = ((a*4+(r+1) % 4)*groups+g)*cells+j
    ca = (((a+1) % AREAS*4+r)*groups+g)*cells+j
    bridges = np.asarray([np.r_[inverse[v[rank]], inverse[v[rank]]+n] for v in (cr, ca)]
                         + [np.r_[np.arange(n)+n, np.arange(n)]])
    return np.asarray(neighbors, dtype=np.int64), bridges.astype(np.int64), delay


def elastic_matrices(areas=AREAS):
    mass = np.full(areas, META_FRACTION*RESOURCE_REFERENCE/OMEGA_SLOW**2)
    laplacian = (np.eye(areas)*areas-np.ones((areas, areas)))/(areas-1)
    stiffness = OMEGA_SLOW**2*(.25*np.diag(mass)+SPRING*np.sqrt(mass[:, None]*mass[None, :])*laplacian)
    eigenvalues, eigenvectors = np.linalg.eigh(stiffness/np.sqrt(mass[:, None]*mass[None, :]))
    return mass, np.sqrt(eigenvalues), eigenvectors


class Operators:
    """Everything that depends only on the graph, built once and shared by every lane."""

    def __init__(self, graph, mask, mode, inputs='warn'):
        if mode not in MODES:
            raise ValueError('Firing mode must be softsign or tanh')
        if inputs not in INPUT_POLICIES:
            raise ValueError('Input policy must be warn, error or ignore')
        self.graph, self.mask, self.mode = graph, np.asarray(mask), mode
        self.input_edges = input_edge_counts(graph, self.mask)
        self.cut_off = tuple(int(a) for a in np.flatnonzero(self.input_edges.sum(1) == 0))
        if self.cut_off and inputs != 'ignore':
            message = (f'Input address(es) {list(self.cut_off)} keep no retained input edge. Events there cannot drive the source, '
                       'so the reader must hold every query that could involve them. Use the guarded mask rule for new graphs.')
            if inputs == 'error':
                raise ValueError(message)
            warnings.warn(message, InputReachabilityWarning, stacklevel=2)
        groups = len(graph.config['lengths'])
        target, source = graph.target, graph.source
        edge_area = graph.area[target]
        counts = np.bincount(edge_area, minlength=AREAS)
        keep = np.flatnonzero(self.mask)
        self.active = keep
        self.nodes, self.edges = graph.nodes, len(keep)
        self.width = 2*graph.nodes

        def selected(values, dtype=np.float64):
            return np.ascontiguousarray(np.asarray(values)[keep], dtype=dtype)

        self.x0 = selected(.02*np.cos(2*np.pi*graph.group[target]/groups))
        self.y0 = selected(.02*np.sin(2*np.pi*graph.group[target]/groups+.2*graph.role[target]))
        self.omega = selected(OMEGA_FAST*np.where(graph.sign[target] < 0, .92, 1.04))
        self.mu = selected(MU_CELL*np.where(graph.sign[target] < 0, .7, 1.))
        self.mass = selected(1/counts[edge_area])
        self.weight = selected(graph.weight)
        self.distance = selected(graph.distance)
        self.source = selected(source, np.int64)
        self.target = selected(target, np.int64)
        self.area = selected(edge_area, np.int64)
        port_index = target*3+graph.port
        self.port_index = selected(port_index, np.int64)
        self.force_group = selected(graph.group[target], np.int64)
        gate = graph.input_active.astype(np.float64)*(graph.role == 0).astype(np.float64)
        self.force_gate = selected(gate[target])
        self.port_gain = np.ascontiguousarray(PORT_GAINS[graph.role].reshape(-1), dtype=np.float64)
        self.port_count = np.maximum(1, np.bincount(port_index, minlength=3*graph.nodes)).astype(np.float64)
        self.edge_count = counts.astype(np.float64)
        self.mm, self.freq, modes = elastic_matrices()
        self.modes = np.ascontiguousarray(modes.reshape(-1), dtype=np.float64)
        neighbors, bridges, delays = receiver_layout(graph)
        self.neighbors = np.ascontiguousarray(neighbors.reshape(-1), dtype=np.int64)
        self.bridges = np.ascontiguousarray(bridges.reshape(-1), dtype=np.int64)
        self.delays = np.ascontiguousarray(delays, dtype=np.int64)
        self.slots = int(delays.max())+1
        self.layout = neighbors, bridges, delays
        validation.operators(self)


def background(seed, repeat):
    """Paired 8-clock noise at the four addresses: the reference's blank input row."""
    base = np.random.default_rng(seed+2000000+47000000+repeat*100000).normal(size=(8, GRID*GRID))
    base *= NOISE_L2/np.linalg.norm(base, axis=1, keepdims=True)
    return base


def carrier_forcing(events):
    y = np.zeros((8, 4), dtype=np.float64)
    for f, a, t, amp in events:
        y[t:t+3, a] += float(amp)*CARRIERS[f]
    return y


def reference_specs():
    return tuple((f, a, t, amp, r) for r in (0, 1) for f in (0, 1) for a in range(4)
                 for t in (1, 3, 5) for amp in (.5, 1.))


def selected_indices(budget):
    if budget not in (16, 96):
        raise ValueError('Registered reference budget required')
    return tuple(i for i, s in enumerate(reference_specs()) if budget == 96 or (s[4] == 0 and s[2] == 1))


MISSING80 = tuple(i for i in range(96) if i not in selected_indices(16))


def query_panel():
    """The fixed 177 confirmation forcing rows: blank, 32 singles, 144 mixtures."""
    rows = [[]]
    for anchor in (3, 4):
        for f in (0, 1):
            for a in range(4):
                for amp in (.5, 1.):
                    rows.append([(f, a, anchor, amp)])
    for anchor in (3, 4):
        for au, av in ((.5, 1.), (1., .5)):
            for a in range(4):
                for b in range(4):
                    if a == b:
                        continue
                    for order in range(3):
                        tu, tv = ((anchor-1, anchor+1), (anchor, anchor), (anchor+1, anchor-1))[order]
                        rows.append([(0, a, tu, au), (1, b, tv, av)])
    return np.stack([carrier_forcing(events) for events in rows])


def check_panel():
    return query_panel()[1:33]


def forcing_label(row):
    """What one forcing row holds: (U address, V address, order), -1 where absent. Order 0 is U first, 1 together, 2 V first."""
    x = np.asarray(row)
    found = {}
    for address in np.flatnonzero(np.any(x != 0, axis=0)):
        column = x[:, address]
        start = int(np.flatnonzero(column)[0])
        # Both carriers last three clocks, U falling and V rising, so one comparison tells them apart.
        found[0 if column[start] > column[start+2] else 1] = (int(address), start)
    if not found:
        return (-1, -1, -1)
    if len(found) == 1:
        return (found[0][0], -1, -1) if 0 in found else (-1, found[1][0], -1)
    first_u, first_v = found[0][1], found[1][1]
    return (found[0][0], found[1][0], 0 if first_u < first_v else 1 if first_u == first_v else 2)


def block_for_check(index, stream):
    """The seeds of one graph pair in a registered check: independent children of one seed sequence per stream."""
    ids = np.random.SeedSequence([20261105, stream, index]).generate_state(5).tolist()
    return dict(block=index, graphs=ids[:2], reference_seed=ids[2], check_seed=ids[3],
                background_seeds=[ids[4], int(np.random.SeedSequence(ids).generate_state(1)[0])])


@dataclass
class Panel:
    """One paired-blank acquisition: forcing rows on a single background."""
    forcing: np.ndarray
    seed: int
    repeat: int
    horizon: int
    role: str = ''
    indices: tuple = ()
    _inputs: np.ndarray = field(default=None, init=False, repr=False, compare=False)

    def inputs(self):
        """Lane 0 is the blank. Read-only and computed once: every graph runs the same lanes."""
        if self._inputs is None:
            base = background(self.seed, self.repeat)
            self._inputs = validation.seal(np.stack([base]+[base+GAIN*row for row in self.forcing]))
        return self._inputs


def reference_panels(indices, seed, role):
    specs = reference_specs()
    panels = []
    for repeat in sorted({specs[i][4] for i in indices}):
        group = tuple(i for i in indices if specs[i][4] == repeat)
        forcing = np.stack([carrier_forcing([specs[i][:4]]) for i in group])
        panels.append(Panel(forcing, seed, repeat, REFERENCE_HORIZON, role, group))
    return panels


def build_forest(panels):
    """Merge lanes whose input prefixes match: equal state and input give equal bits.

    Lanes are sorted so that every shared prefix is a contiguous range. A node runs clocks
    [start, end) and writes its receiver response to all lanes below it.
    """
    all_inputs, nodes, ranges = [], [], []
    offset = 0
    for panel in panels:
        x = panel.inputs()
        keys = [[row.tobytes() for row in lane] for lane in x]
        order = sorted(range(len(x)), key=keys.__getitem__)
        sorted_keys = [keys[i] for i in order]

        def grow(lo, hi, clock, parent):
            c = clock
            while c < 8 and all(sorted_keys[i][c] == sorted_keys[lo][c] for i in range(lo+1, hi)):
                c += 1
            end = panel.horizon if c == 8 else c
            if end > clock:
                nodes.append((parent, clock, end, offset+lo, hi-lo, offset+lo))
                parent = len(nodes)-1
            if c == 8:
                return
            begin = lo
            for i in range(lo+1, hi+1):
                if i == hi or sorted_keys[i][c] != sorted_keys[begin][c]:
                    grow(begin, i, c, parent)
                    begin = i

        grow(0, len(x), 0, -1)
        position = np.empty(len(x), dtype=np.int64)
        position[order] = offset+np.arange(len(x))
        all_inputs.append(x[order])
        ranges.append(position)
        offset += len(x)
    table = np.asarray(nodes, dtype=np.int64)
    inputs = np.ascontiguousarray(np.concatenate(all_inputs), dtype=np.float64)
    rows = max(panel.horizon for panel in panels)+1
    naive = sum(16*panel.horizon*(len(panel.forcing)+1) for panel in panels)
    return validation.forest(dict(parent=table[:, 0].copy(), start=table[:, 1].copy(), end=table[:, 2].copy(), first=table[:, 3].copy(),
                                  count=table[:, 4].copy(), rep=table[:, 5].copy(), inputs=inputs, rows=rows, positions=ranges, naive_source_steps=naive))


def receiver_certificate(peak):
    """Prove the passive receiver cannot clip: alpha==1 at every microstep for |publication|<=peak.

    Layer norms are bounded by the contraction fixed point. Each block's masses sum to one, so
    energy<=s^2/2 and work<=d^2/2+s*d. Supply refills a fraction of the resource deficit per
    microstep, which bounds the deficit for any horizon. Thus the fast path needs no per-lane ledger.
    """
    keep = 1-RECEIVER_RECURRENCE
    b0 = peak/keep
    b1 = b0/keep
    b2 = b1/keep
    decays = np.exp(-RECEIVER_DT/np.asarray(RECEIVER_TAUS))
    d = (1-decays)*np.array([peak+RECEIVER_RECURRENCE*b0, b0+RECEIVER_RECURRENCE*b1, b1+RECEIVER_RECURRENCE*b2])
    state = np.array([b0, b1, b2])
    energy = .5*state*state
    work = .5*d*d+state*d
    refill = RECEIVER_SUPPLY*RECEIVER_DT
    deficit = (RECEIVER_MAINTENANCE*RECEIVER_DT+work)/refill
    room = np.minimum(RECEIVER_RESOURCE-deficit, RECEIVER_LOCAL_BUDGET-energy)
    blocks = 3*AREAS
    headroom = blocks*RECEIVER_GLOBAL-blocks*(RECEIVER_RESOURCE+float(energy.max()))
    supply_uncapped = headroom >= blocks*refill*float(deficit.max())
    margin = float(np.min(room-work*(1+1e-9)))
    return dict(peak=float(peak), margin=margin, certified=bool(margin > 0 and supply_uncapped))
