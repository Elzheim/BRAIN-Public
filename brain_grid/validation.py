"""Owned, bounded, finite arrays at the native boundary, and each array checked once.

Native code reads through raw pointers with the GIL released, so what it reads must be in range and
must not change under it. Copying and re-checking at every call gives that, at the price of the time
this engine exists to save. So an array is checked when it enters and then marked. A marked array is
immutable for good, because its only owner is a read-only buffer, and needs no second look.

Two levels. seal() only makes an array immutable: it says nothing about the values. mark() also says
that one of the checks in this module has passed. Views of marked data stay marked if they are still
contiguous, and copies and arithmetic results are new data that nobody has checked.
"""
import numpy as np

MAX_BYTES = 128 << 20
MAX_THREADS = 256
OPERATOR_FLOATS = ('x0', 'y0', 'omega', 'mu', 'mass', 'weight', 'force_gate', 'distance')
OPERATOR_TABLES = (('port_gain', 192), ('port_count', 192), ('edge_count', 2), ('mm', 2), ('freq', 2), ('modes', 4))
OPERATOR_POSITIVE = ('omega', 'mass', 'mm', 'freq', 'port_count', 'edge_count')
FOREST_TOPOLOGY = ('parent', 'start', 'end', 'first', 'count', 'rep')


class Checked(np.ndarray):
    """An array over a buffer nobody can write through. mark() alone sets the flag that says its values passed."""

    def __array_finalize__(self, obj):
        self.values_checked = getattr(obj, 'values_checked', False) and self.base is not None


def is_checked(value, dtype=None, shape=None):
    """Passed a check here, cannot change, and native code can walk it with a plain pointer."""
    return (isinstance(value, Checked) and value.values_checked and not value.flags.writeable and value.flags.c_contiguous and value.flags.aligned
            and (dtype is None or value.dtype == dtype) and (shape is None or value.shape == shape))


def seal(fresh):
    """Immutable view of an array the caller made and will not keep a writeable reference to. No copy, no check."""
    a = np.asarray(fresh)
    if a.size == 0:
        a.flags.writeable = False
        return a
    if not a.flags.c_contiguous:
        a = a.copy(order='C')
    return np.frombuffer(memoryview(a).toreadonly(), dtype=a.dtype).reshape(a.shape)


def frozen(value, dtype=None):
    """Immutable copy of something borrowed. No check."""
    return seal(np.array(value, dtype=dtype, copy=True, order='C'))


def mark(fresh):
    """seal() for an array whose values have just passed a check. Only code that has checked them may call this."""
    out = seal(fresh).view(Checked)
    out.values_checked = True
    return out


def residual_limit(coordinates):
    """Above this a squared residual over these coordinates could overflow."""
    return np.sqrt(np.finfo(np.float64).max)/(16*np.sqrt(coordinates))


def in_range(a, limit):
    """Min and max propagate NaN and an infinity fails the limit, so one pass covers finite and bounded."""
    return a.size == 0 or bool(a.min() >= -limit and a.max() <= limit)


def matrix(value, name='matrix', *, own=True):
    if is_checked(value, np.float64) and value.ndim == 2 and min(value.shape) >= 1:
        return value
    a = np.asarray(value)
    if (a.dtype != np.float64 or a.ndim != 2 or min(a.shape) < 1 or a.shape[1] > 65536 or a.nbytes > MAX_BYTES
            or not in_range(a, residual_limit(a.shape[1]))):
        raise ValueError('Finite bounded FP64 '+name+' required')
    return mark(np.array(a, copy=True, order='C')) if own else np.require(a, requirements=['C', 'A'])


def pairs(value, atoms):
    a = np.asarray(value)
    if (a.dtype.kind not in 'iu' or a.ndim != 2 or a.shape[1] != 2 or not 1 <= len(a) <= 833 or np.any(a < 0) or np.any(a >= atoms)):
        raise ValueError('In-range integer candidate address pairs required')
    return value if is_checked(value, np.int64) else mark(np.array(a, dtype=np.int64, copy=True, order='C'))


def direct_inputs(x, atoms, ids):
    x, atoms = matrix(x, 'queries'), matrix(atoms, 'atoms')
    ids = pairs(ids, len(atoms))
    if x.shape[1] != atoms.shape[1]:
        raise ValueError('Query and atom coordinate dimensions differ')
    if x.nbytes+atoms.nbytes+ids.nbytes+len(x)*len(ids)*8 > MAX_BYTES:
        raise ValueError('Native residual payload budget exceeded')
    return x, atoms, ids


def _check_table(table, coordinates):
    """Native code walks these by pointer, so a usable copy would not help: the table's own arrays must be right."""
    atoms = table.atoms
    if not isinstance(atoms, np.ndarray) or atoms.dtype != np.float64 or atoms.ndim != 2 or not atoms.flags.c_contiguous or not atoms.flags.aligned:
        raise ValueError('Invalid cached native atoms')
    matrix(atoms, 'cached atoms', own=False)
    if atoms.shape[1] != coordinates:
        raise ValueError('Query/template coordinate mismatch')
    ids = table.ids
    if not isinstance(ids, np.ndarray) or ids.dtype != np.int64 or not ids.flags.c_contiguous or not ids.flags.aligned:
        raise ValueError('Invalid cached native ids')
    pairs(ids, len(atoms))
    if table.coordinates != coordinates or type(table.kept) is not int or not 1 <= table.kept <= coordinates:
        raise ValueError('Invalid cached coordinate extent')
    k, candidates = len(atoms), len(ids)
    fields = (('kept_index', (k*table.kept,), np.int64), ('kept_value', (k*table.kept,), np.float64),
              ('base', (candidates,), np.float64), ('scale', (candidates,), np.float64), ('rest', (k,), np.float64))
    if is_checked(atoms) and all(is_checked(getattr(table, name), dtype, shape) for name, shape, dtype in fields):
        return
    for name, shape, dtype in fields:
        value = getattr(table, name)
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype or not value.flags.c_contiguous or not value.flags.aligned:
            raise ValueError('Invalid cached native '+name)
    for name in ('kept_value', 'base', 'scale', 'rest'):
        if not np.isfinite(getattr(table, name)).all():
            raise ValueError('Invalid cached native '+name)
    if np.any(table.kept_index < 0) or np.any(table.kept_index >= coordinates):
        raise ValueError('Cached coordinate outside atom')
    if np.any(table.rest < 0) or np.any(table.scale < 0):
        raise ValueError('Negative norm bound')


def frontier_inputs(tables, queries, error_coefficient, residual_slack):
    """The two query channels, owned and in range. Marked tables and queries pass on their shapes alone."""
    if len(tables) != 2 or len(queries) != 2:
        raise ValueError('Exactly two channels required')
    t0, t1 = tables
    x0, x1 = (matrix(q, 'channel queries') for q in queries)
    if x0.shape != x1.shape:
        raise ValueError('Channel query shapes differ')
    if (not np.isfinite([error_coefficient, residual_slack]).all() or min(error_coefficient, residual_slack) < 0
            or max(error_coefficient, residual_slack) > 1):
        raise ValueError('Finite roundoff bound parameters within 0..1 required')
    for table in tables:
        _check_table(table, x0.shape[1])
    if t0.atoms.shape != t1.atoms.shape or t0.kept != t1.kept or (t0.ids is not t1.ids and not np.array_equal(t0.ids, t1.ids)):
        raise ValueError('Incompatible channel tables')
    if x0.nbytes+x1.nbytes+len(x0)*len(t0.ids)*4 > MAX_BYTES:
        raise ValueError('Frontier payload budget exceeded')
    return x0, x1


def frontier_result(counts, frontier, candidates):
    """Every counted id in range, strictly ascending. An empty frontier is a failure and never a blank input."""
    if counts.size == 0:
        return
    if counts.min() < 1 or counts.max() > candidates:
        raise FloatingPointError('Invalid/empty frontier; numerical failure is not blank input')
    width = int(counts.max())
    rows = frontier[:, :width]
    counted = np.arange(width) < counts[:, None]
    if np.any(((rows < 0) | (rows >= candidates)) & counted) or (width > 1 and np.any((rows[:, 1:] <= rows[:, :-1]) & counted[:, 1:])):
        raise ValueError('Unsorted, duplicate or out-of-range frontier')


def operators(op):
    """Check and mark the arrays of an Operators, once. Later calls only confirm that each is still that array."""
    addresses = (('source', op.edges, 64), ('target', op.edges, 64), ('area', op.edges, 2), ('port_index', op.edges, 192), ('force_group', op.edges, 4),
                 ('neighbors', 768, 128), ('bridges', 384, 128), ('delays', 128, op.slots))
    floats = [(name, op.edges) for name in OPERATOR_FLOATS]+list(OPERATOR_TABLES)
    if (getattr(op, 'checked_slots', None) == op.slots and all(is_checked(getattr(op, name), np.float64, (count,)) for name, count in floats)
            and all(is_checked(getattr(op, name), np.int64, (count,)) for name, count, _ in addresses)):
        return op
    if (op.nodes != 64 or op.width != 128 or not 1 <= op.edges <= 576 or not 1 <= op.slots <= 4 or op.mode not in ('softsign', 'tanh')):
        raise ValueError('The engine supports the registered 64-node fixed graph only')
    for name, count in floats:
        a = np.asarray(getattr(op, name))
        if a.dtype != np.float64 or a.shape != (count,) or not np.isfinite(a).all():
            raise ValueError('Invalid fixed operator '+name)
        if name in OPERATOR_POSITIVE and np.any(a <= 0):
            raise ValueError('Positive operator required: '+name)
    for name, count, upper in addresses:
        a = np.asarray(getattr(op, name))
        if a.dtype.kind not in 'iu' or a.shape != (count,) or np.any(a < 0) or np.any(a >= upper):
            raise ValueError('Invalid native operator addresses: '+name)
    # Only now, so a refused replacement leaves nothing half done.
    for name, _ in floats:
        setattr(op, name, mark(np.array(getattr(op, name), copy=True, order='C')))
    for name, _, _ in addresses:
        setattr(op, name, mark(np.array(getattr(op, name), dtype=np.int64, copy=True, order='C')))
    op.checked_slots = op.slots
    return op


def forest(value):
    """A forest that cannot write outside its response: causal, in range, siblings never overlapping.

    Returns a dict with every array marked. A forest this package built passes without a copy. The
    topology is looked at every time: it is a few integer comparisons, and it is what guards the writes.
    """
    x = value['inputs']
    if not is_checked(x, np.float64) or x.ndim != 3 or x.shape[1:] != (8, 4) or not len(x):
        x = np.asarray(x)
        if x.dtype != np.float64 or x.ndim != 3 or x.shape[1:] != (8, 4) or not len(x) or not np.isfinite(x).all():
            raise ValueError('Registered finite eight-frame forest required')
        x = mark(np.array(x, copy=True, order='C'))
    rows = value['rows']
    if not isinstance(rows, (int, np.integer)) or rows < 2 or x.nbytes+len(x)*int(rows)*384*8 > MAX_BYTES:
        raise ValueError('Forest payload budget exceeded')
    rows = int(rows)
    out = dict(value, inputs=x, rows=rows)
    arrays = {}
    for name in FOREST_TOPOLOGY:
        a = value[name]
        if not is_checked(a, np.int64) or a.ndim != 1:
            a = np.asarray(a)
            if a.dtype.kind not in 'iu' or a.ndim != 1 or not len(a) or (a.dtype.kind == 'u' and np.any(a > np.iinfo(np.int64).max)):
                raise ValueError('Integer forest layout required')
            # Marked below, once the whole topology has passed: on refusal these copies go away with the exception.
            a = mark(np.array(a, dtype=np.int64, copy=True, order='C'))
        arrays[name] = out[name] = a
    size = len(arrays['parent'])
    if size > 8192 or any(len(a) != size for a in arrays.values()):
        raise ValueError('Forest node budget/extent differs')
    parent, start, end = np.asarray(arrays['parent']), np.asarray(arrays['start']), np.asarray(arrays['end'])
    first, count, rep = np.asarray(arrays['first']), np.asarray(arrays['count']), np.asarray(arrays['rep'])
    stop = first+count
    if (np.any(parent < -1) or np.any(parent >= np.arange(size)) or np.any(start < 0) or np.any(end <= start) or np.any(end >= rows)
            or np.any(first < 0) or np.any(count < 1) or np.any(stop > len(x)) or np.any(rep < first) or np.any(rep >= stop)):
        raise ValueError('Invalid forest topology or lane extent')
    child = parent >= 0
    above = parent[child]
    if np.any(start[~child] != 0) or np.any(start[child] != end[above]) or np.any(first[child] < first[above]) or np.any(stop[child] > stop[above]):
        raise ValueError('Noncausal forest partition')
    # Children of one parent, in lane order, must not overlap: two nodes must never write one lane's rows.
    order = np.lexsort((first, parent))
    same = parent[order[1:]] == parent[order[:-1]]
    if np.any(first[order[1:]][same] < stop[order[:-1]][same]):
        raise ValueError('Overlapping forest siblings')
    return out
