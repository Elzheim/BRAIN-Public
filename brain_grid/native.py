"""Compile kernels.cpp on this machine and call it through ctypes.

Flags match the reference build. No binary is shipped: the same compiler and C runtime
that build the reference kernels build these, so libm results stay comparable.
"""
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from . import model as m, validation
from .build_cache import verified_build

_DP = c.POINTER(c.c_double)
_IP = c.POINTER(c.c_int64)
ERRORS = {1: 'initial energy exceeds the budget', 2: 'source total energy guard failed', 3: 'source local energy guard failed',
          8: 'invalid native arguments', 9: 'native allocation failed'}


class BuildError(RuntimeError):
    pass


class ForestRun(c.Structure):
    _fields_ = ([(k, c.c_int64) for k in ('nodes', 'edges', 'areas', 'width', 'slots', 'source_stride', 'receiver_stride',
                                          'firing_mode', 'threads', 'forest_nodes', 'lanes', 'rows')]
                + [(k, _IP) for k in ('parent', 'start', 'end', 'first', 'count', 'rep')]
                + [('inputs', _DP), ('response', _DP), ('stats', _DP)]
                + [(k, _DP) for k in ('x0', 'y0', 'omega', 'mu', 'mass', 'weight', 'force_gate', 'port_gain', 'port_count',
                                      'distance', 'edge_count', 'mm', 'freq', 'modes')]
                + [(k, _IP) for k in ('source', 'target', 'area', 'port_index', 'force_group', 'neighbors', 'bridges', 'delays')]
                + [(k, c.c_double) for k in ('dt', 'kappa', 'gamma', 'eta', 'local', 'rref', 'global_budget', 'recovery', 'supply',
                                             'mu_meta', 'omega_slow', 'maintenance_cost', 'distance_cost', 'receiver_dt')]
                + [('tau', c.c_double*3), ('recurrence', c.c_double), ('bridge', c.c_double)])


class FrontierRun(c.Structure):
    _fields_ = ([(k, c.c_int64) for k in ('queries', 'dims', 'atoms', 'candidates', 'kept', 'threads')]
                + [(k, _IP) for k in ('ids', 'kept_index0', 'kept_index1')]
                + [(k, _DP) for k in ('atoms0', 'atoms1', 'x0', 'x1', 'kept_value0', 'kept_value1', 'rest0', 'rest1',
                                      'base0', 'base1', 'scale0', 'scale1')]
                + [('error_coefficient', c.c_double), ('residual_slack', c.c_double), ('counts', c.POINTER(c.c_int32)),
                   ('frontier', c.POINTER(c.c_int32)), ('stats', _DP)])


def _doubles(a):
    return a.ctypes.data_as(_DP)


def _ints(a):
    return a.ctypes.data_as(_IP)


def constants(op, threads):
    """The model part of a ForestRun: what source and receiver steps read. Forest fields stay empty.

    The pointers borrow op's arrays, so op must outlive the struct.
    """
    run = ForestRun(nodes=op.nodes, edges=op.edges, areas=m.AREAS, width=op.width, slots=op.slots,
                    source_stride=round(1/m.SOURCE_DT), receiver_stride=round(1/m.RECEIVER_DT),
                    firing_mode=m.MODES.index(op.mode), threads=threads, dt=m.SOURCE_DT, kappa=m.KAPPA, gamma=m.GAMMA,
                    eta=m.ETA, local=m.LOCAL_BUDGET, rref=m.RESOURCE_REFERENCE, global_budget=m.GLOBAL_BUDGET, recovery=m.RECOVERY,
                    supply=m.SUPPLY_RATE, mu_meta=m.MU_META, omega_slow=m.OMEGA_SLOW, maintenance_cost=m.MAINTENANCE_COST,
                    distance_cost=m.DISTANCE_COST, receiver_dt=m.RECEIVER_DT, recurrence=m.RECEIVER_RECURRENCE, bridge=m.RECEIVER_BRIDGE)
    run.tau = (c.c_double*3)(*m.RECEIVER_TAUS)
    for key in ('x0', 'y0', 'omega', 'mu', 'mass', 'weight', 'force_gate', 'port_gain', 'port_count', 'distance', 'edge_count', 'mm', 'freq', 'modes'):
        setattr(run, key, _doubles(getattr(op, key)))
    for key in ('source', 'target', 'area', 'port_index', 'force_group', 'neighbors', 'bridges', 'delays'):
        setattr(run, key, _ints(getattr(op, key)))
    return run


def cache_root():
    value = os.environ.get('BRAIN_ENGINE_CACHE')
    # A short default: MSVC's cl cannot open sources past MAX_PATH.
    root = Path(value).expanduser() if value else Path(tempfile.gettempdir())/'brain_engine_cache'
    root.mkdir(parents=True, exist_ok=True)
    return root


def find_vcvars():
    if os.name != 'nt':
        return None
    roots = [os.environ.get('ProgramFiles(x86)'), os.environ.get('ProgramFiles')]
    vswhere = Path(roots[0] or r'C:\Program Files (x86)')/'Microsoft Visual Studio'/'Installer'/'vswhere.exe'
    if vswhere.exists():
        result = subprocess.run([str(vswhere), '-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                                 '-property', 'installationPath'], capture_output=True, text=True, errors='replace')
        for line in result.stdout.splitlines():
            candidate = Path(line.strip())/'VC'/'Auxiliary'/'Build'/'vcvars64.bat'
            if candidate.exists():
                return candidate
    for root in roots:
        if root:
            found = sorted((Path(root)/'Microsoft Visual Studio').glob('*/*/VC/Auxiliary/Build/vcvars64.bat'))
            if found:
                return found[-1]
    return None


def msvc_environment():
    """Environment of vcvars64 for child processes; nothing persists after this process."""
    vcvars = find_vcvars()
    if not vcvars:
        return None
    # Paths travel through variables and JSON: console code pages mangle non-ASCII user folders.
    with tempfile.TemporaryDirectory(prefix='be', dir=cache_root()) as folder:
        (Path(folder)/'env.bat').write_bytes(
            b'@echo off\r\ncall "%BE_VCVARS%" >nul 2>&1\r\n'
            b'"%BE_PYTHON%" -c "import os,json;json.dump(dict(os.environ),open(\'env.json\',\'w\',encoding=\'utf-8\'))"\r\n')
        subprocess.run(['cmd', '/d', '/c', '.\\env.bat'], capture_output=True, cwd=folder,
                       env=dict(os.environ, BE_VCVARS=str(vcvars), BE_PYTHON=sys.executable))
        captured = Path(folder)/'env.json'
        if not captured.exists():
            return None
        values = json.loads(captured.read_text(encoding='utf-8'))
    values.pop('BE_VCVARS', None)
    values.pop('BE_PYTHON', None)
    values['VSLANG'] = '1033'
    return values if 'INCLUDE' in {k.upper() for k in values} else None


def path_cl_is_x64():
    """A plain Developer Prompt puts the 32-bit cl first, whose DLL a 64-bit Python cannot load."""
    if os.name != 'nt' or not shutil.which('cl'):
        return False
    result = subprocess.run(['cl'], capture_output=True, text=True, errors='replace')
    banner = (result.stderr+result.stdout).splitlines()
    return bool(banner) and 'x64' in banner[0]


def _run(command, cwd, env=None):
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, errors='replace')
    if result.returncode:
        raise BuildError(f"{' '.join(map(str, command))}\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}")


MSVC_FLAGS = ('/nologo', '/std:c++17', '/O2', '/fp:strict', '/utf-8', '/EHsc', '/MD', '/LD')
GCC_FLAGS = ('-std=c++17', '-O2', '-ffp-contract=off', '-shared', '-fPIC', '-pthread')


def _kernels_output():
    source = Path(__file__).with_name('kernels.cpp')
    # The flags are part of what the binary is: changing one must not load the old build.
    tag = hashlib.sha256(' '.join(MSVC_FLAGS+GCC_FLAGS).encode()+source.read_bytes()).hexdigest()[:16]
    suffix = '.dll' if os.name == 'nt' else '.so'
    return cache_root()/f'brain_engine_{tag}{suffix}'


def build():
    return _build_kernels(output=_kernels_output)


@verified_build('native', cache_root, stamp=lambda: dict(msvc=MSVC_FLAGS, gcc=GCC_FLAGS))
def _build_kernels():
    source = Path(__file__).with_name('kernels.cpp')
    output = _kernels_output()
    suffix = output.suffix
    with tempfile.TemporaryDirectory(prefix='be', dir=cache_root()) as folder:
        shutil.copyfile(source, Path(folder)/'kernels.cpp')
        built = Path(folder)/('engine'+suffix)
        msvc = [*MSVC_FLAGS, 'kernels.cpp', '/Fe:'+built.name]
        if os.name == 'nt' and path_cl_is_x64():
            _run(['cl', *msvc], folder)
        elif os.name == 'nt' and find_vcvars():
            env = msvc_environment()
            if env is None:
                raise BuildError('vcvars64 did not produce a compiler environment')
            _run([shutil.which('cl', path=env.get('PATH') or env.get('Path')) or 'cl', *msvc], folder, env=env)
        else:
            compiler = shutil.which('g++') or shutil.which('clang++')
            if not compiler:
                raise BuildError('No C++ compiler: need cl (Visual Studio) or g++/clang++')
            _run([compiler, *GCC_FLAGS, 'kernels.cpp', '-o', built.name], folder)
        os.replace(built, output)
    return output


class NativeBackend:
    name = 'native-cpp'
    bit_exact = True

    def __init__(self, threads=None):
        self.path = build()
        self.lib = c.CDLL(str(self.path))
        for name, argtypes in (('be_run_forest', [c.POINTER(ForestRun)]), ('be_frontier', [c.POINTER(FrontierRun)]),
                               ('be_audit_lane', [c.POINTER(ForestRun), _DP, _DP, c.c_int64]),
                               ('be_direct_costs', [_DP, _DP, _IP, _DP, c.c_int64, c.c_int64, c.c_int64]),
                               ('be_grid_initial', [c.POINTER(ForestRun), _DP]),
                               ('be_grid_refresh', [c.POINTER(ForestRun), c.c_int64, _DP]),
                               ('be_grid_firing', [c.POINTER(ForestRun), c.c_int64, _DP, _DP]),
                               ('be_grid_advance', [c.POINTER(ForestRun), c.c_int64, c.c_int64, _DP, _DP, _DP, _DP, c.c_double,
                                                    _DP, _DP, _DP])):
            getattr(self.lib, name).argtypes = argtypes
            getattr(self.lib, name).restype = c.c_int
        self.lib.be_grid_state_size.argtypes = [c.POINTER(ForestRun)]
        self.lib.be_grid_state_size.restype = c.c_int64
        self.lib.be_forest_struct_size.restype = c.c_int64
        self.lib.be_frontier_struct_size.restype = c.c_int64
        if self.lib.be_forest_struct_size() != c.sizeof(ForestRun) or self.lib.be_frontier_struct_size() != c.sizeof(FrontierRun):
            raise BuildError('Native struct layout differs from the Python declaration')
        self.threads = int(threads or os.cpu_count() or 1)
        if not 1 <= self.threads <= validation.MAX_THREADS:
            raise ValueError('Native threads must be 1..256')

    def run_forest(self, op, forest, *, _audit_input=None):
        """With _audit_input (8 x 4): that one flat lane's ledger, steps x 10, instead of the forest's response."""
        validation.operators(op)
        forest = validation.forest(forest)
        lanes = len(forest['inputs'])
        response = np.zeros((lanes, forest['rows'], 3*op.width))
        stats = np.zeros(4)
        run = constants(op, self.threads)
        run.forest_nodes, run.lanes, run.rows = len(forest['parent']), lanes, forest['rows']
        for key in ('parent', 'start', 'end', 'first', 'count', 'rep'):
            setattr(run, key, _ints(forest[key]))
        run.inputs, run.response, run.stats = _doubles(forest['inputs']), _doubles(response), _doubles(stats)
        if _audit_input is not None:
            value = np.array(_audit_input, dtype=np.float64, copy=True, order='C')
            if value.shape != (8, 4) or not np.isfinite(value).all():
                raise ValueError('Invalid audit forcing')
            steps = (forest['rows']-2)*run.source_stride+(forest['rows']-1)*run.receiver_stride
            out = np.empty((steps, 10))
            code = self.lib.be_audit_lane(c.byref(run), _doubles(value), _doubles(out), out.size)
            if code:
                raise RuntimeError(f'Native ledger failed: {ERRORS.get(code, code)}')
            return out
        code = self.lib.be_run_forest(c.byref(run))
        if code:
            raise RuntimeError(f'Native forest failed: {ERRORS.get(code, code)}')
        return response, dict(publication_peak=float(stats[0]), source_steps=int(stats[1]), receiver_steps=int(stats[2]), threads=int(stats[3]))

    def frontier(self, tables, queries, error_coefficient, residual_slack):
        x0, x1 = validation.frontier_inputs(tables, queries, error_coefficient, residual_slack)
        t0, t1 = tables
        count, dims = len(x0), x0.shape[1]
        counts = np.zeros(count, dtype=np.int32)
        frontier = np.zeros((count, len(t0.ids)), dtype=np.int32)
        stats = np.zeros(2)
        run = FrontierRun(queries=count, dims=dims, atoms=len(t0.atoms), candidates=len(t0.ids), kept=t0.kept, threads=self.threads,
                          ids=_ints(t0.ids), kept_index0=_ints(t0.kept_index), kept_index1=_ints(t1.kept_index),
                          atoms0=_doubles(t0.atoms), atoms1=_doubles(t1.atoms), x0=_doubles(x0), x1=_doubles(x1),
                          kept_value0=_doubles(t0.kept_value), kept_value1=_doubles(t1.kept_value), rest0=_doubles(t0.rest), rest1=_doubles(t1.rest),
                          base0=_doubles(t0.base), base1=_doubles(t1.base), scale0=_doubles(t0.scale), scale1=_doubles(t1.scale),
                          error_coefficient=error_coefficient, residual_slack=residual_slack, counts=counts.ctypes.data_as(c.POINTER(c.c_int32)),
                          frontier=frontier.ctypes.data_as(c.POINTER(c.c_int32)), stats=_doubles(stats))
        code = self.lib.be_frontier(c.byref(run))
        if code:
            raise RuntimeError(f'Native frontier failed: {ERRORS.get(code, code)}')
        validation.frontier_result(counts, frontier, len(t0.ids))
        return counts, frontier, int(stats[0]), int(stats[1])

    def direct_costs(self, x, atoms, ids):
        x, atoms, ids = validation.direct_inputs(x, atoms, ids)
        out = np.empty((len(x), len(ids)))
        code = self.lib.be_direct_costs(_doubles(x), _doubles(atoms), _ints(ids), _doubles(out), len(x), len(ids), x.shape[1])
        if code:
            raise RuntimeError(f'Native direct costs failed: {ERRORS.get(code, code)}')
        return out
