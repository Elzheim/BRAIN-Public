"""Process-safe, verified build cache: a binary loads only if it matches the receipt written when it was built.

A receipt holds the binary's sha256 and what the build used. Checking one reads the binary once per
process and starts no compiler. A binary with no receipt, or one that differs from its receipt, is set
aside and built again. A lock serializes builds across processes, and the usual case of a finished
build never takes it. A lock whose owner has died is taken over.
"""
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

LOCK_TIMEOUT = 600
OWNERLESS_SECONDS = 60
LAST = {}
_held = set()


def _read_bytes(path):
    # A file scanner can hold a fresh binary for a moment. That must not look like a changed binary.
    for attempt in range(4):
        try:
            return Path(path).read_bytes()
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(.25)


def _sha256(path):
    return hashlib.sha256(_read_bytes(path)).hexdigest()


def _receipt(path):
    return path.with_name(path.name+'.json')


def _matches(path):
    receipt = _receipt(path)
    if not path.exists() or not receipt.exists():
        return False
    try:
        recorded = json.loads(receipt.read_text(encoding='utf-8'))['sha256']
    except (ValueError, KeyError):
        return False
    return recorded == _sha256(path)


def _process_alive(pid):
    if os.name == 'nt':
        import ctypes as c
        kernel = c.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = c.c_void_p
        kernel.OpenProcess.argtypes = [c.c_uint32, c.c_int, c.c_uint32]
        kernel.WaitForSingleObject.argtypes = [c.c_void_p, c.c_uint32]
        kernel.CloseHandle.argtypes = [c.c_void_p]
        handle = kernel.OpenProcess(0x00100000, 0, pid)  # SYNCHRONIZE
        if not handle:
            # Access denied means somebody is there. Anything else means nobody is.
            return c.get_last_error() == 5
        try:
            return kernel.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: still running
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True


def _take_over_if_dead(folder):
    """A build killed from outside leaves its lock behind. Its owner's pid says whether anybody still holds it."""
    owner = folder/'owner.json'
    try:
        pid = json.loads(owner.read_text(encoding='utf-8'))['pid']
    except FileNotFoundError:
        # Between making the folder and writing its owner there is a moment with no owner file.
        try:
            if time.time()-folder.stat().st_mtime < OWNERLESS_SECONDS:
                return
        except OSError:
            return
    except (OSError, ValueError, KeyError):
        return
    else:
        # This process's own pid on a lock it no longer holds: its cleanup failed earlier.
        if str(folder) in _held or (pid != os.getpid() and _process_alive(pid)):
            return
    try:
        owner.unlink(missing_ok=True)
        folder.rmdir()
    except OSError:
        pass


@contextmanager
def lock(root, name, timeout=LOCK_TIMEOUT):
    folder = Path(root)/(name+'.lock')
    begin = time.monotonic()
    while True:
        try:
            folder.mkdir()
            break
        except FileExistsError:
            _take_over_if_dead(folder)
            if time.monotonic()-begin > timeout:
                raise TimeoutError('Build lock remains; check that its process is gone, then remove '+str(folder))
            time.sleep(.2)
    _held.add(str(folder))
    try:
        (folder/'owner.json').write_text(json.dumps(dict(pid=os.getpid(), utc_seconds=time.time())), encoding='utf-8')
        yield
    finally:
        _held.discard(str(folder))
        # A finished build must not fail over its lock file. If a scanner holds it, the next taker finds a lock with no holder.
        try:
            (folder/'owner.json').unlink(missing_ok=True)
            folder.rmdir()
        except OSError:
            pass


def _set_aside(path):
    """Keep an unverified binary for inspection instead of overwriting it.

    Windows lets a loaded library be renamed but not overwritten. A file somebody has open cannot be
    moved at all, and building over it would fail after the whole compile, so that is an error now.
    """
    if path.exists():
        try:
            os.replace(path, path.with_name(f'{path.name}.unverified-{uuid.uuid4().hex[:8]}'))
        except OSError as exc:
            raise RuntimeError(f'{path} does not match its receipt and is in use. Close what is using it, or remove it, and run again.') from exc


def verified_build(kind, cache_root, stamp=None):
    """Wrap a function that builds the keyed output path. stamp(*args) records what the build used."""
    def decorate(function):
        @wraps(function)
        def wrapped(*args, output=None, **kwargs):
            begin = time.perf_counter()
            path = output(*args, **kwargs)
            hit = _matches(path)
            if not hit:
                with lock(cache_root(), kind):
                    hit = _matches(path)
                    if not hit:
                        _set_aside(path)
                        built = function(*args, **kwargs)
                        if built != path:
                            raise RuntimeError('Build landed somewhere unexpected: '+str(built))
                        temporary = _receipt(path).with_name(_receipt(path).name+'.'+uuid.uuid4().hex+'.tmp')
                        record = dict(schema=4, sha256=_sha256(path), binary=path.name, built_with=stamp(*args, **kwargs) if stamp else None)
                        temporary.write_text(json.dumps(record, indent=1), encoding='utf-8')
                        os.replace(temporary, _receipt(path))
            LAST[kind] = dict(hit=hit, path=str(path), sha256=_sha256(path), seconds=time.perf_counter()-begin)
            return path
        return wrapped
    return decorate
