"""Content-bound implementation identity, independent of checkout path and line endings.

Hashing every source on each request is slow enough to show, and even looking at each file's time
stamp costs milliseconds on a machine with a scanner on its file system. So the files are looked at
when RECHECK_SECONDS have passed, and a file is read again only when its size or time stamp moved.
"""
import hashlib
import json
from pathlib import Path
import threading
import time

PROFILE = 'brain-batch-fixed64-fp64-v1'
PROFILE_FP32 = 'brain-batch-fixed64-fp32-v2'
RECHECK_SECONDS = 1.
_SUFFIXES = ('.py', '.cpp', '.cu', '.h')
_lock = threading.Lock()
_sources = {}
_files = {}
_manifest = None
_manifest_at = 0.


def _stamp(status):
    return status.st_size, status.st_mtime_ns


def source_manifest():
    """{file name: sha256 with LF line endings} of this package's sources."""
    global _manifest, _manifest_at
    with _lock:
        now = time.monotonic()
        if _manifest is not None and now-_manifest_at < RECHECK_SECONDS:
            return dict(_manifest)
        out = {}
        for path in sorted(Path(__file__).resolve().parent.iterdir()):
            if path.suffix not in _SUFFIXES:
                continue
            stamp = _stamp(path.stat())
            known = _sources.get(path.name)
            if known is None or known[0] != stamp:
                known = _sources[path.name] = stamp, hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            out[path.name] = known[1]
        _manifest, _manifest_at = out, now
        return dict(out)


def source_identity():
    return hashlib.sha256(json.dumps(dict(profile=PROFILE, files=source_manifest()), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_sha256(path):
    """sha256 of a built library, read again only if the file changed."""
    path = Path(path)
    stamp = _stamp(path.stat())
    with _lock:
        known = _files.get(str(path))
        if known is None or known[0] != stamp:
            known = _files[str(path)] = stamp, hashlib.sha256(path.read_bytes()).hexdigest()
        return known[1]


def execution(backend, numpy_version):
    """What produced a result: tokens carry this digest as their source hash unless the caller gives one."""
    precision = getattr(backend, 'precision', 'float64')
    out = dict(profile=PROFILE if precision == 'float64' else PROFILE_FP32, implementation_hash=source_identity(),
               backend=backend.name, precision=precision, numpy=numpy_version)
    if hasattr(backend, 'path'):
        out['native_library_sha256'] = file_sha256(backend.path)
    # A GPU or vector backend still reads with the native kernels.
    reader = getattr(backend, 'reader', None)
    if reader is not None and hasattr(reader, 'path'):
        out['reader_library_sha256'] = file_sha256(reader.path)
    return out


def execution_hash(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
