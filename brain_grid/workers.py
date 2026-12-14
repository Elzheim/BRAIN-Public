"""A shared thread pool for work that releases the GIL: NumPy copies and sha256."""
from concurrent.futures import ThreadPoolExecutor
import os
import threading

_NAME = 'brain-engine'
_lock = threading.Lock()
_pool = None


def thread_map(function, items, threads=None):
    """[function(item) for item in items], in order, on at most `threads` threads."""
    global _pool
    items = list(items)
    cpus = os.cpu_count() or 1
    limit = min(int(threads or cpus), cpus, len(items))
    # A worker waiting on its own pool could deadlock, so nested calls stay serial.
    if limit < 2 or threading.current_thread().name.startswith(_NAME):
        return [function(item) for item in items]
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(cpus, thread_name_prefix=_NAME)
    step = (len(items)+limit-1)//limit
    chunks = [items[i:i+step] for i in range(0, len(items), step)]
    done = _pool.map(lambda chunk: [function(item) for item in chunk], chunks)
    return [value for chunk in done for value in chunk]
