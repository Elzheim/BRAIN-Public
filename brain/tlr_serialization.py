"""Canonical serialization and FP64 identity; independent of legacy readers."""
import json
import hashlib
import numpy as np

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')

def array_hash(x):
    a=np.ascontiguousarray(x)
    return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()
