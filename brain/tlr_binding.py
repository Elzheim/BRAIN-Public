"""Address-aware TLR: fixed observed primitive references, channel SSE/Pareto.

Coordinates preserve input address semantics through a declared temporal-carrier
basis. Mixed template addition is an approximation to a nonlinear source, not a
linearity theorem. Query labels/forcing/split masks are never inference inputs.
"""
import base64
import json
from functools import lru_cache
import numpy as np
import hashlib

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()

from brain.tlr_serialization import canonical, array_hash
from brain.tlr_numeric import direct_costs
from brain.tlr_numeric import channel_variables
from brain.tlr_numeric import pareto_indices

BASIS='binding_temporal_uv_v1'
SCHEMA='tlr-binding-context-v1'
CARRIERS=np.array([[1.,.5,.25],[.25,.5,1.]],dtype=np.float64)
CARRIERS.flags.writeable=False
CAP=8192
_GRAMMAR_CACHE_MAX_BYTES=16<<10


def reference_specs():
    return tuple((f,a,t,amp,r) for r in (0,1) for f in (0,1) for a in range(4)
        for t in (1,3,5) for amp in (.5,1.))


@lru_cache(maxsize=1)
def grammar():
    atoms=tuple((f,a,t,amp) for f in (0,1) for a in range(4) for t in range(2,6) for amp in (.5,1.))
    indices=[(0,0)];labels=[(-1,-1,-1)]
    for i,(f,a,_,_) in enumerate(atoms,1):
        indices.append((i,0));labels.append((a,-1,-1) if f==0 else (-1,a,-1))
    for i,u in enumerate(atoms,1):
        if u[0]!=0:continue
        for j,v in enumerate(atoms,1):
            if v[0]!=1 or u[1]==v[1]:continue
            indices.append((i,j));labels.append((u[1],v[1],0 if u[2]<v[2] else 1 if u[2]==v[2] else 2))
    ids=np.asarray(indices,dtype=np.int16);lab=np.asarray(labels,dtype=np.int8)
    ids.flags.writeable=False;lab.flags.writeable=False
    assert len(atoms)==64 and len(ids)==833
    return atoms,ids,lab


def _grammar_cache_payload(basis,atoms,index_dtype,index_shape,index_bytes,
                           label_dtype,label_shape,label_bytes):
    # Logical retained key bytes +64 ASCII SHA256 value bytes. Python tuple,
    # integer and LRU bookkeeping/RSS are distinct from this payload budget.
    return (len(basis)+len(atoms)+len(index_dtype.encode('ascii'))+8*len(index_shape)+len(index_bytes)
            +len(label_dtype.encode('ascii'))+8*len(label_shape)+len(label_bytes)+64)


@lru_cache(maxsize=1)
def _grammar_digest(basis,atoms,index_dtype,index_shape,index_bytes,
                    label_dtype,label_shape,label_bytes):
    """One bounded, private content snapshot; never cache an ndarray or state."""
    if _grammar_cache_payload(basis,atoms,index_dtype,index_shape,index_bytes,label_dtype,label_shape,label_bytes)>_GRAMMAR_CACHE_MAX_BYTES:
        raise ValueError('Grammar digest cache payload exceeds16KiB')
    i=np.frombuffer(index_bytes,dtype=index_dtype).reshape(index_shape)
    l=np.frombuffer(label_bytes,dtype=label_dtype).reshape(label_shape)
    return digest(dict(basis=json.loads(basis),atoms=json.loads(atoms),indices=i.tolist(),labels=l.tolist()))


def grammar_hash():
    a,i,l=grammar()
    # Integer array bytes are a complete key even after writes are re-enabled.
    # Restrict the cache to plain fixed grammar values. Unsupported/large inputs
    # still take the original expression, including its success/error semantics.
    supported=(type(BASIS) is str and type(a) is tuple and len(a)<=64
        and all(type(row) is tuple and len(row)==4
                and all(type(v) in (int,float,bool) for v in row) for row in a)
        and type(i) is np.ndarray and type(l) is np.ndarray
        and i.dtype.kind in 'iu' and l.dtype.kind in 'iu'
        and i.dtype.metadata is None and l.dtype.metadata is None
        and i.nbytes+l.nbytes<=_GRAMMAR_CACHE_MAX_BYTES-64)
    if supported:
        try:
            # JSON bytes distinguish bool/int and signedzero/float values that
            # compare equal as Python tuples but produce different old digests.
            key=(canonical(BASIS),canonical(a),i.dtype.str,i.shape,i.tobytes(),
                 l.dtype.str,l.shape,l.tobytes())
        except (TypeError,ValueError,OverflowError):
            key=None
        if key is not None and _grammar_cache_payload(*key)<=_GRAMMAR_CACHE_MAX_BYTES:
            return _grammar_digest(*key)
    return digest(dict(basis=BASIS,atoms=a,indices=i.tolist(),labels=l.tolist()))


def carrier_forcing(events):
    """Pure 8-clock by4-address forcing, before gain/background."""
    y=np.zeros((8,4),dtype=np.float64)
    for f,a,t,amp in events:
        if type(f) is not int or f not in (0,1) or type(a) is not int or not 0<=a<4 or type(t) is not int or not 1<=t<=5 or amp not in (.5,1.):
            raise ValueError('Declared carrier/four-address/onset/amplitude domain required')
        y[t:t+3,a]+=float(amp)*CARRIERS[f]
    return y


def raw_input_oracle(pure):
    """Infer components from each physical address column, no event/grammar IDs.

    At most one motif at any occupied address; pure forcing only. The experiment
    verifies actual input-minus-paired-background against this array separately.
    """
    x=np.asarray(pure)
    if x.dtype!=np.float64 or x.shape!=(8,4) or not np.isfinite(x).all() or np.any(x<0):
        raise ValueError('Pure finite nonnegative FP64 8x4 input required')
    events=[];seen=set()
    for a in range(4):
        nz=np.flatnonzero(x[:,a]>0)
        if not len(nz):continue
        if len(nz)!=3 or not np.array_equal(nz,np.arange(nz[0],nz[0]+3)):
            raise ValueError('Address does not contain exactly one three-clock motif')
        values=x[nz,a];first,last=float(values[0]),float(values[-1])
        f=0 if first>last else 1
        amp=float(values.max())
        if amp not in (.5,1.) or not np.array_equal(values,amp*CARRIERS[f]) or f in seen:
            raise ValueError('Unsupported carrier or repeated family')
        seen.add(f);events.append((f,a,int(nz[0]),amp))
    events.sort()
    addr=[-1,-1];time=[None,None]
    for f,a,t,_ in events:addr[f]=a;time[f]=t
    order=-1 if any(t is None for t in time) else 0 if time[0]<time[1] else 1 if time[0]==time[1] else 2
    return tuple(addr+[order]),tuple(events)


def property_packet(ids):
    ids=np.asarray(ids)
    _,_,labels=grammar()
    if ids.dtype.kind not in 'iu' or ids.ndim!=1 or len(np.unique(ids))!=len(ids) or np.any(ids<0) or np.any(ids>=len(labels)):
        raise ValueError('Unique in-range integer event hypotheses required')
    ids=np.sort(ids);lab=labels[ids]
    rows=dict(u_address=lab[:,0:1],v_address=lab[:,1:2],
        presence=((lab[:,0]>=0).astype(int)+2*(lab[:,1]>=0))[:,None],
        binding=lab[:,:2],order=lab[:,2:3],joint=lab)
    props={}
    for name,values in rows.items():
        choices=sorted(set(map(tuple,values.tolist())))
        choices=[v[0] if len(v)==1 else list(v) for v in choices]
        props[name]=dict(status='conflict' if not choices else 'unique' if len(choices)==1 else 'ambiguous',
            value=choices[0] if len(choices)==1 else None,values=choices)
    return dict(hypothesis_ids=ids.tolist(),candidates=len(ids),properties=props,
        status=props['joint']['status'],scope='Empirical additive-template Pareto candidates, not a confidence or truth-containing set')


class BindingReader:
    def __init__(self,reference):
        x=np.asarray(reference)
        if x.dtype!=np.float64 or x.shape!=(96,18,384) or not np.isfinite(x).all() or np.any(x[:,0]):
            raise ValueError('96 complete observed primitive references 0..17 at known reset required')
        self.reference_hash=array_hash(x)
        ref=x.reshape(2,48,18,384).mean(0)
        specs=[v[:4] for v in reference_specs()[:48]]
        lookup={k:i for i,k in enumerate(specs)};atoms,_,_=grammar()
        templates=np.zeros((65,17,384),dtype=np.float64)
        for i,(f,a,t,amp) in enumerate(atoms,1):
            start=max(v for v in (1,3,5) if v<=t);shift=t-start
            for clock in range(t+1,17):
                source_clock=clock-shift
                if not 0<=source_clock<=17:raise ValueError('Template clock unavailable')
                templates[i,clock]=ref[lookup[(f,a,start,amp)],source_clock]
        templates.flags.writeable=False;self.templates=templates
        self.channels=channel_variables(templates)
        for c in self.channels:c.flags.writeable=False

    def costs(self,query):
        y=np.asarray(query)
        if y.dtype!=np.float64 or y.ndim!=3 or y.shape[1:]!=(17,384) or np.any(y[:,0]):
            raise ValueError('Complete 384-state receiver clock16 prefix and known reset required')
        x=channel_variables(y);ids=grammar()[1]
        return np.stack([direct_costs(v,t,ids) for v,t in zip(x,self.channels)],axis=-1)

    def read(self,query):
        return [property_packet(pareto_indices(row)) for row in self.costs(query)]

    def read_available(self,stream):
        y=np.asarray(stream)
        if y.ndim!=3 or y.shape[1]<17:raise ValueError('Clock16 not available')
        return self.read(y[:,:17])


def encode(row,*,graph_id,source_hash,reference_hash,observation_hash):
    expected=property_packet(np.asarray(row['hypothesis_ids'],dtype=np.int64))
    if canonical(expected)!=canonical(row):raise ValueError('Packet/grammar mismatch')
    for v in (graph_id,source_hash,reference_hash,observation_hash):
        if not isinstance(v,str) or not v:raise ValueError('Nonempty provenance required')
    count=len(grammar()[1]);bits=np.zeros(count,dtype=np.uint8);bits[row['hypothesis_ids']]=1
    token=dict(schema=SCHEMA,algorithm='TLR-binding-channel-SSE-Pareto-v1',basis=BASIS,grammar_hash=grammar_hash(),graph_id=graph_id,
        source_hash=source_hash,reference_hash=reference_hash,observation_hash=observation_hash,
        external_addresses=4,address_axis='row-major-2x2',source_nodes=64,publication_width=128,receiver_states=384,observation_window=[0,16],available_clock=16,
        eof=True,semantic_complete=False,revision=0,hypothesis_count=count,
        bitset=base64.b64encode(np.packbits(bits,bitorder='little').tobytes()).decode(),
        properties=row['properties'],status=row['status'],uncertainty='empirical_frontier_not_confidence_set')
    raw=canonical(token)
    if len(raw)>CAP:raise ValueError('Aggregate token overflow')
    return raw


def decode(raw):
    if not isinstance(raw,bytes) or len(raw)>CAP:raise ValueError('Bounded token bytes required')
    t=json.loads(raw)
    if canonical(t)!=raw or t.get('schema')!=SCHEMA or t.get('basis')!=BASIS or t.get('grammar_hash')!=grammar_hash():
        raise ValueError('Unsupported or noncanonical token')
    count=len(grammar()[1]);b=base64.b64decode(t['bitset'],validate=True)
    if len(b)!=(count+7)//8:raise ValueError('Bitset width mismatch')
    bits=np.unpackbits(np.frombuffer(b,dtype=np.uint8),bitorder='little')
    if bits[count:].any():raise ValueError('Nonzero padding')
    row=property_packet(np.flatnonzero(bits[:count]))
    # Re-encode all fields: catches extra/missing fields, time/status tampering.
    expected=encode(row,**{k:t[k] for k in ('graph_id','source_hash','reference_hash','observation_hash')})
    if expected!=raw:raise ValueError('Token property/clock contract mismatch')
    return row,t
