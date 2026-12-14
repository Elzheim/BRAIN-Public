"""Experimental observed-reference budget reader; production contract unchanged.

Never fills absent observations or claims missing references were measured.
Reduced onset banks use explicit time translation of the nearest earlier onset.
"""
import numpy as np
from brain.tlr_binding import BindingReader,reference_specs,grammar
from brain.tlr_serialization import array_hash
from brain.tlr_numeric import channel_variables


def selected_indices(budget):
    if budget not in (16,32,48,96):raise ValueError('Registered reference budget required')
    starts={1} if budget==16 else {1,3} if budget==32 else {1,3,5}
    return tuple(i for i,s in enumerate(reference_specs()) if (budget==96 or s[4]==0) and s[2] in starts)


class ReferenceBudgetReader(BindingReader):
    def __init__(self, observed, indices, *, wrong_addresses=False):
        indices=tuple(indices);budget=len(indices)
        if indices!=selected_indices(budget):raise ValueError('Exact registered indices/order required')
        x=np.asarray(observed)
        if x.dtype!=np.float64 or x.shape!=(budget,18,384) or not np.isfinite(x).all() or np.any(x[:,0]):raise ValueError('Only actual selected complete references allowed')
        specs=reference_specs();self.reference_hash=array_hash(x);group={}
        for i,y in zip(indices,x):
            f,a,t,amp,_=specs[i]
            # Controlled address-label rotation only; never relabel query truth.
            key=(f,(a+1)%4 if wrong_addresses else a,t,amp)
            group.setdefault(key,[]).append(y)
        ref={k:np.mean(v,axis=0) for k,v in group.items()}
        templates=np.zeros((65,17,384),dtype=np.float64)
        for i,(f,a,t,amp) in enumerate(grammar()[0],1):
            start=max(k[2] for k in ref if k[0]==f and k[1]==a and k[3]==amp and k[2]<=t)
            shift=t-start
            for clock in range(t+1,17):templates[i,clock]=ref[(f,a,start,amp)][clock-shift]
        templates.flags.writeable=False;self.templates=templates
        self.channels=channel_variables(templates)
        for c in self.channels:c.flags.writeable=False
        self.budget=budget;self.indices=indices;self.wrong_addresses=wrong_addresses
