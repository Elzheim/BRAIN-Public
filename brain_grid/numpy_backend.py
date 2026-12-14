"""Pure NumPy fallback with the same operation order as kernels.cpp.

It exists so the program still runs without a C++ compiler and as an independent second
implementation for self-tests. NumPy's tanh/exp/sin/cos are not the C runtime's, so results can
differ by rounding from the native kernels: use it to run, not to claim bit-identity.
"""
import os

import numpy as np

from . import model as m
from .reader import certified_survivors, direct_costs, pareto_indices


class LayeredSum:
    """Per-bin sums in edge order across a whole batch: each layer touches a bin at most once."""

    def __init__(self, index, size):
        self.size = size
        seen = np.zeros(size, dtype=np.int64)
        layer = np.empty(len(index), dtype=np.int64)
        for e, b in enumerate(index):
            layer[e] = seen[b]
            seen[b] += 1
        self.layers = [(np.flatnonzero(layer == k), index[layer == k]) for k in range(int(seen.max())+1)] if len(index) else []

    def __call__(self, values):
        out = np.zeros((len(values), self.size))
        for edges, bins in self.layers:
            out[:, bins] += values[:, edges]
        return out


class NumpyBackend:
    name = 'numpy'
    bit_exact = False

    def __init__(self, threads=None):
        self.threads = 1

    def run_forest(self, op, forest):
        lanes = forest['inputs']
        L, rows = len(lanes), forest['rows']
        A, a, n, W = op.edges, m.AREAS, op.nodes, op.width
        horizons = np.zeros(L, dtype=np.int64)
        for first, count, end in zip(forest['first'], forest['count'], forest['end']):
            horizons[first:first+count] = np.maximum(horizons[first:first+count], end)
        dt = m.SOURCE_DT
        port_sum, area_sum, node_sum = LayeredSum(op.port_index, 3*n), LayeredSum(op.area, a), LayeredSum(op.target, n)
        cf, sf = np.cos(op.omega*dt/2), np.sin(op.omega*dt/2)
        cm, sm = np.cos(op.freq*dt/2), np.sin(op.freq*dt/2)
        sq = np.sqrt(op.mm)
        modes = op.modes.reshape(a, a)
        damp = np.exp(-m.GAMMA*dt/2)
        G = np.exp(1.)-2e-6
        rate = (m.MAINTENANCE_COST+m.DISTANCE_COST*op.distance)/op.edge_count[op.area]
        fee = area_sum((dt*rate)[None])[0]
        x = np.tile(op.x0, (L, 1))
        y = np.tile(op.y0, (L, 1))
        vx, vy = np.zeros((L, A)), np.zeros((L, A))
        R = np.full((L, a), m.RESOURCE_REFERENCE)
        z = np.tile(.1*np.cos(2*np.arccos(-1.)*np.arange(a)/a), (L, 1))
        vz = np.zeros((L, a))
        delta, nodedelta, deltaG = np.zeros((L, a)), np.zeros((L, n)), np.zeros(L)

        def energy():
            val = .5*op.mass*(vx*vx+vy*vy+op.omega*op.omega*(x*x+y*y))
            return area_sum(val), node_sum(val)

        def normal():
            weights = modes*sq[:, None]
            return (weights.T@z.T).T, (weights.T@vz.T).T

        def total():
            h, node = energy()
            zm, vm = normal()
            return h, node, np.sum(h+R+.5*(vm*vm+op.freq*op.freq*zm*zm), axis=1)

        def rotate_meta():
            nonlocal z, vz
            zm, vm = normal()
            zm, vm = cm*zm+sm*vm/op.freq, cm*vm-sm*op.freq*zm
            z, vz = (modes@zm.T).T/sq, (modes@vm.T).T/sq

        def gain(d):
            return np.tanh(np.copysign(np.log1p(np.abs(d)), d))

        def limit(aa, bb, room):
            room = np.maximum(0., room)
            alpha = np.ones_like(aa)
            curved = aa > 1e-20
            disc = np.sqrt(bb*bb+4*aa*room)
            with np.errstate(divide='ignore', invalid='ignore'):
                value = np.where(bb >= 0, 2*room/np.maximum(bb+disc, 1e-30), (-bb+disc)/(2*aa))
                flat = room/bb
            alpha = np.where(curved, value, np.where(bb > 0, flat, alpha))
            return np.clip(alpha, 0., 1.)

        h, nodeprev, prevE = total()
        neighbors, bridges, delays = op.layout
        r = np.zeros((3, W, L))
        buffer = np.zeros((op.slots, W, L))
        address = np.arange(W)
        rho = np.exp(-m.RECEIVER_DT/np.asarray(m.RECEIVER_TAUS))
        response = np.zeros((L, rows, 3*W))
        gate = op.force_gate
        peak = 0.
        source_stride, receiver_stride = round(1/dt), round(1/m.RECEIVER_DT)
        horizon = int(horizons.max())
        for clock in range(horizon):
            comp = port_sum(x)/op.port_count
            v = comp.reshape(L, n, 3)*op.port_gain.reshape(n, 3)
            pub = np.concatenate(((v[..., 0]-v[..., 1])/np.sqrt(2.), (v[..., 0]+v[..., 1]-2*v[..., 2])/np.sqrt(6.)), axis=1)
            peak = max(peak, float(np.max(np.abs(pub))))
            for i in range(receiver_stride):
                cursor = (clock*receiver_stride+i) % op.slots
                buffer[cursor] = pub.T
                delayed = buffer[(cursor-delays) % op.slots, address]
                s0, s1, s2 = r
                in1 = (1-m.RECEIVER_BRIDGE)*s0+.5*m.RECEIVER_BRIDGE*(s0[bridges[0]]+s0[bridges[1]])
                in2 = (1-m.RECEIVER_BRIDGE)*s1+.5*m.RECEIVER_BRIDGE*(s1[bridges[0]]+s1[bridges[2]])
                half = m.RECEIVER_RECURRENCE*.5
                r = np.stack([s0*rho[0]+(1-rho[0])*(delayed+half*(s0[neighbors[0, 0]]+s0[neighbors[0, 1]])),
                              s1*rho[1]+(1-rho[1])*(in1+half*(s1[neighbors[1, 0]]+s1[neighbors[1, 1]])),
                              s2*rho[2]+(1-rho[2])*(in2+half*(s2[neighbors[2, 0]]+s2[neighbors[2, 1]]))])
            response[:, clock+1] = r.reshape(3*W, L).T
            if clock+1 == horizon:
                break
            force = lanes[:, clock][:, op.force_group]*gate if clock < 8 else None
            for _ in range(source_stride):
                prev, oldh = prevE, h
                request = m.SUPPLY_RATE*np.maximum(m.RESOURCE_REFERENCE-R, 0.)*dt
                supplied = np.sum(request, axis=1)
                factor = np.minimum(1., np.maximum(0., m.GLOBAL_BUDGET*a-prev)/np.maximum(supplied, 1e-30))
                R = R+request*factor[:, None]
                rsum = np.sum(R, axis=1, keepdims=True)
                R = R+m.ETA*dt*(rsum-a*R)/(a-1)
                R = R-np.minimum(R, fee)
                angle = m.KAPPA*np.tanh(y)*dt/2
                ct, st = np.cos(angle), np.sin(angle)
                vx, vy = ct*vx+st*vy, ct*vy-st*vx
                comp = port_sum(x)/op.port_count
                s = np.sum(comp.reshape(L, n, 3)*op.port_gain.reshape(n, 3), axis=2)
                q = np.tanh(s) if op.mode == 'tanh' else s/(1+np.abs(s))
                global_gain = np.exp(-.1*gain(deltaG))[:, None]
                beta = R/(R+m.RESOURCE_REFERENCE)
                beta = beta*(np.clip(1+.3*np.tanh(z), 0., 1.3)/1.3)
                beta = beta*np.exp(-.15*gain(delta))
                beta = np.clip(beta*global_gain, 0., 1.)
                w = beta[:, op.area]*op.weight*(1e-6+G/(1+np.exp(-y)))*np.maximum(q[:, op.source]-.001, 0.)
                rx = np.clip((m.GAMMA+op.mu*(1-x*x))*dt, -20., 20.)
                ry = np.clip((m.GAMMA+op.mu*(1-y*y))*dt, -20., 20.)
                ex, ey = np.expm1(rx), np.expm1(ry)
                phix = np.where(np.abs(rx) > 1e-12, ex/np.where(rx == 0, 1., rx), 1.)
                phiy = np.where(np.abs(ry) > 1e-12, ey/np.where(ry == 0, 1., ry), 1.)
                drive = m.KAPPA*w if force is None else m.KAPPA*w+.25*force
                dx = vx*ex+dt*phix*drive
                dy = vy*ey+dt*phiy*m.KAPPA*np.tanh(10*(nodedelta[:, op.target]-nodedelta[:, op.source]))
                AA = area_sum(.5*op.mass*(dx*dx+dy*dy))
                BB = area_sum(op.mass*(vx*dx+vy*dy))
                h, _ = energy()
                alpha = limit(AA, BB, np.minimum(R, np.maximum(m.LOCAL_BUDGET-h, 0.)))
                work = AA*alpha*alpha+BB*alpha
                R = R-np.maximum(work, 0.)+m.RECOVERY*np.maximum(-work, 0.)
                scale = alpha[:, op.area]
                vx, vy = vx+scale*dx, vy+scale*dy
                vx, vy = ct*vx+st*vy, ct*vy-st*vx
                for _repeat in range(2):
                    x, vx = cf*x+sf*vx/op.omega, cf*vx-sf*op.omega*x
                    y, vy = cf*y+sf*vy/op.omega, cf*vy-sf*op.omega*y
                    vx, vy = vx*damp, vy*damp
                rrmean = np.sum(R/m.RESOURCE_REFERENCE, axis=1, keepdims=True)/a
                rm = np.clip(m.MU_META*(1-z*z)*dt, -20., 20.)
                exm = np.expm1(rm)
                phi = np.where(np.abs(rm) > 1e-12, exm/np.where(rm == 0, 1., rm), 1.)
                dv = vz*exm+dt*phi*.1*m.OMEGA_SLOW*m.OMEGA_SLOW*(R/m.RESOURCE_REFERENCE-rrmean)
                ma = np.sum(.5*op.mm*dv*dv, axis=1)
                mb = np.sum(op.mm*vz*dv, axis=1)
                al = limit(ma, mb, a*np.min(R, axis=1))
                metawork = (ma*al*al+mb*al)[:, None]
                vz = vz+al[:, None]*dv
                R = R-np.maximum(metawork, 0.)/a+m.RECOVERY*np.maximum(-metawork, 0.)/a
                rotate_meta()
                rotate_meta()
                h, node, curr = total()
                nodedelta = (node-nodeprev)/dt
                nodeprev = node
                delta = (h-oldh)/dt
                deltaG = (curr-prev)/dt
                prevE = curr
                if not np.isfinite(curr).all() or np.any(curr > m.GLOBAL_BUDGET*a+1e-9):
                    raise RuntimeError('Source total energy guard failed')
                if np.any(R < -1e-10) or np.any(h > m.LOCAL_BUDGET+1e-9):
                    raise RuntimeError('Source local energy guard failed')
        return response, dict(publication_peak=peak, source_steps=L*(horizon-1)*source_stride,
                              receiver_steps=L*horizon*receiver_stride, threads=1)

    def frontier(self, tables, queries, error_coefficient, residual_slack):
        (t0, t1), (x0, x1) = tables, queries
        ids = t0.ids
        left, right = ids.T
        counts = np.zeros(len(x0), dtype=np.int32)
        frontier = np.zeros((len(x0), len(ids)), dtype=np.int32)
        survivors = direct = 0
        slack = 1+1e-12
        for q in range(len(x0)):
            centers, errors = [], []
            for table, x in zip(tables, (x0[q], x1[q])):
                index = table.kept_index.reshape(-1, table.kept)
                values = table.kept_value.reshape(-1, table.kept)
                picked = x[index]
                inner = np.sum(picked*values, axis=1)
                squared = float(x@x)
                remainder = np.sqrt(np.maximum(squared-np.sum(picked*picked, axis=1), 0.)+residual_slack*squared)*table.rest
                centers.append(squared-2*(inner[left]+inner[right])+table.base)
                size = (np.sqrt(squared)+table.scale)*slack
                errors.append(2*(remainder[left]+remainder[right])*slack+error_coefficient*size*size+1e-300)
            selected = np.flatnonzero(certified_survivors(centers[0], errors[0], centers[1], errors[1]))
            survivors += len(selected)
            if len(selected) > 1:
                direct += len(selected)
                cost0 = direct_costs(x0[q:q+1], t0.atoms, ids[selected])[0]
                cost1 = direct_costs(x1[q:q+1], t1.atoms, ids[selected])[0]
                selected = selected[pareto_indices(np.column_stack((cost0, cost1)))]
            counts[q] = len(selected)
            frontier[q, :len(selected)] = selected
        return counts, frontier, survivors, direct
