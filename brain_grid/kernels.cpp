// BRAIN engine kernels: source, role tap, passive receiver and certified TLR frontier.
//
// One call runs a whole prefix forest of lanes instead of one call per lane and clock.
// FP64 arithmetic order mirrors developmental_native.cpp (fixed mask, kick-drift),
// connected_native.cpp (passive, alpha==1) and NumPy's DOUBLE_pairwise_sum (128/8), so
// results stay bit-identical. Build without fast-math or FMA contraction.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <system_error>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define BE_EXPORT extern "C" __declspec(dllexport)
#else
#define BE_EXPORT extern "C" __attribute__((visibility("default")))
#endif

using I = std::int64_t;

enum { BE_OK = 0, BE_INITIAL_ENERGY = 1, BE_ENERGY_TOTAL = 2, BE_ENERGY_LOCAL = 3, BE_BAD_ARGUMENT = 8, BE_NO_MEMORY = 9 };

struct ForestRun {
  I nodes, edges, areas, width, slots, source_stride, receiver_stride, firing_mode, threads;
  I forest_nodes, lanes, rows;
  const I *parent, *start, *end, *first, *count, *rep;
  const double *inputs;
  double *response, *stats;
  const double *x0, *y0, *omega, *mu, *mass, *weight, *force_gate, *port_gain, *port_count, *distance, *edge_count, *mm, *freq, *modes;
  const I *source, *target, *area, *port_index, *force_group, *neighbors, *bridges, *delays;
  double dt, kappa, gamma, eta, local, rref, global, recovery, supply, mu_meta, omega_slow, maintenance_cost, distance_cost;
  double receiver_dt, tau[3], recurrence, bridge;
};

namespace {

double limit(double a, double b, double room) {
  room = std::max(0., room);
  double alpha = 1.;
  if (a > 1e-20) {
    double disc = std::sqrt(b * b + 4 * a * room);
    alpha = b >= 0 ? 2 * room / std::max(b + disc, 1e-30) : (-b + disc) / (2 * a);
  } else if (b > 0) alpha = room / b;
  return std::clamp(alpha, 0., 1.);
}

inline double energy_gain(double d) { return std::tanh(std::copysign(std::log1p(std::abs(d)), d)); }

struct Model {
  const ForestRun &p;
  const I n, A, a, W, slots, S, T;
  double damp, G, half_recurrence, keep, half_bridge, sqrt2, sqrt6;
  double rho[3], rho_gain[3];
  std::vector<double> cf, sf, sq, cm, sm, maintenance, initial;

  explicit Model(const ForestRun &run)
      : p(run), n(run.nodes), A(run.edges), a(run.areas), W(run.width), slots(run.slots),
        S(4 * run.edges + 5 * run.areas + 2 * run.nodes + 2), T(3 * run.width + run.slots * run.width),
        cf(A), sf(A), sq(a), cm(a), sm(a), maintenance(a, 0.), initial(S + T, 0.) {
    const double dt = p.dt;
    damp = std::exp(-p.gamma * dt / 2);
    G = std::exp(1.) - 2e-6;
    for (I j = 0; j < A; j++) {
      cf[j] = std::cos(p.omega[j] * dt / 2);
      sf[j] = std::sin(p.omega[j] * dt / 2);
    }
    for (I j = 0; j < a; j++) {
      sq[j] = std::sqrt(p.mm[j]);
      cm[j] = std::cos(p.freq[j] * dt / 2);
      sm[j] = std::sin(p.freq[j] * dt / 2);
    }
    // Fixed-mask structural fee: the same per-area sum the reference rebuilds every microstep.
    for (I j = 0; j < A; j++) {
      const double rate = (p.maintenance_cost + p.distance_cost * p.distance[j]) / p.edge_count[p.area[j]];
      maintenance[p.area[j]] += dt * rate;
    }
    for (I k = 0; k < 3; k++) {
      rho[k] = std::exp(-p.receiver_dt / p.tau[k]);
      rho_gain[k] = 1 - rho[k];
    }
    half_recurrence = p.recurrence * .5;
    keep = 1 - p.bridge;
    half_bridge = .5 * p.bridge;
    sqrt2 = std::sqrt(2.);
    sqrt6 = std::sqrt(6.);
  }
};

struct Worker {
  const Model &m;
  std::vector<double> state, ct, st, dx, dy, w, comp, q, nodeE, AA, BB, alpha, beta, oldh, request, dv, zm, vm, pub, old;
  // The energy ledger, only when be_audit_lane points these at a row: rows it writes never change a state.
  double *audit = nullptr;
  double receiver_resource[6] = {2, 2, 2, 2, 2, 2};
  std::vector<double> damping;
  // The structural fee of the last ledger step, for callers that keep the reference's structural_cost.
  double fee_paid = 0;
  double peak = 0;
  I source_steps = 0, receiver_steps = 0;

  explicit Worker(const Model &model)
      : m(model), state(m.S + m.T), ct(m.A), st(m.A), dx(m.A), dy(m.A), w(m.A), comp(3 * m.n), q(m.n), nodeE(m.n),
        AA(m.a), BB(m.a), alpha(m.a), beta(m.a), oldh(m.a), request(m.a), dv(m.a), zm(m.a), vm(m.a), pub(m.W), old(3 * m.W) {}

  void energy(const double *s, double *h) {
    const ForestRun &p = m.p;
    const I A = m.A;
    const double *x = s, *vx = s + A, *y = s + 2 * A, *vy = s + 3 * A;
    std::fill(h, h + m.a, 0.);
    std::fill(nodeE.begin(), nodeE.end(), 0.);
    for (I j = 0; j < A; j++) {
      const double val = .5 * p.mass[j] * (vx[j] * vx[j] + vy[j] * vy[j] + p.omega[j] * p.omega[j] * (x[j] * x[j] + y[j] * y[j]));
      h[p.area[j]] += val;
      nodeE[p.target[j]] += val;
    }
  }

  void normal(const double *z, const double *vz) {
    const ForestRun &p = m.p;
    const I a = m.a;
    for (I k = 0; k < a; k++) {
      zm[k] = 0;
      vm[k] = 0;
      for (I j = 0; j < a; j++) {
        zm[k] += p.modes[j * a + k] * m.sq[j] * z[j];
        vm[k] += p.modes[j * a + k] * m.sq[j] * vz[j];
      }
    }
  }

  double total(const double *s, const double *R, const double *z, const double *vz, double *h) {
    const ForestRun &p = m.p;
    energy(s, h);
    normal(z, vz);
    double E = 0;
    for (I j = 0; j < m.a; j++) E += h[j] + R[j] + .5 * (vm[j] * vm[j] + p.freq[j] * p.freq[j] * zm[j] * zm[j]);
    return E;
  }

  void rotate_meta(double *z, double *vz) {
    const ForestRun &p = m.p;
    const I a = m.a;
    normal(z, vz);
    for (I j = 0; j < a; j++) {
      const double zz = m.cm[j] * zm[j] + m.sm[j] * vm[j] / p.freq[j];
      vm[j] = m.cm[j] * vm[j] - m.sm[j] * p.freq[j] * zm[j];
      zm[j] = zz;
    }
    for (I j = 0; j < a; j++) {
      z[j] = 0;
      vz[j] = 0;
      for (I k = 0; k < a; k++) {
        z[j] += p.modes[j * a + k] * zm[k];
        vz[j] += p.modes[j * a + k] * vm[k];
      }
      z[j] /= m.sq[j];
      vz[j] /= m.sq[j];
    }
  }

  int initialize(double *s) {
    const ForestRun &p = m.p;
    const I A = m.A, a = m.a, n = m.n;
    std::fill(s, s + m.S + m.T, 0.);
    std::copy(p.x0, p.x0 + A, s);
    std::copy(p.y0, p.y0 + A, s + 2 * A);
    double *R = s + 4 * A, *z = R + a, *vz = z + a, *delta = vz + a, *h = delta + a, *nodeprev = h + a, *nodedelta = nodeprev + n;
    for (I j = 0; j < a; j++) {
      R[j] = p.rref;
      z[j] = .1 * std::cos(2 * std::acos(-1.) * j / a);
    }
    const double initial = total(s, R, z, vz, h);
    if (initial >= p.global * a) return BE_INITIAL_ENERGY;
    std::copy(nodeE.begin(), nodeE.end(), nodeprev);
    nodedelta[n + 1] = initial;
    return BE_OK;
  }

  // Firing values of the cells from the edge displacements: the q every source step starts from.
  void firing(const double *x, double *out) {
    const ForestRun &p = m.p;
    const I n = m.n;
    std::fill(comp.begin(), comp.end(), 0.);
    for (I j = 0; j < m.A; j++) comp[p.port_index[j]] += x[j];
    for (I j = 0; j < n * 3; j++) comp[j] /= p.port_count[j];
    for (I j = 0; j < n; j++) {
      double v = 0;
      for (I k = 0; k < 3; k++) v += comp[j * 3 + k] * p.port_gain[j * 3 + k];
      out[j] = p.firing_mode ? std::tanh(v) : v / (1 + std::abs(v));
    }
  }

  // Keep is the ledger. Compiled apart, so the normal path has no trace of it in its inner loops.
  template <bool Keep>
  int source_step(double *s, const double *force) {
    const ForestRun &p = m.p;
    const I n = m.n, A = m.A, a = m.a;
    const double dt = p.dt, kappa = p.kappa;
    double *x = s, *vx = s + A, *y = s + 2 * A, *vy = s + 3 * A, *R = s + 4 * A, *z = R + a, *vz = z + a, *delta = vz + a, *h = delta + a,
           *nodeprev = h + a, *nodedelta = nodeprev + n;
    double &deltaG = nodedelta[n], &prevE = nodedelta[n + 1];
    // prevE and h equal the reference's total() at step start: no state changes in between.
    const double prev = prevE;
    for (I j = 0; j < a; j++) oldh[j] = h[j];
    double supplied = 0, audit_supply = 0, audit_loss = 0, audit_positive = 0, audit_negative = 0;
    const auto paid_work = [&](double work) {
      audit_loss += (1 - p.recovery) * std::max(-work, 0.);
      audit_positive += std::max(work, 0.);
      audit_negative += std::max(-work, 0.);
    };
    (void)paid_work;
    if constexpr (Keep) {
      damping.assign(A, 0.);
      fee_paid = 0;
    }
    for (I j = 0; j < a; j++) {
      request[j] = p.supply * std::max(p.rref - R[j], 0.) * dt;
      supplied += request[j];
    }
    const double factor = std::min(1., std::max(0., p.global * a - prev) / std::max(supplied, 1e-30));
    for (I j = 0; j < a; j++) {
      request[j] *= factor;
      R[j] += request[j];
      if constexpr (Keep) audit_supply += request[j];
    }
    double rsum = 0;
    for (I j = 0; j < a; j++) rsum += R[j];
    for (I j = 0; j < a; j++) R[j] += p.eta * dt * (rsum - a * R[j]) / (a - 1);
    for (I j = 0; j < a; j++) {
      const double paid = std::min(R[j], m.maintenance[j]);
      R[j] -= paid;
      if constexpr (Keep) {
        audit_loss += paid;
        fee_paid += paid;
      }
    }
    for (I j = 0; j < A; j++) {
      const double angle = kappa * std::tanh(y[j]) * dt / 2;
      ct[j] = std::cos(angle);
      st[j] = std::sin(angle);
      const double xx = ct[j] * vx[j] + st[j] * vy[j];
      vy[j] = ct[j] * vy[j] - st[j] * vx[j];
      vx[j] = xx;
    }
    firing(x, q.data());
    const double global_gain = std::exp(-.1 * energy_gain(deltaG));
    for (I ar = 0; ar < a; ar++) {
      beta[ar] = R[ar] / (R[ar] + p.rref);
      beta[ar] *= std::clamp(1 + .3 * std::tanh(z[ar]), 0., 1.3) / 1.3;
      beta[ar] *= std::exp(-.15 * energy_gain(delta[ar]));
      beta[ar] *= global_gain;
      beta[ar] = std::clamp(beta[ar], 0., 1.);
    }
    for (I j = 0; j < A; j++) {
      const double gate = 1e-6 + m.G / (1 + std::exp(-y[j]));
      w[j] = beta[p.area[j]] * p.weight[j] * gate * std::max(q[p.source[j]] - .001, 0.);
    }
    std::fill(AA.begin(), AA.end(), 0.);
    std::fill(BB.begin(), BB.end(), 0.);
    for (I j = 0; j < A; j++) {
      const double scheduled = force ? force[p.force_group[j]] * p.force_gate[j] : 0.;
      const double rx = std::clamp((p.gamma + p.mu[j] * (1 - x[j] * x[j])) * dt, -20., 20.);
      const double ry = std::clamp((p.gamma + p.mu[j] * (1 - y[j] * y[j])) * dt, -20., 20.);
      const double ex = std::expm1(rx), ey = std::expm1(ry), phix = std::abs(rx) > 1e-12 ? ex / rx : 1., phiy = std::abs(ry) > 1e-12 ? ey / ry : 1.;
      dx[j] = vx[j] * ex + dt * phix * (kappa * w[j] + .25 * scheduled);
      dy[j] = vy[j] * ey + dt * phiy * kappa * std::tanh(10 * (nodedelta[p.target[j]] - nodedelta[p.source[j]]));
      dx[j] += 0.;
      const I ar = p.area[j];
      AA[ar] += .5 * p.mass[j] * (dx[j] * dx[j] + dy[j] * dy[j]);
      BB[ar] += p.mass[j] * (vx[j] * dx[j] + vy[j] * dy[j]);
    }
    energy(s, h);
    for (I j = 0; j < a; j++) {
      alpha[j] = limit(AA[j], BB[j], std::min(R[j], std::max(p.local - h[j], 0.)));
      const double work = AA[j] * alpha[j] * alpha[j] + BB[j] * alpha[j];
      R[j] -= std::max(work, 0.);
      R[j] += p.recovery * std::max(-work, 0.);
      if constexpr (Keep) paid_work(work);
    }
    for (I j = 0; j < A; j++) {
      const double scale = alpha[p.area[j]];
      vx[j] += scale * dx[j];
      vy[j] += scale * dy[j];
    }
    for (I j = 0; j < A; j++) {
      const double xx = ct[j] * vx[j] + st[j] * vy[j];
      vy[j] = ct[j] * vy[j] - st[j] * vx[j];
      vx[j] = xx;
    }
    for (int repeat = 0; repeat < 2; repeat++) {
      for (I j = 0; j < A; j++) {
        const double cf = m.cf[j], sf = m.sf[j], om = p.omega[j];
        const double xx = cf * x[j] + sf * vx[j] / om;
        vx[j] = cf * vx[j] - sf * om * x[j];
        x[j] = xx;
        const double yy = cf * y[j] + sf * vy[j] / om;
        vy[j] = cf * vy[j] - sf * om * y[j];
        y[j] = yy;
        if constexpr (Keep) damping[j] += .5 * p.mass[j] * (vx[j] * vx[j] + vy[j] * vy[j]) * (1 - m.damp * m.damp);
        vx[j] *= m.damp;
        vy[j] *= m.damp;
      }
    }
    double rrmean = 0;
    for (I j = 0; j < a; j++) rrmean += R[j] / p.rref;
    rrmean /= a;
    double ma = 0, mb = 0;
    for (I j = 0; j < a; j++) {
      const double rm = std::clamp(p.mu_meta * (1 - z[j] * z[j]) * dt, -20., 20.), ex = std::expm1(rm), phi = std::abs(rm) > 1e-12 ? ex / rm : 1.;
      dv[j] = vz[j] * ex + dt * phi * .1 * p.omega_slow * p.omega_slow * (R[j] / p.rref - rrmean);
      ma += .5 * p.mm[j] * dv[j] * dv[j];
      mb += p.mm[j] * vz[j] * dv[j];
    }
    const double al = limit(ma, mb, a * (*std::min_element(R, R + a))), work = ma * al * al + mb * al;
    if constexpr (Keep) paid_work(work);
    for (I j = 0; j < a; j++) {
      vz[j] += al * dv[j];
      R[j] -= std::max(work, 0.) / a;
      R[j] += p.recovery * std::max(-work, 0.) / a;
    }
    rotate_meta(z, vz);
    rotate_meta(z, vz);
    const double curr = total(s, R, z, vz, h);
    for (I j = 0; j < n; j++) {
      nodedelta[j] = (nodeE[j] - nodeprev[j]) / dt;
      nodeprev[j] = nodeE[j];
    }
    for (I j = 0; j < a; j++) delta[j] = (h[j] - oldh[j]) / dt;
    deltaG = (curr - prev) / dt;
    prevE = curr;
    if constexpr (Keep) {
      double drift = 0;
      for (I j = 0; j < A; j++) drift += damping[j];
      const double loss = audit_loss + drift;
      const double row[10] = {prev, curr, audit_supply, loss, curr - prev - audit_supply + loss, std::min(R[0], R[1]), std::max(h[0], h[1]), audit_positive, audit_negative, drift};
      std::copy(row, row + 10, audit);
    }
    if (!std::isfinite(curr) || curr > p.global * a + 1e-9) return BE_ENERGY_TOTAL;
    for (I j = 0; j < a; j++)
      if (R[j] < -1e-10 || h[j] > p.local + 1e-9) return BE_ENERGY_LOCAL;
    return BE_OK;
  }

  void tap(const double *x) {
    const ForestRun &p = m.p;
    const I n = m.n;
    std::fill(comp.begin(), comp.end(), 0.);
    for (I j = 0; j < m.A; j++) comp[p.port_index[j]] += x[j];
    for (I j = 0; j < n; j++) {
      const double v0 = comp[j * 3] / p.port_count[j * 3] * p.port_gain[j * 3];
      const double v1 = comp[j * 3 + 1] / p.port_count[j * 3 + 1] * p.port_gain[j * 3 + 1];
      const double v2 = comp[j * 3 + 2] / p.port_count[j * 3 + 2] * p.port_gain[j * 3 + 2];
      pub[j] = (v0 - v1) / m.sqrt2;
      pub[n + j] = (v0 + v1 - 2 * v2) / m.sqrt6;
    }
    for (I j = 0; j < m.W; j++) peak = std::max(peak, std::abs(pub[j]));
  }

  template <bool Keep>
  void receiver_step(double *r, double *buffer, I cursor) {
    const ForestRun &p = m.p;
    const I W = m.W, slots = m.slots;
    double *current = buffer + cursor * W;
    std::copy(pub.begin(), pub.end(), current);
    std::copy(r, r + 3 * W, old.begin());
    const double *o = old.data();
    for (I k = 0; k < 3; k++) {
      const double rho = m.rho[k], gain = m.rho_gain[k];
      const I *n1 = p.neighbors + (k * 2) * W, *n2 = p.neighbors + (k * 2 + 1) * W, *other = p.bridges + (k == 1 ? 1 : 2) * W;
      const double *layer = o + k * W, *below = k ? o + (k - 1) * W : nullptr;
      double *out = r + k * W;
      for (I j = 0; j < W; j++) {
        const double in = k == 0 ? buffer[((cursor - p.delays[j] + slots) % slots) * W + j]
                                 : m.keep * below[j] + m.half_bridge * (below[p.bridges[j]] + below[other[j]]);
        out[j] = layer[j] * rho + gain * (in + m.half_recurrence * (layer[n1[j]] + layer[n2[j]]));
      }
    }
    if constexpr (Keep) receiver_ledger(r);
  }

  // The same account, in the same order, as be_receiver_ledger in fused_source.h. Reads old and r only.
  void receiver_ledger(const double *r) {
    const I W = m.W, n = m.n;
    double before[6] = {}, after[6] = {}, aa[6] = {}, bb[6] = {}, previous = 0, requested = 0;
    double *resources = receiver_resource;
    for (int b = 0; b < 6; b++) requested += (.6 * .125) * std::max(2. - resources[b], 0.);
    for (I k = 0; k < 3; k++)
      for (I j = 0; j < W; j++) {
        const I b = k * 2 + (j % n) / (n / 2), i = k * W + j;
        const double o = old[i], damped = o * m.rho[k], v = r[i], d = v - damped, mass = 1. / n;
        before[b] += .5 * mass * o * o;
        after[b] += .5 * mass * v * v;
        aa[b] += .5 * mass * d * d;
        bb[b] += mass * damped * d;
      }
    for (int b = 0; b < 6; b++) previous += before[b] + resources[b];
    const double factor = std::min(1., std::max(0., 18. - previous) / std::max(requested, 1e-30));
    double supply = 0, loss = 0, pos = 0, neg = 0, drift = 0, current = 0, minr = 2., maxh = 0;
    for (int b = 0; b < 6; b++) {
      const double paid = (.6 * .125) * std::max(2. - resources[b], 0.) * factor;
      resources[b] += paid;
      supply += paid;
      const double fee = std::min(resources[b], .0002 * .125);
      resources[b] -= fee;
      loss += fee;
      const double damped = before[b] * m.rho[b / 2] * m.rho[b / 2], spent = before[b] - damped;
      loss += spent;
      drift += spent;
      const double work = aa[b] + bb[b];
      resources[b] -= std::max(work, 0.);
      resources[b] += .8 * std::max(-work, 0.);
      loss += .2 * std::max(-work, 0.);
      pos += std::max(work, 0.);
      neg += std::max(-work, 0.);
      current += after[b] + resources[b];
      minr = std::min(minr, resources[b]);
      maxh = std::max(maxh, after[b]);
    }
    const double row[10] = {previous, current, supply, loss, current - previous - supply + loss, minr, maxh, pos, neg, drift};
    std::copy(row, row + 10, audit);
  }

  int run_node(I id, const double *from, double *snapshot) {
    const ForestRun &p = m.p;
    double *s = state.data(), *r = s + m.S, *buffer = r + 3 * m.W;
    std::copy(from, from + m.S + m.T, s);
    const I begin = p.start[id], stop = p.end[id], states = 3 * m.W;
    const double *lane_input = p.inputs + p.rep[id] * 32;
    double *rows = p.response + p.first[id] * p.rows * states;
    const I lanes = p.count[id];
    for (I clock = begin; clock < stop; clock++) {
      tap(s);
      for (I i = 0; i < p.receiver_stride; i++) receiver_step<false>(r, buffer, (clock * p.receiver_stride + i) % m.slots);
      receiver_steps += p.receiver_stride;
      for (I lane = 0; lane < lanes; lane++) std::memcpy(rows + (lane * p.rows + clock + 1) * states, r, sizeof(double) * states);
      // The last source interval of a leaf only exists to feed a publication nobody reads.
      if (!snapshot && clock + 1 == stop) break;
      const double *force = clock < 8 ? lane_input + clock * 4 : nullptr;
      for (I i = 0; i < p.source_stride; i++)
        if (const int code = source_step<false>(s, force)) return code;
      source_steps += p.source_stride;
    }
    if (snapshot) std::copy(s, s + m.S + m.T, snapshot);
    return BE_OK;
  }
};

// Starting a dozen threads for every native call costs milliseconds per request, so they stay and sleep.
// Never destroyed: joining threads while a library unloads can deadlock, and the process ending takes them along.
class SleepingWorkers {
 public:
  // False when another caller has them. Then that caller's work is not this caller's to wait for.
  bool run(I threads, const std::function<void(I)> &body) {
    std::unique_lock<std::mutex> turn(turn_, std::try_to_lock);
    if (!turn.owns_lock()) return false;
    std::unique_lock<std::mutex> guard(lock_);
    while (static_cast<I>(workers_.size()) < threads - 1)
      workers_.emplace_back([this, slot = static_cast<I>(workers_.size()), seen = generation_] { loop(slot, seen); });
    job_ = &body;
    wanted_ = threads - 1;
    active_ = threads - 1;
    generation_++;
    guard.unlock();
    wake_.notify_all();
    body(0);
    guard.lock();
    done_.wait(guard, [this] { return active_ == 0; });
    job_ = nullptr;
    return true;
  }

 private:
  void loop(I slot, unsigned long long seen) {
    std::unique_lock<std::mutex> guard(lock_);
    for (;;) {
      wake_.wait(guard, [&] { return generation_ != seen; });
      seen = generation_;
      if (slot >= wanted_) continue;
      const auto *body = job_;
      guard.unlock();
      (*body)(slot + 1);
      guard.lock();
      if (--active_ == 0) done_.notify_all();
    }
  }

  std::mutex turn_, lock_;
  std::condition_variable wake_, done_;
  std::vector<std::thread> workers_;
  const std::function<void(I)> *job_ = nullptr;
  I wanted_ = 0, active_ = 0;
  unsigned long long generation_ = 0;
};

SleepingWorkers &sleeping_workers() {
  static SleepingWorkers *instance = new SleepingWorkers();
  return *instance;
}

template <class Body>
int run_workers(I threads, Body body) {
  std::atomic<int> failure{BE_OK};
  auto guarded = [&](I index) {
    try {
      const int code = body(index);
      if (code) failure.store(code);
    } catch (const std::bad_alloc &) {
      failure.store(BE_NO_MEMORY);
    } catch (...) {
      failure.store(BE_BAD_ARGUMENT);
    }
  };
  if (threads <= 1) {
    guarded(0);
    return failure.load();
  }
  try {
    if (sleeping_workers().run(threads, guarded)) return failure.load();
  } catch (const std::system_error &) {
    // No thread could start. The plain path below copes with having fewer.
    if (failure.load() != BE_OK) return failure.load();
  }
  std::vector<std::thread> pool;
  pool.reserve(threads > 0 ? threads - 1 : 0);
  try {
    for (I t = 1; t < threads; t++) pool.emplace_back(guarded, t);
  } catch (...) {
    // Fewer threads only costs time; the remaining ones finish all the work.
  }
  guarded(0);
  for (auto &worker : pool) worker.join();
  return failure.load();
}

}  // namespace

BE_EXPORT I be_forest_struct_size() { return static_cast<I>(sizeof(ForestRun)); }

// One flat lane with the full source and passive receiver ledger, for checking. rows-1 clocks, as a request runs them.
BE_EXPORT int be_audit_lane(const ForestRun *run, const double *input, double *out, I length) {
  if (!run || !input || !out || run->areas != 2 || run->rows < 2 || run->slots < 1) return BE_BAD_ARGUMENT;
  if (length != ((run->rows - 2) * run->source_stride + (run->rows - 1) * run->receiver_stride) * 10) return BE_BAD_ARGUMENT;
  try {
    Model model(*run);
    Worker worker(model);
    if (const int code = worker.initialize(model.initial.data())) return code;
    std::vector<double> state(model.initial);
    double *s = state.data(), *r = s + model.S, *buffer = r + 3 * model.W;
    double *row = out;
    I cursor = 0;
    for (I clock = 0; clock + 1 < run->rows; clock++) {
      worker.tap(s);
      for (I i = 0; i < run->receiver_stride; i++, row += 10) {
        worker.audit = row;
        worker.receiver_step<true>(r, buffer, cursor);
        cursor = (cursor + 1) % model.slots;
      }
      if (clock + 2 == run->rows) break;
      for (I i = 0; i < run->source_stride; i++, row += 10) {
        worker.audit = row;
        if (const int code = worker.source_step<true>(s, clock < 8 ? input + 4 * clock : nullptr)) return code;
      }
    }
    return BE_OK;
  } catch (const std::bad_alloc &) {
    return BE_NO_MEMORY;
  } catch (...) {
    return BE_BAD_ARGUMENT;
  }
}

BE_EXPORT int be_run_forest(const ForestRun *run) {
  if (!run || run->forest_nodes < 1 || run->threads < 1 || run->slots < 1 || run->rows < 2) return BE_BAD_ARGUMENT;
  try {
    const ForestRun &p = *run;
    Model model(p);
    {
      Worker first(model);
      if (const int code = first.initialize(model.initial.data())) return code;
    }
    const I total = p.forest_nodes;
    std::vector<std::vector<I>> children(total);
    std::vector<I> ready;
    for (I id = total - 1; id >= 0; id--) {
      if (p.parent[id] >= 0) children[p.parent[id]].push_back(id);
      else ready.push_back(id);
    }
    std::vector<std::vector<double>> snapshots(total);
    std::mutex lock;
    std::condition_variable wake;
    I remaining = total;
    bool failed = false;
    double peak = 0;
    I source_steps = 0, receiver_steps = 0;
    const I threads = std::min(p.threads, total);
    const int code = run_workers(threads, [&](I) -> int {
      Worker worker(model);
      int local = BE_OK;
      for (;;) {
        I id;
        {
          std::unique_lock<std::mutex> guard(lock);
          wake.wait(guard, [&] { return failed || remaining == 0 || !ready.empty(); });
          if (failed || remaining == 0) break;
          id = ready.back();
          ready.pop_back();
        }
        const double *from = p.parent[id] < 0 ? model.initial.data() : snapshots[p.parent[id]].data();
        double *snapshot = nullptr;
        if (!children[id].empty()) {
          snapshots[id].resize(model.S + model.T);
          snapshot = snapshots[id].data();
        }
        local = worker.run_node(id, from, snapshot);
        {
          std::lock_guard<std::mutex> guard(lock);
          if (local) failed = true;
          remaining--;
          ready.insert(ready.end(), children[id].rbegin(), children[id].rend());
        }
        wake.notify_all();
        if (local) break;
      }
      std::lock_guard<std::mutex> guard(lock);
      peak = std::max(peak, worker.peak);
      source_steps += worker.source_steps;
      receiver_steps += worker.receiver_steps;
      return local;
    });
    if (p.stats) {
      p.stats[0] = peak;
      p.stats[1] = static_cast<double>(source_steps);
      p.stats[2] = static_cast<double>(receiver_steps);
      p.stats[3] = static_cast<double>(threads);
    }
    return code;
  } catch (const std::bad_alloc &) {
    return BE_NO_MEMORY;
  } catch (...) {
    return BE_BAD_ARGUMENT;
  }
}

// Continuous lanes for a caller that keeps them between calls: the clearance grid's cells.
//
// A clock is source_stride microsteps of the same source_step an acquisition runs, under one
// force row (the four addresses) held for the whole clock. So a lane here equals an acquisition
// lane bit for bit, given the same state and rows. Lanes are independent: threads only split them.
//
// Lane state is source_step's layout, be_grid_state_size doubles. be_grid_initial writes the reset
// lane. be_grid_refresh rebuilds the derived area energies and total after a caller loads lanes.
BE_EXPORT I be_grid_state_size(const ForestRun *run) {
  if (!run || run->edges < 1 || run->nodes < 1 || run->areas != 2) return -1;
  return 4 * run->edges + 5 * run->areas + 2 * run->nodes + 2;
}

BE_EXPORT int be_grid_initial(const ForestRun *run, double *state) {
  if (!run || !state || run->areas != 2) return BE_BAD_ARGUMENT;
  try {
    Model model(*run);
    Worker worker(model);
    std::vector<double> full(model.S + model.T);
    if (const int code = worker.initialize(full.data())) return code;
    std::copy(full.begin(), full.begin() + model.S, state);
    return BE_OK;
  } catch (const std::bad_alloc &) {
    return BE_NO_MEMORY;
  } catch (...) {
    return BE_BAD_ARGUMENT;
  }
}

BE_EXPORT int be_grid_refresh(const ForestRun *run, I lanes, double *states) {
  if (!run || !states || lanes < 1 || run->areas != 2) return BE_BAD_ARGUMENT;
  try {
    Model model(*run);
    Worker worker(model);
    const I A = model.A, a = model.a, n = model.n;
    for (I lane = 0; lane < lanes; lane++) {
      double *s = states + lane * model.S, *R = s + 4 * A, *z = R + a, *vz = z + a, *h = vz + 2 * a, *nodedelta = h + a + n;
      // nodeprev is state of its own, as in the reference, so only h and the total are derived.
      nodedelta[n + 1] = worker.total(s, R, z, vz, h);
    }
    return BE_OK;
  } catch (const std::bad_alloc &) {
    return BE_NO_MEMORY;
  } catch (...) {
    return BE_BAD_ARGUMENT;
  }
}

BE_EXPORT int be_grid_firing(const ForestRun *run, I lanes, const double *states, double *neurons) {
  if (!run || !states || !neurons || lanes < 1 || run->areas != 2) return BE_BAD_ARGUMENT;
  try {
    Model model(*run);
    Worker worker(model);
    for (I lane = 0; lane < lanes; lane++) worker.firing(states + lane * model.S, neurons + lane * model.n);
    return BE_OK;
  } catch (const std::bad_alloc &) {
    return BE_NO_MEMORY;
  } catch (...) {
    return BE_BAD_ARGUMENT;
  }
}

// drive: lanes x clocks x 4. ledger: lanes x 8 running values: supply, loss, largest step residual,
// smallest cell alpha, smallest resource, largest local energy, structural fee, microsteps.
// avg: lanes x nodes activity averages, avg += rate * (|q| - avg) every microstep. applied: lanes x
// edges, the last microstep's alpha * w. neurons: lanes x nodes firing values of the final state.
// rows: null, or lanes x clocks*source_stride x 10 ledger rows for checking.
BE_EXPORT int be_grid_advance(const ForestRun *run, I lanes, I clocks, double *states, const double *drive, double *ledger,
                              double *avg, double avg_rate, double *applied, double *neurons, double *rows) {
  if (!run || !states || !drive || !ledger || !avg || !applied || !neurons || lanes < 1 || clocks < 1 || run->threads < 1 ||
      run->areas != 2 || run->source_stride < 1)
    return BE_BAD_ARGUMENT;
  try {
    const ForestRun &p = *run;
    Model model(p);
    const I S = model.S, A = model.A, n = model.n, stride = p.source_stride;
    std::atomic<I> next{0};
    return run_workers(std::min(p.threads, lanes), [&](I) -> int {
      Worker worker(model);
      double scratch[10];
      for (;;) {
        const I lane = next.fetch_add(1);
        if (lane >= lanes) return BE_OK;
        double *s = states + lane * S, *book = ledger + lane * 8, *mean = avg + lane * n;
        const double *force = drive + lane * clocks * 4;
        for (I clock = 0; clock < clocks; clock++) {
          for (I i = 0; i < stride; i++) {
            double *row = rows ? rows + ((lane * clocks + clock) * stride + i) * 10 : scratch;
            worker.audit = row;
            if (const int code = worker.source_step<true>(s, force + clock * 4)) return code;
            book[0] += row[2];
            book[1] += row[3];
            book[2] = std::max(book[2], std::abs(row[4]));
            book[3] = std::min(book[3], std::min(worker.alpha[0], worker.alpha[1]));
            book[4] = std::min(book[4], row[5]);
            book[5] = std::max(book[5], row[6]);
            book[6] += worker.fee_paid;
            book[7] += 1;
            for (I j = 0; j < n; j++) mean[j] += avg_rate * (std::abs(worker.q[j]) - mean[j]);
          }
        }
        for (I j = 0; j < A; j++) applied[lane * A + j] = worker.alpha[p.area[j]] * worker.w[j];
        worker.firing(s, neurons + lane * n);
      }
    });
  } catch (const std::bad_alloc &) {
    return BE_NO_MEMORY;
  } catch (...) {
    return BE_BAD_ARGUMENT;
  }
}

struct FrontierRun {
  I queries, dims, atoms, candidates, kept, threads;
  const I *ids, *kept_index0, *kept_index1;
  const double *atoms0, *atoms1, *x0, *x1, *kept_value0, *kept_value1, *rest0, *rest1, *base0, *base1, *scale0, *scale1;
  double error_coefficient, residual_slack;
  std::int32_t *counts, *frontier;
  double *stats;
};

namespace {

inline double square_residual(double x, double t) {
  const double delta = x - t;
  return delta * delta;
}

// Same reduction schedule as np.sum over a row: 8-lane leaves below 128, halved above.
// The schedule follows NumPy's DOUBLE_pairwise_sum (BSD-3-Clause).
// Copyright (c) 2005-2025, NumPy Developers. All rights reserved.
// See LICENSES/NumPy-BSD-3-Clause.txt at the repository root for the full notice.
double residual_sum(const double *x, const double *t, I n) {
  if (n < 8) {
    double result = -0.0;
    for (I i = 0; i < n; ++i) result += square_residual(x[i], t[i]);
    return result;
  }
  if (n > 128) {
    const I middle = (n / 2) / 8 * 8;
    const double left = residual_sum(x, t, middle);
    const double right = residual_sum(x + middle, t + middle, n - middle);
    return left + right;
  }
  double lanes[8];
  for (int j = 0; j < 8; ++j) lanes[j] = square_residual(x[j], t[j]);
  I i = 8;
  for (; i < n - n % 8; i += 8)
    for (int j = 0; j < 8; ++j) lanes[j] += square_residual(x[i + j], t[i + j]);
  double result = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
  for (; i < n; ++i) result += square_residual(x[i], t[i]);
  return result;
}

}  // namespace

BE_EXPORT I be_frontier_struct_size() { return static_cast<I>(sizeof(FrontierRun)); }

BE_EXPORT int be_direct_costs(const double *x, const double *atoms, const I *ids, double *out, I queries, I candidates, I dims) {
  try {
    std::vector<double> tile(dims);
    for (I c = 0; c < candidates; c++) {
      const double *a = atoms + ids[2 * c] * dims, *b = atoms + ids[2 * c + 1] * dims;
      for (I d = 0; d < dims; d++) tile[d] = a[d] + b[d];
      for (I q = 0; q < queries; q++) out[q * candidates + c] = 0.0 + residual_sum(x + q * dims, tile.data(), dims);
    }
  } catch (const std::bad_alloc &) {
    return BE_NO_MEMORY;
  }
  return BE_OK;
}

// Certified Pareto frontier. Each atom's largest coordinates give an estimate of every
// cost and Cauchy-Schwarz bounds the coordinates left out. A candidate is discarded only
// when the bound proves another one strictly better in both channels. A lone survivor is
// the frontier: it must be non-empty. Otherwise survivors get the direct FP64 residual.
BE_EXPORT int be_frontier(const FrontierRun *run) {
  if (!run || run->queries < 1 || run->dims < 1 || run->candidates < 1 || run->threads < 1 || run->kept < 1) return BE_BAD_ARGUMENT;
  const FrontierRun &p = *run;
  std::atomic<I> next{0};
  std::atomic<I> survivors_total{0}, direct_total{0};
  const I threads = std::min(p.threads, p.queries);
  const int code = run_workers(threads, [&](I) -> int {
    const I C = p.candidates, D = p.dims, K = p.atoms, M = p.kept;
    std::vector<double> low0(C), high0(C), low1(C), high1(C), sorted(C), prefix(C), cost0, cost1, tile(D), inner(K), remainder(K);
    std::vector<I> order(C), survivors, contenders, rank, keep;
    survivors.reserve(C);
    contenders.reserve(C);
    I survived = 0, directly = 0;
    const auto bounds = [&](const double *x, const I *index, const double *value, const double *rest, const double *base, const double *scale,
                            double *low, double *high) {
      double squared = 0;
      for (I d = 0; d < D; d++) squared += x[d] * x[d];
      for (I k = 0; k < K; k++) {
        double partial = 0, kept = 0;
        const I *at = index + k * M;
        const double *a = value + k * M;
        for (I i = 0; i < M; i++) {
          const double v = x[at[i]];
          partial += v * a[i];
          kept += v * v;
        }
        inner[k] = partial;
        remainder[k] = std::sqrt(std::max(squared - kept, 0.) + p.residual_slack * squared) * rest[k];
      }
      const double norm = std::sqrt(squared), slack = 1 + 1e-12;
      for (I c = 0; c < C; c++) {
        const I l = p.ids[2 * c], r = p.ids[2 * c + 1];
        const double center = squared - 2 * (inner[l] + inner[r]) + base[c];
        const double size = (norm + scale[c]) * slack;
        const double error = 2 * (remainder[l] + remainder[r]) * slack + p.error_coefficient * size * size + 1e-300;
        low[c] = center - error;
        high[c] = center + error;
      }
    };
    for (;;) {
      const I q = next.fetch_add(1);
      if (q >= p.queries) break;
      bounds(p.x0 + q * D, p.kept_index0, p.kept_value0, p.rest0, p.base0, p.scale0, low0.data(), high0.data());
      bounds(p.x1 + q * D, p.kept_index1, p.kept_value1, p.rest1, p.base1, p.scale1, low1.data(), high1.data());
      // "d dominates c" means d's upper bounds lie below c's lower bounds in both channels. That
      // is transitive, and nothing dominates itself, so every dominated candidate is dominated by
      // an undominated one. Dropping what three strong candidates dominate therefore keeps every
      // survivor and every dominator that matters, and usually leaves a handful of the 833.
      I strong0 = 0, strong1 = 0, strong2 = 0;
      for (I c = 1; c < C; c++) {
        if (high0[c] < high0[strong0]) strong0 = c;
        if (high1[c] < high1[strong1]) strong1 = c;
        if (high0[c] + high1[c] < high0[strong2] + high1[strong2]) strong2 = c;
      }
      const auto dominated_by = [&](I d, I c) { return high0[d] < low0[c] && high1[d] < low1[c]; };
      contenders.clear();
      for (I c = 0; c < C; c++)
        if (!dominated_by(strong0, c) && !dominated_by(strong1, c) && !dominated_by(strong2, c)) contenders.push_back(c);
      const I n = static_cast<I>(contenders.size());
      std::copy(contenders.begin(), contenders.end(), order.begin());
      std::sort(order.begin(), order.begin() + n, [&](I a, I b) { return high0[a] < high0[b]; });
      double best = std::numeric_limits<double>::infinity();
      for (I i = 0; i < n; i++) {
        sorted[i] = high0[order[i]];
        best = std::min(best, high1[order[i]]);
        prefix[i] = best;
      }
      survivors.clear();
      for (const I c : contenders) {
        const I ahead = std::lower_bound(sorted.begin(), sorted.begin() + n, low0[c]) - sorted.begin();
        if (!(ahead > 0 && prefix[ahead - 1] < low1[c])) survivors.push_back(c);
      }
      const I m = static_cast<I>(survivors.size());
      survived += m;
      if (m == 1) {
        p.counts[q] = 1;
        p.frontier[q * C] = static_cast<std::int32_t>(survivors[0]);
        continue;
      }
      directly += m;
      cost0.resize(m);
      cost1.resize(m);
      for (I s = 0; s < m; s++) {
        const I c = survivors[s], l = p.ids[2 * c], r = p.ids[2 * c + 1];
        const double *a = p.atoms0 + l * D, *b = p.atoms0 + r * D;
        for (I d = 0; d < D; d++) tile[d] = a[d] + b[d];
        cost0[s] = 0.0 + residual_sum(p.x0 + q * D, tile.data(), D);
        a = p.atoms1 + l * D;
        b = p.atoms1 + r * D;
        for (I d = 0; d < D; d++) tile[d] = a[d] + b[d];
        cost1[s] = 0.0 + residual_sum(p.x1 + q * D, tile.data(), D);
      }
      rank.resize(m);
      std::iota(rank.begin(), rank.end(), I(0));
      std::stable_sort(rank.begin(), rank.end(), [&](I a, I b) { return cost0[a] < cost0[b]; });
      keep.clear();
      double previous = std::numeric_limits<double>::infinity();
      for (I i = 0; i < m;) {
        I j = i;
        double group = cost1[rank[i]];
        while (j < m && cost0[rank[j]] == cost0[rank[i]]) {
          group = std::min(group, cost1[rank[j]]);
          j++;
        }
        if (group < previous) {
          for (I k = i; k < j; k++)
            if (cost1[rank[k]] == group) keep.push_back(survivors[rank[k]]);
          previous = group;
        }
        i = j;
      }
      std::sort(keep.begin(), keep.end());
      p.counts[q] = static_cast<std::int32_t>(keep.size());
      std::int32_t *out = p.frontier + q * C;
      for (std::size_t i = 0; i < keep.size(); i++) out[i] = static_cast<std::int32_t>(keep[i]);
    }
    survivors_total.fetch_add(survived);
    direct_total.fetch_add(directly);
    return BE_OK;
  });
  if (p.stats) {
    p.stats[0] = static_cast<double>(survivors_total.load());
    p.stats[1] = static_cast<double>(direct_total.load());
  }
  return code;
}
