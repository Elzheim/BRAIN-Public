# Forward relation evidence — use contract

## Supported profile

This edition supports the registered finite-domain research task: two temporal carrier families, four external addresses, at most one event of each family at distinct addresses, known reset and paired blank observations. It is not an arbitrary-media reader, a learned recognition system, or a decoder that regenerates input from tokens.

The CPU pipeline (`brain_grid.pipeline`) supplies graph-local references and queries in the declared domain. Use `run_request(backend=load_backend("native", threads=2))` or the provided example; select `numpy` for the reference fallback. The demo acquires 96 references and selects a 16-reference subset; it does not measure true actual16 acquisition savings.

For a caller-supplied observation bank, `brain.tlr.CalibratedReader(references, epoch, budget=16|96)` accepts FP64 reference arrays of shape (budget, 18, 384) and read observations of shape (17, 384), both with zero clock 0. The `CalibrationEpoch` binds graph ID, graph fingerprint, source hash, reference array hash, firing mode and declared domain. Use `brain.tlr_serialization.array_hash` for the array hash. Trusted acquisition is responsible for physical address, time, reset, graph, mode and paired background correspondence. Hashes are not authentication signatures. Batch length is bounded to 256.

## Tokens and interpretation

`reader.read(observation)` returns a bounded canonical evidence token; `brain.tlr_binding.decode` checks its grammar and canonical form, and `brain.tlr_use_contract.validate_token` checks expected epoch and observation hash. Preserve the joint candidate set and property consensus. A unique consensus is not a probability-one guarantee, and ambiguous or conflict states must not be silently converted into a blank or a chosen candidate.

The evidence consumer is bounded and single-owner. A change in acquisition identity or calibration invalidates the old epoch; start a new session. Evidence is not permanent object identity, persistent memory or truth confirmation.

## CGS

Fixed16 and fixed96 are finite-domain research profiles. Adaptive supplementation is experimental: `SupplementSession.query(..., supplement=True)` is an explicit opt-in; the default is disabled. More references are not guaranteed to improve individual decisions. See [CGS evidence](CGS_EVIDENCE.md). A2 is not recommended for unconditional use.

## Supported execution

Linux/Python 3.12/NumPy 2.3.5 and a C++17 compiler are the CI target. The compiled backend is source-built, and no precompiled binary is supplied. Use trusted inputs and the validated Python API; a complete adversarial pointer-boundary and production security audit has not been performed. GPU, continuous grid cognition, arbitrary-input generalization and biological fidelity are outside this release.
