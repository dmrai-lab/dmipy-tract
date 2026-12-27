# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Upgrading from 0.1.0

Install the new set together: dmipy-tract **0.2** pairs with dmipy-replay **0.4**, dmipy-sim **4.0**,
dmipy-fit **4.0** (the `acceptance` extra) and dmipy-analytic **3**, and the umbrella is dmipy **4.0**
(`pip install "dmipy[tract]"` adds this package). The 0.1.0 pins (`dmipy-replay>=0.2,<0.3`,
`dmipy-sim>=3,<4`, and `dmipy-fit>=3,<4` in the `acceptance` extra) do not resolve beside the new
releases. Little changed in this package's own code since 0.1.0; what a user meets comes from the
packages below it, and none of their changes stops a tract script or moves a tractogram (below). For
the changes of those packages themselves, read their own logs, listed in the dmipy 4.0 umbrella log.

### What stops a script

Nothing. This package imports only dmipy-replay's spherical-harmonic helpers
(`dmipy_replay.replay.so3`: `lmax_of`, `rotate_sh`), dmipy-sim's MRtrix readers and writers
(`dmipy_sim.io.mrtrix.read_mif`, `dmipy_sim.io.strands.read_tck` / `write_tck`) and dmipy-analytic's
`real_sh` basis; dmipy-fit appears only in the `acceptance` extra (the DiSCo CSD benchmark), whose entry
points (`csd_tournier_jax` and the `solver="csd_tournier07_jax"` name, `acquisition_scheme_from_bvalues`,
`MultiCompartmentSphericalHarmonicsModel`, `white_matter_response_tournier07`) are unchanged in
dmipy-fit 4.0. None of the calls the dmipy-replay 0.4, dmipy-sim 4.0 or dmipy-fit 4.0 logs refuse is a
call this package makes.

### Numbers that change without an error

None: **tractograms do not change.** Checked by running the same field, seeds and key on the released
stack (dmipy-replay 0.3.5, dmipy-sim 3.0.2, dmipy-fit 3.1.0) and on the present stack (dmipy-replay
0.4.0, dmipy-sim 4.0.0, dmipy-fit 4.0.0): a 16^3 crossing field (two orthogonal bundles, SH order 8),
192 seeds strided over the whole mask, key 20261223, both tracking rules. The probabilistic and
deterministic tractograms are bit for bit identical (5,981 and 6,022 points; positions, offsets, seed
indices and stop reasons), as are the connectivity matrices, the `so3` helper outputs and the `.mif` /
`.tck` round trips, the written files' bytes included. One caveat: the DiSCo acceptance benchmark fits
its FODs through dmipy-fit, whose 4.0 log lists signal changes of its own — read that log before
comparing the benchmark's fitted values across the upgrade; the tracking half of the benchmark is the
part this package owns, and it is covered by the check above.

### Added

- The DiSCo benchmark's reference-volume outputs are recorded (`benchmarks/out/disco_reference_cpu.json`),
  and the README's benchmark table now states which replay each correlation was measured on.
- That output is of the reference volume as corrected on 27 December 2026 (its walkers' weights): 0.930 against
  the strand count and 0.932 against the area, 0.929 and 0.931 before; still 120 pairs with 0 missed.

### Fixed

- The DiSCo benchmark names a missing remote input (the file and the dataset) instead of failing inside
  the hub client.

### Internal

- The benchmark's remote inputs are tested to exist (HEAD requests that follow the hub's redirects), and
  `huggingface_hub` joined the `test` extra.
- CI prints test durations and runs the shared quality floor (pinned ruff and mypy, the coverage action).

## [0.1.0] - 2026-11-02

dmipy-tract tracks streamlines on fibre-orientation-distribution fields, batched on the device.

- **One data model, one tracker, one output.** `FODField(sh, affine, mask)` holds spherical-harmonic FODs in
  [dmipy-analytic](https://github.com/dmrai-lab/dmipy-analytic)'s basis (`dmipy_analytic.harmonics.real_sh`;
  `FODField.from_mif` reads an MRtrix FOD, and a dmipy-fit CSD fit is the same basis).
  `track(field, seeds, rule="probabilistic" | "deterministic", backend="jax" | "torch")` returns a ragged `Tractogram`
  (`.to_tck` writes MRtrix format). `seeds_from_mask` seeds a mask and `connectivity` counts streamlines between
  regions.
- **dipy's conventions.** The stopping, seeding and direction rules are those of dipy's `LocalTracking`; the
  deterministic rule reproduces dipy point for point and the probabilistic rule agrees within dipy's own scatter.
- **Reproducible.** Randomness is counter-based: a streamline is a function of the key, its seed index and the field,
  not of the chunk size, the batch or the other seeds.
- **Pairs with** dmipy-analytic `>=3,<4` (the SH basis), [dmipy-replay](https://github.com/dmrai-lab/dmipy-replay)
  `>=0.2,<0.3` (the SH layout helpers) and [dmipy-sim](https://github.com/dmrai-lab/dmipy-sim) `>=3,<4` (the `.mif` reader
  and the `.tck` writer). The
  `acceptance` extra adds dmipy-fit `>=3,<4` for the DiSCo acceptance and its benchmark; the `torch` extra adds the
  PyTorch kernel and the `cuda` extra JAX on CUDA 12. NumPy >= 2.0, JAX >= 0.6.2, Python >= 3.10.
- **Licence** AGPL-3.0-only or commercial.
