---
name: txpipe-compare-outputs
description: Use to check whether a code change altered TXPipe science outputs, by diffing two pipeline output directories (or two individual HDF5/SACC files) with numerical tolerances. Trigger when asked "did my change alter the results?", for scientific regression testing of a refactor or bug fix, when comparing outputs of master vs a branch, or when comparing two runs of an example pipeline (e.g. examples/test/metadetect).
---

# Compare TXPipe pipeline outputs

`compare_outputs.py` (next to this file) pairs files by relative path in two output directories and reports
which are identical, within tolerance, different, or missing on one side. Worst offenders are listed first.
Exit code is 0 if everything is identical/within tolerance, 1 otherwise.

What it compares:
- **HDF5** (`.hdf5`, `.hdf`, `.h5`): group/dataset structure, dtype, shape, numeric values (max abs/rel
  difference, number of values beyond tolerance), string datasets exactly, and attributes. Datasets are
  read in chunks, so large catalogs are fine. The ceci `provenance` group (uuid, creation time, user,
  domain, git diff/head, config, module versions — see `txpipe/base_stage.py:gather_provenance`) and
  volatile attributes (`uuid`, `creation`, `domain`, `username`, `gitdiff`, `githead`) are ignored unless
  `--include-provenance`.
- **SACC** (`.sacc`, or `.fits` files that `sacc.Sacc.load` can read): tracers (all attributes incl. n(z)),
  data point types/tracers/tags, mean vector, dense covariance, and metadata except `provenance/*` keys.
- **Everything else** (png, yml, txt, pkl, pq): presence plus byte-identity. Byte differences show as
  `bytes-differ` and do *not* fail the check (plots and yml often embed timestamps) unless `--strict-other`.
- Byte-identical files are reported `identical` without being parsed. Sacc checkpoint pickles
  (`inprogress_*`, `*.checkpoint*`) are skipped by default; add more with `--skip SUBSTRING`.

Statuses: `identical` (bitwise equal), `close` (not bitwise equal but within rtol/atol), `different`,
`only-in-A`, `only-in-B`, `error` (e.g. unreadable/empty file), `bytes-differ` (non-science files only).
An `error` for an empty `twopoint_data_*_raw.sacc` is expected when `TXSmokescreenBlinding` runs with
`delete_unblinded: true` (it empties the unblinded file on purpose); compare the blinded file instead.
The table's FRAC_BEYOND_TOL is over all values compared in the file; the per-dataset details below the
table give per-dataset fractions.

## Usage

Always use the repo's conda env:

```bash
conda activate ./conda   # or call ./conda/bin/python directly
python .agents/skills/txpipe-compare-outputs/compare_outputs.py REF_DIR NEW_DIR [--rtol 1e-5] [--atol 1e-8]
python .agents/skills/txpipe-compare-outputs/compare_outputs.py ref/twopoint_data_real.sacc new/twopoint_data_real.sacc
```

Options: `--rtol`, `--atol` (numpy `isclose` semantics: `|a-b| <= atol + rtol*|b|`, NaNs equal NaNs),
`--include-provenance`, `--strict-other`, `--skip`, `--show-identical`, `--max-details N`, `-v/--verbose`.

## Workflow: did my change alter the results?

1. **Make the reference outputs from unchanged code.** Either
   - `git stash` your changes (check `git status` is clean for tracked files), or
   - use a worktree: `git worktree add ../TXPipe-ref master`. Pipeline YAMLs use paths relative to the repo
     root (`data/example/inputs/...`), so run ceci from inside the worktree and symlink the data in
     (`ln -s $PWD/data ../TXPipe-ref/data`) — but then send outputs somewhere other than the shared
     `data/test/...` dir (see step 2).
2. **Run the pipeline into a dedicated output dir.** `output_dir:` (and `log_dir:`) are top-level keys in the
   pipeline YAML (e.g. `examples/test/metadetect/pipeline.yml` has
   `output_dir: data/test/metadetect/outputs_metadetect`). Override them on the ceci command line with
   trailing `key=value` arguments (dotted keys for nested entries, e.g. `launcher.name=mini`):
   ```bash
   ceci examples/test/metadetect/pipeline.yml output_dir=/path/to/outputs_ref log_dir=/path/to/logs_ref resume=restart
   ```
   `resume=restart` forces every stage to re-run; without it (`resume: true` in the YAML) ceci skips
   stages whose outputs already exist, which would silently reuse old results. Alternatively run with
   the default dir and then `cp -R` it aside before re-running.
3. **Restore your change** (`git stash pop`) and run again into a different dir, e.g. `output_dir=.../outputs_new`,
   again with `resume=restart`.
4. **Compare**: `python .agents/skills/txpipe-compare-outputs/compare_outputs.py outputs_ref outputs_new`.
   Check the stage logs (`<log_dir>/<StageName>.out`) for any file reported `error` or `only-in-*`.

To test a single stage, run just that stage twice (see `ceci --dry-run ...` in AGENTS.md for the command
line) writing to two different output paths, and compare the two files directly.

Do not delete or overwrite the user's existing `data/` outputs to do this unless they ask; write new runs to
new directories.

## Choosing tolerances

Outputs are often not bitwise reproducible even with identical code:
- **MPI / multiple processes** (`launcher`/`site` settings, `nprocess` in the pipeline YAML): reductions
  sum chunks in different orders, so floating-point sums differ at the ~1e-12–1e-15 relative level;
  TreeCorr/NaMaster results can differ by more. Compare runs made with the same process counts.
- **Random seeds**: randoms catalogs, photo-z realizations, noise maps, and jackknife patches depend on
  seeds in `config.yml` (e.g. `seed:`, `random_seed:`). If a stage draws random numbers without a fixed seed,
  or the number of draws per rank changes, its outputs (and everything downstream) will differ at the
  statistical-noise level, not at round-off level.
- **Threads** (`OMP_NUM_THREADS`, dask, numba) can also reorder sums.

Suggested approach: first compare two runs of the *same* code to measure the noise floor, then compare
before/after with tolerances just above it. A pure refactor should give `identical` or `close` at
`--rtol 1e-10`; `close` at `--rtol 1e-5` is typically acceptable for MPI runs. Report max_rel per file —
a large max_abs with tiny max_rel usually comes from healsparse sentinel values (`-1.6375e30`) or other
very large numbers.

When reporting to the user, list files that are `different`/`missing`/`error` with their worst datasets,
say which tolerances were used, and distinguish science files (HDF5/SACC) from plots/text.
