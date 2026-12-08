---
name: txpipe-debug-stage
description: Diagnose a failed or misbehaving stage in a TXPipe/ceci pipeline. Use when a `ceci <pipeline.yml>` run fails, a stage crashes or hangs, a stage produces empty/suspicious output (NaNs, wrong shapes, empty bins, odd plots), or when asked to "debug stage X", "why did the pipeline fail", or "re-run just this stage". Covers finding the stage log, extracting and re-running the exact stage command (serial first, then MPI), inspecting HDF5/map/SACC files, common failure classes, and safely clearing downstream outputs before resuming.
---

# Debugging a TXPipe pipeline stage

Work from the repo root with the environment active. Every shell is fresh, so prefix each command:

```bash
conda activate ./conda   # then: which python  -> must be inside ./conda
```

Never run `rm` commands, full pipelines, or `resume=restart` without the user's agreement - they can
take a long time and destroy outputs that are expensive to regenerate.

## 1. Find the log

Paths come from top-level keys in the pipeline YAML (relative to the repo root):

- `log_dir` - one file per stage: `<log_dir>/<instance_name>.out` (stdout+stderr). The instance name is
  the `name:` in the `stages:` list, *not* the `classname:` (e.g. `TXPhotozPlotSource.out`, not
  `TXPhotozPlot.out`).
- `output_dir` - all stage outputs.
- `pipeline_log` - overall launcher log. `config` - the per-stage config YAML.

```bash
grep -E '^(log_dir|output_dir|pipeline_log|config|resume):' examples/test/metadetect/pipeline.yml
# -> log_dir: data/test/metadetect/logs_metadetect, output_dir: data/test/metadetect/outputs_metadetect
tail -50 data/test/metadetect/logs_metadetect/<STAGE>.out
grep -l -E 'Traceback|Error' data/test/metadetect/logs_metadetect/*.out   # which stages failed
```

Under MPI, interleaved output from several ranks lands in the same file; TXPipe lines are usually
prefixed with the rank. Look for the *first* traceback, not the last. If ceci failed before launching
anything (bad YAML, unknown stage, missing input tag), there is no stage log - the error is on the
terminal from `ceci` itself.

## 2. Get the exact command and re-run just that stage

Print just one stage's command by trimming the pipeline to that stage with ceci's `from=`/`to=`
overrides (any top-level pipeline key can be overridden as `key=value`):

```bash
ceci --dry-run examples/test/metadetect/pipeline.yml from=<STAGE> to=<STAGE>
```

(Plain `ceci --dry-run <pipeline.yml>` prints every stage; it ends with `# X is complete and could be
skipped` lines for stages whose outputs already exist.) The command looks like:

```
OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1  mpirun -n 2 python3 -m txpipe TXSourceDiagnosticPlots \
   --shear_catalog=... --config=examples/test/metadetect/config.yml --g_psf_T=... --mpi
```

Notes on what you see:
- Stages using `classname:` appear as the class, with `--name=<instance_name>` so the right config
  section is used. RAIL stages run as `python3 -m ceci rail.module.ClassName ...`.
- Inputs/outputs are already alias-resolved to real paths. Inputs produced by earlier stages must
  exist on disk (run the pipeline far enough first).
- `python -m txpipe` imports `txpipe` *and* `txpipe.extensions` (see `txpipe/__main__.py`).

Re-run, in this order:
1. **Serial first**: delete the leading `mpirun -n N` and the trailing `--mpi`. If it fails the same
   way, it is not a parallelism bug - debug serially.
2. Add debugging flags (from `ceci/stage.py`): `--pdb` (post-mortem debugger on exception; only
   serial/interactive), `--memmon 10` (memory report every 10 s), `--cprofile out.prof`, `--trace`
   (send a signal to print a stack trace of a hung process). Any config option can also be
   overridden on the command line, e.g. `--chunk_rows=1000`, `--verbose` / `--no-verbose` for bools.
3. **Then MPI**: restore `mpirun -n 2 ... --mpi`. If only this fails, see the MPI section below.
4. For dask stages (maps, `txpipe/maps/`, some diagnostics) set `TX_DASK_DEBUG=1` to replace dask with
   numpy so tracebacks point at real code (CI does this for `metadetect_source_only`).

Stages write to `<output_dir>/inprogress_<file>` and only rename to the final name in `finalize()` on
success, so a crashed stage normally leaves `inprogress_*` files, not final ones.

## 3. Inspect inputs and outputs

```bash
python bin/h5show.py <file.hdf5>            # tree of groups, datasets (dtype, shape) and attrs
python bin/h5show.py --prov <file.hdf5>     # also show the provenance group
python bin/h5show.py <directory>            # every *.hdf / *.hdf5 in a directory
python bin/mapshow.py <maps.hdf5> <mapname> [--projection cartview]   # opens a plot window
```

- Provenance attrs (`provenance/config/*`, input UUIDs, git revision) record the exact config and
  inputs that produced a file - compare against what you *expected* the stage to use.
- `h5show` on a shear catalog: look at `shear` group attrs (`catalog_type`) and whether there are
  `1p/1m/2p/2m` subgroups (metadetect) or `g1_1p`-style columns (metacal).
- For map names, list them first with `h5show` (maps live under the `maps` group). Avoid piping
  `h5show` into `head` (it raises BrokenPipeError); redirect to a file or use `grep` instead.
- SACC files (`*.sacc`) - use `sacc.Sacc.load`, which auto-detects FITS/HDF5:

```bash
python -c "import sacc,sys; s=sacc.Sacc.load(sys.argv[1]); print(len(s.mean), list(s.tracers), s.get_data_types(), s.covariance)" <file.sacc>
```

Check for 0-byte files (`ls -la <output_dir>`), NaNs/all-zero arrays, empty tomographic bins, and
counts that drop sharply between consecutive stages (e.g. selection -> binned catalog).

An empty raw two-point file (e.g. `twopoint_data_real_raw.sacc`) is *not* a failure when the pipeline
runs `TXSmokescreenBlinding` with `delete_unblinded: true`: that stage deliberately replaces the unblinded
file with an empty one after writing the blinded `twopoint_data_real.sacc`, to enforce blinding.

## 4. Common failure classes

Match the first error in the log:

- **Environment not active**: `ModuleNotFoundError` for txpipe/ceci/treecorr/sacc/pymaster, or
  `python3` resolving outside `./conda`. Fix: `conda activate ./conda`. If `./conda` is missing, ask
  the user to run `bin/install.sh` - do not create an env.
- **Unknown stage** (`StageNotFound: Unknown stage 'X'`): the module defining it is not listed
  under `modules:` in the pipeline YAML. Extension stages need e.g. `txpipe.extensions` or
  `txpipe.extensions.hos.fsb`; RAIL stages need their `rail.*` module. Or the class file is not
  imported by the package `__init__.py`.
- **Missing config option** (`Missing configuration option <key>` / `Error configuring <Stage>`):
  a required `config_options` entry (bare type, no default) is absent from the stage's section of
  config.yml and from `global:`. Section names match the *instance* name. Conversely, a misspelt
  key (or section name) is *silently accepted* by ceci and the default is used - a common cause of
  "my setting had no effect"; confirm via `h5show.py --prov` on the output (`provenance/config/*`).
- **Missing input / alias** (`The following files are needed by the pipeline but not generated by
  any stage: - <tag> - needed by stages [...]`): add the tag to `inputs:`, add the producing stage,
  or remap with `aliases:` on the consuming stage (see `TXPhotozPlotSource` in
  `examples/test/metadetect/pipeline.yml`). Related: `Output <tag> is generated by multiple stages`
  (needs an alias) and `Tag <tag> is generated by pipeline stage ... but is also listed as an
  overall input`. Running a stage by hand with an input flag missing gives
  `Missing these names on the command line`.
- **Wrong shear catalog type**: `ShearCatalog` picks its concrete class via
  `class_for_shear_catalog_type` in `txpipe/data_types.py`, from the `shear` group attr
  `catalog_type`, else by sniffing columns (`g1_1p` -> metacal, `2p` -> metadetect, `1p` ->
  scalar_metadetect, `c1` -> lensfit; else `Could not figure out catalog format`). `Unknown catalog
  type` means a bad attr. Also check the pipeline uses the matching per-type stages: e.g.
  `TXMetaDetectSelection` + `TXComputeShearCalibrationMetadetect` for metadetect
  (`txpipe/selection/source_selection.py`, `txpipe/calibration/`); a metacal selector on a metadetect
  file fails with missing columns/groups (`KeyError`).
- **MPI problems**: works serially but not under `mpirun` -> look for rank-0-only code paths that
  other ranks wait on (hangs), collective calls skipped on some ranks, ranks with zero rows in
  `iterate_hdf` chunks, or files opened for writing without `parallel=True`. `--mpi` on a
  non-parallel stage gives `you used the --mpi flag ... but that stage cannot be run in parallel`.
  Use `--trace` to see where a hung rank is stuck.
- **Dask problems**: retry with `TX_DASK_DEBUG=1`; check memory with `--memmon`.
- **Stale cached state**: `TXTwoPoint`/`TXTwoPointPixel` (and the SCIA extension) silently reload
  `<output>.checkpoint-i-j-k.pkl` files from `output_dir` (log line `WARNING USING THIS PICKLE FILE
  I FOUND`). After changing their code or config these must be removed or results will not change.
- **Resume skipped a broken stage**: resume only checks that output files *exist*, not that they are
  valid - a 0-byte or stale output makes ceci skip the stage (dry-run says "is complete").

## 5. After the fix: clear downstream outputs and resume

Resume semantics (`ceci/pipeline/pipeline.py`, `should_skip_stage`): `resume: true` (the default,
and what the example pipelines set) skips any stage whose outputs *all* exist; `resume=restart` (or
`false`) reruns everything; `resume=refuse` errors if outputs exist. So fixing stage X and
re-running with plain resume does nothing unless X's outputs are removed - and stages downstream of
X would keep stale results.

List the files to remove with `bin/delete_downstream.py` (prints only, never deletes; ceci's own
messages go to stderr, so stdout holds just the commands):

```bash
python bin/delete_downstream.py <pipeline.yml> <STAGE> [--existing]
```

It prints the stages at/downstream of `<STAGE>` and an `rm -f` line for each of their outputs. Show
these to the user and get agreement before running them. Some outputs are directories (e.g.
`map_systematic_correlations`) and need `rm -r`; also remove any `inprogress_*` /
`*.checkpoint-*.pkl` leftovers for those stages. Then resume:

```bash
ceci examples/test/metadetect/pipeline.yml          # reruns only stages with missing outputs
```

Alternatives without deleting anything:
- `ceci <pipeline.yml> from=<STAGE> resume=restart` - reruns `<STAGE>` and everything downstream
  (`from=`/`to=` trim the graph; outputs of trimmed upstream stages must already exist).
- `resume=restart` for the whole pipeline - slow; use only as a final regression check.

## Checklist for the report back to the user

Stage and instance name, the first error from the log, the root-cause class above, the exact
command used to reproduce (serial/MPI), the fix, and which outputs need clearing before resuming.
