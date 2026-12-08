# AGENTS.md

This file provides guidance to AI coding agents (Claude Code, Codex, Cursor, etc.) working with code in this
repository. `CLAUDE.md` just imports this file, so edit this one.

## Agent skills

Task-specific skills live in `.agents/skills/<skill-name>/SKILL.md` (the cross-tool location);
`.claude/skills` is a symlink to it so Claude Code finds them too. Add new skills under `.agents/skills/`.
Current skills:

- `txpipe-new-stage` — adding a new pipeline stage (class, MPI-safe `run()`, registration, example pipeline, test).
- `txpipe-debug-stage` — diagnosing a failed or misbehaving stage (logs, re-running one stage, inspecting files).
- `txpipe-regression` — running only the example pipelines affected by the current change.
- `txpipe-compare-outputs` — diffing two pipeline output directories to see whether a change altered results.

If your tool does not load skills automatically, read the relevant `SKILL.md` before starting that kind of task.

## What this is

TXPipe is the LSST-DESC 3x2pt pipeline: it measures galaxy clustering and weak lensing 2-point statistics
(and associated systematics tests) from catalog data, in both real and Fourier space. It is built as a
collection of pipeline stages connected together by [ceci](https://github.com/LSSTDESC/ceci), the DESC
workflow engine.

## Environment

This project uses a conda environment at `./conda` (created by `./bin/install.sh`, or `./bin/perlmutter-install.sh`
on NERSC Perlmutter). It should already exist — do not run `conda create`; if `./conda` is missing, ask the
user to run the installer.

Activate it from the repo root before running anything (Python, pytest, ceci, pip):

```bash
conda activate ./conda
```

This does not persist across tool calls/shells, so re-run it each time. Verify with `which python` — it should
resolve inside `./conda`.

This environment also contains the `gh` package for interacting with github.

## Common commands

Run the full unit test suite:

```bash
pytest txpipe
```

Run a single test module while iterating:

```bash
pytest txpipe/test/test_misc.py
```

Download example data (needed to run actual pipelines, not needed for unit tests):

```bash
curl -O https://portal.nersc.gov/cfs/lsst/txpipe/data/example.tar.gz
tar -zxvf example.tar.gz
```

Run a full example pipeline end-to-end:

```bash
ceci examples/test/metadetect/pipeline.yml
```

Outputs land in `data/test/metadetect/outputs_metadetect`, logs in `data/test/metadetect/logs_metadetect/<STAGE_NAME>.out`.
When a stage fails, check its log file there first.

Re-run a pipeline from scratch (slow — only do this at the end of a change, as a regression check):

```bash
ceci examples/test/metadetect/pipeline.yml resume=restart
```

Run just one stage in isolation during development (requires the rest of the pipeline to have been run
already, so its inputs exist on disk): use `ceci --dry-run examples/test/metadetect/pipeline.yml` to print the
command line for every stage, find the line for the stage you're working on, and run that line directly.

Run a single stage directly from the command line (bypassing ceci) using its registered name:

```bash
python -m txpipe <StageName> --<input>=... --<output>=... --config=...
```

Other example pipelines live under `examples/<group>/<name>/pipeline.yml` with a matching `config.yml`
(e.g. `metacal`, `lensfit`, `redmagic`, `mock_shear`, `cmb`, `dp1`, `dp2`, `desi_mocks`). CI
(`.github/workflows/ci.yml`) runs several of these end-to-end on every PR.

This is scientific software — favor simple, clear implementations over premature optimization unless a
piece of code is a demonstrated bottleneck. In general it does not use the convention that an underscore precedes
functions inteded to be private.

## Architecture

### Pipeline stages

Everything in TXPipe is a "stage": a Python class inheriting from `txpipe.base_stage.PipelineStage` (itself
a subclass of ceci's `PipelineStage`). Each stage class declares, as class attributes:

- `name` — the string used to select the stage on the command line or in pipeline YAML.
- `inputs` / `outputs` — lists of `(tag, FileType)` tuples. The tag is the logical name for a file (e.g.
  `"shear_catalog"`); the type (e.g. `HDFFile`, `ShearCatalog`, `SACCFile`, `MapsFile`) is defined in
  `txpipe/data_types.py` and governs how the stage reads/writes/validates it.
  Pipeline stages normally hold references to the files, not open them directly: use `self.open_input(tag)` /
  `self.open_output(tag)`.
- `config_options` — a dict of parameter names to `ceci.config.StageParameter(type, default, msg=...)`
  entries (or a bare type for a required parameter with no default). Users set these via the pipeline's
  config YAML.
- `run(self)` — does the actual work, using inherited helpers (e.g. `self.iterate_hdf`,
  `self.combined_iterators` for chunked/MPI-parallel reads across multiple HDF5 files, `self.time_stamp`,
  `self.memory_report`).

Stages are invoked standalone via `python -m txpipe <StageName> ...`, or chained together by ceci using a
pipeline YAML (`stages:` list, referencing each stage by `name`, optionally with `classname:` overrides and
`aliases:` to remap input/output tags between stages) plus a separate config YAML (per-stage parameter
values, with a `global:` section shared across all stages). See `docs/src/structure.rst` and
`docs/src/adding.rst` for more detail, and `examples/*/*/pipeline.yml` + `examples/*/*/config.yml` for real
examples.

Stage classes register themselves with ceci when their module is imported, so each stage's module must be imported (directly or via its subpackage) from `txpipe/__init__.py`; the class itself need not be named there. `txpipe/extensions/`
holds add-on science projects (cluster counts, CMB lensing cross-correlations, SciA, higher-order stats) —
these are *not* auto-imported from `txpipe/__init__.py` (to avoid dependency conflicts e.g. on NERSC/LSST
stack environments); in a ceci pipeline they must be listed under `modules:` in the pipeline YAML
(or imported explicitly with `import txpipe.extensions`). `python -m txpipe <Stage>` does import them, via
`txpipe/__main__.py`.

### Directory layout (non-obvious parts)

- `txpipe/data_types.py` — TXPipe-specific file types (shear catalogs dispatch to a concrete subclass like
  `MetacalShearCatalog`/`MetaDetectShearCatalog`/`LensfitShearCatalog`/`HSCShearCatalog` based on catalog
  metadata — see `class_for_shear_catalog_type`).
- `txpipe/selection/` — source selection (`source_selection.py`: `TXSimpleSelection` and per-shear-type
  subclasses such as `TXMetaDetectSelection`, `TXMetacalSelection`, `TXAnacalSelection`, `TXDP2*Selection`),
  lens selection (`lens_selector.py`), and tomographic binning helpers (`selection/binning/`).
- `txpipe/calibration/` — shear calibration. `calibration/shear_calibration/` has per-shear-type
  implementations (`metacal.py`, `metadetect.py`, `scalar_metadetect.py`, `anacal.py`, `lensfit.py`,
  `hsc.py`, `simple.py`) built on a shared `base.py`; `calibration/calibration_utils/` holds shared
  calibration calculators, calibrators and column-naming logic used across those catalog types.
- `txpipe/ingest/` — stages that convert external/raw data (DESI, DP0.2/DP1/LSST, GCR, SSI, flagship mocks,
  redmagic, etc.) into TXPipe's standard catalog formats.
- Stage modules are grouped into subpackages by topic: `maps/` (pixelized maps, masks, noise maps; low-level
  map-making in `maps/mapping/`), `twopoint/`, `photoz/` (including RAIL integration in `photoz/rail/`),
  `randoms/`, `covariance/`, `blinding/`, `diagnostics/`, `systematics/`, `theory/`, and `plotting/`
  (shared plotting helpers).
- `txpipe/ui/` — standalone monitoring tools (`pipeline_monitor.py`, `nersc_monitor.py`), not pipeline
  stages themselves.
- `txpipe/utils/` — shared numerical/IO helpers (healpix/pixelization, MPI iteration helpers, HDF5 tools,
  dask helpers, provenance tracking).
- `docs/src/` — Sphinx docs (hosted on ReadTheDocs); `structure.rst` and `adding.rst` are the best starting
  points for the stage/pipeline model.

### Parallelism

Stages generally support being run under MPI (`self.rank`, `self.iterate_hdf(..., parallel=True)` splits
chunks across ranks) and some use dask instead (those setting `dask_parallel = True`, e.g. `TXSourceMaps`, `TXLensMaps` and the
stages in `txpipe/maps/auxiliary_maps.py`; `TXNoiseMapsJax` is a separate JAX-based stage; see also the
`TX_DASK_DEBUG` env var used in CI for the `metadetect_source_only` pipeline). Don't assume single-process,
single-thread execution when editing stage `run()` methods.
