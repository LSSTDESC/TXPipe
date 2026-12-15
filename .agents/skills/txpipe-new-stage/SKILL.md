---
name: txpipe-new-stage
description: Use when adding a new pipeline stage to TXPipe (a new PipelineStage subclass under txpipe/ or txpipe/extensions/), or when wiring an existing stage class into a pipeline. Covers the class definition (name, inputs/outputs, config_options), an MPI-safe run(), registration via imports, adding it to an example pipeline.yml/config.yml, a unit test, running it in isolation, and docs.
---

# Adding a new TXPipe pipeline stage

Follow these steps in order. Keep the code simple and clear (this is scientific code, not
optimized unless a bottleneck is demonstrated); helper functions do not get a leading underscore.
Activate the env first in every shell: `conda activate ./conda` (or call `./conda/bin/python`).

Background docs: `docs/src/adding.rst` (most useful), `docs/src/structure.rst`, `docs/src/parallel.rst`.

## 1. Decide where it lives

- Core 3x2pt work: a module in the matching subpackage of `txpipe/` (`selection/`, `calibration/`,
  `photoz/`, `maps/`, `twopoint/`, `covariance/`, `diagnostics/`, `systematics/`, `ingest/`, ...).
- Add-on science project: `txpipe/extensions/<project>/`.
- Put heavy numerics in plain functions (or an external library) and keep the stage thin.

## 2. Write the class

Start from `template_stage.py` in this skill directory (a verified, runnable stage: chunked
parallel read, MPI reduction, root-only write). Canonical real examples:

- `txpipe/selection/source_selection.py` -> `TXSimpleSelection`: chunked `iterate_hdf`, parallel
  HDF5 output, `allreduce` of a count. Its subclasses show how to specialise by overriding class
  attributes/methods.
- `txpipe/diagnostics/spatial_diagnostics.py` -> `TXFocalPlanePlot`: minimal serial
  (`parallel = False`) stage producing a `PNGFile`.
- `txpipe/maps/auxiliary_maps.py` -> `TXPSFMaps`: a `dask_parallel = True` stage.

Class attributes:

- `name = "TXSomething"` — identical to the class name; core stages start with `TX`. Duplicate
  names raise `DuplicateStageName` at import.
- A docstring: first line appears in the stage listing, the rest on the stage's doc page.
- `inputs` / `outputs`: lists of `(tag, FileType)`. Reuse existing tags where the file already
  exists in the pipeline (`grep -rn '"the_tag"' txpipe examples`). Types are in
  `txpipe/data_types.py` (`ShearCatalog`, `TomographyCatalog`, `CatalogSelection`, `BinAssignments`,
  `MapsFile`, `SACCFile`, `QPNOfZFile`, ...) or re-exported from `ceci.file_types` (`HDFFile`,
  `PNGFile`, `YamlFile`, `TextFile`, `FitsFile`, `Directory`, `ParquetFile`, ...). Never use an
  input tag called `config` (reserved), and never define a class attribute called `config`.
- `config_options`: `{"opt": StageParameter(type, default, msg="...")}` from `ceci.config`;
  required options use `StageParameter(int, required=True, msg=...)` (a `None` default is also
  required). Values come from command line > config YAML stage section > `global:` > default, and
  are read as `self.config["opt"]`. `chunk_rows` is conventionally set in `global:`.
- Optional: `parallel = False` (serial only), `dask_parallel = True` (dask instead of MPI).
  Default is MPI-capable (`parallel = True`).

## 3. Write an MPI-safe `run()`

Stages may run under `mpirun -n N ... --mpi`; never assume one process. Available on every stage:
`self.rank`, `self.size`, `self.comm` (`None` when serial — always guard `if self.comm is not None`).

Reading:
- `self.open_input(tag)` returns the raw handle (e.g. `h5py.File`); `wrapper=True` returns the
  `data_types` object (e.g. a `ShearCatalog` subclass with `get_primary_catalog_group()`), raw
  file at `.file`. Use `self.get_input(tag)` only when a library needs a path.
- `self.iterate_hdf(tag, group, cols, chunk_rows)` yields `(start, end, data_dict)`; with the default
  `parallel=True` each rank gets a different round-robin share of chunks.
- `self.combined_iterators(chunk_rows, tag1, group1, cols1, tag2, group2, cols2, ...)` reads
  matching rows from several files/groups at once (e.g. catalog + `shear_tomography_catalog`).
- Other helpers (ceci): `self.split_tasks_by_rank(tasks)`, `self.map_tasks_by_rank(fn, inputs)`,
  `self.data_ranges_by_rank(n, chunk_rows)`, `self.iterate_fits(...)`.

Combining results (collective ops — every rank must call them, so never put them after an early
`return` or inside a rank-dependent branch):
- scalars: `self.comm.allreduce(x)`; arrays: `in_place_reduce(arr, self.comm)` or
  `mpi_reduce_large(...)` from `txpipe/utils/mpi_utils.py` (`in_place_reduce` is a no-op for serial).
  The `parallel_statistics` package (`ParallelMeanVariance`, `ParallelMean`) is also used.

Writing — choose one:
- Small result: reduce to rank 0, then `if self.rank != 0: return` and have rank 0 alone call
  `self.open_output(tag)` (pattern in `template_stage.py`; also `finalize_mappers` in
  `txpipe/maps/noise_maps.py`).
- Catalog-sized result: `self.open_output(tag, parallel=True)` on *all* ranks (HDF5 via mpio). Then
  `create_group`/`create_dataset`/`attrs` are collective: every rank makes the same calls with the
  same shapes and values; each rank writes only its own `[start:end]` slices (`TXSimpleSelection.run`).
- `open_output` returns the raw `h5py.File` by default, `wrapper=True` for the data-type object.
  Provenance is written either way. Outputs go to `inprogress_<name>` and are renamed by
  `finalize()`, which ceci calls after `run()`.

Use `self.time_stamp(tag)` / `self.memory_report(tag)` for progress logging, and print with the
rank (`print(f"Rank {self.rank} ...")`). For dask instead of MPI, see `TXPSFMaps` and the other
`dask_parallel = True` stages in `txpipe/maps/`, and `txpipe/utils/debuggable_dask.py` (`import_dask`; `TX_DASK_DEBUG` env var).

## 4. Register it

ceci registers every complete `PipelineStage` subclass automatically when its *module is imported*
(`__init_subclass__`). So the module just has to be imported, directly or indirectly, from
`txpipe/__init__.py`; the class itself need not be named there:
- New stage in an existing module that is already imported: nothing to do.
- New module in a subpackage: import something from it in that subpackage's `__init__.py`
  (e.g. `txpipe/maps/__init__.py`), which `txpipe/__init__.py` already imports. Adding the class
  name to `txpipe/__init__.py` too is fine, but not required.
- Extensions (`txpipe/extensions/`) are *not* imported by `txpipe/__init__.py`. Import the module
  from `txpipe/extensions/__init__.py` (or its project subpackage) and list it under `modules:` in
  the pipeline YAML (e.g. `txpipe.extensions`). `python -m txpipe` also imports `txpipe.extensions`
  (see `txpipe/__main__.py`).

Check: `python -m txpipe TXSomething --help` lists its inputs, outputs, and options.

## 5. Unit test in `txpipe/test/`

Add `txpipe/test/test_<topic>.py` (run with `pytest txpipe/test/test_<topic>.py`). Pattern from
`txpipe/test/test_cuts.py::test_simple_cuts`: in a `TemporaryDirectory`, write a minimal config
(`global: {}`) and small input files with `h5py`, then

```python
stage = TXSomething({"shear_catalog": path_in, "my_output": path_out, "config": config_path, "opt": 3})
stage.run()
stage.finalize()   # moves inprogress_ outputs to their final names
```

and assert on the output contents. Prefer synthetic inputs; tests that read
`data/example/inputs/...` need the example tarball (CI downloads it). Test pure functions
separately (`test_combine.py` shows a tiny in-test stage). For MPI logic, `mockmpi.mock_mpiexec(n,
fn)` runs `fn(comm)` with a fake communicator (see `txpipe/test/test_cal.py`).

## 6. Add to an example pipeline

1. Add `- name: TXSomething` to the `stages:` list of an example such as
   `examples/test/metadetect/pipeline.yml` (add `nprocess: 2` to exercise MPI, `classname:` to
   reuse a class under a second name, `aliases:` to remap tags to/from other stages). Each input
   must be either an output of an earlier stage or listed under the pipeline's `inputs:`.
2. Add a `TXSomething:` section with non-default options to the matching `config.yml`.
3. Check wiring without running: `ceci --dry-run examples/test/metadetect/pipeline.yml`. It prints
   one command per stage (`python3 -m txpipe TXSomething --tag=path ... --config=...`, prefixed with
   `mpirun -n N` and suffixed `--mpi` when `nprocess > 1`), and fails with "needed by the pipeline but not generated by any stage" if an input tag is unresolved.
4. Consider whether CI (`.github/workflows/ci.yml`) pipelines should include it.

## 7. Run it in isolation

With the example data (`curl -O https://portal.nersc.gov/cfs/lsst/txpipe/data/example.tar.gz`) and
upstream outputs on disk (run the pipeline once: `ceci examples/test/metadetect/pipeline.yml`), copy
the stage's line from the `--dry-run` output and run it directly, or by hand:

```bash
python -m txpipe TXSomething --shear_catalog=... --my_output=... --config=examples/test/metadetect/config.yml
mpirun -n 2 python -m txpipe TXSomething ... --mpi     # check the parallel result matches serial
```

Logs from pipeline runs are in `data/test/metadetect/logs_metadetect/TXSomething.out`.
Finish with a full regression run: `ceci examples/test/metadetect/pipeline.yml resume=restart`.

## 8. Docs

- Add the stage name to a section in `docs/make-stages.py`, then run `cd docs && python make-stages.py`
  (it warns about stages not in any section).
- New output tag/file format: describe it in `docs/src/files.rst` / `docs/src/file_details/`
  as appropriate; bigger features may merit their own page in `docs/src/` linked from `index.rst`.
