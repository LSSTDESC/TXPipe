---
name: txpipe-regression
description: Run only the TXPipe example regression pipelines affected by the current change, instead of all of CI. Use after changing TXPipe stage code (anything under txpipe/, examples/test/, or the bin/ prep scripts) when you want to check the change end-to-end before pushing, or when asked to "run the regression tests", "check the pipelines still work", or "run the affected pipelines".
---

# TXPipe targeted regression tests

`bin/run_regression_tests.sh` runs the example pipelines exactly as CI does. Running all of them is
slow, so this skill works out which ones the current change can affect and runs only those.

## 1. Activate the environment

Each shell is fresh, so prefix commands with the activation (from the repo root):

```bash
conda activate ./conda   # or: source ./conda/bin/activate
which python             # must resolve inside ./conda
```

If `./conda` is missing, stop and ask the user to run `./bin/install.sh`. Do not create it yourself.

## 2. Make sure the example data is there

The pipelines read from `data/example/` (and, for the `cmb` pipeline, `data/cmb/`). If those are
missing, download and extract them from the repo root (see README.md / AGENTS.md):

```bash
curl -O https://portal.nersc.gov/cfs/lsst/txpipe/data/example.tar.gz
tar -zxvf example.tar.gz
# only needed for the cmb pipeline:
curl -O https://portal.nersc.gov/cfs/lsst/txpipe/data/example-cmb-lensing.tar.gz
tar -zxvf example-cmb-lensing.tar.gz
```

CI pins a particular data version (`EXAMPLE_DATA_FILE_VERSION` in `.github/workflows/ci.yml`). If
the pipelines fail because input columns or files are missing, the local data may be out of date.

## 3. Work out which pipelines are affected

```bash
python .agents/skills/txpipe-regression/affected_pipelines.py
```

By default this compares the merge-base with `master` against the working tree, including untracked
files. Other forms:

```bash
python .agents/skills/txpipe-regression/affected_pipelines.py HEAD~3          # since HEAD~3, incl. working tree
python .agents/skills/txpipe-regression/affected_pipelines.py HEAD~3..HEAD    # committed changes in a range only
python .agents/skills/txpipe-regression/affected_pipelines.py --files txpipe/maps/convergence.py  # what-if
python .agents/skills/txpipe-regression/affected_pipelines.py -v              # also list affected modules
```

The reasoning goes to stderr. The last line on stdout lists the pipeline names, separated by spaces.
How it decides:

- **Core files** (`txpipe/base_stage.py`, `txpipe/data_types.py`, `txpipe/__init__.py`,
  `txpipe/metadata.py`, `txpipe/utils/`, `bin/environment*`, `bin/install.sh`, the regression
  script itself) select **every** pipeline.
- For any other changed module under `txpipe/`, it follows the static import graph to find every
  module that imports it, directly or indirectly. Classes defined in those modules are candidate
  stages. A pipeline is selected if any stage in its YAML matches one of them, using `classname:`
  if the entry has one and `name:` otherwise.
- A change to a pipeline's `examples/test/<x>/` directory, its config file, or a `bin/` script used
  in its prep step selects that pipeline.
- `txpipe/test/` and `txpipe/ui/` are ignored. They only need `pytest`.

The selection may include more than it needs to, but it can still miss things: dynamic imports,
external packages such as RAIL or ceci, and changes to the example data are not detected. If you
are unsure, add pipelines by hand. To see all names, run `bin/run_regression_tests.sh --list`.

**If the output is empty, do not run `bin/run_regression_tests.sh` with no arguments, because that
runs every pipeline.** Report that no regression pipelines are affected, then run the unit tests.

## 4. Run them

While iterating, run without `--restart`. ceci resumes and only re-runs stages whose outputs are
missing. Delete the relevant outputs first if you need a changed stage to re-run:

```bash
bin/run_regression_tests.sh metadetect lensfit        # names from step 3
```

As the final check before declaring the change done, force a full re-run:

```bash
bin/run_regression_tests.sh --restart metadetect lensfit
```

These runs are slow, often several minutes per pipeline. Run them in the background and wait for
them to finish. Do not poll them in a tight loop. The script ends with a Passed/Failed summary and
exits non-zero if any pipeline failed. A pipeline passes only if ceci succeeds **and** the expected
output file exists.

Notes:
- `metadetect_different_lengths` reuses the `metadetect` pipeline and its output directory, and
  always restarts, so it overwrites the `metadetect` outputs.
- `scalar_metadetect` and `metadetect_different_lengths` run a `bin/*.py` prep script first.
- `metadetect_source_only` runs with `TX_DASK_DEBUG=1`. The script sets this for you.

## 5. On failure

The script prints the tail of every log in the failing pipeline's log directory. Find the stage
that failed and read its full log:

| pipeline | log directory |
|---|---|
| most (`<name>`) | `data/test/<name>/logs_<name>/<StageName>.out` |
| `cmb` | `data/test/cmb/logs_quaia/` |
| `metadetect_different_lengths` | `data/test/metadetect/logs_metadetect/` |

To reproduce and fix a single failing stage without re-running the whole pipeline, use the
`txpipe-debug-stage` skill if it is available. If it is not, run
`ceci --dry-run <pipeline.yml>` to print each stage's command line, then run the line for the
failing stage directly.

## 6. Unit tests

Also run the unit tests. They are fast and are not covered by the pipelines:

```bash
pytest txpipe                         # full suite
pytest txpipe/test/test_misc.py       # one module while iterating
```

## Authority

`.github/workflows/ci.yml` is the authority on which pipelines CI actually runs (the `Pipelines`
matrix and `CMB_Lensing_Pipeline` job) and how they are run. CI also builds DP2 flow charts with
`ceci --flow-chart` and runs the Welcome notebook, which this skill does not cover. If CI and
`bin/run_regression_tests.sh` disagree, trust CI and tell the user.
