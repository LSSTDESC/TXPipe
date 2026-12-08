"""
Print `rm -f` commands for every output of a stage AND everything downstream
of it in a ceci pipeline. Prints only - it never deletes anything.

Replacement for bin/delete_downstream.py, which fails under ceci >= 2.x
(`ceci.main.prepare_for_pipeline` moved) and, even when it ran, omitted the
target stage's own outputs (it seeded the set with a stale loop variable).

This uses ceci's own `from=` graph trimming, so it handles aliases and
instance names (e.g. TXPhotozPlotSource, classname TXPhotozPlot).

Usage (from the repo root, with ./conda active):
    python .agents/skills/txpipe-debug-stage/downstream_outputs.py <pipeline.yml> <StageInstanceName> [--existing]

--existing : only print files that currently exist on disk
"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())

import ceci
from ceci.pipeline.pipeline import prepare_for_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pipeline_file")
    parser.add_argument("stage", help="Stage instance name, as in the pipeline's stages: list")
    parser.add_argument("--existing", action="store_true", help="Only list files that exist")
    args = parser.parse_args()

    pipe_config = ceci.Pipeline.build_config(
        args.pipeline_file, [f"from={args.stage}", "resume=restart"], dry_run=True
    )
    with prepare_for_pipeline(pipe_config):
        pipeline = ceci.Pipeline.create(pipe_config)

    output_dir = pipe_config.get("output_dir", ".")
    stages = pipeline.stages
    print(f"# {len(stages)} stage(s) at or downstream of {args.stage}:")
    print("#   " + " ".join(s.instance_name for s in stages))
    for stage in stages:
        for path in stage.find_outputs(output_dir).values():
            if args.existing and not os.path.exists(path):
                continue
            print(f"rm -f {path}")


if __name__ == "__main__":
    main()
