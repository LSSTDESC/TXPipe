"""
Print the commands to delete every output of a pipeline stage and of all the
stages downstream of it.

If one stage was wrong and you need to re-run everything it affected, run the
printed commands and then re-run the pipeline with resume=True: ceci will then
re-run exactly the stages whose outputs are missing. This script only prints
the commands; it never deletes anything itself, so review them first.

(Alternatively, `ceci <pipeline.yml> from=<StageName> resume=restart` re-runs
the same set of stages without deleting anything.)

Usage, from the repo root with the conda environment active:

    python bin/delete_downstream.py <pipeline.yml> <StageName> [--existing]

StageName is the stage's name as given in the pipeline file's stages: list
(for a stage with a classname: entry this is its instance name).
"""
import argparse
import contextlib
import os
import sys

sys.path.insert(0, os.getcwd())

import ceci
from ceci.pipeline.pipeline import prepare_for_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Print rm commands for the outputs of a stage and everything downstream of it."
    )
    parser.add_argument("pipeline_file", help="Pipeline YAML file")
    parser.add_argument("stage", help="Stage name, as in the pipeline's stages: list")
    parser.add_argument(
        "--existing", action="store_true", help="Only list files that currently exist"
    )
    args = parser.parse_args()

    # ceci prints progress messages while building the pipeline; send them
    # to stderr so that stdout contains only the commands.
    with contextlib.redirect_stdout(sys.stderr):
        full_config = ceci.Pipeline.build_config(args.pipeline_file, [], dry_run=True)
        stage_names = [s["name"] for s in full_config["stages"]]
        if args.stage not in stage_names:
            sys.exit(
                f"No stage called {args.stage} in {args.pipeline_file}. "
                f"Stages are: {' '.join(stage_names)}"
            )

        # ceci's "from" option trims the pipeline to this stage and everything
        # that depends on it, following aliases and renamed stages.
        pipe_config = ceci.Pipeline.build_config(
            args.pipeline_file, [f"from={args.stage}", "resume=restart"], dry_run=True
        )
        with prepare_for_pipeline(pipe_config):
            pipeline = ceci.Pipeline.create(pipe_config)

    stages = pipeline.stages

    output_dir = pipe_config.get("output_dir", ".")
    print(f"# {len(stages)} stage(s) at or downstream of {args.stage}:")
    print("#   " + " ".join(stage.instance_name for stage in stages))
    for stage in stages:
        for path in stage.find_outputs(output_dir).values():
            if args.existing and not os.path.exists(path):
                continue
            print(f"rm -f {path}")


if __name__ == "__main__":
    main()
