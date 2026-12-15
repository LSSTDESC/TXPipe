"""
Tests for bin/delete_downstream.py, which prints rm commands for the outputs
of a pipeline stage and everything downstream of it.

The script is run as a subprocess on a small pipeline file written to a
temporary directory. Nothing in it is actually run, so the input files
do not need to exist.
"""
import os
import subprocess
import sys

import pytest
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRIPT = os.path.join(REPO_ROOT, "bin", "delete_downstream.py")


def make_pipeline(tmp_path):
    """
    Write a small pipeline: a chain of shear stages ending in a renamed,
    aliased map stage, plus a renamed stage that nothing else depends on.
    """
    output_dir = tmp_path / "outputs"
    config_file = tmp_path / "config.yml"
    config_file.write_text(
        "global: {}\nTXComputeShearCalibrationMetadetect:\n    delta_gamma: 0.02\n"
    )

    pipeline = {
        "modules": "txpipe",
        "launcher": {"name": "mini", "interactive": True},
        "site": {"name": "local", "max_threads": 1},
        "inputs": {
            "shear_catalog": str(tmp_path / "shear_catalog.hdf5"),
            "shear_bin_assignments": str(tmp_path / "shear_bin_assignments.hdf5"),
            "fiducial_cosmology": str(tmp_path / "fiducial_cosmology.yml"),
            "photoz_stack": str(tmp_path / "photoz_stack.hdf5"),
        },
        "stages": [
            {"name": "TXMetaDetectSelection"},
            {"name": "TXComputeShearCalibrationMetadetect"},
            {"name": "TXShearCalibration"},
            {
                "name": "MakeSourceMaps",
                "classname": "TXSourceMaps",
                "aliases": {"source_maps": "my_source_maps"},
            },
            {"name": "PlotNZ", "classname": "TXPhotozPlot"},
        ],
        "config": str(config_file),
        "output_dir": str(output_dir),
        "log_dir": str(tmp_path / "logs"),
        "pipeline_log": str(tmp_path / "log.txt"),
        "resume": True,
    }
    pipeline_file = tmp_path / "pipeline.yml"
    pipeline_file.write_text(yaml.safe_dump(pipeline))
    return pipeline_file, output_dir


def run_script(*args):
    # The script expects to be run from the repo root, so that txpipe
    # can be imported.
    return subprocess.run(
        [sys.executable, SCRIPT, *map(str, args)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def removed_files(stdout):
    lines = stdout.strip().splitlines()
    # stdout should contain only comments and rm commands, so that it can be
    # piped to a shell; ceci's own messages should go to stderr.
    for line in lines:
        assert line.startswith("#") or line.startswith("rm -f "), line
    return {
        os.path.basename(line[len("rm -f ") :])
        for line in lines
        if line.startswith("rm -f ")
    }


def test_downstream_chain(tmp_path):
    pipeline_file, _ = make_pipeline(tmp_path)
    result = run_script(pipeline_file, "TXComputeShearCalibrationMetadetect")
    assert result.returncode == 0, result.stderr

    # The chosen stage's own output, and those of the stages downstream of it,
    # including the renamed stage's aliased output.
    assert removed_files(result.stdout) == {
        "shear_tomography_catalog.hdf5",
        "binned_shear_catalog.hdf5",
        "my_source_maps.hdf5",
    }
    assert (
        "TXComputeShearCalibrationMetadetect TXShearCalibration MakeSourceMaps"
        in result.stdout
    )


def test_last_stage_in_chain(tmp_path):
    pipeline_file, _ = make_pipeline(tmp_path)
    result = run_script(pipeline_file, "MakeSourceMaps")
    assert result.returncode == 0, result.stderr
    assert removed_files(result.stdout) == {"my_source_maps.hdf5"}


def test_renamed_independent_stage(tmp_path):
    pipeline_file, _ = make_pipeline(tmp_path)
    result = run_script(pipeline_file, "PlotNZ")
    assert result.returncode == 0, result.stderr
    assert removed_files(result.stdout) == {"nz_plot.png"}


def test_existing_only(tmp_path):
    pipeline_file, output_dir = make_pipeline(tmp_path)
    output_dir.mkdir()
    (output_dir / "binned_shear_catalog.hdf5").write_text("")

    result = run_script(pipeline_file, "TXComputeShearCalibrationMetadetect", "--existing")
    assert result.returncode == 0, result.stderr
    assert removed_files(result.stdout) == {"binned_shear_catalog.hdf5"}


def test_unknown_stage(tmp_path):
    pipeline_file, _ = make_pipeline(tmp_path)
    result = run_script(pipeline_file, "NotAStage")
    assert result.returncode != 0
    assert result.stdout == ""
    assert "No stage called NotAStage" in result.stderr
    assert "TXShearCalibration" in result.stderr
