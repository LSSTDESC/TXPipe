"""
Template for a new TXPipe stage. Copy into the right subpackage of txpipe/
(e.g. txpipe/diagnostics/my_stage.py), rename, and replace the science.

Pattern shown: every MPI rank reads different chunks of a catalog, accumulates
a partial result, the partial results are summed onto rank 0, and only rank 0
writes the (small) output file.
"""
import numpy as np
from ceci.config import StageParameter
from ..base_stage import PipelineStage
from ..data_types import ShearCatalog, HDFFile
from ..utils.mpi_utils import in_place_reduce


class TXColumnHistogram(PipelineStage):
    """
    Histogram one column of the shear catalog (first docstring line is shown in the stage listing)

    The rest of the docstring appears on the stage's documentation page; say what
    the stage does, what it reads, and any important choices.
    """

    name = "TXColumnHistogram"  # must match the class name; core stages start with TX
    # parallel = False          # uncomment if the stage cannot run under MPI
    # dask_parallel = True      # use dask instead of MPI (see TXPSFMaps for an example)

    inputs = [
        ("shear_catalog", ShearCatalog),
    ]

    outputs = [
        ("column_histogram", HDFFile),
    ]

    config_options = {
        "column": StageParameter(str, "s2n", msg="Column of the primary shear group to histogram"),
        "nbin": StageParameter(int, 50, msg="Number of histogram bins"),
        "vmin": StageParameter(float, 0.0, msg="Lower edge of the histogram"),
        "vmax": StageParameter(float, 100.0, msg="Upper edge of the histogram"),
        "chunk_rows": StageParameter(int, 100_000, msg="Number of rows to read at once"),
    }

    def run(self):
        column = self.config["column"]
        edges = np.linspace(self.config["vmin"], self.config["vmax"], self.config["nbin"] + 1)

        # Ask the file wrapper which group holds the main catalog, since this
        # differs between shear catalog types (e.g. "shear" vs "shear/ns").
        with self.open_input("shear_catalog", wrapper=True) as f:
            group = f.get_primary_catalog_group()

        # Each rank gets a different subset of the chunks (parallel=True is the default)
        counts = np.zeros(len(edges) - 1)
        it = self.iterate_hdf("shear_catalog", group, [column, "weight"], self.config["chunk_rows"])
        for start, end, data in it:
            print(f"Rank {self.rank} processing rows {start:,} - {end:,}")
            counts += np.histogram(data[column], bins=edges, weights=data["weight"])[0]

        # Collective operation: every rank must reach this line.
        # It does nothing if self.comm is None (serial run).
        in_place_reduce(counts, self.comm)

        # Only the root has the complete result, so only it writes
        if self.rank != 0:
            return

        with self.open_output("column_histogram") as f:
            g = f.create_group("histogram")
            g.attrs["column"] = column
            g.create_dataset("edges", data=edges)
            g.create_dataset("counts", data=counts)
