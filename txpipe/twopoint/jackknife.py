from ..base_stage import PipelineStage
from ..data_types import RandomsCatalog, ShearCatalog, MapsFile, PNGFile, TextFile
from ceci.config import StageParameter
import numpy as np


class TXJackknifeCenters(PipelineStage):
    """
    Generate jack-knife centers from random catalogs.

    This uses TreeCorr but cuts down the amount of data by taking
    only every n'th point.
    """

    name = "TXJackknifeCenters"
    parallel = False

    inputs = [
        ("random_cats", RandomsCatalog),
    ]
    outputs = [
        ("patch_centers", TextFile),
        ("jk", PNGFile),
    ]
    config_options = {
        "npatch": StageParameter(int, 10, msg="Number of jackknife patches to create"),
        "every_nth": StageParameter(int, 100, msg="Use every nth point from the random catalog to reduce data size"),
    }

    def plot(self, ra, dec, patch):
        """
        Plot the jackknife regions.
        """
        import matplotlib

        matplotlib.rcParams["xtick.direction"] = "in"
        matplotlib.rcParams["ytick.direction"] = "in"
        import matplotlib.pyplot as plt

        jk_plot = self.open_output("jk", wrapper=True, figsize=(6.0, 4.5))
        # Choose colormap
        rng = np.random.default_rng(12345)
        cm = matplotlib.colors.ListedColormap(rng.random(size=(256, 3)))
        sc = plt.scatter(ra, dec, c=patch, cmap=cm, s=1, vmin=0)
        plt.xlabel("RA")
        plt.ylabel("DEC")
        plt.tight_layout()
        jk_plot.close()

    def generate_catalog(self):
        import treecorr

        input_filename = self.get_input("random_cats")

        # Build config info
        npatch = self.config["npatch"]
        every_nth = self.config["every_nth"]
        config = {
            "ext": "randoms",
            "ra_col": "ra",
            "dec_col": "dec",
            "ra_units": "degree",
            "dec_units": "degree",
            "every_nth": every_nth,
            "npatch": npatch,
        }

        # Create the catalog
        cat = treecorr.Catalog(input_filename, config)
        return cat

    def run(self):
        import treecorr
        import matplotlib

        matplotlib.use("agg")

        cat = self.generate_catalog()

        #  Generate and write the output patch centres
        output_filename = self.get_output("patch_centers")
        npatch = self.config["npatch"]
        print(f"generating {npatch} centers")
        cat.write_patch_centers(output_filename)

        # Should have loaded at this point
        self.plot(np.degrees(cat.ra), np.degrees(cat.dec), cat.patch)


class TXJackknifeCentersSource(TXJackknifeCenters):
    """
    Generate jack-knife centers from a shear catalog.
    """

    name = "TXJackknifeCentersSource"
    parallel = False

    inputs = [
        ("shear_catalog", ShearCatalog),
    ]

    def generate_catalog(self):
        import treecorr

        input_filename = self.get_input("shear_catalog")

        with self.open_input("shear_catalog", wrapper=True) as f:
            group = f.get_primary_catalog_group()

        # Build config info
        npatch = self.config["npatch"]
        every_nth = self.config["every_nth"]
        config = {
            "ext": group,
            "ra_col": "ra",
            "dec_col": "dec",
            "ra_units": "degree",
            "dec_units": "degree",
            "every_nth": every_nth,
            "npatch": npatch,
            "file_type": "HDF5",
        }

        # Create the catalog
        cat = treecorr.Catalog(input_filename, config)
        return cat


class TXJackknifeCentersMask(TXJackknifeCenters):
    """
    Generate jack-knife centers from uniform randoms drawn within a mask.

    This uses healsparse to generate uniform random points inside the
    valid pixels of the mask, at a fixed density, and then TreeCorr's
    k-means to split them into patches. Any pixel present in the mask
    is treated as fully valid; fractional coverage is not used.
    """

    name = "TXJackknifeCentersMask"
    parallel = False

    inputs = [
        ("mask", MapsFile),
    ]

    config_options = {
        "npatch": StageParameter(int, 10, msg="Number of jackknife patches to create"),
        "density": StageParameter(float, 1.0, msg="Density of random points to generate, per square arcminute"),
        "seed": StageParameter(int, 12345, msg="Random seed for generating the random points"),
    }

    def generate_catalog(self):
        import treecorr
        import healsparse as hsp

        with self.open_input("mask", wrapper=True) as f:
            mask = f.read_mask(returnbool=True)

        # Work out how many points we need for the requested density
        area_arcmin2 = mask.get_valid_area(degrees=True) * 3600.0
        n_random = int(np.round(area_arcmin2 * self.config["density"]))
        print(f"Generating {n_random:,} random points over {area_arcmin2 / 3600.0:.2f} deg^2")

        rng = np.random.default_rng(self.config["seed"])
        ra, dec = hsp.make_uniform_randoms(mask, n_random, rng=rng)

        cat = treecorr.Catalog(
            ra=ra,
            dec=dec,
            ra_units="degree",
            dec_units="degree",
            npatch=self.config["npatch"],
        )
        return cat
