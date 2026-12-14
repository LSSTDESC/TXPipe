from ceci.config import StageParameter
from ..base_stage import PipelineStage
from ..data_types import Directory, ShearCatalog, HDFFile, PNGFile, TomographyCatalog, RandomsCatalog, YamlFile, TextFile, BinnedCatalog
import numpy as np
import sys
import os
from ..utils import read_shear_catalog_type
from ..plotting import manual_step_histogram
from ..calibration.calibration_utils import Calibrator


STAR_PSF_USED = 0
STAR_PSF_RESERVED = 1
STAR_TYPES = [STAR_PSF_USED, STAR_PSF_RESERVED]
STAR_TYPE_NAMES = ["PSF-used", "PSF-reserved"]
STAR_COLORS = ["blue", "orange", "green"]


def choose_star_groups(stage):
    """
    Work out which HDF5 groups to read star data from, and whether
    the shape columns are called e1/e2 or g1/g2.

    Older star catalogs have a single "stars" group; newer ones have
    one sub-group per band, "stars/{band}", which are selected with
    the stage's "bands" option.

    Returns
    -------
    groups: list of str
        HDF5 group names to read from
    labels: list of str
        Band names for each group, or [""] if there are no bands
    shape_name: str
        "e" or "g", the prefix for the shape columns
    """
    bands = list(stage.config["bands"])
    if bands:
        groups = [f"stars/{b}" for b in bands]
        labels = bands
    else:
        # This is the default, and suited to older data files.
        # For DP2 we should specify bands.
        groups = ["stars"]
        labels = [""]

    with stage.open_input("star_catalog") as f:
        g = f[groups[0]]
        if "measured_g1" in g:
            shape_name = "g"
        elif "measured_e1" in g:
            shape_name = "e"
        else:
            raise ValueError(f"Could not find measured_g1 or measured_e1 in star catalog group {groups[0]}")

    return groups, labels, shape_name


def band_subgroup(parent, label):
    """
    Get the HDF5 group to save results for one band in. If there are no
    bands (label is "") then we use the parent group, as in older files.
    """
    return parent.create_group(label) if label else parent


def band_title(label, title):
    return f"{label} {title}".strip()


class TXPSFDiagnostics(PipelineStage):
    """
    Make histograms of PSF values

    This makes histograms of e1 and e2 residuals, and of the fractional
    PSF size excess.
    """

    name = "TXPSFDiagnostics"

    inputs = [("star_catalog", HDFFile)]
    outputs = [
        ("g1_psf_residual_hist", PNGFile),
        ("g2_psf_residual_hist", PNGFile),
        ("T_frac_psf_residual_hist", PNGFile),
        ("star_psf_stats", YamlFile),
    ]
    config_options = {
        "bands": StageParameter(
            list,
            default=[],
            msg="Bands to analyze, each read from a stars/{band} group. Empty means a single stars group.",
        ),
        "chunk_rows": StageParameter(int, default=100_000, msg="Number of rows to read at once."),
    }

    def run(self):
        # PSF tests
        import matplotlib

        matplotlib.use("agg")

        groups, labels, shape_name = choose_star_groups(self)

        # Make plotters - in each case we supply the function to make
        # the thing we want to histogram, the name, label, and range.
        # The data passed to the functions always uses g1/g2 names, whatever
        # the names in the input file
        edges = np.linspace(-0.1, 0.1, 51)
        plotters = [
            PSFHistogramPlotter(
                lambda d: (d["measured_g1"] - d["model_g1"]),
                "g1_psf_residual",
                f"${shape_name}_{{1}}-{shape_name}_{{1,psf}}$",
                edges,
                labels,
            ),
            PSFHistogramPlotter(
                lambda d: (d["measured_g2"] - d["model_g2"]),
                "g2_psf_residual",
                f"${shape_name}_{{2}}-{shape_name}_{{2,psf}}$",
                edges,
                labels,
            ),
            PSFHistogramPlotter(
                lambda d: (d["measured_T"] - d["model_T"]) / d["model_T"],
                "T_frac_psf_residual",
                "$(T-T_{psf})/T_{psf}$",
                edges,
                labels,
            ),
        ]

        # Columns to read, in the input file's naming scheme
        chunk_rows = self.config["chunk_rows"]
        star_cols = [
            f"measured_{shape_name}1",
            f"model_{shape_name}1",
            f"measured_{shape_name}2",
            f"model_{shape_name}2",
            "measured_T",
            "model_T",
            "calib_psf_used",
            "calib_psf_reserved",
        ]

        # Loop through each band in turn, and through the chunks of data
        # within it. iterate_hdf splits the chunks among the processes;
        # the plotters combine them again at the end.
        for i, group in enumerate(groups):
            for start, end, data in self.iterate_hdf("star_catalog", group, star_cols, chunk_rows):
                print(f"Rank {self.rank} read {group} data {start:,} - {end:,}")
                # Standardize on g1/g2 names for the plotter functions
                for c in ["measured", "model"]:
                    for j in [1, 2]:
                        data[f"{c}_g{j}"] = data[f"{c}_{shape_name}{j}"]
                data["star_type"] = load_star_type(data)
                for plotter in plotters:
                    plotter.add_data(i, data)

        # Collect the results from all the processes. This must be
        # called on every process, but only the root gets the results
        # and makes the plots.
        results = {}
        for plotter in plotters:
            plotter.collect(self.comm)
            if self.rank == 0:
                plotter.plot(self)
                results.update(plotter.summary())

        # save all counts, means, and sigmas to yaml file
        if self.rank == 0:
            with self.open_output("star_psf_stats", wrapper=True) as f:
                f.write(results)


class PSFHistogramPlotter:
    """
    Accumulate histograms and mean/variance statistics of a quantity derived
    from the star catalog, split by band and star type, then plot them.
    """

    def __init__(self, function, output_name, xlabel, edges, labels):
        from parallel_statistics import ParallelHistogram, ParallelMeanVariance

        self.function = function
        self.output_name = output_name
        self.xlabel = xlabel
        self.edges = edges
        self.labels = labels
        nband = len(labels)
        self.counters = [{s: ParallelHistogram(edges) for s in STAR_TYPES} for _ in range(nband)]
        self.stats = [ParallelMeanVariance(len(STAR_TYPES)) for _ in range(nband)]

    def add_data(self, band_index, data):
        # Get the specific quantity to plot from the full data set
        value = self.function(data)
        counters = self.counters[band_index]
        stats = self.stats[band_index]

        for s in STAR_TYPES:
            d = value[data["star_type"] == s]
            # There are some NaNs in here which are presumably
            # not propagated to PSF estimation anyway
            d = d[np.isfinite(d)]
            counters[s].add_data(d)
            stats.add_data(s, d)

    def collect(self, comm):
        # Sum up results from all processes. Only the root process
        # gets the complete results.
        self.counts = [{s: counters[s].collect(comm) for s in STAR_TYPES} for counters in self.counters]
        self.collected_stats = [stats.collect(comm) for stats in self.stats]

    def plot(self, stage):
        nband = len(self.labels)
        nrow = len(STAR_TYPES)
        fig = stage.open_output(self.output_name + "_hist", wrapper=True, figsize=(4 * nband, 4 * nrow))
        axes = fig.file.subplots(nrow, nband, squeeze=False)
        for i, s in enumerate(STAR_TYPES):
            for j, label in enumerate(self.labels):
                ax = axes[i, j]
                manual_step_histogram(self.edges, self.counts[j][s], ax=ax, color=STAR_COLORS[s])
                ax.set_title(f"{label} {STAR_TYPE_NAMES[s]}".strip())
                ax.set_xlabel(self.xlabel)
                ax.set_ylabel(r"$N_{stars}$")
        fig.file.tight_layout()
        fig.close()

    def summary(self):
        results = {}
        for label, (n, mu, sigma2) in zip(self.labels, self.collected_stats):
            prefix = f"{label}_" if label else ""
            for s in STAR_TYPES:
                name = STAR_TYPE_NAMES[s]
                results[f"{prefix}{self.output_name}_{name}_n"] = int(n[s])
                results[f"{prefix}{self.output_name}_{name}_mu"] = float(mu[s])
                results[f"{prefix}{self.output_name}_{name}_std"] = float(sigma2[s] ** 0.5)
        return results


class TXPSFMomentCorr(PipelineStage):
    """
    Compute PSF Moments
    """

    name = "TXPSFMomentCorr"
    parallel = False
    inputs = [("star_catalog", HDFFile)]
    outputs = [
        ("moments", PNGFile),
        ("moments_stats", HDFFile),
    ]

    config_options = {
        "min_sep": StageParameter(float, default=0.5, msg="Minimum separation in arcmin."),
        "max_sep": StageParameter(float, default=250.0, msg="Maximum separation in arcmin."),
        "nbins": StageParameter(int, default=20, msg="Number of bins."),
        "bin_slop": StageParameter(float, default=0.01, msg="Bin slop for treecorr."),
        "sep_units": StageParameter(str, default="arcmin", msg="Separation units."),
        "subtract_mean": StageParameter(bool, default=False, msg="Subtract mean from data."),
        "bands": StageParameter(
            list,
            default=[],
            msg="Bands to analyze, each read from a stars/{band} group. Empty means a single stars group.",
        ),
    }

    def run(self):
        import treecorr
        import h5py
        import matplotlib

        self.config["num_threads"] = int(os.environ.get("OMP_NUM_THREADS", 1))

        matplotlib.use("agg")

        groups, labels, shape_name = choose_star_groups(self)

        # Dictionary of results for each band
        moments_stats = {}
        for group, label in zip(groups, labels):
            print(f"Computing moment correlations for stars in {group}")
            moments_stats[label] = self.compute_band(group, shape_name)

        self.save_stats(moments_stats)
        self.moment_plots(moments_stats)

    def compute_band(self, group, shape_name):
        # Load the star catalog
        ra, dec, e_meas, e_mod, de, moment4_meas, moment4_mod, dmoment4, star_type = self.load_stars(group, shape_name)

        moments_stats = {}
        for t in STAR_TYPES:
            s = np.where(star_type == t)[0]
            moments_stats[0, t] = self.compute_momentcorr(0, s, ra, dec, e_mod, e_mod)
            moments_stats[1, t] = self.compute_momentcorr(1, s, ra, dec, moment4_mod, e_mod)
            moments_stats[2, t] = self.compute_momentcorr(2, s, ra, dec, moment4_mod, moment4_mod)
            moments_stats[3, t] = self.compute_momentcorr(3, s, ra, dec, de, e_mod)
            moments_stats[4, t] = self.compute_momentcorr(4, s, ra, dec, de, moment4_mod)
            moments_stats[5, t] = self.compute_momentcorr(5, s, ra, dec, dmoment4, moment4_mod)
            moments_stats[6, t] = self.compute_momentcorr(6, s, ra, dec, e_mod, dmoment4)
            moments_stats[7, t] = self.compute_momentcorr(7, s, ra, dec, de, de)
            moments_stats[8, t] = self.compute_momentcorr(8, s, ra, dec, de, dmoment4)
            moments_stats[9, t] = self.compute_momentcorr(9, s, ra, dec, dmoment4, dmoment4)
        return moments_stats

    def load_stars(self, group, shape_name):
        with self.open_input("star_catalog") as f:
            g = f[group]
            ra = g["ra"][:]
            dec = g["dec"][:]
            e1meas = g[f"measured_{shape_name}1"][:]
            e2meas = g[f"measured_{shape_name}2"][:]
            e1mod = g[f"model_{shape_name}1"][:]
            e2mod = g[f"model_{shape_name}2"][:]
            e1meas_moment4 = g["measured_moment4_e1"][:]
            e2meas_moment4 = g["measured_moment4_e2"][:]
            e1mod_moment4 = g["model_moment4_e1"][:]
            e2mod_moment4 = g["model_moment4_e2"][:]

            # Note: definition are flipped for this paper
            de1 = e1mod - e1meas
            de2 = e2mod - e2meas
            de1_moment4 = e1mod_moment4 - e1meas_moment4
            de2_moment4 = e2mod_moment4 - e2meas_moment4

            if self.config["subtract_mean"]:
                e_meas = np.array((e1meas - np.mean(e1meas), e2meas - np.mean(e2meas)))
                e_mod = np.array((e1mod - np.mean(e1mod), e2mod - np.mean(e2mod)))
                de = np.array((de1 - np.mean(de1), de2 - np.mean(de2)))
                moment4_meas = np.array(
                    (e1meas_moment4 - np.mean(e1meas_moment4), e2meas_moment4 - np.mean(e2meas_moment4))
                )
                moment4_mod = np.array((e1mod_moment4 - np.mean(e1mod_moment4), e2mod_moment4 - np.mean(e2mod_moment4)))
                dmoment4 = np.array((de1_moment4 - np.mean(de1_moment4), de2_moment4 - np.mean(de2_moment4)))
            else:
                e_meas = np.array((e1meas, e2meas))
                e_mod = np.array((e1mod, e2mod))
                de = np.array((de1, de2))
                moment4_meas = np.array((e1meas_moment4, e2meas_moment4))
                moment4_mod = np.array((e1mod_moment4, e2mod_moment4))
                dmoment4 = np.array((de1_moment4, de2_moment4))

            star_type = load_star_type(g)

        return ra, dec, e_meas, e_mod, de, moment4_meas, moment4_mod, dmoment4, star_type

    def compute_momentcorr(self, i, s, ra, dec, q1, q2):
        # select a subset of the stars
        ra = ra[s]
        dec = dec[s]
        q1 = q1[:, s]
        q2 = q2[:, s]
        n = len(ra)
        print(f"Computing Rowe statistic rho_{i} from {n} objects")
        import treecorr

        corr = treecorr.GGCorrelation(self.config)
        cat1 = treecorr.Catalog(ra=ra, dec=dec, g1=q1[0], g2=q1[1], ra_units="deg", dec_units="deg")
        cat2 = treecorr.Catalog(ra=ra, dec=dec, g1=q2[0], g2=q2[1], ra_units="deg", dec_units="deg")
        corr.process(cat1, cat2)
        return corr.meanr, corr.xip, corr.varxip**0.5

    def moment_plots(self, moments_stats):
        # Plot statistic 0 for each star type (rows) and band (columns)
        labels = list(moments_stats.keys())
        nband = len(labels)
        nrow = len(STAR_TYPES)

        f = self.open_output("moments", wrapper=True, figsize=(10 * nband, 6 * nrow))
        axes = f.file.subplots(nrow, nband, squeeze=False)

        for k, label in enumerate(labels):
            for s in STAR_TYPES:
                ax = axes[s, k]
                for i in [0]:
                    theta, xi, err = moments_stats[label][i, s]
                    ax.errorbar(
                        theta,
                        abs(xi),
                        err,
                        fmt=".",
                        label=rf"$\rho_{i}$",
                        capsize=3,
                    )
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel(r"$\theta$")
                ax.set_ylabel(r"$\xi_+(\theta)$")
                ax.legend()
                ax.set_title(band_title(label, STAR_TYPE_NAMES[s]))
        f.file.tight_layout()
        f.close()

    def save_stats(self, moments_stats):
        f = self.open_output("moments_stats")
        g = f.create_group("moment_statistics")
        for label, band_stats in moments_stats.items():
            b = band_subgroup(g, label)
            for i in range(0, 10):
                for s in STAR_TYPES:
                    theta, xi, err = band_stats[i, s]
                    name = STAR_TYPE_NAMES[s]
                    h = b.create_group(f"moment4_{i}_{name}")
                    h.create_dataset("theta", data=theta)
                    h.create_dataset("xi_plus", data=xi)
                    h.create_dataset("xi_err", data=err)
        f.close()


class TXTauStatistics(PipelineStage):
    """
    Compute and plot PSF Tau statistics where the definition of Tau stats are eq. 20-22
    of Gatti et al 2023.
    """

    name = "TXTauStatistics"
    parallel = False
    inputs = [
        ("binned_shear_catalog", BinnedCatalog),
        ("star_catalog", HDFFile),
        ("rowe_stats", HDFFile),
    ]

    outputs = [
        ("tau0", PNGFile),
        ("tau2", PNGFile),
        ("tau5", PNGFile),
        ("tau_stats", HDFFile),
    ]

    config_options = {
        "min_sep": StageParameter(float, default=0.5, msg="Minimum separation in arcmin."),
        "max_sep": StageParameter(float, default=250.0, msg="Maximum separation in arcmin."),
        "nbins": StageParameter(int, default=20, msg="Number of bins."),
        "bin_slop": StageParameter(float, default=0.01, msg="Bin slop for treecorr."),
        "sep_units": StageParameter(str, default="arcmin", msg="Separation units."),
        "npatch": StageParameter(int, default=150, msg="Number of patches for variance calculation and processing."),
        "psf_size_units": StageParameter(str, default="sigma", msg="Units for PSF size."),
        "subtract_mean": StageParameter(bool, default=False, msg="Subtract mean from data."),
        "dec_cut": StageParameter(bool, default=True, msg="Affects KiDS-1000 only."),
        "cov_method": StageParameter(str, default="bootstrap", msg="Covariance method."),
        "flip_g2": StageParameter(bool, default=False, msg="Flip g2 sign."),
        "tomographic": StageParameter(bool, default=True, msg="Use tomographic bins."),
        "bands": StageParameter(
            list,
            default=[],
            msg="Bands to analyze, each read from a stars/{band} group. Empty means a single stars group.",
        ),
    }

    def run(self):
        import treecorr
        import h5py
        import matplotlib
        import emcee

        matplotlib.use("agg")

        groups, labels, shape_name = choose_star_groups(self)

        # Dictionaries of results for each band. We do the bands one at
        # a time so that only one band's stars are in memory at once.
        tau_stats = {}
        p_bestfits = {}
        for group, label in zip(groups, labels):
            print(f"Computing tau statistics for stars in {group}")
            tau_stats[label], p_bestfits[label] = self.compute_band(group, label, shape_name)

        # Save tau stats in a h5 file
        self.save_tau_stats(tau_stats, p_bestfits)

        # Save tau plots
        self.tau_plots(tau_stats)

    def compute_band(self, group, label, shape_name):
        # Results for each star type
        tau_stats = {}
        p_bestfits = {}

        # Load star properties
        ra, dec, e_psf, e_mod, de_psf, T_f, star_type = self.load_stars(group, shape_name)

        # Skip any star types with no stars in this band.
        # TXRoweStatistics does the same.
        star_types = [s for s in STAR_TYPES if np.any(star_type == s)]

        # Load precomputed Rowe stats
        rowe_stats = {s: self.load_rowe(s, label) for s in star_types}
        for s in star_types:
            tau_stats[s] = {}
            p_bestfits[s] = {}

        # set ranges for mcmc
        ranges = {}
        ranges["alpha"] = [-1000.00, 1000.00]
        ranges["beta"] = [-1000.00, 1000.00]
        ranges["eta"] = [-1000.00, 1000.00]

        for n in self.galaxy_bins():
            # Load galaxies once for all the star types
            gal_ra, gal_dec, gal_g1, gal_g2, gal_weight = self.load_galaxies(n)
            gal_g = np.array((gal_g1, gal_g2))
            for s in star_types:
                print(f"computing tau stats for bin {n} with {STAR_TYPE_NAMES[s]} stars")
                # Joint tau 0-2-5 data vector and cov
                # tau_stats contains [ang, tau0, tau2, tau5, cov]
                tau_stats[s][f"bin_{n}"] = self.compute_all_tau(
                    gal_ra, gal_dec, gal_g, gal_weight, s, ra, dec, e_psf, e_mod, de_psf, T_f, star_type
                )

                # Run simple mcmc to find best-fit values for alpha,beta,eta
                p_bestfits[s][f"bin_{n}"] = self.sample(tau_stats[s][f"bin_{n}"], rowe_stats[s], ranges)

        return tau_stats, p_bestfits

    def galaxy_bins(self):
        if self.config["tomographic"]:
            with self.open_input("binned_shear_catalog") as f:
                return list(range(f["shear"].attrs["nbin_source"])) + ["all"]
        else:
            return ["all"]

    def load_rowe(self, s, label):
        rowe_stats = {}

        with self.open_input("rowe_stats") as f:
            # Rowe stats for each band are in a sub-group,
            # if there are bands.
            g = f["rowe_statistics"]
            if label:
                g = g[label]

            for i in 0, 1, 2, 3, 4, 5:
                name = STAR_TYPE_NAMES[s]
                h = g[f"rowe_{i}_{name}"]
                theta = h["theta"][:]
                xi_plus = h["xi_plus"][:]
                xi_minus = h["xi_minus"][:]
                xip_err = h["xip_err"][:]
                xim_err = h["xim_err"][:]

                rowe_stats[i] = theta, xi_plus, xi_minus, xip_err, xim_err

        return rowe_stats

    def sample(self, tau_stats, rowe_stats, ranges, nwalkers=32, ndim=3):
        """
        Run a simple mcmc chain to detemine the best-fit values for alpha, beta, eta
        """
        import emcee
        import scipy.optimize as optimize

        _, _, _, _, _, _, _, cov = tau_stats
        mask = cov.diagonal() > 0
        cov = cov[mask][:, mask]
        # We debias the covariance with two correction factors from Hartlap et. al 2006 eq. 17 and Dodelson & Schneider 2013 eq. 28
        Njk = self.config["npatch"]
        Ndv = 6 * self.config["nbins"]
        if not Ndv < Njk - 2:
            raise ValueError("Hartlap correction only valid for N data vector elements < N jackknife patches - 2")
        f_H = 1.0 * (Njk - Ndv - 2) / (Njk - 1)
        f_DS = 1 / (1 + (Ndv - ndim) * (Njk - Ndv - 2) / (Njk - Ndv - 1) / (Njk - Ndv - 4))
        cov = cov / f_H / f_DS

        _, tau0p, tau0m, tau2p, tau2m, tau5p, tau5m, _ = tau_stats
        invcov = np.linalg.inv(cov)

        initguess = [0, -1, 1]
        bestpars = optimize.minimize(
            self.chi2, initguess, args=(tau_stats, rowe_stats, invcov, mask), method="Nelder-Mead", tol=1e-6
        )
        initpos = [bestpars.x + 1e-4 * np.random.randn(ndim) for i in range(nwalkers)]

        print("Computing best-fit alpha, beta, eta")
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, self.logProb, args=(tau_stats, rowe_stats, ranges, invcov, mask)
        )
        sampler.run_mcmc(initpos, nsteps=4000, progress=False)
        flat_samples = sampler.get_chain(discard=2000, flat=True)

        ret = {}
        var = ["alpha", "beta", "eta"]
        for i, v in enumerate(var):
            mcmc = np.percentile(flat_samples[:, i], [16, 50, 84])
            q = np.diff(mcmc)
            ret[v] = {"median": mcmc[1], "lerr": q[0], "rerr": q[1]}

        chi2 = self.chi2(
            [ret["alpha"]["median"], ret["beta"]["median"], ret["eta"]["median"]], tau_stats, rowe_stats, invcov, mask
        )
        # degree of freedom = nbins * 6 (i.e. tau 0+/-, tau2+/-, tau5+/-) - ndim
        dof = (self.config["nbins"] * 6) - ndim
        print("Best-fit finished. Resulting chi^2/dof: ", chi2 / dof)
        return ret

    def logPrior(self, theta, ranges):
        """
        If parameter in defined range return 0, otherwise -np.inf
        """
        alpha, beta, eta = theta

        if (
            (ranges["alpha"][0] < alpha < ranges["alpha"][1])
            and (ranges["beta"][0] < beta < ranges["beta"][1])
            and (ranges["eta"][0] < eta < ranges["eta"][1])
        ):
            return 0.0
        return -np.inf

    def chi2(self, theta, tau_stats, rowe_stats, invcov, mask):
        """
        Compute likelihood
        theta     : parameters
        tau_stats : Measured tau stats
        rowe_stats: Measured rowe stats to be used for Tau
        invcov    : Inverse covariance matrix
        """

        # Load parameters
        alpha, beta, eta = theta

        # Load rowe and tau
        _, rowe0p, rowe0m, _, _ = rowe_stats[0]
        _, rowe1p, rowe1m, _, _ = rowe_stats[1]
        _, rowe2p, rowe2m, _, _ = rowe_stats[2]
        _, rowe3p, rowe3m, _, _ = rowe_stats[3]
        _, rowe4p, rowe4m, _, _ = rowe_stats[4]
        _, rowe5p, rowe5m, _, _ = rowe_stats[5]
        _, tau0p, tau0m, tau2p, tau2m, tau5p, tau5m, _ = tau_stats

        # Create combined template
        T0p = alpha * rowe0p + beta * rowe2p + eta * rowe5p
        T0m = alpha * rowe0m + beta * rowe2m + eta * rowe5m
        T2p = alpha * rowe2p + beta * rowe1p + eta * rowe4p
        T2m = alpha * rowe2m + beta * rowe1m + eta * rowe4m
        T5p = alpha * rowe5p + beta * rowe4p + eta * rowe3p
        T5m = alpha * rowe5m + beta * rowe4m + eta * rowe3m

        # Create data and template vector
        Tall = np.concatenate([T0p, T0m, T2p, T2m, T5p, T5m])[mask]
        Xall = np.concatenate([tau0p, tau0m, tau2p, tau2m, tau5p, tau5m])[mask]

        return np.dot(Xall - Tall, np.dot(Xall - Tall, invcov))

    def logProb(self, theta, tau_stats, rowe_stats, ranges, invcov, mask):
        lp = self.logPrior(theta, ranges)
        if not np.isfinite(lp):
            return -np.inf
        return lp + (-0.5) * self.chi2(theta, tau_stats, rowe_stats, invcov, mask)

    def compute_all_tau(self, gra, gdec, g, gw, s, sra, sdec, e_meas, e_mod, de, T_f, star_type):
        """
        Compute tau0, tau2, tau5.
        All three needs to be computed at once due to covariance.

        gra    : RA of galaxies
        gdec   : DEC of galaxies
        g      : shear for observed galaxies np.array((e1, e2)
        gw     : weights

        s      : indices of stars to use in calculation
        sra    : RA of stars
        sdec   : DEC of stars

        e_meas : measured ellipticities of PSF from stars -- np.array((e1meas, e2meas))
        e_mod  : model ellipticities of PSF               -- np.array((e1mod, e2mod))
        de     : e_meas-e_mod                              -- np.array((de1, de2))
        T_f    : (T_meas - T_model)/T_meas                -- np.array(T_f)
        """

        import treecorr

        p = e_mod
        q = de
        w = e_meas * T_f

        sra, sdec = np.array((sra[star_type == s], sdec[star_type == s]))  # Get ra/dec for specific stars
        p = np.array(([p[0][star_type == s], p[1][star_type == s]]))  # Get p for specific stars
        q = np.array(([q[0][star_type == s], q[1][star_type == s]]))  # Get q for specific stars
        w = np.array(([w[0][star_type == s], w[1][star_type == s]]))  # Get w for specific stars

        print(f"Computing Tau 0,2,5 and the covariance")
        self.config["num_threads"] = int(os.environ.get("OMP_NUM_THREADS", 1))

        # Load all catalogs
        catg = treecorr.Catalog(
            ra=gra, dec=gdec, g1=g[0], g2=g[1], w=gw, ra_units="deg", dec_units="deg", npatch=self.config["npatch"]
        )  # galaxy shear
        catp = treecorr.Catalog(
            ra=sra, dec=sdec, g1=p[0], g2=p[1], ra_units="deg", dec_units="deg", patch_centers=catg.patch_centers
        )  # e_model
        catq = treecorr.Catalog(
            ra=sra, dec=sdec, g1=q[0], g2=q[1], ra_units="deg", dec_units="deg", patch_centers=catg.patch_centers
        )  # (e_* - e_model)
        catw = treecorr.Catalog(
            ra=sra, dec=sdec, g1=w[0], g2=w[1], ra_units="deg", dec_units="deg", patch_centers=catg.patch_centers
        )  # (e_*(T_* - T_model)/T_* )

        # Compute all corrleations
        print(f"Computing shear-e_model correlation {catg.nobj} x {catp.nobj}")
        corr0 = treecorr.GGCorrelation(self.config)
        corr0.process(catg, catp)
        print(f"Computing shear-(e_*-e_model) correlation {catg.nobj} x {catq.nobj}")
        corr2 = treecorr.GGCorrelation(self.config)
        corr2.process(catg, catq)
        print(f"Computing shear-(e_*(T_* - T_model)/T_*) correlation {catg.nobj} x {catw.nobj}")
        corr5 = treecorr.GGCorrelation(self.config)
        corr5.process(catg, catw)

        # Estimate covariance using bootstrap. The ordering is xip0,xim0,xip2,xim2,xip5,xim5.
        cov = treecorr.estimate_multi_cov([corr0, corr2, corr5], self.config.cov_method)
        if self.config["cov_method"] == "shot":
            cov = np.diag(cov)

        return corr0.meanr, corr0.xip, corr0.xim, corr2.xip, corr2.xim, corr5.xip, corr5.xim, cov

    def save_tau_stats(self, tau_stats, p_bestfits):
        """
        tau_stats: (dict) dictionary containing theta,tau0,tau2,tau5 and cov
        """
        f = self.open_output("tau_stats")
        top_group = f.create_group("tau_statistics")

        for label in tau_stats:
            g = band_subgroup(top_group, label)
            self.save_band_tau_stats(g, tau_stats[label], p_bestfits[label])

        f.close()

    def save_band_tau_stats(self, g, tau_stats, p_bestfits):
        nbin = self.galaxy_bins()
        # Star types with no stars are skipped in compute_band
        for s in tau_stats:
            for n in nbin:
                theta, tau0p, tau0m, tau2p, tau2m, tau5p, tau5m, cov = tau_stats[s][f"bin_{n}"]
                name = STAR_TYPE_NAMES[s]
                h = g.create_group(f"tau_{name}/bin_{n}/")
                h.create_dataset("theta", data=theta)
                h.create_dataset("tau0p", data=tau0p)
                h.create_dataset("tau0m", data=tau0m)
                h.create_dataset("tau2p", data=tau2p)
                h.create_dataset("tau2m", data=tau2m)
                h.create_dataset("tau5p", data=tau5p)
                h.create_dataset("tau5m", data=tau5m)
                h.create_dataset("cov", data=cov)

                # Also save best-fit values
                h = g.create_group(f"bestfits_{name}/bin_{n}")
                alpha_err = max(p_bestfits[s][f"bin_{n}"]["alpha"]["lerr"], p_bestfits[s][f"bin_{n}"]["alpha"]["rerr"])
                beta_err = max(p_bestfits[s][f"bin_{n}"]["beta"]["lerr"], p_bestfits[s][f"bin_{n}"]["beta"]["rerr"])
                eta_err = max(p_bestfits[s][f"bin_{n}"]["eta"]["lerr"], p_bestfits[s][f"bin_{n}"]["eta"]["rerr"])
                h.create_dataset("alpha", data=p_bestfits[s][f"bin_{n}"]["alpha"]["median"])
                h.create_dataset("alpha_err", data=alpha_err)
                h.create_dataset("beta", data=p_bestfits[s][f"bin_{n}"]["beta"]["median"])
                h.create_dataset("beta_err", data=beta_err)
                h.create_dataset("eta", data=p_bestfits[s][f"bin_{n}"]["eta"]["median"])
                h.create_dataset("eta_err", data=eta_err)

    def load_stars(self, group, shape_name):
        with self.open_input("star_catalog") as f:
            g = f[group]
            ra = g["ra"][:]
            dec = g["dec"][:]
            e1meas = g[f"measured_{shape_name}1"][:]
            e2meas = g[f"measured_{shape_name}2"][:]
            e1mod = g[f"model_{shape_name}1"][:]
            e2mod = g[f"model_{shape_name}2"][:]
            if self.config["flip_g2"]:
                e2meas *= -1
                e2mod *= -1
            de1 = e1meas - e1mod
            de2 = e2meas - e2mod

            if self.config["psf_size_units"] == "Tmeas":
                T_frac = (g["measured_T"][:] - g["model_T"][:]) / g["measured_T"][:]
            elif self.config["psf_size_units"] == "Tmodel":
                T_frac = (g["measured_T"][:] - g["model_T"][:]) / g["model_T"][:]
            elif self.config["psf_size_units"] == "sigma":
                T_frac = (g["measured_T"][:] ** 2 - g["model_T"][:] ** 2) / g["measured_T"][:] ** 2
            else:
                raise ValueError("Need to specify measured_T: Tmeas/Tmodel/sigma")

            if self.config["subtract_mean"]:
                e_meas = np.array((e1meas - np.mean(e1meas), e2meas - np.mean(e2meas)))
                e_mod = np.array((e1mod - np.mean(e1mod), e2mod - np.mean(e2mod)))
                de = np.array((de1 - np.mean(de1), de2 - np.mean(de2)))

            else:
                e_meas = np.array((e1meas, e2meas))
                e_mod = np.array((e1mod, e2mod))
                de = np.array((de1, de2))

            star_type = load_star_type(g)

        return ra, dec, e_meas, e_mod, de, T_frac, star_type

    def load_galaxies(self, zbin):
        with self.open_input("binned_shear_catalog") as f:
            g = f[f"shear/bin_{zbin}/"]
            ra = g["ra"][:]
            dec = g["dec"][:]
            g1 = g["g1"][:]
            g2 = g["g2"][:]
            w = g["weight"][:]

        if self.config["subtract_mean"]:
            g1 = g1 - np.average(g1, weights=w)
            g2 = g2 - np.average(g2, weights=w)

        if self.config["flip_g2"]:
            g2 *= -1

        return ra, dec, g1, g2, w

    def tau_plots(self, tau_stats):
        # Plot non-tomographic stats 0, 2, 5, one figure for each, with
        # a row for each star type and a column for each band
        labels = list(tau_stats.keys())
        nband = len(labels)
        nrow = len(STAR_TYPES)

        for i in [0, 2, 5]:
            f = self.open_output(f"tau{i}", wrapper=True, figsize=(10 * nband, 6 * nrow))
            axes = f.file.subplots(nrow, nband, squeeze=False)

            for k, label in enumerate(labels):
                for s in STAR_TYPES:
                    ax = axes[s, k]
                    ax.set_title(band_title(label, "Non-tomographic " + STAR_TYPE_NAMES[s]))
                    # Star types with no stars are skipped in compute_band
                    if s not in tau_stats[label]:
                        continue
                    self.plot_tau(ax, i, tau_stats[label][s]["bin_all"])

            f.file.tight_layout()
            f.close()

    def plot_tau(self, ax, i, stats):
        theta, tau0p, tau0m, tau2p, tau2m, tau5p, tau5m, cov = stats
        nb = len(theta)
        taus = {"0p": tau0p, "0m": tau0m, "2p": tau2p, "2m": tau2m, "5p": tau5p, "5m": tau5m}
        # The covariance is ordered 0p, 0m, 2p, 2m, 5p, 5m
        errs = {}
        for m, name in enumerate(taus.keys()):
            errs[name] = np.diag(cov[m * nb : (m + 1) * nb, m * nb : (m + 1) * nb]) ** 0.5

        ax.errorbar(
            theta,
            taus[f"{i}p"],
            errs[f"{i}p"],
            fmt=".",
            label=rf"$\tau_{i}+$",
            capsize=3,
            color="blue",
        )
        ax.errorbar(
            theta,
            taus[f"{i}m"],
            errs[f"{i}m"],
            fmt=".",
            label=rf"$\tau_{i}-$",
            capsize=3,
            color="red",
        )

        ax.set_xscale("log")
        ax.set_yscale("symlog")
        ax.set_xlabel(r"$\theta$")
        ax.set_ylabel(rf"$\tau_{i}(\theta)$")
        ax.legend()


class TXRoweStatistics(PipelineStage):
    """
    Compute PSF Rowe statistics

    The results are plotted by TXRoweStatisticsPlots.

    People sometimes think that these statistics are called the Rho statistics,
    because we usually use that letter for them.  Not so.  They are named after
    the wonderful Barney Rowe, now sadly lost to high finance,
    who presented the first two of them in MNRAS 404, 350 (2010).
    """

    name = "TXRoweStatistics"
    parallel = False
    inputs = [("star_catalog", HDFFile), ("patch_centers", TextFile)]
    outputs = [
        ("rowe_stats", HDFFile),
    ]

    config_options = {
        "min_sep": StageParameter(float, default=0.5, msg="Minimum separation in arcmin."),
        "max_sep": StageParameter(float, default=250.0, msg="Maximum separation in arcmin."),
        "nbins": StageParameter(int, default=20, msg="Number of bins."),
        "bin_slop": StageParameter(float, default=0.01, msg="Bin slop for treecorr."),
        "sep_units": StageParameter(str, default="arcmin", msg="Separation units."),
        "psf_size_units": StageParameter(str, default="sigma", msg="Units for PSF size."),
        "definition": StageParameter(str, default="des-y1", msg="Definition for Rowe statistics."),
        "subtract_mean": StageParameter(bool, default=False, msg="Subtract mean from data."),
        "var_method": StageParameter(str, default="bootstrap", msg="Variance method."),
        "flip_g2": StageParameter(bool, default=False, msg="Flip g2 sign."),
        "bands": StageParameter(
            list,
            default=[],
            msg="Bands to analyze, each read from a stars/{band} group. Empty means a single stars group.",
        ),
    }

    def run(self):
        self.config["num_threads"] = int(os.environ.get("OMP_NUM_THREADS", 1))

        groups, labels, shape_name = choose_star_groups(self)

        # Dictionary of results for each band
        rowe_stats = {}
        for group, label in zip(groups, labels):
            print(f"Computing Rowe statistics for stars in {group}")
            rowe_stats[label] = self.compute_band(group, shape_name)

        self.save_stats(rowe_stats)

    def compute_band(self, group, shape_name):
        ra, dec, e_meas, e_mod, de, T_f, star_type = self.load_stars(group, shape_name)
        rowe_stats = {}
        for t in STAR_TYPES:
            s = np.where(star_type == t)[0]
            if len(s) == 0:
                continue
            if self.config["definition"] == "des-y1" or self.config["definition"] == "des-y3":
                print("Using DES's definition of Rowes")
                rowe_stats[0, t] = self.compute_rowe(0, s, ra, dec, e_mod, e_mod)
                rowe_stats[1, t] = self.compute_rowe(1, s, ra, dec, de, de)
                rowe_stats[2, t] = self.compute_rowe(2, s, ra, dec, de, e_mod)
                rowe_stats[3, t] = self.compute_rowe(3, s, ra, dec, e_meas * T_f, e_meas * T_f)
                rowe_stats[4, t] = self.compute_rowe(4, s, ra, dec, de, e_meas * T_f)
                rowe_stats[5, t] = self.compute_rowe(5, s, ra, dec, e_mod, e_meas * T_f)
            elif self.config["definition"] == "hsc-y1" or self.config["definition"] == "hsc-y3":
                print("Using HSC's definition of Rowes")
                # de =  g_meas - g_model
                # dT = (T_meas - T_model)/Tmodel
                # rho1 = de x de
                # rho2 = e_mod x de
                # rho3 = e_mod(dT/T_mod) x e_mod(dT/T_mod)
                # rho4 = de(e_mod*dT/T_mod)
                # rho5 = e_mod*(e_mod*dT/T_mod)
                rowe_stats[0, t] = self.compute_rowe(0, s, ra, dec, e_mod, e_mod)
                rowe_stats[1, t] = self.compute_rowe(1, s, ra, dec, de, de)
                rowe_stats[2, t] = self.compute_rowe(2, s, ra, dec, de, e_mod)
                rowe_stats[3, t] = self.compute_rowe(3, s, ra, dec, e_mod * T_f, e_mod * T_f)
                rowe_stats[4, t] = self.compute_rowe(4, s, ra, dec, de, e_mod * T_f)
                rowe_stats[5, t] = self.compute_rowe(5, s, ra, dec, e_mod, e_meas * T_f)
        return rowe_stats

    def load_stars(self, group, shape_name):
        with self.open_input("star_catalog") as f:
            g = f[group]
            ra = g["ra"][:]
            dec = g["dec"][:]
            e1meas = g[f"measured_{shape_name}1"][:]
            e2meas = g[f"measured_{shape_name}2"][:]
            e1mod = g[f"model_{shape_name}1"][:]
            e2mod = g[f"model_{shape_name}2"][:]
            if self.config["flip_g2"]:
                e2meas *= -1
                e2mod *= -1
            de1 = e1meas - e1mod
            de2 = e2meas - e2mod
            if self.config["psf_size_units"] == "Tmeas":
                T_frac = (g["measured_T"][:] - g["model_T"][:]) / g["measured_T"][:]
            elif self.config["psf_size_units"] == "Tmodel":
                T_frac = (g["measured_T"][:] - g["model_T"][:]) / g["model_T"][:]
            elif self.config["psf_size_units"] == "sigma":
                T_frac = (g["measured_T"][:] ** 2 - g["model_T"][:] ** 2) / g["measured_T"][:] ** 2
            else:
                sys.exit("Need to specify measured_T: Tmeas/Tmodel/sigma")

            if self.config["subtract_mean"]:
                e_meas = np.array((e1meas - np.mean(e1meas), e2meas - np.mean(e2meas)))
                e_mod = np.array((e1mod - np.mean(e1mod), e2mod - np.mean(e2mod)))
                de = np.array((de1 - np.mean(de1), de2 - np.mean(de2)))

            else:
                e_meas = np.array((e1meas, e2meas))
                e_mod = np.array((e1mod, e2mod))
                de = np.array((de1, de2))

            star_type = load_star_type(g)

        return ra, dec, e_meas, e_mod, de, T_frac, star_type

    def compute_rowe(self, i, s, ra, dec, q1, q2):
        # select a subset of the stars
        ra = ra[s]
        dec = dec[s]
        q1 = q1[:, s]
        q2 = q2[:, s]
        n = len(ra)
        print(f"Computing Rowe statistic rho_{i} from {n} objects")
        import treecorr

        corr = treecorr.GGCorrelation(self.config)
        cat1 = treecorr.Catalog(
            ra=ra,
            dec=dec,
            g1=q1[0],
            g2=q1[1],
            ra_units="deg",
            dec_units="deg",
            patch_centers=self.get_input("patch_centers"),
        )
        cat2 = treecorr.Catalog(
            ra=ra,
            dec=dec,
            g1=q2[0],
            g2=q2[1],
            ra_units="deg",
            dec_units="deg",
            patch_centers=self.get_input("patch_centers"),
        )
        corr.process(cat1, cat2)
        return corr.meanr, corr.xip, corr.xim, corr.varxip**0.5, corr.varxim**0.5

    def save_stats(self, rowe_stats):
        f = self.open_output("rowe_stats")
        g = f.create_group("rowe_statistics")
        # HDF5 lists groups alphabetically, so save the band order
        g.attrs["bands"] = list(rowe_stats.keys())
        for label, band_stats in rowe_stats.items():
            b = band_subgroup(g, label)
            for i in 0, 1, 2, 3, 4, 5:
                for s in STAR_TYPES:
                    # Star types with no stars are skipped in compute_band
                    if (i, s) not in band_stats:
                        continue
                    theta, xip, xim, xip_err, xim_err = band_stats[i, s]
                    name = STAR_TYPE_NAMES[s]
                    h = b.create_group(f"rowe_{i}_{name}")
                    h.create_dataset("theta", data=theta)
                    h.create_dataset("xi_plus", data=xip)
                    h.create_dataset("xi_minus", data=xim)
                    h.create_dataset("xip_err", data=xip_err)
                    h.create_dataset("xim_err", data=xim_err)
        f.close()


class TXRoweStatisticsPlots(PipelineStage):
    """
    Plot PSF Rowe statistics computed by TXRoweStatistics

    This makes one figure per statistic, with a row for each star type
    and a column for each band.
    """

    name = "TXRoweStatisticsPlots"
    parallel = False
    inputs = [("rowe_stats", HDFFile)]
    outputs = [
        ("rowe0", PNGFile),
        ("rowe1", PNGFile),
        ("rowe2", PNGFile),
        ("rowe3", PNGFile),
        ("rowe4", PNGFile),
        ("rowe5", PNGFile),
    ]
    config_options = {}

    def run(self):
        import matplotlib

        matplotlib.use("agg")
        rowe_stats = self.load_stats()
        self.rowe_plots(rowe_stats)

    def load_stats(self):
        rowe_stats = {}
        with self.open_input("rowe_stats") as f:
            g = f["rowe_statistics"]
            # Files with no bands have the statistics directly in this group
            if any(k.startswith("rowe_") for k in g.keys()):
                rowe_stats[""] = self.load_band(g)
            else:
                # Older files don't record the band order
                bands = list(g.attrs.get("bands", g.keys()))
                for label in bands:
                    rowe_stats[label] = self.load_band(g[label])
        return rowe_stats

    def load_band(self, g):
        band_stats = {}
        for i in range(6):
            for s in STAR_TYPES:
                name = f"rowe_{i}_{STAR_TYPE_NAMES[s]}"
                # Star types with no stars are not saved
                if name not in g:
                    continue
                h = g[name]
                band_stats[i, s] = (
                    h["theta"][:],
                    h["xi_plus"][:],
                    h["xi_minus"][:],
                    h["xip_err"][:],
                    h["xim_err"][:],
                )
        return band_stats

    def rowe_plots(self, rowe_stats):
        # One figure for each statistic, with a row for each star type and a
        # column for each band. We plot on log axes, so negative values are
        # flipped and shown with hollow markers.
        labels = list(rowe_stats.keys())
        nband = len(labels)
        nrow = len(STAR_TYPES)

        for i in range(6):
            f = self.open_output(f"rowe{i}", wrapper=True, figsize=(10 * nband, 6 * nrow))
            axes = f.file.subplots(nrow, nband, squeeze=False)
            for k, label in enumerate(labels):
                for s in STAR_TYPES:
                    ax = axes[s, k]
                    ax.set_title(band_title(label, STAR_TYPE_NAMES[s]))
                    # Star types with no stars are not saved
                    if (i, s) not in rowe_stats[label]:
                        continue
                    theta, xip, xim, xip_err, xim_err = rowe_stats[label][i, s]
                    for xi, err, sign, color in [(xip, xip_err, "+", "blue"), (xim, xim_err, "-", "red")]:
                        pos = xi > 0
                        neg = xi < 0
                        if pos.any():
                            ax.errorbar(
                                theta[pos],
                                xi[pos],
                                err[pos],
                                fmt="o",
                                label=rf"$\rho_{i}{sign}$",
                                capsize=3,
                                color=color,
                            )
                        if neg.any():
                            ax.errorbar(
                                theta[neg],
                                -xi[neg],
                                err[neg],
                                fmt="o",
                                capsize=3,
                                color=color,
                                markerfacecolor="white",
                            )
                    ax.set_xscale("log")
                    ax.set_yscale("log")
                    ax.set_xlabel(r"$\theta$")
                    ax.set_ylabel(r"$\xi(\theta)$")
                    ax.legend()
            f.file.tight_layout()
            f.close()


class TXGalaxyStarShear(PipelineStage):
    """
    Compute and plot star x galaxy and star x star correlations.

    These are shape correlations; they differ from the Rowe stats slightly
    because they measure star values not interpolated PSF values.
    """

    name = "TXGalaxyStarShear"
    parallel = False

    inputs = [
        ("shear_catalog", ShearCatalog),
        ("star_catalog", HDFFile),
        ("shear_tomography_catalog", TomographyCatalog),
    ]
    outputs = [
        ("star_shear_test", PNGFile),
        ("star_star_test", PNGFile),
        ("star_shear_stats", HDFFile),
    ]

    config_options = {
        "min_sep": StageParameter(float, default=0.5, msg="Minimum separation in arcmin."),
        "max_sep": StageParameter(float, default=250.0, msg="Maximum separation in arcmin."),
        "nbins": StageParameter(int, default=20, msg="Number of bins."),
        "bin_slop": StageParameter(float, default=0.1, msg="Bin slop for treecorr."),
        "sep_units": StageParameter(str, default="arcmin", msg="Separation units."),
        "psf_size_units": StageParameter(str, default="sigma", msg="Units for PSF size."),
        "shear_catalog_type": StageParameter(str, default="metacal", msg="Shear catalog type."),
        "star_type": StageParameter(str, default="PSF-reserved", msg="Star type to use."),
        "flip_g2": StageParameter(bool, default=False, msg="Flip g2 sign."),
        "bands": StageParameter(
            list,
            default=[],
            msg="Bands to analyze, each read from a stars/{band} group. Empty means a single stars group.",
        ),
    }

    def run(self):
        import treecorr
        import h5py
        import matplotlib

        matplotlib.use("agg")
        self.config["num_threads"] = int(os.environ.get("OMP_NUM_THREADS", 1))
        groups, labels, shape_name = choose_star_groups(self)
        ra_gal, dec_gal, g1, g2, weight = self.load_galaxies()

        # Dictionaries of results for each band
        galaxy_star_stats = {}
        star_star_stats = {}
        for group, label in zip(groups, labels):
            print(f"Computing star-shear statistics for stars in {group}")
            ra, dec, e_psf, de_psf, star_type = self.load_stars(group, shape_name)
            galaxy_star_stats[label] = {}
            star_star_stats[label] = {}

            # only use the chosen star type (usually reserved) for these statistics
            for t in STAR_TYPES:
                s = star_type == t
                if STAR_TYPE_NAMES[t] != self.config.star_type:
                    continue
                gs = galaxy_star_stats[label]
                ss = star_star_stats[label]
                gs[1, t] = self.compute_galaxy_star(ra, dec, e_psf, s, ra_gal, dec_gal, g1, g2, weight)
                gs[2, t] = self.compute_galaxy_star(ra, dec, de_psf, s, ra_gal, dec_gal, g1, g2, weight)
                ss[1, t] = self.compute_star_star(ra, dec, e_psf, s, ra_gal, dec_gal, e_psf, weight)
                ss[2, t] = self.compute_star_star(ra, dec, de_psf, s, ra_gal, dec_gal, de_psf, weight)

        self.save_stats(galaxy_star_stats, star_star_stats)
        self.correlation_plots(galaxy_star_stats, "star_shear_test", "galaxy cross star")
        self.correlation_plots(star_star_stats, "star_star_test", "star cross star")

    def load_stars(self, group, shape_name):
        with self.open_input("star_catalog") as f:
            g = f[group]
            ra = g["ra"][:]
            dec = g["dec"][:]
            e1 = g[f"measured_{shape_name}1"][:]
            e2 = g[f"measured_{shape_name}2"][:]
            de1 = e1 - g[f"model_{shape_name}1"][:]
            de2 = e2 - g[f"model_{shape_name}2"][:]
            e_psf = np.array((e1, e2))
            de_psf = np.array((de1, de2))

            star_type = load_star_type(g)

        return ra, dec, e_psf, de_psf, star_type

    def load_galaxies(self):
        # Columns we need from the shear catalog
        # TODO: not sure of an application where we would want to use true shear but can be added
        cat_type = read_shear_catalog_type(self)
        _, cal = Calibrator.load(self.get_input("shear_tomography_catalog"))

        with self.open_input("shear_catalog", wrapper=True) as f:
            primary_group = f.get_primary_catalog_group()
            extra_cal_cols = f.get_extra_calibration_columns(mode="apply")
            tomo_col = f.get_tomography_bin_columns()[0]

        with self.open_input("shear_tomography_catalog", wrapper=True) as f:
            source_bin = f.file[f"tomography/{tomo_col}"][:]
            mask = source_bin != -1  # Only use the sources that pass the fiducial cuts

        with self.open_input("shear_catalog", wrapper=True) as f:
            g = f.file[primary_group]
            extra_cal_cols = f.get_extra_calibration_columns(mode="apply")

            ra = g["ra"][:][mask]
            dec = g["dec"][:][mask]
            g1 = g["g1"][:][mask]
            g2 = g["g2"][:][mask]
            weight = g["weight"][:][mask]
            extra = {col: g[col][:][mask] for col in extra_cal_cols}

        g1, g2 = cal.apply(g1, g2, **extra)

        if self.config["flip_g2"]:
            g2 *= -1

        return ra, dec, g1, g2, weight

    def compute_galaxy_star(self, ra, dec, q, s, ra_gal, dec_gal, g1, g2, weight):
        # select the star type
        ra = ra[s]
        dec = dec[s]
        q = q[:, s]  # PSF quantity, either ellipticity or residual
        n = len(ra)
        i = len(ra_gal)
        print(f"Computing galaxy-cross-star statistic from {n} stars and {i} galaxies")
        import treecorr

        corr = treecorr.GGCorrelation(self.config)
        cat1 = treecorr.Catalog(ra=ra, dec=dec, g1=q[0], g2=q[1], ra_units="deg", dec_units="deg")
        cat2 = treecorr.Catalog(
            ra=ra_gal,
            dec=dec_gal,
            g1=g1,
            g2=g2,
            ra_units="deg",
            dec_units="deg",
            w=weight,
        )
        corr.process(cat1, cat2)
        return corr.meanr, corr.xip, corr.varxip**0.5

    def compute_star_star(self, ra, dec, q1, s, ra_gal, dec_gal, q2, weight):
        # select the star type
        ra = ra[s]
        dec = dec[s]
        q1 = q1[:, s]
        q2 = q2[:, s]
        n = len(ra)
        i = len(ra_gal)
        print(f"Computing galaxy-cross-star statistic from {n} stars and {i} galaxies")
        import treecorr

        corr = treecorr.GGCorrelation(self.config)
        cat1 = treecorr.Catalog(ra=ra, dec=dec, g1=q1[0], g2=q1[1], ra_units="deg", dec_units="deg")
        cat2 = treecorr.Catalog(ra=ra, dec=dec, g1=q2[0], g2=q2[1], ra_units="deg", dec_units="deg")
        corr.process(cat1, cat2)
        return corr.meanr, corr.xip, corr.varxip**0.5

    def correlation_plots(self, stats, tag, description):
        # One panel for each band
        s = STAR_TYPE_NAMES.index(self.config.star_type)
        labels = list(stats.keys())
        nband = len(labels)

        f = self.open_output(tag, wrapper=True, figsize=(10 * nband, 6))
        axes = f.file.subplots(1, nband, squeeze=False)
        TEST_TYPES = ["shear", "residual"]
        for k, label in enumerate(labels):
            ax = axes[0, k]
            for i in [1, 2]:
                theta, xi, err = stats[label][i, s]
                ax.errorbar(
                    theta,
                    abs(xi),
                    err,
                    fmt=".",
                    label=f"{description} {TEST_TYPES[i - 1]}",
                    capsize=3,
                )
            ax.set_title(band_title(label, STAR_TYPE_NAMES[s]))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(r"$\theta$")
            ax.set_ylabel(r"$\xi_+(\theta)$")
            ax.legend()
        f.close()

    def save_stats(self, galaxy_star_stats, star_star_stats):
        f = self.open_output("star_shear_stats")
        for top_name, stats in [("star_cross_galaxy", galaxy_star_stats), ("star_cross_star", star_star_stats)]:
            g = f.create_group(top_name)
            for label, band_stats in stats.items():
                b = band_subgroup(g, label)
                for i in 1, 2:
                    for s in STAR_TYPES:
                        if STAR_TYPE_NAMES[s] != self.config.star_type:
                            continue
                        theta, xi, err = band_stats[i, s]
                        name = STAR_TYPE_NAMES[s]
                        h = b.create_group(f"{top_name}_{i}_{name}")
                        h.create_dataset("theta", data=theta)
                        h.create_dataset("xi_plus", data=xi)
                        h.create_dataset("xi_err", data=err)
        f.close()


class TXGalaxyStarDensity(PipelineStage):
    """
    Compute and plot star x galaxy and star x star density correlations

    This version uses the source catalog, though a version with lens
    samples might also be useful.
    """

    name = "TXGalaxyStarDensity"
    parallel = False

    inputs = [
        ("shear_catalog", ShearCatalog),
        ("star_catalog", HDFFile),
        ("shear_tomography_catalog", TomographyCatalog),
        ("random_cats", RandomsCatalog),
    ]
    outputs = [
        ("star_density_test", PNGFile),
        ("star_density_stats", HDFFile),
    ]

    config_options = {
        "min_sep": StageParameter(float, default=0.5, msg="Minimum separation in arcmin."),
        "max_sep": StageParameter(float, default=250.0, msg="Maximum separation in arcmin."),
        "nbins": StageParameter(int, default=20, msg="Number of bins."),
        "bin_slop": StageParameter(float, default=0.1, msg="Bin slop for treecorr."),
        "sep_units": StageParameter(str, default="arcmin", msg="Separation units."),
        "psf_size_units": StageParameter(str, default="sigma", msg="Units for PSF size."),
        "star_type": StageParameter(str, default="PSF-reserved", msg="Star type to use."),
        "flip_g2": StageParameter(bool, default=False, msg="Flip g2 sign."),
        "bands": StageParameter(
            list,
            default=[],
            msg="Bands to analyze, each read from a stars/{band} group. Empty means a single stars group.",
        ),
    }

    def run(self):
        import treecorr
        import h5py
        import matplotlib

        matplotlib.use("agg")
        self.config["num_threads"] = int(os.environ.get("OMP_NUM_THREADS", 1))
        groups, labels, _ = choose_star_groups(self)
        ra_gal, dec_gal = self.load_galaxies()
        ra_random, dec_random = self.load_randoms()

        # Dictionary of results for each band
        galaxy_star_stats = {}
        for group, label in zip(groups, labels):
            print(f"Computing star density statistics for stars in {group}")
            ra, dec, star_type = self.load_stars(group)
            stats = galaxy_star_stats[label] = {}
            for t in STAR_TYPES:
                s = star_type == t
                if STAR_TYPE_NAMES[t] != self.config.star_type:
                    continue
                stats[1, t] = self.compute_galaxy_star(ra, dec, s, ra_gal, dec_gal, ra_random, dec_random)
                stats[2, t] = self.compute_star_star(ra, dec, s, ra_gal, dec_gal, ra_random, dec_random)

        self.save_stats(galaxy_star_stats)
        self.galaxy_star_plots(galaxy_star_stats)

    def load_stars(self, group):
        with self.open_input("star_catalog") as f:
            g = f[group]
            ra = g["ra"][:]
            dec = g["dec"][:]

            star_type = load_star_type(g)

        return ra, dec, star_type

    def load_randoms(self):
        with self.open_input("random_cats") as f:
            group = f["randoms"]
            ra_random = group["ra"][:]
            dec_random = group["dec"][:]
        return ra_random, dec_random

    def load_galaxies(self):
        # Columns we need from the shear catalog
        # TODO: not sure of an application where we would want to use true shear but can be added
        read_shear_catalog_type(self)

        # load tomography data
        with self.open_input("shear_tomography_catalog") as f:
            source_bin = f["tomography/bin"][:]
            mask = source_bin != -1  # Only use the sources that pass the fiducial cuts

        with self.open_input("shear_catalog", wrapper=True) as f:
            g = f.file[f.get_primary_catalog_group()]
            ra = g["ra"][:][mask]
            dec = g["dec"][:][mask]

        return ra, dec

    def compute_galaxy_star(self, ra, dec, s, ra_gal, dec_gal, ra_random, dec_random):
        # select the star type
        ra = ra[s]
        dec = dec[s]
        n = len(ra)
        i = len(ra_gal)
        print(f"Computing galaxy-cross-star statistic from {n} stars and {i} galaxies")

        import treecorr

        rancat = treecorr.Catalog(ra=ra_random, dec=dec_random, ra_units="degree", dec_units="degree")

        cat1 = treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg")
        cat2 = treecorr.Catalog(ra=ra_gal, dec=dec_gal, ra_units="deg", dec_units="deg")

        nn = treecorr.NNCorrelation(self.config)
        rn = treecorr.NNCorrelation(self.config)
        nr = treecorr.NNCorrelation(self.config)
        rr = treecorr.NNCorrelation(self.config)

        nn.process(cat1, cat2)
        nr.process(cat1, rancat)
        rn.process(rancat, cat2)
        rr.process(rancat, rancat)

        nn.calculateXi(rr=rr, dr=nr, rd=rn)
        return nn.meanr, nn.xi, nn.varxi**0.5

    def compute_star_star(self, ra, dec, s, ra_gal, dec_gal, ra_random, dec_random):
        # select the star type
        ra = ra[s]
        dec = dec[s]
        n = len(ra)
        i = len(ra_gal)
        print(f"Computing galaxy-cross-star statistic from {n} stars and {i} galaxies")

        import treecorr

        rancat = treecorr.Catalog(ra=ra_random, dec=dec_random, ra_units="degree", dec_units="degree")

        cat1 = treecorr.Catalog(ra=ra, dec=dec, ra_units="deg", dec_units="deg")
        cat2 = treecorr.Catalog(ra=ra_gal, dec=dec_gal, ra_units="deg", dec_units="deg")

        nn = treecorr.NNCorrelation(self.config)
        rn = treecorr.NNCorrelation(self.config)
        nr = treecorr.NNCorrelation(self.config)
        rr = treecorr.NNCorrelation(self.config)

        nn.process(cat1, cat1)
        nr.process(cat1, rancat)
        rn.process(rancat, cat1)
        rr.process(rancat, rancat)

        nn.calculateXi(rr=rr, dr=nr, rd=rn)
        return nn.meanr, nn.xi, nn.varxi**0.5

    def galaxy_star_plots(self, galaxy_star_stats):
        # One panel for each band
        s = STAR_TYPE_NAMES.index(self.config.star_type)
        labels = list(galaxy_star_stats.keys())
        nband = len(labels)

        f = self.open_output("star_density_test", wrapper=True, figsize=(10 * nband, 6))
        axes = f.file.subplots(1, nband, squeeze=False)
        TEST_TYPES = ["star cross galaxy", "star cross star"]
        for k, label in enumerate(labels):
            ax = axes[0, k]
            for i in [1, 2]:
                theta, xi, err = galaxy_star_stats[label][i, s]
                ax.errorbar(
                    theta,
                    abs(xi),
                    err,
                    fmt=".",
                    label=f"{TEST_TYPES[i - 1]} density stats",
                    capsize=3,
                )
            ax.set_title(band_title(label, STAR_TYPE_NAMES[s]))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(r"$\theta$")
            ax.set_ylabel(r"$\xi_+(\theta)$")
            ax.legend()
        f.close()

    def save_stats(self, galaxy_star_stats):
        f = self.open_output("star_density_stats")
        g = f.create_group("star_density")
        for label, band_stats in galaxy_star_stats.items():
            b = band_subgroup(g, label)
            for i in 1, 2:
                for s in STAR_TYPES:
                    if STAR_TYPE_NAMES[s] != self.config.star_type:
                        continue
                    theta, xi, err = band_stats[i, s]
                    name = STAR_TYPE_NAMES[s]
                    h = b.create_group(f"star_density_{i}_{name}")
                    h.create_dataset("theta", data=theta)
                    h.create_dataset("xi_plus", data=xi)
                    h.create_dataset("xi_err", data=err)
        f.close()


class TXBrighterFatterPlot(PipelineStage):
    """
    Compute and plot a diagnostic of the brighter-fatter effect

    This plots the mean e1, e2, and size difference between that interpolated
    at star locations and the star values themselves, as a function of magnitude.
    """

    name = "TXBrighterFatterPlot"
    parallel = False

    inputs = [("star_catalog", HDFFile)]

    outputs = [
        ("brighter_fatter_plot", PNGFile),
        ("brighter_fatter_data", HDFFile),
    ]

    config_options = {
        "band": StageParameter(
            str, default="r", msg="Band to use for magnitude, if the star catalog has no per-band groups."
        ),
        "mag_column": StageParameter(
            str,
            default="mag_{band}",
            msg="Magnitude column name. {band} is replaced with the band name, from 'bands' or 'band'.",
        ),
        "nbin": StageParameter(int, default=20, msg="Number of magnitude bins."),
        "mmin": StageParameter(float, default=18.5, msg="Minimum magnitude."),
        "mmax": StageParameter(float, default=23.5, msg="Maximum magnitude."),
        "bands": StageParameter(
            list,
            default=[],
            msg="Bands to analyze, each read from a stars/{band} group. Empty means a single stars group.",
        ),
    }

    def run(self):
        import h5py
        import matplotlib

        matplotlib.use("agg")

        groups, labels, shape_name = choose_star_groups(self)

        # Dictionary of results for each band. The inner dictionaries
        # are keyed by star type.
        results = {}
        for group, label in zip(groups, labels):
            print(f"Computing brighter-fatter statistics for stars in {group}")
            data = self.load_stars(group, label, shape_name)
            results[label] = {}
            for s in STAR_TYPES:
                w = data["star_type"] == s
                data_s = {k: v[w] for k, v in data.items()}
                results[label][s] = self.compute_binned_stats(data_s)

        self.save_stats(results)
        self.save_plots(results, shape_name)

    def magnitude_band(self, label):
        # If we have no bands then the band for the magnitude
        # comes from the "band" option.
        return label if label else self.config["band"]

    def load_stars(self, group, label, shape_name):
        mag_col = self.config["mag_column"].format(band=self.magnitude_band(label))
        with self.open_input("star_catalog") as f:
            g = f[group]

            data = {}
            data["mag"] = g[mag_col][:]
            data["delta_e1"] = g[f"measured_{shape_name}1"][:] - g[f"model_{shape_name}1"][:]
            data["delta_e2"] = g[f"measured_{shape_name}2"][:] - g[f"model_{shape_name}2"][:]
            data["delta_T"] = g["measured_T"][:] - g["model_T"][:]
            data["star_type"] = load_star_type(g)

        return data

    def compute_binned_stats(self, data):
        # Which band this corresponds to depends on the
        # configuration option chosen
        mag = data["mag"]
        mmin = self.config["mmin"]
        mmax = self.config["mmax"]
        nbin = self.config["nbin"]
        # bin edges in magnitude
        edges = np.linspace(mmin, mmax, nbin + 1)
        index = np.digitize(mag, edges)

        # Space for all the output values to go in
        dT = np.zeros(nbin)
        errT = np.zeros(nbin)
        e1 = np.zeros(nbin)
        e2 = np.zeros(nbin)
        err1 = np.zeros(nbin)
        err2 = np.zeros(nbin)
        m = np.zeros(nbin)

        for i in range(nbin):
            # Select only objects where everything is finite, as well
            # as only thing in this tomographic bin
            w = np.where(
                (index == i + 1)
                & np.isfinite(data["delta_T"])
                & np.isfinite(data["delta_e1"])
                & np.isfinite(data["delta_e2"])
            )
            # x-value = mean mag
            m[i] = mag[w].mean()
            # y values
            dT_i = data["delta_T"][w]
            e1_i = data["delta_e1"][w]
            e2_i = data["delta_e2"][w]
            # Mean and error on mean of each of these quantities
            dT[i] = dT_i.mean()
            errT[i] = dT_i.std() / np.sqrt(dT_i.size)
            e1[i] = e1_i.mean()
            err1[i] = e1_i.std() / np.sqrt(e1_i.size)
            e2[i] = e2_i.mean()
            err2[i] = e2_i.std() / np.sqrt(e2_i.size)

        return [m, dT, errT, e1, err1, e2, err2]

    def save_plots(self, results, shape_name):
        # One row for each star type, and two columns for each band,
        # for the size and shape residuals
        labels = list(results.keys())
        nband = len(labels)
        nrow = len(STAR_TYPES)
        f = self.open_output("brighter_fatter_plot", wrapper=True, figsize=(12 * nband, 8))
        axes = f.file.subplots(nrow, 2 * nband, squeeze=False)

        for k, label in enumerate(labels):
            band = self.magnitude_band(label)
            for s, res in results[label].items():
                m, dT, errT, e1, err1, e2, err2 = res
                title = band_title(label, STAR_TYPE_NAMES[s])

                # Left plot - classic BF size plot, the size residual as a function of
                # magnitude
                ax = axes[s, 2 * k]
                ax.set_title(title)
                ax.errorbar(m, dT, errT, fmt=".")
                ax.set_xlabel(f"{band}-band magnitude")
                ax.set_ylabel(r"$T_\mathrm{PSF} - T_\mathrm{model}$ ($\mathrm{arcsec}^2$)")
                ax.set_ylim(-0.025, 0.1)

                # Right plot - the e1 and e2 residuals as a function of mag
                ax = axes[s, 2 * k + 1]
                ax.set_title(title)
                ax.errorbar(m, e1, err1, label=f"${shape_name}_1$", fmt=".")
                ax.errorbar(m, e2, err2, label=f"${shape_name}_2$", fmt=".")
                ax.set_ylabel(rf"${shape_name}_\mathrm{{PSF}} - {shape_name}_\mathrm{{model}}$")
                ax.set_xlabel(f"{band}-band magnitude")
                # May need to adjust this range
                ax.set_ylim(-0.02, 0.02)
                ax.legend()
        f.file.tight_layout()
        f.close()

    def save_stats(self, results):
        # Save all the stats in results for later plotting
        # Save to standard HDF5 format.
        f = self.open_output("brighter_fatter_data")
        g1 = f.create_group("brighter_fatter")
        for label, band_results in results.items():
            b = band_subgroup(g1, label)
            b.attrs["band"] = self.magnitude_band(label)
            for s, res in band_results.items():
                (m, dT, errT, e1, err1, e2, err2) = res
                g = b.create_group(STAR_TYPE_NAMES[s])
                g.create_dataset("mag", data=m)
                g.create_dataset("delta_T", data=dT)
                g.create_dataset("delta_T_error", data=errT)
                g.create_dataset("delta_e1", data=e1)
                g.create_dataset("delta_e1_error", data=err1)
                g.create_dataset("delta_e2", data=e2)
                g.create_dataset("delta_e2_error", data=err2)
        f.close()


def load_star_type(data):
    used = data["calib_psf_used"][:].astype("int")
    reserved = data["calib_psf_reserved"][:].astype("int")

    star_type = np.full(used.size, -99, dtype=int)
    star_type[used == 1] = STAR_PSF_USED
    star_type[reserved == 1] = STAR_PSF_RESERVED

    return star_type
