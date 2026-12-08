"""
Tests of CLClusterEnsembleProfiles, on sources with a pure tangential shear
G_T around each cluster: the stacked profiles must give back G_T (or
Sigma_crit G_T for Delta Sigma), also after calibrating catalogs whose
measured shears are R g.
"""
import tempfile
import pickle
import numpy as np
import pytest
import h5py
from ...extensions.cluster_counts import CLClusterBinningRedshiftRichness
from .cluster_mocks import (
    make_cluster_field, run_cluster_stages, run_stage, sigma_crit, G_T, ZEDGE, RICHEDGE, N_PER_BIN,
    angular_distance_arcmin, varied_shear_factor,
)

NBINS = 3
# radial ranges inside the rings of sources (1.5 to 10 arcmin) for all the clusters
RADIAL_RANGE = {"arcmin": (2.0, 9.0), "mpc": (0.5, 1.8)}


def read_profiles(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)


# both profiles in both units, and each covariance once
@pytest.mark.parametrize("delta_sigma, bin_units, cov_type", [
    (False, "arcmin", "sample_covariance"),
    (True, "mpc", "sample_covariance"),
    (False, "mpc", "jackknife_covariance"),
    (True, "arcmin", "bootstrap_covariance"),
])
def test_ring_profiles(delta_sigma, bin_units, cov_type):
    r_min, r_max = RADIAL_RANGE[bin_units]
    ensemble = {
        "delta_sigma": delta_sigma,
        "redshift_weight_criterion": "ztrue" if delta_sigma else "none",
        "bin_units": bin_units, "r_min": r_min, "r_max": r_max, "nbins": NBINS,
        "cov_type": cov_type, "bootstrap_nboot": 10, "jackknife_nside": 128,
    }
    with tempfile.TemporaryDirectory() as dirname:
        paths = make_cluster_field(dirname, "simple")
        run_cluster_stages(dirname, paths, ["binning", "select", "ensemble"], ensemble=ensemble)
        profiles = read_profiles(paths["cluster_profiles"])
        with h5py.File(paths["cluster_source_quantities"], "r") as f:
            tangential = f["index/tangential_comp"][:]
            counts = f["catalog/cluster_sample_count"][:]
            sigma_c = f["index/sigma_c"][:] if delta_sigma else None

    assert len(profiles) == (len(ZEDGE) - 1) * (len(RICHEDGE) - 1)
    assert np.all(counts > 0)
    for name, stack in profiles.items():
        assert stack["n_cl"] == N_PER_BIN
        assert stack["profile_type"] == ("delta_sigma" if delta_sigma else "reduced_shear")
        z_cluster = 0.5 * (stack["cluster_bin_edges"]["z_min"] + stack["cluster_bin_edges"]["z_max"])
        expected = G_T * (sigma_crit(z_cluster) if delta_sigma else 1.0)
        profile = stack["clmm_cluster_ensemble"].stacked_data
        assert len(profile) == NBINS
        assert np.allclose(profile["tangential_comp"], expected, rtol=1e-6)
        assert np.allclose(profile["cross_comp"], 0, atol=1e-4 * expected)
        assert np.all(np.isfinite(stack["clmm_cluster_ensemble"].cov[{"sample_covariance": "tan_sc", "jackknife_covariance": "tan_jk", "bootstrap_covariance": "tan_bs"}[cov_type]]))

    # every source keeps its own tangential component
    if delta_sigma:
        assert np.allclose(tangential / sigma_c, G_T, rtol=1e-6)
    else:
        assert np.allclose(tangential, G_T, rtol=1e-6)


@pytest.mark.parametrize("catalog_type, radial_calibration", [("metadetect", False), ("scalar_metadetect", True), ("anacal", True)])
def test_calibrated_profiles(catalog_type, radial_calibration):
    """
    The shears R g of the catalog, calibrated with the response of each stack, give back G_T.
    With radial_calibration the response changes with radius, so each radial bin needs its own.
    """
    select = {"variant_pairs": True}
    if catalog_type == "anacal":
        select["redshift_cut_criterion"] = "catalog_redshift"
    radial = {"r_min": 2.0, "r_max": 9.0, "nbins": NBINS, "bin_units": "arcmin"}
    with tempfile.TemporaryDirectory() as dirname:
        paths = make_cluster_field(dirname, catalog_type, radial_response=radial_calibration)
        run_cluster_stages(dirname, paths, ["binning", "select", "calibrator", "ensemble"], select=select,
                           calibrator={**radial, "radial_calibration": radial_calibration},
                           ensemble={**radial, "shear_calibration": "cluster_stack"})
        profiles = read_profiles(paths["cluster_profiles"])

    for stack in profiles.values():
        profile = stack["clmm_cluster_ensemble"].stacked_data
        assert np.allclose(profile["tangential_comp"], G_T, rtol=1e-6)
        assert np.allclose(profile["cross_comp"], 0, atol=1e-4 * G_T)


def test_calibration_errors():
    radial = {"r_min": 2.0, "r_max": 9.0, "nbins": NBINS, "bin_units": "arcmin"}
    with tempfile.TemporaryDirectory() as dirname:
        paths = make_cluster_field(dirname, "metadetect")
        run_cluster_stages(dirname, paths, ["binning", "select", "calibrator"], select={"variant_pairs": True},
                           calibrator=radial)

        # measured metadetect shears must be calibrated
        with pytest.raises(ValueError, match="must be calibrated"):
            run_cluster_stages(dirname, paths, ["ensemble"], ensemble={**radial, "shear_calibration": "none"})
        # the response must exist and match the radial bins of the profiles
        with pytest.raises(ValueError, match="radial bins"):
            run_cluster_stages(dirname, paths, ["ensemble"], ensemble={**radial, "nbins": NBINS + 1, "shear_calibration": "cluster_stack"})
        # the response must have the weights of the profiles, and metadetect sheared
        # versions have no redshift for Sigma_crit weights
        delta_sigma = {"delta_sigma": True, "redshift_weight_criterion": "ztrue"}
        with pytest.raises(ValueError, match="uniform weights, but the profiles use Sigma_crit"):
            run_cluster_stages(dirname, paths, ["ensemble"], ensemble={**radial, **delta_sigma, "shear_calibration": "cluster_stack"})
        with pytest.raises(ValueError, match="not implemented for the pairs of the sheared"):
            run_cluster_stages(dirname, paths, ["calibrator"], calibrator={**radial, **delta_sigma})
        response = paths["cluster_shear_response"]
        paths["cluster_shear_response"] = "none"
        with pytest.raises(ValueError, match="cluster_shear_response"):
            run_cluster_stages(dirname, paths, ["ensemble"], ensemble={**radial, "shear_calibration": "cluster_stack"})
        paths["cluster_shear_response"] = response

        # a response made with other cluster stacks
        paths["cluster_catalog_tomography"] = dirname + "/other_binning.hdf5"
        run_stage(CLClusterBinningRedshiftRichness, cluster_catalog=paths["cluster_catalog"],
                  cluster_catalog_tomography=paths["cluster_catalog_tomography"], zedge=ZEDGE, richedge=[5.0, 7.0, 20.0])
        with pytest.raises(ValueError, match="another cluster binning"):
            run_cluster_stages(dirname, paths, ["ensemble"], ensemble={**radial, "shear_calibration": "cluster_stack"})

    # Delta Sigma needs a redshift for Sigma_crit
    with tempfile.TemporaryDirectory() as dirname:
        paths = make_cluster_field(dirname, "simple")
        run_cluster_stages(dirname, paths, ["binning", "select"])
        with pytest.raises(ValueError, match="cannot be none"):
            run_cluster_stages(dirname, paths, ["ensemble"], ensemble={**radial, "delta_sigma": True, "redshift_weight_criterion": "none"})

    # a response made for another type of catalog
    with tempfile.TemporaryDirectory() as dir_anacal, tempfile.TemporaryDirectory() as dir_meta:
        anacal = make_cluster_field(dir_anacal, "anacal")
        run_cluster_stages(dir_anacal, anacal, ["binning", "select", "calibrator"], calibrator=radial,
                           select={"variant_pairs": True, "redshift_cut_criterion": "catalog_redshift"})
        paths = make_cluster_field(dir_meta, "metadetect")
        run_cluster_stages(dir_meta, paths, ["binning", "select"])
        paths["cluster_shear_response"] = anacal["cluster_shear_response"]
        with pytest.raises(ValueError, match="anacal catalog"):
            run_cluster_stages(dir_meta, paths, ["ensemble"], ensemble={**radial, "shear_calibration": "cluster_stack"})


@pytest.mark.parametrize("chunk_rows", [100000, 97])
def test_weighted_stack(chunk_rows):
    """
    Sources at several redshifts and clusters with different shears: the stacked
    Delta Sigma is the mean of Sigma_crit g_t over all the sources of a stack with
    weights Sigma_crit^-2, and its sample covariance is the covariance of the
    profiles of its clusters divided by their number.
    """
    r_min, r_max = 2.0, 9.0
    ensemble = {"delta_sigma": True, "redshift_weight_criterion": "ztrue", "bin_units": "arcmin",
                "r_min": r_min, "r_max": r_max, "nbins": NBINS, "cov_type": "sample_covariance", "chunk_rows": chunk_rows}
    with tempfile.TemporaryDirectory() as dirname:
        paths = make_cluster_field(dirname, "simple", varied=True)
        run_cluster_stages(dirname, paths, ["binning", "select", "ensemble"], ensemble=ensemble)
        profiles = read_profiles(paths["cluster_profiles"])
        with h5py.File(paths["cluster_catalog"], "r") as f:
            clusters = {col: f[f"clusters/{col}"][:] for col in ["cluster_id", "ra", "dec", "redshift"]}
        with h5py.File(paths["shear_catalog"], "r") as f:
            source = {col: f[f"shear/{col}"][:] for col in ["ra", "dec", "redshift_true"]}
        with h5py.File(paths["shear_bin_assignments"], "r") as f:
            in_bin = f["bin"][:] >= 0

    edges = np.logspace(np.log10(r_min), np.log10(r_max), NBINS + 1)
    for name, stack in profiles.items():
        ensemble = stack["clmm_cluster_ensemble"]
        z_min, z_max = stack["cluster_bin_edges"]["z_min"], stack["cluster_bin_edges"]["z_max"]
        cluster_profiles = []
        sums = np.zeros((3, NBINS))
        for c in np.flatnonzero((clusters["redshift"] >= z_min) & (clusters["redshift"] < z_max)):
            if int(clusters["cluster_id"][c]) not in np.asarray(ensemble.data["cluster_id"]).astype(int):
                continue
            d = angular_distance_arcmin(clusters["ra"][c], clusters["dec"][c], source["ra"], source["dec"])
            sc = sigma_crit(clusters["redshift"][c], source["redshift_true"])
            delta_sigma = sc * G_T * varied_shear_factor(c)
            w = sc ** -2.0
            profile = []
            for b in range(NBINS):
                sel = in_bin & (d >= edges[b]) & ((d < edges[b + 1]) if b < NBINS - 1 else (d <= edges[b + 1]))
                profile.append(np.sum(w[sel] * delta_sigma[sel]) / np.sum(w[sel]))
                sums[0, b] += np.sum(w[sel] * delta_sigma[sel])
                sums[1, b] += np.sum(w[sel])
                sums[2, b] += np.sum(w[sel] * d[sel])
            cluster_profiles.append(profile)
        cluster_profiles = np.array(cluster_profiles)
        assert len(cluster_profiles) == N_PER_BIN
        assert np.allclose(ensemble.stacked_data["tangential_comp"], sums[0] / sums[1], rtol=1e-6)
        expected_cov = np.cov(cluster_profiles.T, bias=False) / len(cluster_profiles)
        assert np.allclose(ensemble.cov["tan_sc"], expected_cov, rtol=1e-5, atol=0)
        # the radius of each bin is the weighted mean distance of its sources
        assert np.allclose(ensemble.stacked_data["radius"], sums[2] / sums[1], rtol=1e-3)
