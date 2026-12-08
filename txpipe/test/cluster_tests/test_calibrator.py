"""
Tests of CLClusterShearCalibrator: it must give back the response the fake
catalogs are built with.
"""
import tempfile
import numpy as np
import pytest
import h5py
from .cluster_mocks import (
    make_cluster_field, run_cluster_stages, read_pairs, sigma_crit, R_METADETECT,
    R_ANACAL, RING_RADII, N_PER_RING, N_PER_BIN, ZEDGE, RICHEDGE,
)

R_TRUE = {"metadetect": R_METADETECT, "scalar_metadetect": R_METADETECT[0, 0], "anacal": R_ANACAL}


def read_response(filename):
    with h5py.File(filename, "r") as f:
        g = f["calibration"]
        # the stacks without sources have no response
        return {name: (g[name]["R"][:], g[name]["R_err"][:], dict(g[name].attrs)) for name in g.keys() if "R" in g[name]}


# each catalog type once, and radial_calibration on and off (test_calibrated_profiles
# of test_ensemble.py runs the other combinations)
@pytest.mark.parametrize("catalog_type, radial_calibration", [("metadetect", True), ("scalar_metadetect", False), ("anacal", False)])
def test_known_response(catalog_type, radial_calibration):
    """
    The response of every stack (and radial bin) is the one of the catalog. The metadetect
    1m catalog has other rows than ns, so its pairs must be its own (variant_pairs).
    """
    with tempfile.TemporaryDirectory() as dirname:
        paths = make_cluster_field(dirname, catalog_type, other_lengths=catalog_type == "metadetect")
        select = {"variant_pairs": True}
        if catalog_type == "anacal":
            select["redshift_cut_criterion"] = "catalog_redshift"
        run_cluster_stages(dirname, paths, ["binning", "select", "calibrator"], select=select,
                           calibrator={"radial_calibration": radial_calibration})
        response = read_response(paths["cluster_shear_response"])

    nbin = (len(ZEDGE) - 1) * (len(RICHEDGE) - 1)
    assert len(response) == nbin
    for name, (R, R_err, attrs) in response.items():
        assert attrs["n_clusters"] == N_PER_BIN
        # the sources with a tomographic bin, all inside [r_min, r_max]
        assert 0.8 * N_PER_BIN * RING_RADII.size * N_PER_RING < attrs["n_sources"] < N_PER_BIN * RING_RADII.size * N_PER_RING
        expected = np.broadcast_to(R_TRUE[catalog_type], R.shape[1:] if radial_calibration else R.shape)
        for r in (R if radial_calibration else [R]):
            assert np.allclose(r, expected, rtol=0, atol=1e-10)
        # every bootstrap resampling has the same response
        assert np.allclose(R_err, 0, atol=1e-10)


def test_without_variant_pairs():
    """
    Without the pairs of the sheared versions every version uses the pairs of
    the main catalog, with a warning. The response is then the mean of
    (g_1p - g_1m) / delta_gamma over those pairs.
    """
    with tempfile.TemporaryDirectory() as dirname:
        paths = make_cluster_field(dirname, "metadetect")
        with pytest.warns(UserWarning, match="variant_pairs"):
            run_cluster_stages(dirname, paths, ["binning", "select", "calibrator"])
        response = read_response(paths["cluster_shear_response"])
    assert len(response) > 0
    for R, _, _ in response.values():
        assert np.allclose(R, R_METADETECT, rtol=0, atol=1e-10)


def test_sigma_crit_weights():
    """
    With delta_sigma, the response is the mean over the pairs with the
    Sigma_crit^-2 weights of the Delta Sigma profiles. AnaCal sources with
    their own shape response give the weighted mean of it, and a response that
    is the same for every source is not changed by the weights.
    """
    weights = {"delta_sigma": True, "redshift_weight_criterion": "ztrue"}
    with tempfile.TemporaryDirectory() as dirname:
        paths = make_cluster_field(dirname, "anacal", varied=True)
        with h5py.File(paths["shear_catalog"], "r+") as f:
            de_dg = np.random.default_rng(1).uniform(0.6, 0.9, f["shear/ra"].size)
            f["shear/de1_dg1"][:] = f["shear/de2_dg2"][:] = de_dg
            z_source = f["shear/redshift_true"][:]
        run_cluster_stages(dirname, paths, ["binning", "select", "calibrator"], calibrator=weights,
                           select={"variant_pairs": True, "redshift_cut_criterion": "catalog_redshift"})
        response = read_response(paths["cluster_shear_response"])
        pairs = read_pairs(paths["cluster_shear_selection"])
        with h5py.File(paths["cluster_catalog_tomography"], "r") as f:
            stacks = {name: (g["cluster_id"][:], g["redshift"][:]) for name, g in f["cluster_bin"].items()}

    for name, (cluster_id, z_cluster) in stacks.items():
        sources = np.concatenate([pairs[int(c)][0] for c in cluster_id])
        w = np.concatenate([sigma_crit(z, z_source[pairs[int(c)][0]]) ** -2.0 for c, z in zip(cluster_id, z_cluster)])
        assert np.isclose(response[name][0], np.sum(w * de_dg[sources]) / np.sum(w), rtol=1e-10, atol=0)

    with tempfile.TemporaryDirectory() as dirname:
        paths = make_cluster_field(dirname, "metadetect", varied=True)
        with pytest.warns(UserWarning, match="variant_pairs"):
            run_cluster_stages(dirname, paths, ["binning", "select", "calibrator"], calibrator=weights)
        response = read_response(paths["cluster_shear_response"])
        assert len(response) > 0
        for R, _, _ in response.values():
            assert np.allclose(R, R_METADETECT, rtol=0, atol=1e-10)
