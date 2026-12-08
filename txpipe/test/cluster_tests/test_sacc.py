"""Tests of CLClusterSACC, on the profiles of the ring sources of the ensemble tests."""
import os
import pickle
import tempfile
import numpy as np
import pytest
from ...extensions.cluster_counts import CLClusterSACC
from .cluster_mocks import make_cluster_field, run_cluster_stages, run_stage, ZEDGE, RICHEDGE, N_PER_BIN

NBINS = 3
COV_KEY = {"sample_covariance": "tan_sc", "bootstrap_covariance": "tan_bs"}


def make_sacc(dirname, delta_sigma=False, cov_type="sample_covariance", n_per_bin=None):
    # clusters with different shears, so that the covariance of the profiles is not zero
    paths = make_cluster_field(dirname, "simple", n_per_bin=n_per_bin, varied=True)
    ensemble = {"delta_sigma": delta_sigma, "redshift_weight_criterion": "ztrue" if delta_sigma else "none",
                "r_min": 2.0, "r_max": 9.0, "nbins": NBINS, "bin_units": "arcmin", "cov_type": cov_type,
                "bootstrap_nboot": 10}
    run_cluster_stages(dirname, paths, ["binning", "select", "ensemble"], ensemble=ensemble)
    sacc_file = os.path.join(dirname, "cluster_sacc_catalog.sacc")
    run_stage(CLClusterSACC, cluster_profiles=paths["cluster_profiles"], cluster_sacc_catalog=sacc_file,
              cov_component=COV_KEY[cov_type], survey_name="mock_survey", area=10.0)
    return sacc_file, paths


@pytest.mark.parametrize("delta_sigma, cov_type", [(False, "sample_covariance"), (True, "bootstrap_covariance")])
def test_cluster_sacc(delta_sigma, cov_type):
    import sacc
    with tempfile.TemporaryDirectory() as dirname:
        sacc_file, paths = make_sacc(dirname, delta_sigma, cov_type)
        s = sacc.Sacc.load_fits(sacc_file)
        profiles = pickle.load(open(paths["cluster_profiles"], "rb"))

    nz = len(ZEDGE) - 1
    nr = len(RICHEDGE) - 1
    # one count per (redshift, richness) bin
    counts = s.get_data_points(sacc.standard_types.cluster_counts)
    assert len(counts) == nz * nr
    assert all(d.value == N_PER_BIN for d in counts)

    # one profile point per (redshift, richness, radius) bin, of the right type
    shear_type, other_type = sacc.standard_types.cluster_shear, sacc.standard_types.cluster_delta_sigma
    if delta_sigma:
        shear_type, other_type = other_type, shear_type
    points = s.get_data_points(shear_type)
    assert len(points) == nz * nr * NBINS
    assert len(s.get_data_points(other_type)) == 0

    # tracers for the bins and the survey
    assert s.tracers["mock_survey"].sky_area == 10.0
    for i in range(nz):
        t = s.tracers[f"bin_z_{i}"]
        assert (t.lower, t.upper) == (ZEDGE[i], ZEDGE[i + 1])
    for j in range(nr):
        t = s.tracers[f"bin_rich_{j}"]
        assert np.isclose(t.lower, np.log10(RICHEDGE[j]))
        assert np.isclose(t.upper, np.log10(RICHEDGE[j + 1]))

    # block diagonal covariance with the Poisson counts first
    n = nz * nr * (1 + NBINS)
    cov = s.covariance.dense
    assert cov.shape == (n, n)
    assert np.allclose(np.diag(cov)[s.indices(sacc.standard_types.cluster_counts)], N_PER_BIN)

    # the profile and covariance of each stack are those of its ensemble
    for name, stack in profiles.items():
        i, j = name.split("_")[2], name.split("_")[4]
        index = [s.indices(shear_type, ("mock_survey", f"bin_rich_{j}", f"bin_z_{i}", f"radius_{k}"))[0] for k in range(NBINS)]
        ensemble = stack["clmm_cluster_ensemble"]
        assert np.allclose(s.mean[index], ensemble.stacked_data["tangential_comp"], rtol=1e-12)
        block = ensemble.cov[f"tan_{COV_KEY[cov_type].split('_')[1]}"]
        assert np.abs(block).max() > 0
        assert np.allclose(cov[np.ix_(index, index)], block, rtol=1e-12, atol=0)


def test_cluster_sacc_bin_without_ensemble():
    # A bin with a single cluster has no ensemble profile, and the stage
    # should say which bin is the problem
    n_per_bin = {(0, 0): 3, (0, 1): 3, (1, 0): 3, (1, 1): 1}
    with tempfile.TemporaryDirectory() as dirname:
        with pytest.raises(ValueError, match="bin_zbin_1_richbin_1"):
            make_sacc(dirname, n_per_bin=n_per_bin)
