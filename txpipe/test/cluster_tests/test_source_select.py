"""
Tests of CLClusterSourceSelect: the pairs it finds are compared with a brute
force search over every cluster and source, for each redshift cut.
"""
import os
import tempfile
import numpy as np
import pytest
import mockmpi
import h5py
from ...extensions.cluster_counts import CLClusterSourceSelect
from ...data_types import FiducialCosmology
from .cluster_mocks import (
    run_stage, write_cluster_catalog, write_source_files, read_pairs, angular_distance_arcmin,
    FIDUCIAL_COSMOLOGY, META_VARIANTS, ANACAL_SUFFIXES,
)

# Clusters: two whose fields overlap (sources behind both), one across RA = 0,
# and one with no sources around it. The second one has z + DELTA_Z inside the
# last tomographic bin, where the tomo_bins cut keeps the last bin.
CLUSTER_RA = np.array([10.0, 10.1, 359.95, 50.0])
CLUSTER_DEC = np.array([0.0, 0.1, -0.1, 0.0])
CLUSTER_Z = np.array([0.3, 0.75, 0.2, 0.4])
CLUSTER_ID = np.array([11, 7, 3, 25])

BIN_EDGES = [0.2, 0.5, 0.8, 1.2]
DELTA_Z = 0.1
MAX_RADIUS = 3.0  # Mpc
MAX_ANGLE = 12.0  # arcmin
PDF_FRACTION = 0.9
PHOTOZ_CRITERIA = ["zmode", "zmean", "zmedian", "pdf"]


def random_sources(rng, n):
    """Sources in two patches, around the first two clusters and across RA = 0."""
    na = n // 2
    ra = np.concatenate([rng.uniform(9.5, 10.8, na), rng.uniform(-0.4, 0.3, n - na) % 360])
    dec = np.concatenate([rng.uniform(-0.5, 0.7, na), rng.uniform(-0.5, 0.3, n - na)])
    z = rng.uniform(0.05, 1.5, n)
    cols = {
        "ra": ra,
        "dec": dec,
        "g1": rng.normal(0, 0.1, n),
        "g2": rng.normal(0, 0.1, n),
        "redshift_true": z,
        "mean_z": z + rng.normal(0, 0.05, n),
        "selection": rng.uniform(size=n) < 0.8,
    }
    cols["bin"] = np.digitize(cols["mean_z"], BIN_EDGES) - 1
    cols["bin"][(cols["mean_z"] < BIN_EDGES[0]) | (cols["mean_z"] >= BIN_EDGES[-1])] = -1
    return cols


def random_photoz(rng, z):
    return {
        "zmode": z + rng.normal(0, 0.05, z.size),
        "zmean": z + rng.normal(0, 0.05, z.size),
        "zmedian": z + rng.normal(0, 0.05, z.size),
        "pdf": z + rng.normal(0, 0.05, z.size),
    }


def theta_max_arcmin(use_radius):
    """The search radius of each cluster, as the stage computes it."""
    if not use_radius:
        return np.full(CLUSTER_Z.size, MAX_ANGLE)
    cosmo = FiducialCosmology(FIDUCIAL_COSMOLOGY, "r").to_ccl()
    d_a = cosmo.angular_diameter_distance(1.0 / (1 + CLUSTER_Z))
    return np.degrees(MAX_RADIUS / d_a) * 60


def behind(criterion, z_cluster, cols, photoz):
    """Whether each source is behind a cluster, for each redshift cut."""
    zmin = z_cluster + DELTA_Z
    if criterion == "ztrue":
        return cols["redshift_true"] > zmin
    if criterion == "catalog_redshift":
        return cols["mean_z"] > zmin
    if criterion in ["zmode", "zmean", "zmedian"]:
        return photoz[criterion] > zmin
    if criterion == "pdf":
        from .cluster_mocks import PDF_Z, PDF_SIGMA
        pdf = np.exp(-0.5 * ((PDF_Z[np.newaxis] - photoz["pdf"][:, np.newaxis]) / PDF_SIGMA) ** 2)
        return pdf[:, PDF_Z > zmin].sum(axis=1) / pdf.sum(axis=1) > PDF_FRACTION
    if criterion == "tomo_bins":
        # The sources in the bins whose lower edge is above z_cluster + delta_z. When that
        # is inside the last bin, the last bin is kept, so that it is not thrown away.
        edges = np.array(BIN_EDGES)
        first_bin = (edges[:-1] > zmin).argmax() if (edges[:-1] > zmin).any() else len(edges) - 1
        if edges[-2] < zmin < edges[-1]:
            first_bin = len(edges) - 2
        return (cols["bin"] >= first_bin) & (cols["bin"] >= 0)
    raise ValueError(criterion)


def brute_force_pairs(cols, photoz, criterion, use_radius, require_tomo_bin):
    """The pairs of each cluster, searching every source."""
    sample = cols["selection"].copy()
    if require_tomo_bin:
        sample &= cols["bin"] >= 0
    pairs = {}
    for cid, ra, dec, z, theta_max in zip(CLUSTER_ID, CLUSTER_RA, CLUSTER_DEC, CLUSTER_Z, theta_max_arcmin(use_radius)):
        d = angular_distance_arcmin(ra, dec, cols["ra"], cols["dec"])
        near = d < theta_max if use_radius else d <= theta_max
        keep = np.flatnonzero(sample & near & behind(criterion, z, cols, photoz))
        pairs[int(cid)] = (keep, d[keep])
    return pairs


def assert_same_pairs(found, expected):
    assert found.keys() == expected.keys()
    for cid in expected:
        rows, dist = found[cid]
        expected_rows, expected_dist = expected[cid]
        assert np.array_equal(rows, expected_rows), f"cluster {cid}"
        assert np.allclose(dist, expected_dist, rtol=0, atol=1e-8)


def run_source_select(dirname, paths, criterion, **config):
    output = os.path.join(dirname, "cluster_shear_selection.hdf5")
    photoz = paths.get("source_photoz_pdfs", "none") if criterion in PHOTOZ_CRITERIA else "none"
    run_stage(
        CLClusterSourceSelect,
        cluster_catalog=paths["cluster_catalog"],
        shear_catalog=paths["shear_catalog"],
        fiducial_cosmology=FIDUCIAL_COSMOLOGY,
        shear_selection=paths["shear_selection"],
        source_photoz_pdfs=photoz,
        shear_bin_assignments=paths["shear_bin_assignments"],
        cluster_shear_selection=output,
        redshift_cut_criterion=criterion,
        redshift_cut_criterion_pdf_fraction=PDF_FRACTION,
        delta_z=DELTA_Z,
        max_radius=MAX_RADIUS,
        max_angle=MAX_ANGLE,
        chunk_rows=500,
        **config,
    )
    return output


# every redshift cut, and the search in arcmin and without the tomographic bin requirement once each
@pytest.mark.parametrize("criterion, use_radius, require_tomo_bin", [
    *[(c, True, True) for c in ["ztrue", "zmode", "zmean", "zmedian", "pdf", "catalog_redshift", "tomo_bins"]],
    ("ztrue", False, True),
    ("ztrue", True, False),
])
def test_pairs_brute_force(criterion, use_radius, require_tomo_bin):
    rng = np.random.default_rng(1)
    cols = random_sources(rng, 3000)
    photoz = random_photoz(rng, cols["redshift_true"])
    with tempfile.TemporaryDirectory() as dirname:
        paths = write_source_files(dirname, "simple", {"": cols}, BIN_EDGES, zphot=photoz)
        paths["cluster_catalog"] = os.path.join(dirname, "cluster_catalog.hdf5")
        write_cluster_catalog(paths["cluster_catalog"], CLUSTER_RA, CLUSTER_DEC, CLUSTER_Z, np.full(4, 20.0), CLUSTER_ID)
        output = run_source_select(dirname, paths, criterion, use_radius=use_radius, require_tomo_bin=require_tomo_bin)
        found = read_pairs(output)

        with h5py.File(output, "r") as f:
            theta_max = f["catalog/cluster_theta_max_arcmin"][:]
            assert not any(k.startswith("index_") for k in f.keys())

    expected = brute_force_pairs(cols, photoz, criterion, use_radius, require_tomo_bin)
    assert_same_pairs(found, expected)
    assert np.allclose(theta_max, theta_max_arcmin(use_radius), rtol=1e-5)
    # the test covers sources behind two clusters, across RA = 0 and a cluster without sources
    assert len(expected[25][0]) == 0
    assert len(expected[3][0]) > 0
    assert np.intersect1d(expected[11][0], expected[7][0]).size > 0


def test_variant_pairs_metadetect():
    """
    Metadetect versions are separate catalogs, with other objects and lengths:
    each version gets its own pairs, from its own positions, cuts and bins.
    """
    rng = np.random.default_rng(2)
    versions = {v: random_sources(rng, n) for v, n in zip(META_VARIANTS, [3000, 2950, 3040, 2990, 3010])}
    with tempfile.TemporaryDirectory() as dirname:
        paths = write_source_files(dirname, "metadetect", versions, BIN_EDGES)
        paths["cluster_catalog"] = os.path.join(dirname, "cluster_catalog.hdf5")
        write_cluster_catalog(paths["cluster_catalog"], CLUSTER_RA, CLUSTER_DEC, CLUSTER_Z, np.full(4, 20.0), CLUSTER_ID)

        output = run_source_select(dirname, paths, "tomo_bins", variant_pairs=True)
        found = {v: read_pairs(output, None if v == "ns" else v) for v in META_VARIANTS}
        main_only = read_pairs(run_source_select(dirname, paths, "tomo_bins"))

    for v in META_VARIANTS:
        assert_same_pairs(found[v], brute_force_pairs(versions[v], None, "tomo_bins", True, True))
    # the main pairs do not change with variant_pairs
    assert_same_pairs(found["ns"], main_only)


def test_variant_pairs_anacal():
    """
    AnaCal versions are columns of the same rows: each version has the
    positions of the catalog, and its own cuts, bin and redshift.
    """
    rng = np.random.default_rng(3)
    base = random_sources(rng, 3000)
    versions = {"": base}
    for suffix in ANACAL_SUFFIXES[1:]:
        v = random_sources(rng, 3000)
        versions[suffix] = {**base, "selection": v["selection"], "bin": v["bin"], "mean_z": v["mean_z"]}

    with tempfile.TemporaryDirectory() as dirname:
        paths = write_source_files(dirname, "anacal", versions, BIN_EDGES)
        paths["cluster_catalog"] = os.path.join(dirname, "cluster_catalog.hdf5")
        write_cluster_catalog(paths["cluster_catalog"], CLUSTER_RA, CLUSTER_DEC, CLUSTER_Z, np.full(4, 20.0), CLUSTER_ID)
        output = run_source_select(dirname, paths, "catalog_redshift", variant_pairs=True)
        found = {suffix: read_pairs(output, suffix[1:] or None) for suffix in ANACAL_SUFFIXES}

    for suffix in ANACAL_SUFFIXES:
        assert_same_pairs(found[suffix], brute_force_pairs(versions[suffix], None, "catalog_redshift", True, True))


def test_input_errors():
    rng = np.random.default_rng(4)
    versions = {v: random_sources(rng, 500) for v in META_VARIANTS}
    with tempfile.TemporaryDirectory() as dirname:
        paths = write_source_files(dirname, "metadetect", versions, BIN_EDGES)
        paths["cluster_catalog"] = os.path.join(dirname, "cluster_catalog.hdf5")
        write_cluster_catalog(paths["cluster_catalog"], CLUSTER_RA, CLUSTER_DEC, CLUSTER_Z, np.full(4, 20.0), CLUSTER_ID)
        # separate version catalogs have other rows than the true redshift of ns
        with pytest.raises(ValueError, match="tomo_bins"):
            run_source_select(dirname, paths, "ztrue", variant_pairs=True)
        # a photo-z cut without a photo-z file
        with pytest.raises(ValueError, match="source_photoz_pdfs"):
            run_stage(
                CLClusterSourceSelect,
                cluster_catalog=paths["cluster_catalog"],
                shear_catalog=paths["shear_catalog"],
                fiducial_cosmology=FIDUCIAL_COSMOLOGY,
                shear_selection=paths["shear_selection"],
                source_photoz_pdfs="none",
                shear_bin_assignments=paths["shear_bin_assignments"],
                cluster_shear_selection=os.path.join(dirname, "out.hdf5"),
                redshift_cut_criterion="zmode",
            )
        # the tomographic bins without a bin file
        paths["shear_bin_assignments"] = "none"
        with pytest.raises(ValueError, match="shear_bin_assignments"):
            run_source_select(dirname, paths, "ztrue")


def core_collect_empty(comm):
    # A cluster with no sources on any process
    stage = CLClusterSourceSelect(
        dict(config={}, cluster_catalog="", fiducial_cosmology="", shear_catalog="", shear_selection="",
             source_photoz_pdfs="", shear_bin_assignments=""),
        comm=comm,
    )
    indices, distances = stage.collect(np.zeros(0, dtype=int), np.zeros(0))
    assert indices.size == 0
    assert distances.size == 0


def test_collect_empty():
    # mockmpi does not implement the Gatherv used for clusters with sources
    mockmpi.mock_mpiexec(2, core_collect_empty)
