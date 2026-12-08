"""
Small fake input files for the tests of the cluster_counts stages.

The files are written by the tests themselves, in a temporary directory, so
that the expected outputs of each stage are known: for example sources on
rings with a pure tangential shear, or sheared versions of a catalog built
with a known response.
"""
import os
import numpy as np
import h5py

# the tests are run from the repository root, like the other TXPipe tests
FIDUCIAL_COSMOLOGY = "data/fiducial_cosmology.yml"

# delta_gamma of TXComputeShearCalibrationMetadetect and CLClusterShearCalibrator:
# the shear difference between the 1p and 1m versions
DELTA_GAMMA = 0.02

META_VARIANTS = ["ns", "1p", "1m", "2p", "2m"]
SCALAR_META_VARIANTS = ["ns", "1p", "1m"]
ANACAL_SUFFIXES = ["", "_1p", "_1m", "_2p", "_2m"]

# The shear (g1, g2) applied to each sheared version: +-0.01, so that 1p and 1m
# differ by DELTA_GAMMA = 0.02
STEP = DELTA_GAMMA / 2
SHEAR_STEP = {
    "ns": (0.0, 0.0),
    "1p": (STEP, 0.0),
    "1m": (-STEP, 0.0),
    "2p": (0.0, STEP),
    "2m": (0.0, -STEP),
}

# redshift grid and width of the fake photo-z PDFs
PDF_Z = np.linspace(0.0, 3.0, 301)
PDF_SIGMA = 0.02


def run_stage(cls, **args):
    """
    Build a stage from its input and output paths and config options,
    run it, and move its outputs to their final names.
    """
    args.setdefault("config", {})
    stage = cls(args)
    stage.run()
    stage.finalize()
    return stage


def write_cluster_catalog(filename, ra, dec, redshift, richness, cluster_id=None):
    n = len(ra)
    if cluster_id is None:
        cluster_id = np.arange(n)
    with h5py.File(filename, "w") as f:
        g = f.create_group("clusters")
        g.create_dataset("cluster_id", data=np.array(cluster_id, dtype=np.int64))
        g.create_dataset("ra", data=np.array(ra, dtype=float))
        g.create_dataset("dec", data=np.array(dec, dtype=float))
        g.create_dataset("redshift", data=np.array(redshift, dtype=float))
        g.create_dataset("redshift_err", data=np.zeros(n))
        g.create_dataset("richness", data=np.array(richness, dtype=float))
        g.create_dataset("richness_err", data=np.zeros(n))
        g.create_dataset("scaleval", data=np.ones(n))


def ring(ra_cluster, dec_cluster, radius_arcmin, n):
    """
    Positions of n objects on a ring around a cluster, and their
    position angle phi measured from the RA direction.
    """
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = radius_arcmin / 60.0
    ra = ra_cluster + r * np.cos(phi) / np.cos(np.radians(dec_cluster))
    dec = dec_cluster + r * np.sin(phi)
    return ra, dec, phi


def tangential_shear(phi, g_t):
    """
    g1, g2 giving a tangential shear g_t around a cluster, for objects at
    position angle phi on a ring, in the celestial convention of CLMM used by
    CLClusterEnsembleProfiles. The flat-sky ring gives a cross shear below
    1e-4 g_t.
    """
    return -g_t * np.cos(2 * phi), -g_t * np.sin(2 * phi)


def angular_distance_arcmin(ra1, dec1, ra2, dec2):
    """Great circle distance in arcmin, for the brute force pair search."""
    ra1, dec1, ra2, dec2 = (np.radians(x) for x in (ra1, dec1, ra2, dec2))
    s = np.sin(0.5 * (dec2 - dec1)) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin(0.5 * (ra2 - ra1)) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(s))) * 60


def sheared_versions(g1, g2, R, versions):
    """
    The shears of sheared versions of a catalog with a response R
    (2x2 matrix): g_v = R @ (g + step_v), so that
    (<g>_1p - <g>_1m) / DELTA_GAMMA = R[:, 0] and the response measured by
    the calculators is R.
    """
    g = np.array([g1, g2], dtype=float)
    out = {}
    for v in versions:
        step = np.array(SHEAR_STEP[v])[:, np.newaxis]
        out[v] = R @ (g + step)
    return out


def write_source_files(dirname, catalog_type, versions, bin_edges, zphot=None):
    """
    Write a shear catalog, its shear_selection and shear_bin_assignments
    files and, with zphot, a qp-style photo-z file, and return their paths.

    versions maps the name of each version of the catalog to a dict of its
    columns: ra, dec, g1, g2 and redshift_true, plus selection (bool), bin
    (int, -1 for no bin) and optionally mean_z.

    - simple: a single version "".
    - metadetect and scalar_metadetect: "ns", "1p", ... as separate
      catalogs, which can have different lengths.
    - anacal: "", "_1p", ... as columns of the same rows. Only the positions,
      shears and true redshift of "" are used, and the other versions give
      their selection, bin and mean_z. The AnaCal response columns are set
      so that the response is R_shape = de_dg, with no detection or
      selection response if the selections are equal.
    """
    paths = {
        "shear_catalog": os.path.join(dirname, "shear_catalog.hdf5"),
        "shear_selection": os.path.join(dirname, "shear_selection.hdf5"),
        "shear_bin_assignments": os.path.join(dirname, "shear_bin_assignments.hdf5"),
    }
    shear_cols = ["ra", "dec", "g1", "g2", "redshift_true", "mean_z"]

    with h5py.File(paths["shear_catalog"], "w") as cat, \
            h5py.File(paths["shear_selection"], "w") as sel, \
            h5py.File(paths["shear_bin_assignments"], "w") as tomo:
        cat_group = cat.create_group("shear")
        cat_group.attrs["catalog_type"] = catalog_type
        sel_group = sel.create_group("shear")
        tomo.attrs["bin_edges"] = np.array(bin_edges, dtype=float)
        tomo.attrs["nbin_source"] = len(bin_edges) - 1

        for name, cols in versions.items():
            n = len(cols["selection"])
            if catalog_type in ["simple", "metadetect", "scalar_metadetect"]:
                prefix = "" if catalog_type == "simple" else f"{name}/"
                for col in shear_cols:
                    if col in cols:
                        cat_group.create_dataset(f"{prefix}{col}", data=np.asarray(cols[col], dtype=float))
                cat_group.create_dataset(f"{prefix}weight", data=np.ones(n))
                sel_group.create_dataset(f"{prefix}selection", data=np.asarray(cols["selection"], dtype=bool))
                tomo.create_dataset(f"{prefix}bin", data=np.asarray(cols["bin"], dtype=np.int16))
            elif catalog_type == "anacal":
                if name == "":
                    for col in ["ra", "dec", "redshift_true"]:
                        cat_group.create_dataset(col, data=np.asarray(cols[col], dtype=float))
                    # e = wsel * e_raw with wsel = 1: the response is de_dg, with no detection response
                    for i in [1, 2]:
                        cat_group.create_dataset(f"e{i}", data=np.asarray(cols[f"g{i}"], dtype=float))
                        cat_group.create_dataset(f"e{i}_raw", data=np.asarray(cols[f"g{i}"], dtype=float))
                        cat_group.create_dataset(f"de{i}_dg{i}", data=np.broadcast_to(cols.get("de_dg", 1.0), n).astype(float))
                        cat_group.create_dataset(f"weight_dg{i}", data=np.zeros(n))
                    cat_group.create_dataset("wsel", data=np.ones(n))
                    cat_group.create_dataset("weight", data=np.ones(n))
                if "mean_z" in cols:
                    cat_group.create_dataset(f"mean_z{name}", data=np.asarray(cols["mean_z"], dtype=float))
                sel_group.create_dataset(f"selection{name}", data=np.asarray(cols["selection"], dtype=bool))
                tomo.create_dataset(f"bin{name}", data=np.asarray(cols["bin"], dtype=np.int16))
            else:
                raise ValueError(f"No fake shear catalog for {catalog_type}")

    if zphot is not None:
        paths["source_photoz_pdfs"] = os.path.join(dirname, "source_photoz_pdfs.hdf5")
        write_photoz_file(paths["source_photoz_pdfs"], zphot)
    return paths


def write_photoz_file(filename, zphot):
    """
    A qp-style photo-z file with Gaussian PDFs centred on zphot["pdf"] and
    the point estimates zphot["zmode"], zphot["zmean"] and zphot["zmedian"].
    """
    pdfs = np.exp(-0.5 * ((PDF_Z[np.newaxis] - np.asarray(zphot["pdf"])[:, np.newaxis]) / PDF_SIGMA) ** 2)
    with h5py.File(filename, "w") as f:
        for col in ["zmode", "zmean", "zmedian"]:
            f.create_dataset(f"ancil/{col}", data=np.asarray(zphot[col], dtype=float))
        f.create_dataset("data/yvals", data=pdfs)
        f.create_dataset("meta/xvals", data=PDF_Z[np.newaxis])


def read_pairs(filename, version=None):
    """
    The pairs of cluster_shear_selection as a dict cluster_id ->
    (sorted source rows, distances in arcmin).
    """
    suffix = "" if version is None else f"_{version}"
    pairs = {}
    with h5py.File(filename, "r") as f:
        cat = f[f"catalog{suffix}"]
        index = f[f"index{suffix}"]
        source_index = index["source_index"][:]
        distance = index["distance_arcmin"][:]
        for cid, start, count in zip(cat["cluster_id"][:], cat["cluster_sample_start"][:], cat["cluster_sample_count"][:]):
            pairs[int(cid)] = (source_index[start:start + count], distance[start:start + count])
    return pairs


# Clusters for the calibrator, ensemble and SACC tests: N_PER_BIN clusters in
# the middle of each redshift-richness bin, one degree apart, each with rings
# of sources from 1.5 to 10 arcmin with a pure tangential shear G_T, all at
# redshift Z_SOURCE, in one tomographic bin. The fields do not overlap, so
# each source is a pair of a single cluster.
ZEDGE = [0.1, 0.3, 0.5]
RICHEDGE = [5.0, 10.0, 20.0]
N_PER_BIN = 3
G_T = 0.05
Z_SOURCE = 1.0
SOURCE_BIN_EDGES = [0.6, 1.5]
RING_RADII = np.geomspace(1.5, 10.0, 12)
N_PER_RING = 24
# source redshifts of the rings of the varied fields
VARIED_Z_SOURCE = [0.8, 1.0, 1.4]


def sigma_crit(z_cluster, z_source=Z_SOURCE):
    """Sigma_crit of the fiducial cosmology, with CLMM as in the cluster stages."""
    import clmm.cosmology.ccl
    from ...data_types import FiducialCosmology
    cosmo = clmm.cosmology.ccl.CCLCosmology()
    cosmo.set_be_cosmo(FiducialCosmology(FIDUCIAL_COSMOLOGY, "r").to_ccl())
    return cosmo.eval_sigma_crit(z_cluster, z_source)


def varied_shear_factor(c):
    """The tangential shear of cluster c of a varied field, in units of G_T."""
    return 1.0 + 0.15 * c


# the response of the fake catalogs: a matrix for metadetect, a number for AnaCal
R_METADETECT = np.array([[0.8, 0.03], [0.02, 0.7]])
R_ANACAL = 0.75


def make_cluster_field(dirname, catalog_type, n_per_bin=None, seed=0, varied=False, radial_response=False,
                       other_lengths=False):
    """
    Write a fake cluster catalog and shear catalog, where the right answer of
    each stage is known, and return a dict of their paths.

    Each cluster is surrounded by rings of sources, all with the same tangential
    shear G_T. A random 10% of the sources have no tomographic bin.

    - simple: the catalog shears are G_T, so the profile must be G_T.
    - metadetect, scalar_metadetect, anacal: the catalog shears are R times the
      true shear, and the sheared versions are made with the same R
      (R_METADETECT or R_ANACAL). The response of every stack must be R, and
      the calibrated profile must be G_T.

    Options:
    - varied: the source redshift changes from ring to ring and G_T from cluster
      to cluster, for the Sigma_crit weights and the scatter between clusters.
    - radial_response: R grows from ring to ring (times 1 + 0.1 k for ring k), so
      that each radial bin has its own response.
    - other_lengths (metadetect): the 1m catalog loses the objects with no
      tomographic bin, so it has other rows than ns, as real metadetect
      versions. The sources and the response R do not change.
    """
    rng = np.random.default_rng(seed)
    if n_per_bin is None:
        n_per_bin = {(i, j): N_PER_BIN for i in range(len(ZEDGE) - 1) for j in range(len(RICHEDGE) - 1)}
    cluster_z = []
    cluster_richness = []
    for (i, j), n in n_per_bin.items():
        cluster_z += [0.5 * (ZEDGE[i] + ZEDGE[i + 1])] * n
        cluster_richness += [0.5 * (RICHEDGE[j] + RICHEDGE[j + 1])] * n
    ncluster = len(cluster_z)
    cluster_ra = 20.0 + 1.0 * np.arange(ncluster)
    cluster_dec = np.zeros(ncluster)
    paths = {"cluster_catalog": os.path.join(dirname, "cluster_catalog.hdf5")}
    write_cluster_catalog(paths["cluster_catalog"], cluster_ra, cluster_dec, cluster_z, cluster_richness)

    ra, dec, g1, g2, z, factor = [], [], [], [], [], []
    for c in range(ncluster):
        for k, radius in enumerate(RING_RADII):
            r, d, phi = ring(cluster_ra[c], cluster_dec[c], radius, N_PER_RING)
            e1, e2 = tangential_shear(phi, G_T * (varied_shear_factor(c) if varied else 1.0))
            ra.append(r)
            dec.append(d)
            g1.append(e1)
            g2.append(e2)
            z.append(np.full(r.size, VARIED_Z_SOURCE[k % len(VARIED_Z_SOURCE)] if varied else Z_SOURCE))
            factor.append(np.full(r.size, 1.0 + 0.1 * k if radial_response else 1.0))
    ra, dec, g1, g2, z, factor = (np.concatenate(x) for x in (ra, dec, g1, g2, z, factor))
    n = ra.size
    source_bin = np.where(rng.uniform(size=n) < 0.1, -1, 0)
    base = {"ra": ra, "dec": dec, "redshift_true": z, "mean_z": z, "bin": source_bin}

    if catalog_type == "simple":
        versions = {"": {**base, "g1": g1, "g2": g2, "selection": np.ones(n, dtype=bool)}}
    elif catalog_type in ["metadetect", "scalar_metadetect"]:
        variants = META_VARIANTS if catalog_type == "metadetect" else SCALAR_META_VARIANTS
        R = R_METADETECT if catalog_type == "metadetect" else np.eye(2) * R_METADETECT[0, 0]
        shears = sheared_versions(g1, g2, R, variants)
        versions = {v: {**base, "g1": factor * shears[v][0], "g2": factor * shears[v][1],
                        "selection": np.ones(n, dtype=bool)} for v in variants}
        if other_lengths:
            versions["1m"] = {key: col[source_bin >= 0] for key, col in versions["1m"].items()}
    elif catalog_type == "anacal":
        versions = {"": {**base, "g1": R_ANACAL * factor * g1, "g2": R_ANACAL * factor * g2,
                       "selection": np.ones(n, dtype=bool), "de_dg": R_ANACAL * factor}}
        for suffix in ANACAL_SUFFIXES[1:]:
            versions[suffix] = {"selection": np.ones(n, dtype=bool), "bin": source_bin, "mean_z": z}
    else:
        raise ValueError(f"No cluster field for {catalog_type}")

    paths.update(write_source_files(dirname, catalog_type, versions, SOURCE_BIN_EDGES))
    paths["fiducial_cosmology"] = FIDUCIAL_COSMOLOGY
    return paths


def run_cluster_stages(dirname, paths, stages, select=None, calibrator=None, ensemble=None):
    """
    Run the cluster stages in stages (binning, select, calibrator, ensemble)
    on the files of make_cluster_field, with the config options in the
    dicts select, calibrator and ensemble, and add their outputs to paths.
    """
    from ...extensions.cluster_counts import (
        CLClusterBinningRedshiftRichness, CLClusterSourceSelect, CLClusterShearCalibrator, CLClusterEnsembleProfiles,
    )
    for tag in ["cluster_catalog_tomography", "cluster_shear_selection", "cluster_shear_response",
                "cluster_source_quantities"]:
        paths.setdefault(tag, os.path.join(dirname, f"{tag}.hdf5"))
    paths.setdefault("cluster_profiles", os.path.join(dirname, "cluster_profiles.pkl"))
    paths.setdefault("source_photoz_pdfs", "none")

    def inputs(cls):
        return {tag: paths[tag] for tag, _ in cls.inputs + cls.outputs}

    if "binning" in stages:
        run_stage(CLClusterBinningRedshiftRichness, **inputs(CLClusterBinningRedshiftRichness),
                  zedge=ZEDGE, richedge=RICHEDGE)
    if "select" in stages:
        config = {"redshift_cut_criterion": "tomo_bins", "delta_z": 0.1, "use_radius": False, "max_angle": 12.0,
                  **(select or {})}
        run_stage(CLClusterSourceSelect, **inputs(CLClusterSourceSelect), **config)
    if "calibrator" in stages:
        config = {"r_min": 1.0, "r_max": 12.0, "nbins": 3, "bin_units": "arcmin", "delta_gamma": DELTA_GAMMA,
                  "n_bootstrap": 10, **(calibrator or {})}
        run_stage(CLClusterShearCalibrator, **inputs(CLClusterShearCalibrator), **config)
    if "ensemble" in stages:
        config = {"r_min": 1.0, "r_max": 12.0, "nbins": 3, "bin_units": "arcmin", "delta_sigma": False,
                  "redshift_weight_criterion": "none", "cov_type": "sample_covariance", **(ensemble or {})}
        run_stage(CLClusterEnsembleProfiles, **inputs(CLClusterEnsembleProfiles), **config)
    return paths
