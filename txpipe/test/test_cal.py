from ..calibration.calibration_utils import (
    MeanShearInBins,
    MetacalCalculator,
    MetaDetectCalculator,
    ScalarMetaDetectCalculator,
    MetaCalibrator,
    NullCalibrator,
    AnaCalCalculator
)

import numpy as np
import mockmpi


def select_all_bool(data):
    return np.repeat(True, data["g2"].size)


def select_all_index(data):
    return np.arange(data["g2"].size)


def select_all_where(data):
    # we just want to select everything here too
    return np.where(data["g2"] * 0 == 0)

def select_all_anacal(data):
    return np.repeat(True, data["e2"].size)



def core_metacal(comm):
    delta_gamma = 0.02

    nproc = 1 if comm is None else comm.size

    N = 10
    g1_true = np.random.normal(0, 0.1, size=N)
    g2_true = np.random.normal(0, 0.1, size=N)
    g_true = np.array([g1_true, g2_true])
    R_true = np.array([[0.9, 0.1], [0.07, 0.8]])
    g = R_true @ g_true
    g_1p = R_true @ (g_true + 0.5 * delta_gamma * np.array([+1, 0])[:, np.newaxis])
    g_1m = R_true @ (g_true + 0.5 * delta_gamma * np.array([-1, 0])[:, np.newaxis])
    g_2p = R_true @ (g_true + 0.5 * delta_gamma * np.array([0, +1])[:, np.newaxis])
    g_2m = R_true @ (g_true + 0.5 * delta_gamma * np.array([0, -1])[:, np.newaxis])
    weight = np.ones(N)

    data = {
        "g1": g[0],
        "g1_1p": g_1p[0],
        "g1_1m": g_1m[0],
        "g1_2p": g_2p[0],
        "g1_2m": g_2m[0],
        "g2": g[1],
        "g2_1p": g_1p[1],
        "g2_1m": g_1m[1],
        "g2_2p": g_2p[1],
        "g2_2m": g_2m[1],
        "weight": weight,
    }

    # test each type of selector
    for sel in [select_all_bool, select_all_where, select_all_index]:
        cal = MetacalCalculator(select_all_bool, delta_gamma)
        cal.add_data(data)
        stats = cal.collect(comm, allgather=True)
        calibrator = stats.calibrator

        assert isinstance(calibrator, MetaCalibrator)
        assert np.allclose(calibrator.R, R_true)
        assert np.allclose(calibrator.R_sel, 0.0)
        assert stats.source_count == N * nproc

    # equal non-unit weights - everything should be the same.
    data["weight"] *= 0.5
    # test each type of selector
    for sel in [select_all_bool, select_all_where, select_all_index]:
        cal = MetacalCalculator(sel, delta_gamma)
        cal.add_data(data)
        stats = cal.collect(comm, allgather=True)
        calibrator = stats.calibrator

        assert np.allclose(calibrator.R, R_true)
        assert np.allclose(calibrator.R_sel, 0.0)
        assert stats.source_count == N * nproc

    # random weights.  since R is constant this should still be the same
    data["weight"] = np.random.uniform(0, 1, size=N)
    # test each type of selector
    for sel in [select_all_bool, select_all_where, select_all_index]:
        cal = MetacalCalculator(sel, delta_gamma)
        cal.add_data(data)
        stats = cal.collect(comm, allgather=True)
        calibrator = stats.calibrator
        # print("R = ", calibrator.R)

        assert np.allclose(calibrator.R, R_true)
        assert np.allclose(calibrator.R_sel, 0.0)
        assert stats.source_count == N * nproc


def core_metadet(comm):
    delta_gamma = 0.02

    nproc = 1 if comm is None else comm.size

    N = 10
    g1_true = np.random.normal(0, 0.1, size=N)
    g2_true = np.random.normal(0, 0.1, size=N)
    g_true = np.array([g1_true, g2_true])
    R_true = np.array([[0.9, 0.1], [0.07, 0.8]])
    g = R_true @ g_true
    g_1p = R_true @ (g_true + 0.5 * delta_gamma * np.array([+1, 0])[:, np.newaxis])
    g_1m = R_true @ (g_true + 0.5 * delta_gamma * np.array([-1, 0])[:, np.newaxis])
    g_2p = R_true @ (g_true + 0.5 * delta_gamma * np.array([0, +1])[:, np.newaxis])
    g_2m = R_true @ (g_true + 0.5 * delta_gamma * np.array([0, -1])[:, np.newaxis])
    weight = np.ones(N)

    data = {
        "ns/g1": g[0],
        "1p/g1": g_1p[0],
        "1m/g1": g_1m[0],
        "2p/g1": g_2p[0],
        "2m/g1": g_2m[0],
        "ns/g2": g[1],
        "1p/g2": g_1p[1],
        "1m/g2": g_1m[1],
        "2p/g2": g_2p[1],
        "2m/g2": g_2m[1],
        "ns/weight": weight.copy(),
        "1p/weight": weight.copy(),
        "1m/weight": weight.copy(),
        "2p/weight": weight.copy(),
        "2m/weight": weight.copy(),
    }

    # test each type of selector
    for sel in [select_all_bool, select_all_where, select_all_index]:
        cal = MetaDetectCalculator(sel, delta_gamma)
        cal.add_data(data)
        stats = cal.collect(comm, allgather=True)
        calibrator = stats.calibrator

        assert np.allclose(calibrator.R, R_true)
        assert np.allclose(calibrator.R_sel, 0.0)
        assert stats.source_count == N * nproc


    # Also check that we can do this variant by variant instead
    # of all at once
    for sel in [select_all_bool, select_all_where, select_all_index]:
        cal = MetaDetectCalculator(sel, delta_gamma)
        for variant in ["ns", "1p", "1m", "2p", "2m"]:
            data_v = {k: v for k, v in data.items() if k.startswith(variant)}
            print(data_v)
            cal.add_data(data_v)
        stats = cal.collect(comm, allgather=True)
        calibrator = stats.calibrator

        assert np.allclose(calibrator.R, R_true)
        assert np.allclose(calibrator.R_sel, 0.0)
        assert stats.source_count == N * nproc



    # equal non-unit weights - everything should be the same.
    data["ns/weight"] *= 0.5
    data["1p/weight"] *= 0.5
    data["1m/weight"] *= 0.5
    data["2p/weight"] *= 0.5
    data["2m/weight"] *= 0.5
    print('weight = ', data['1p/weight'])

    # test each type of selector
    for sel in [select_all_bool, select_all_where, select_all_index]:
        cal = MetaDetectCalculator(sel, delta_gamma)
        cal.add_data(data)
        stats = cal.collect(comm, allgather=True)
        calibrator = stats.calibrator
        # print("R = ", calibrator.R)
        assert np.allclose(calibrator.R_sel, 0.0)
        assert stats.source_count == N * nproc


def core_anacal(comm):
    # Half-step convention: each ±1 variant is at ±delta_gamma from baseline,
    # matching xlens' photoZPipe DISTORTIONS (±0.01) and the on-disk zmode
    # variants in the merged catalog.  Not to be confused with metacal, where
    # delta_gamma above is the full 1p−1m separation (0.02 there).
    delta_gamma = 0.01
    nproc = 1 if comm is None else comm.size
    N = 10

    R_shape_true = 0.4 # known test value
    R_weight_true = 0.3

    # Convention A: TXIngestAnacal exposes the pre-multiplied observable
    # "e1"/"e2" (= wsel · e_raw), plus separate "e1_raw"/"e2_raw" and "wsel"
    # columns.  With wsel=1 uniformly (as in this test) the pre-multiplied
    # and raw shapes coincide, and Σweight_dg·e / Σweight equals the plain
    # ⟨weight_dg · e_raw⟩ that the new R_detect accumulator computes.
    e1 = np.random.normal(0, 0.1, size=N)
    e2 = np.random.normal(0, 0.1, size=N)
    base_data = {
        "e1": e1,
        "e2": e2,
        "e1_raw": e1,
        "e2_raw": e2,
        "wsel": np.ones(N),
        "weight": np.ones(N),
        "weight_dg1": np.zeros(N),
        "weight_dg2": np.zeros(N),
        "de1_dg1": np.zeros(N),
        "de2_dg2": np.zeros(N),
        "m00": np.ones(N),
        "m20": np.ones(N),
        "dm00_dg1": np.zeros(N),
        "dm00_dg2": np.zeros(N),
        "dm20_dg1": np.zeros(N),
        "dm20_dg2": np.zeros(N),
        "n_mask_base": np.zeros(N)
    }

    # case 1: pure shape response
    data = {**base_data, "de1_dg1": np.full(N, R_shape_true), "de2_dg2": np.full(N, R_shape_true)}
    cal = AnaCalCalculator(select_all_anacal, delta_gamma)
    cal.add_data(data)
    stats = cal.collect(comm, allgather=True)
    assert np.allclose(stats.calibrator.R, R_shape_true)
    assert stats.source_count == N * nproc

    # case 2: pure weight-bias response
    data = {**base_data, "weight_dg1": np.full(N, R_weight_true), "weight_dg2": np.full(N, R_weight_true)}
    cal = AnaCalCalculator(select_all_anacal, delta_gamma)
    cal.add_data(data)
    stats = cal.collect(comm, allgather=True)
    expected_R_weight = 0.5 * (np.sum(data["weight_dg1"] * data["e1"]) +
                               np.sum(data["weight_dg2"] * data["e2"])) / np.sum(data["weight"])
    assert np.allclose(stats.calibrator.R, expected_R_weight)

    # Case 3: both contributions add correctly
    data = {**base_data,
            "de1_dg1": np.full(N, R_shape_true),
            "de2_dg2": np.full(N, R_shape_true),
            "weight_dg1": np.full(N, R_weight_true),
            "weight_dg2": np.full(N, R_weight_true),
            }
    cal = AnaCalCalculator(select_all_anacal, delta_gamma)
    cal.add_data(data)
    stats = cal.collect(comm, allgather=True)
    expected_R_weight = 0.5 * (np.sum(data["weight_dg1"] * data["e1"]) +
                               np.sum(data["weight_dg2"] * data["e2"])) / np.sum(data["weight"])
    assert np.allclose(stats.calibrator.R, R_shape_true + expected_R_weight)

    # Case 4: per-object weights (weight_col) in the shape and detection responses
    w = np.random.uniform(0.5, 2.0, size=N)
    de = np.random.uniform(0.2, 0.6, size=N)
    data = {**base_data, "de1_dg1": de, "de2_dg2": de,
            "weight_dg1": np.full(N, R_weight_true), "weight_dg2": np.full(N, R_weight_true), "w": w}
    cal = AnaCalCalculator(select_all_anacal, delta_gamma, weight_col="w")
    cal.add_data(data)
    stats = cal.collect(comm, allgather=True)
    expected_R = np.sum(w * de) / np.sum(w) + 0.5 * R_weight_true * np.sum(w * (e1 + e2)) / np.sum(w)
    assert np.allclose(stats.calibrator.R, expected_R)

    # Case 5: weighted selection response, with the weights of each sheared sample (w_1p, ...)
    selections = {f"selection{s}": np.random.uniform(size=N) < 0.7 for s in ["", "_1p", "_1m", "_2p", "_2m"]}
    weights = {f"w{s}": np.random.uniform(0.5, 2.0, size=N) for s in ["", "_1p", "_1m", "_2p", "_2m"]}
    data = {**base_data, **selections, **weights}
    cal = AnaCalCalculator(lambda d: d["selection"], delta_gamma, weight_col="w")
    cal.add_data(data)
    stats = cal.collect(comm, allgather=True)
    def mean(e, s):
        return np.sum(weights[f"w{s}"] * e * selections[f"selection{s}"]) / np.sum(weights[f"w{s}"] * selections[f"selection{s}"])
    expected_R = 0.5 * (mean(e1, "_1p") - mean(e1, "_1m") + mean(e2, "_2p") - mean(e2, "_2m")) / (2 * delta_gamma)
    assert np.allclose(stats.calibrator.R, expected_R)

def core_scalar_metadet(comm):
    delta_gamma = 0.02

    nproc = 1 if comm is None else comm.size

    N = 10
    g1_true = np.random.normal(0, 0.1, size=N)
    g2_true = np.random.normal(0, 0.1, size=N)
    g_true = np.array([g1_true, g2_true])
    R_true = 1.3
    R_matrix = np.eye(2) * R_true
    g = R_matrix @ g_true
    g_1p = R_matrix @ (g_true + 0.5 * delta_gamma * np.array([+1, 0])[:, np.newaxis])
    g_1m = R_matrix @ (g_true + 0.5 * delta_gamma * np.array([-1, 0])[:, np.newaxis])
    weight = np.ones(N)

    data = {
        "ns/g1": g[0],
        "1p/g1": g_1p[0],
        "1m/g1": g_1m[0],
        "ns/g2": g[1],
        "1p/g2": g_1p[1],
        "1m/g2": g_1m[1],
        "ns/weight": weight.copy(),
        "1p/weight": weight.copy(),
        "1m/weight": weight.copy(),
    }

    # test each type of selector
    for sel in [select_all_bool, select_all_where, select_all_index]:
        cal = ScalarMetaDetectCalculator(sel, delta_gamma)
        for variant in ["ns", "1p", "1m"]:
            data_v = {k: v for k, v in data.items() if k.startswith(variant)}
            cal.add_data(data_v)
        stats = cal.collect(comm, allgather=True)
        calibrator = stats.calibrator

        assert np.allclose(calibrator.R, R_true)
        assert stats.source_count == N * nproc

    # test each type of selector
    for sel in [select_all_bool, select_all_where, select_all_index]:
        cal = ScalarMetaDetectCalculator(sel, delta_gamma)
        cal.add_data(data)
        stats = cal.collect(comm, allgather=True)
        calibrator = stats.calibrator

        assert np.allclose(calibrator.R, R_true)
        assert stats.source_count == N * nproc

    # equal non-unit weights - everything should be the same.
    data["ns/weight"] *= 0.5
    data["1p/weight"] *= 0.5
    data["1m/weight"] *= 0.5
    print('weight = ', data['1p/weight'])

    # test each type of selector
    for sel in [select_all_bool, select_all_where, select_all_index]:
        cal = ScalarMetaDetectCalculator(sel, delta_gamma)
        cal.add_data(data)
        stats = cal.collect(comm, allgather=True)
        calibrator = stats.calibrator
        # print("R = ", calibrator.R)
        assert stats.source_count == N * nproc
        assert np.allclose(calibrator.R, R_true)



def test_metacalibrator_serial():
    core_metacal(None)


def test_metadetect_serial():
    core_metadet(None)

def test_anacal_serial():
    core_anacal(None)

def test_scalar_metadetect_serial():
    core_scalar_metadet(None)


def test_metadetect_parallel():
    mockmpi.mock_mpiexec(2, core_metadet)
    mockmpi.mock_mpiexec(10, core_metadet)

def test_scalar_metadetect_parallel():
    mockmpi.mock_mpiexec(2, core_scalar_metadet)
    mockmpi.mock_mpiexec(10, core_scalar_metadet)


def test_mean_shear_no_weights():
    name = "x"
    limits = [-1.0, 0.0, 1.0]
    delta_gamma = 0.02

    # equal weights
    b1 = MeanShearInBins(name, limits, delta_gamma)

    # fake data set in two bins, with the x values in the middle
    # of the bins and the g1, g2 some fixed simple values, with metacal
    # factors perfectly applied
    data = {
        "x": np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5]),
        "x_1p": np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5]),
        "x_1m": np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5]),
        "x_2p": np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5]),
        "x_2m": np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5]),
        "g1": np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]),
        "g1_1p": np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]) + 0.5 * delta_gamma,
        "g1_1m": np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]) - 0.5 * delta_gamma,
        "g1_2p": np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]),
        "g1_2m": np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]),
        "g2": 2 * np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]),
        "g2_1p": 2 * np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]),
        "g2_1m": 2 * np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]),
        "g2_2p": 2 * np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]) + 0.5 * delta_gamma,
        "g2_2m": 2 * np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3]) - 0.5 * delta_gamma,
        "weight": np.array([1, 1, 1, 1, 1, 1, 1, 1]),
    }
    b1.add_data(data)

    mu, g1, g2, sigma1, sigma2 = b1.collect()
    assert np.allclose(mu, [-0.5, 0.5])
    assert np.allclose(g1, [-0.5, 0.5])
    assert np.allclose(g2, [-1.0, 1.0])

    # using var([0.7, 0.6, 0.4, 0.3]) == var([-0.2, -0.1, 0.1, 0.2])
    # this should equal the sigma (error on the mean) from the numbers above.
    expected_sigma1 = np.std([-0.2, -0.1, 0.1, 0.2]) / np.sqrt(4)
    expected_sigma2 = 2 * expected_sigma1
    assert np.allclose(sigma1, expected_sigma1)
    assert np.allclose(sigma2, expected_sigma2)


def test_mean_shear_weights():
    name = "x"
    limits = [-1.0, 0.0, 1.0]
    delta_gamma = 0.02
    # downweighting half of samples
    b1 = MeanShearInBins(name, limits, delta_gamma)

    x = np.array([-0.5, -0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5])
    g1 = np.array([-0.7, -0.6, -0.4, -0.3, 0.7, 0.6, 0.4, 0.3])
    g2 = 2 * g1
    data = {
        "x": x,
        "x_1p": x,
        "x_1m": x,
        "x_2p": x,
        "x_2m": x,
        "g1": g1,
        "g1_1p": g1 + 0.5 * delta_gamma,
        "g1_1m": g1 - 0.5 * delta_gamma,
        "g1_2p": g1,
        "g1_2m": g1,
        "g2": g2,
        "g2_1p": g2,
        "g2_1m": g2,
        "g2_2p": g2 + 0.5 * delta_gamma,
        "g2_2m": g2 - 0.5 * delta_gamma,
        "weight": np.array([1, 1, 0, 0, 0, 0, 1, 1]),
    }
    b1.add_data(data)

    mu, g1, g2, sigma1, sigma2 = b1.collect()
    # Now we have downweighted some of the samples some of these values change.
    assert np.allclose(mu, [-0.5, 0.5])
    assert np.allclose(g1, [-0.65, 0.35])
    assert np.allclose(g2, [-1.3, 0.7])
    expected_sigma1 = np.std([-0.2, -0.1]) / np.sqrt(2)
    expected_sigma2 = 2 * expected_sigma1
    # print(sigma1, expected_sigma1)
    assert np.allclose(sigma1, expected_sigma1)
    assert np.allclose(sigma2, expected_sigma2)


def test_metacal_scalar():
    # metacal calibrator
    R = np.array([[2, 3], [4, 5]])
    S = np.zeros_like(R)
    g1 = 0.2
    g2 = -0.3
    g_obs = R @ [g1, g2]
    mu = np.zeros(2)
    cal = MetaCalibrator(R, S, mu)
    g1_, g2_ = cal.apply(g_obs[0], g_obs[1])

    assert np.allclose(g1_, g1)
    assert np.allclose(g2_, g2)
    assert type(g1) == float
    assert type(g2) == float


def test_metacal_array():
    # array version
    R = np.array([[2, 3], [4, 5]])
    S = np.zeros_like(R)
    mu = np.zeros(2)
    cal = MetaCalibrator(R, S, mu)
    g1 = np.random.normal(size=10)
    g2 = np.random.normal(size=10)
    g_obs = R @ [g1, g2]
    g1_, g2_ = cal.apply(g_obs[0], g_obs[1])

    assert np.allclose(g1_, g1)
    assert np.allclose(g2_, g2)
    assert type(g1) == np.ndarray
    assert type(g2) == np.ndarray


def test_metacal_mean():
    # array version with mean
    R = np.array([[2, 3], [4, 5]])
    S = np.zeros_like(R)
    mu = [0.1, 0.2]
    g1 = np.random.normal(size=10)
    g2 = np.random.normal(size=10)
    g_obs = R @ [g1, g2]
    g_obs[0] += mu[0]
    g_obs[1] += mu[1]
    cal = MetaCalibrator(R, S, mu, mu_is_calibrated=False)
    g1_, g2_ = cal.apply(g_obs[0], g_obs[1])
    assert np.allclose(g1_, g1)
    assert np.allclose(g2_, g2)
    assert type(g1) == np.ndarray
    assert type(g2) == np.ndarray

    g_obs = R @ [g1 + mu[0], g2 + mu[1]]
    cal = MetaCalibrator(R, S, mu, mu_is_calibrated=True)
    g1_, g2_ = cal.apply(g_obs[0], g_obs[1])
    assert np.allclose(g1_, g1)
    assert np.allclose(g2_, g2)
    assert type(g1) == np.ndarray
    assert type(g2) == np.ndarray


def test_null():
    # null calibrator
    R = np.eye(2)
    g1 = 0.2
    g2 = -0.3
    g_obs = R @ [g1, g2]
    assert g_obs.shape == (2,)
    cal = NullCalibrator()
    g1_, g2_ = cal.apply(float(g_obs[0]), float(g_obs[1]))
    assert np.allclose(g1_, g1)
    assert np.allclose(g2_, g2)
    assert type(g1) == float
    assert type(g2) == float

    g1 = np.random.normal(size=10)
    g2 = np.random.normal(size=10)
    g_obs = R @ [g1, g2]
    g1_, g2_ = cal.apply(g_obs[0], g_obs[1])

    assert np.allclose(g1_, g1)
    assert np.allclose(g2_, g2)
    assert type(g1) == np.ndarray
    assert type(g2) == np.ndarray


def test_null_mean():
    # null calibrator
    R = np.eye(2)
    g1 = 0.2
    g2 = -0.3
    g_obs = R @ [g1, g2]
    mu = [0.05, 0.06]
    assert g_obs.shape == (2,)
    cal = NullCalibrator(mu)
    g1_, g2_ = cal.apply(float(g_obs[0]), float(g_obs[1]), subtract_mean=True)
    assert np.allclose(g1_, g1 - mu[0])
    assert np.allclose(g2_, g2 - mu[1])
    assert type(g1) == float
    assert type(g2) == float

    g1 = np.random.normal(size=10)
    g2 = np.random.normal(size=10)
    g_obs = R @ [g1, g2]
    g1_, g2_ = cal.apply(g_obs[0], g_obs[1], subtract_mean=True)

    assert np.allclose(g1_, g1 - mu[0])
    assert np.allclose(g2_, g2 - mu[1])
    assert type(g1) == np.ndarray
    assert type(g2) == np.ndarray


if __name__ == "__main__":
    test_metacalibrator_serial()
    test_metadetect_parallel()
    test_mean_shear_no_weights()
    test_mean_shear_weights()
    test_anacal_serial()
