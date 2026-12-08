import os
import subprocess
import sys

import h5py
import numpy as np

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "bin", "cut_out_example.py")

RA_MIN, RA_MAX, DEC_MIN, DEC_MAX, THIN = 60.0, 61.0, -31.0, -30.0, 2


def expected_mask(ra, dec):
    mask = (ra > RA_MIN) & (ra < RA_MAX) & (dec > DEC_MIN) & (dec < DEC_MAX)
    mask[np.arange(mask.size) % THIN > 0] = False
    return mask


def run_script(input_file, output_file):
    subprocess.run(
        [
            sys.executable, SCRIPT, str(input_file), str(output_file),
            "--ra-min", str(RA_MIN), "--ra-max", str(RA_MAX),
            "--dec-min", str(DEC_MIN), "--dec-max", str(DEC_MAX),
            "--thin", str(THIN),
        ],
        check=True,
        capture_output=True,
    )


def test_cut_out_example(tmp_path):
    rng = np.random.default_rng(1234)
    n = 1000
    n_top = 500
    input_file = tmp_path / "input.hdf5"
    output_file = tmp_path / "output.hdf5"

    shear_ra = rng.uniform(59, 62, n)
    shear_dec = rng.uniform(-32, -29, n)
    top_ra = rng.uniform(59, 62, n_top)
    top_dec = rng.uniform(-32, -29, n_top)

    with h5py.File(input_file, "w") as f:
        f.attrs["file_attr"] = 1
        prov = f.create_group("provenance")
        prov.attrs["uuid"] = "input-uuid"
        prov.attrs["creation"] = "2000-01-01T00:00:00"
        prov.attrs["other_key"] = "kept"

        # Top-level catalog columns
        f["ra"] = top_ra
        f["dec"] = top_dec
        f["mag"] = np.arange(n_top)

        # A catalog group, with an attribute and a nested subgroup
        shear = f.create_group("shear")
        shear.attrs["group_attr"] = "x"
        shear["ra"] = shear_ra
        shear["dec"] = shear_dec
        shear["g1"] = np.arange(n)
        shear["g1"].attrs["units"] = "none"
        shear["scalar"] = 3.0
        meta = shear.create_group("meta")
        meta["per_object"] = np.arange(n) * 2  # same length: should be cut
        meta["bins"] = np.arange(7)  # different length: copied in full

        # A group with no ra/dec anywhere above it: copied in full
        f.create_group("tomography")["values"] = np.arange(n)

    run_script(input_file, output_file)

    shear_mask = expected_mask(shear_ra, shear_dec)
    top_mask = expected_mask(top_ra, top_dec)
    # make sure the test is actually cutting something
    assert 0 < shear_mask.sum() < n
    assert 0 < top_mask.sum() < n_top

    with h5py.File(output_file, "r") as f:
        assert f.attrs["file_attr"] == 1

        # Top-level datasets are trimmed
        np.testing.assert_array_equal(f["ra"][:], top_ra[top_mask])
        np.testing.assert_array_equal(f["mag"][:], np.arange(n_top)[top_mask])

        # Group columns are trimmed using the group's own ra/dec
        shear = f["shear"]
        assert shear.attrs["group_attr"] == "x"
        np.testing.assert_array_equal(shear["ra"][:], shear_ra[shear_mask])
        np.testing.assert_array_equal(shear["dec"][:], shear_dec[shear_mask])
        np.testing.assert_array_equal(shear["g1"][:], np.arange(n)[shear_mask])
        assert shear["g1"].attrs["units"] == "none"
        assert shear["scalar"][()] == 3.0

        # Subgroups use the parent's cut only for matching-length columns
        np.testing.assert_array_equal(
            shear["meta/per_object"][:], (np.arange(n) * 2)[shear_mask]
        )
        np.testing.assert_array_equal(shear["meta/bins"][:], np.arange(7))

        # Groups with no ra/dec are copied through in full
        np.testing.assert_array_equal(f["tomography/values"][:], np.arange(n))

        # Provenance is kept and the cut is recorded
        prov = f["provenance"].attrs
        assert prov["uuid"] != "input-uuid"
        assert len(prov["uuid"]) == 32
        assert prov["other_key"] == "kept"
        assert prov["creation"] != "2000-01-01T00:00:00"
        assert prov["cut_out/input_uuid"] == "input-uuid"
        assert prov["cut_out/input_file"] == os.path.abspath(input_file)
        assert prov["cut_out/ra_min"] == RA_MIN
        assert prov["cut_out/ra_max"] == RA_MAX
        assert prov["cut_out/dec_min"] == DEC_MIN
        assert prov["cut_out/dec_max"] == DEC_MAX
        assert prov["cut_out/thin"] == THIN


def test_cut_out_example_no_provenance(tmp_path):
    input_file = tmp_path / "input.hdf5"
    output_file = tmp_path / "output.hdf5"
    with h5py.File(input_file, "w") as f:
        f["values"] = np.arange(10)

    run_script(input_file, output_file)

    with h5py.File(output_file, "r") as f:
        np.testing.assert_array_equal(f["values"][:], np.arange(10))
        prov = f["provenance"].attrs
        assert prov["cut_out/input_uuid"] == "UNKNOWN"
        assert len(prov["uuid"]) == 32
        assert "creation" in prov
