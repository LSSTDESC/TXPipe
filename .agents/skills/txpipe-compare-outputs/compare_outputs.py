#!/usr/bin/env python
"""
Compare two TXPipe output directories (or two individual files) to check
whether a code change altered the science outputs.

Files are paired by their path relative to each directory. Then:

  * HDF5 files (.hdf5, .hdf): group/dataset structure, dtype, shape,
    numerical values (with rtol/atol), strings (exactly) and attributes.
    The ceci "provenance" group is skipped unless --include-provenance.
  * SACC files (.sacc, or .fits files that sacc can load): tracers, data
    point types/tracers/tags, mean values, covariance, and non-provenance metadata.
  * Everything else (png, yml, txt, pkl, ...): presence and byte-identity only.
    Byte differences in these files are reported but do not fail the comparison
    unless --strict-other is set.

Exit code is 0 if everything is identical or within tolerance, 1 otherwise.

Example:
    python compare_outputs.py outputs_before outputs_after --rtol 1e-6 --atol 1e-10
"""
import argparse
import filecmp
import os
import sys

import h5py
import numpy as np


HDF5_SUFFIXES = (".hdf5", ".hdf", ".h5")
SACC_SUFFIXES = (".sacc",)
MAYBE_SACC_SUFFIXES = (".fits",)

# Attributes that change on every run and say nothing about the science
VOLATILE_ATTRS = {"uuid", "creation", "domain", "username", "gitdiff", "githead"}

# Status labels, in order from worst to best. The first group is a failure.
FAIL_STATUSES = ["error", "only-in-A", "only-in-B", "different"]
STATUS_ORDER = FAIL_STATUSES + ["bytes-differ", "close", "identical"]

# Number of array elements to read in one go from HDF5 datasets
CHUNK_ELEMENTS = 10_000_000


class Stats:
    """
    Accumulate the comparison of numerical values, possibly over many chunks.
    """

    def __init__(self):
        self.n = 0
        self.n_unequal = 0  # not bitwise equal
        self.n_outside = 0  # outside tolerance
        self.max_abs = 0.0
        self.max_rel = 0.0

    def add(self, a, b, rtol, atol):
        a = np.asarray(a)
        b = np.asarray(b)
        if a.dtype.kind == "b":
            a = a.astype(int)
        if b.dtype.kind == "b":
            b = b.astype(int)
        a = a.astype(np.float64).ravel()
        b = b.astype(np.float64).ravel()
        self.n += a.size
        if a.size == 0:
            return

        both_nan = np.isnan(a) & np.isnan(b)
        unequal = (a != b) & ~both_nan
        self.n_unequal += int(unequal.sum())
        if not unequal.any():
            return

        close = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
        self.n_outside += int((~close).sum())

        with np.errstate(invalid="ignore", divide="ignore"):
            diff = np.abs(a - b)[unequal]
            scale = np.maximum(np.abs(a), np.abs(b))[unequal]
            rel = np.where(scale > 0, diff / scale, 0.0)
        # A NaN on only one side, or infinities, count as infinitely different
        diff = np.where(np.isfinite(diff), diff, np.inf)
        rel = np.where(np.isfinite(rel), rel, np.inf)
        self.max_abs = max(self.max_abs, float(diff.max()))
        self.max_rel = max(self.max_rel, float(rel.max()))

    def merge(self, other):
        self.n += other.n
        self.n_unequal += other.n_unequal
        self.n_outside += other.n_outside
        self.max_abs = max(self.max_abs, other.max_abs)
        self.max_rel = max(self.max_rel, other.max_rel)

    def status(self):
        if self.n_outside:
            return "different"
        if self.n_unequal:
            return "close"
        return "identical"

    def describe(self):
        frac = self.n_outside / self.n if self.n else 0.0
        return (
            f"max_abs={self.max_abs:.3g} max_rel={self.max_rel:.3g} "
            f"n_beyond_tol={self.n_outside}/{self.n} ({frac:.2%})"
        )


class FileResult:
    """
    The outcome of comparing a single pair of files.
    """

    def __init__(self, path, kind):
        self.path = path
        self.kind = kind
        self.stats = Stats()
        self.problems = []  # list of (max_rel, message) for things beyond tolerance
        self.forced_status = None

    def problem(self, message, max_rel=np.inf):
        self.problems.append((max_rel, message))

    def status(self):
        if self.forced_status is not None:
            return self.forced_status
        if self.problems:
            return "different"
        return self.stats.status()

    def sort_key(self):
        # Worst status first, then biggest relative difference
        return (STATUS_ORDER.index(self.status()), -self.stats.max_rel, self.path)


def is_numeric(dtype):
    return dtype.kind in "biufc"


def values_equal(a, b, rtol, atol):
    """
    Compare two small python/numpy values (e.g. attributes, tags, metadata).
    Returns (status, Stats-or-None).
    """
    if isinstance(a, bytes):
        a = a.decode(errors="replace")
    if isinstance(b, bytes):
        b = b.decode(errors="replace")
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return "different", None
        statuses = [values_equal(a[k], b[k], rtol, atol)[0] for k in a]
        return worst_status(statuses), None
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return ("identical" if a == b else "different"), None

    try:
        a_arr = np.asarray(a)
        b_arr = np.asarray(b)
    except Exception:
        return ("identical" if a == b else "different"), None

    if a_arr.shape != b_arr.shape:
        return "different", None
    if is_numeric(a_arr.dtype) and is_numeric(b_arr.dtype):
        stats = Stats()
        stats.add(a_arr, b_arr, rtol, atol)
        return stats.status(), stats
    return ("identical" if np.array_equal(a_arr, b_arr) else "different"), None


def worst_status(statuses):
    if not statuses:
        return "identical"
    return min(statuses, key=STATUS_ORDER.index)


def compare_attrs(result, name, attrs_a, attrs_b, args):
    keys_a = set(attrs_a.keys())
    keys_b = set(attrs_b.keys())
    if not args.include_provenance:
        keys_a -= VOLATILE_ATTRS
        keys_b -= VOLATILE_ATTRS
    for key in sorted(keys_a - keys_b):
        result.problem(f"{name}: attribute '{key}' only in A")
    for key in sorted(keys_b - keys_a):
        result.problem(f"{name}: attribute '{key}' only in B")
    for key in sorted(keys_a & keys_b):
        status, stats = values_equal(attrs_a[key], attrs_b[key], args.rtol, args.atol)
        if stats is not None:
            result.stats.merge(stats)
        if status == "different":
            rel = stats.max_rel if stats is not None else np.inf
            result.problem(
                f"{name}: attribute '{key}' differs: {attrs_a[key]!r} vs {attrs_b[key]!r}", rel
            )


# ----------------------------------------------------------------------------
# HDF5
# ----------------------------------------------------------------------------


def list_hdf5_objects(f, include_provenance):
    """Return a dict of name -> h5py object for everything in the file"""
    objects = {}

    def visit(name, obj):
        if not include_provenance and name.split("/")[0] == "provenance":
            return
        objects[name] = obj

    f.visititems(visit)
    return objects


def compare_dataset(result, name, ds_a, ds_b, args):
    if ds_a.shape != ds_b.shape:
        result.problem(f"{name}: shape {ds_a.shape} vs {ds_b.shape}")
        return
    if ds_a.dtype != ds_b.dtype:
        # Report it, but still compare values if both are numeric
        result.problem(f"{name}: dtype {ds_a.dtype} vs {ds_b.dtype}")
        if not (is_numeric(ds_a.dtype) and is_numeric(ds_b.dtype)):
            return

    # Scalar datasets
    if ds_a.shape == ():
        status, stats = values_equal(ds_a[()], ds_b[()], args.rtol, args.atol)
        if stats is not None:
            result.stats.merge(stats)
        if status == "different":
            rel = stats.max_rel if stats is not None else np.inf
            result.problem(f"{name}: scalar value differs", rel)
        return

    # Read in chunks along the first axis so we don't load huge columns at once
    row_size = int(np.prod(ds_a.shape[1:])) if len(ds_a.shape) > 1 else 1
    chunk_rows = max(1, CHUNK_ELEMENTS // max(row_size, 1))
    n_rows = ds_a.shape[0]
    stats = Stats()
    n_string_diff = 0
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        a = ds_a[start:end]
        b = ds_b[start:end]
        if a.dtype.names:
            # Compound dtype - compare each field
            for field in a.dtype.names:
                if is_numeric(a.dtype[field]) and is_numeric(b.dtype[field]):
                    stats.add(a[field], b[field], args.rtol, args.atol)
                else:
                    n_string_diff += int(np.sum(a[field] != b[field]))
        elif is_numeric(a.dtype) and is_numeric(b.dtype):
            stats.add(a, b, args.rtol, args.atol)
        else:
            # strings, opaque, etc: exact comparison
            n_string_diff += int(np.sum(a != b))

    result.stats.merge(stats)
    if stats.n_outside:
        result.problem(f"{name}: {stats.describe()}", stats.max_rel)
    if n_string_diff:
        result.problem(f"{name}: {n_string_diff} non-numeric entries differ")


def compare_hdf5(path_a, path_b, rel_path, args):
    result = FileResult(rel_path, "hdf5")
    with h5py.File(path_a, "r") as fa, h5py.File(path_b, "r") as fb:
        objs_a = list_hdf5_objects(fa, args.include_provenance)
        objs_b = list_hdf5_objects(fb, args.include_provenance)

        for name in sorted(set(objs_a) - set(objs_b)):
            result.problem(f"{name}: only in A")
        for name in sorted(set(objs_b) - set(objs_a)):
            result.problem(f"{name}: only in B")

        compare_attrs(result, "/", fa.attrs, fb.attrs, args)

        for name in sorted(set(objs_a) & set(objs_b)):
            obj_a = objs_a[name]
            obj_b = objs_b[name]
            a_is_ds = isinstance(obj_a, h5py.Dataset)
            b_is_ds = isinstance(obj_b, h5py.Dataset)
            if a_is_ds != b_is_ds:
                result.problem(f"{name}: dataset in one file, group in the other")
                continue
            compare_attrs(result, name, obj_a.attrs, obj_b.attrs, args)
            if a_is_ds:
                compare_dataset(result, name, obj_a, obj_b, args)
    return result


# ----------------------------------------------------------------------------
# SACC
# ----------------------------------------------------------------------------


def load_sacc(path):
    import sacc

    return sacc.Sacc.load(path)


def is_sacc_file(path):
    try:
        load_sacc(path)
        return True
    except Exception:
        return False


def compare_sacc(path_a, path_b, rel_path, args):
    result = FileResult(rel_path, "sacc")
    sa = load_sacc(path_a)
    sb = load_sacc(path_b)

    # Tracers - compare every attribute (z, nz, ell, beam, metadata, ...)
    names_a = set(sa.tracers)
    names_b = set(sb.tracers)
    for name in sorted(names_a - names_b):
        result.problem(f"tracer {name}: only in A")
    for name in sorted(names_b - names_a):
        result.problem(f"tracer {name}: only in B")
    for name in sorted(names_a & names_b):
        ta = sa.tracers[name]
        tb = sb.tracers[name]
        if type(ta) is not type(tb):
            result.problem(f"tracer {name}: type {type(ta).__name__} vs {type(tb).__name__}")
            continue
        compare_attrs(result, f"tracer {name}", vars(ta), vars(tb), args)

    # Data points: types, tracers and tags must match; values within tolerance
    if len(sa.data) != len(sb.data):
        result.problem(f"number of data points {len(sa.data)} vs {len(sb.data)}")
    else:
        n_label_diff = 0
        tag_stats = Stats()
        for i, (da, db) in enumerate(zip(sa.data, sb.data)):
            if da.data_type != db.data_type or tuple(da.tracers) != tuple(db.tracers):
                n_label_diff += 1
                if n_label_diff <= 3:
                    result.problem(
                        f"data point {i}: {da.data_type}{da.tracers} vs {db.data_type}{db.tracers}"
                    )
                continue
            if set(da.tags) != set(db.tags):
                n_label_diff += 1
                continue
            for key in da.tags:
                if np.isscalar(da.tags[key]) and is_numeric(np.asarray(da.tags[key]).dtype):
                    tag_stats.add(da.tags[key], db.tags[key], args.rtol, args.atol)
                elif values_equal(da.tags[key], db.tags[key], args.rtol, args.atol)[0] == "different":
                    n_label_diff += 1
        if n_label_diff:
            result.problem(f"{n_label_diff} data points have different type/tracers/tag names")
        if tag_stats.n_outside:
            result.problem(f"data point tags: {tag_stats.describe()}", tag_stats.max_rel)
        result.stats.merge(tag_stats)

        mean_stats = Stats()
        mean_stats.add(sa.mean, sb.mean, args.rtol, args.atol)
        result.stats.merge(mean_stats)
        if mean_stats.n_outside:
            result.problem(f"mean: {mean_stats.describe()}", mean_stats.max_rel)

    # Covariance
    has_cov_a = sa.covariance is not None
    has_cov_b = sb.covariance is not None
    if has_cov_a != has_cov_b:
        result.problem(f"covariance present in A={has_cov_a}, B={has_cov_b}")
    elif has_cov_a:
        cov_a = sa.covariance.dense
        cov_b = sb.covariance.dense
        if cov_a.shape != cov_b.shape:
            result.problem(f"covariance shape {cov_a.shape} vs {cov_b.shape}")
        else:
            cov_stats = Stats()
            cov_stats.add(cov_a, cov_b, args.rtol, args.atol)
            result.stats.merge(cov_stats)
            if cov_stats.n_outside:
                result.problem(f"covariance: {cov_stats.describe()}", cov_stats.max_rel)

    # Metadata, skipping provenance entries unless asked
    def science_metadata(s):
        return {
            k: v
            for k, v in s.metadata.items()
            if args.include_provenance or not k.startswith("provenance/")
        }

    compare_attrs(result, "metadata", science_metadata(sa), science_metadata(sb), args)
    return result


# ----------------------------------------------------------------------------
# Other files
# ----------------------------------------------------------------------------


def compare_other(path_a, path_b, rel_path, args):
    result = FileResult(rel_path, "other")
    if filecmp.cmp(path_a, path_b, shallow=False):
        result.forced_status = "identical"
    elif args.strict_other:
        result.forced_status = "different"
        result.problem("bytes differ")
    else:
        result.forced_status = "bytes-differ"
    return result


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------


def compare_pair(path_a, path_b, rel_path, args):
    lower = rel_path.lower()
    try:
        # Byte-identical files need no further inspection
        if filecmp.cmp(path_a, path_b, shallow=False):
            result = FileResult(rel_path, "same")
            result.forced_status = "identical"
            return result
        if lower.endswith(HDF5_SUFFIXES):
            return compare_hdf5(path_a, path_b, rel_path, args)
        if lower.endswith(SACC_SUFFIXES):
            return compare_sacc(path_a, path_b, rel_path, args)
        if lower.endswith(MAYBE_SACC_SUFFIXES) and is_sacc_file(path_a):
            return compare_sacc(path_a, path_b, rel_path, args)
        return compare_other(path_a, path_b, rel_path, args)
    except Exception as error:
        result = FileResult(rel_path, "?")
        result.forced_status = "error"
        result.problem(f"{type(error).__name__}: {error}")
        return result


def list_files(directory, skip_patterns):
    """All files under directory, as paths relative to it"""
    files = set()
    for root, _dirs, names in os.walk(directory):
        for name in names:
            if any(pattern in name for pattern in skip_patterns):
                continue
            full = os.path.join(root, name)
            files.add(os.path.relpath(full, directory))
    return files


def compare_directories(dir_a, dir_b, args):
    files_a = list_files(dir_a, args.skip)
    files_b = list_files(dir_b, args.skip)
    results = []
    for rel_path in sorted(files_a | files_b):
        if rel_path not in files_b:
            result = FileResult(rel_path, "-")
            result.forced_status = "only-in-A"
        elif rel_path not in files_a:
            result = FileResult(rel_path, "-")
            result.forced_status = "only-in-B"
        else:
            if args.verbose:
                print(f"comparing {rel_path}", file=sys.stderr)
            result = compare_pair(
                os.path.join(dir_a, rel_path), os.path.join(dir_b, rel_path), rel_path, args
            )
        results.append(result)
    return results


def print_report(results, args):
    results = sorted(results, key=FileResult.sort_key)
    width = max([len(r.path) for r in results] + [4])

    print(f"{'STATUS':<13} {'KIND':<6} {'FILE':<{width}}  {'MAX_ABS':>9} {'MAX_REL':>9} {'FRAC_BEYOND_TOL':>15}")
    for r in results:
        status = r.status()
        if status == "identical" and not args.show_identical:
            continue
        if r.kind in ("hdf5", "sacc") and r.stats.n:
            frac = r.stats.n_outside / r.stats.n
            numbers = f"{r.stats.max_abs:9.3g} {r.stats.max_rel:9.3g} {frac:15.3%}"
        else:
            numbers = f"{'':9} {'':9} {'':15}"
        print(f"{status:<13} {r.kind:<6} {r.path:<{width}}  {numbers}")

    # Details for failing files, worst items first
    failing = [r for r in results if r.status() in FAIL_STATUSES and r.problems]
    if failing:
        print("\nDetails (worst first):")
    for r in failing:
        print(f"  {r.path}")
        problems = sorted(r.problems, key=lambda p: -p[0])
        shown = problems if args.verbose else problems[: args.max_details]
        for _rel, message in shown:
            print(f"      {message}")
        if len(shown) < len(problems):
            print(f"      ... and {len(problems) - len(shown)} more (use --verbose)")

    counts = {s: 0 for s in STATUS_ORDER}
    for r in results:
        counts[r.status()] += 1
    summary = ", ".join(f"{counts[s]} {s}" for s in reversed(STATUS_ORDER) if counts[s])
    print(f"\nSummary ({len(results)} files, rtol={args.rtol:g}, atol={args.atol:g}): {summary}")
    n_fail = sum(counts[s] for s in FAIL_STATUSES)
    print("RESULT:", "DIFFERENT" if n_fail else "OK (all identical or within tolerance)")
    return n_fail


def main():
    parser = argparse.ArgumentParser(
        description="Compare two TXPipe output directories or files for science regressions."
    )
    parser.add_argument("a", help="Reference output directory or file (A)")
    parser.add_argument("b", help="New output directory or file (B)")
    parser.add_argument("--rtol", type=float, default=1e-5, help="Relative tolerance (default 1e-5)")
    parser.add_argument("--atol", type=float, default=1e-8, help="Absolute tolerance (default 1e-8)")
    parser.add_argument(
        "--include-provenance",
        action="store_true",
        help="Also compare provenance groups/metadata and volatile attributes (uuid, creation, ...)",
    )
    parser.add_argument(
        "--strict-other",
        action="store_true",
        help="Treat byte differences in non-HDF5/non-SACC files (png, yml, ...) as failures",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=["inprogress_", ".checkpoint"],
        help="Skip files whose name contains this string (repeatable). "
        "Default skips sacc checkpoint pickles.",
    )
    parser.add_argument("--show-identical", action="store_true", help="List identical files too")
    parser.add_argument("--max-details", type=int, default=5, help="Problems shown per file")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show all problems and progress")
    args = parser.parse_args()

    if os.path.isdir(args.a) and os.path.isdir(args.b):
        results = compare_directories(args.a, args.b, args)
    elif os.path.isfile(args.a) and os.path.isfile(args.b):
        results = [compare_pair(args.a, args.b, os.path.basename(args.b), args)]
    else:
        parser.error("Both arguments must be existing directories, or both existing files")

    n_fail = print_report(results, args)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
