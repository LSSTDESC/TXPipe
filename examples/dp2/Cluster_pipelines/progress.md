# DP2 cluster ΔΣ with TXDeltaSigma: progress (2026-10-30)

## Done so far
- New pipeline, config and sbatch files: `pipeline-dp2-CL-deltasigma-rubin-nersc.yml`, `config-dp2-CL-deltasigma.yml`,
  `dp2-deltasigma-rubin-nersc.sub`.
- Randoms: `CLClusterRandoms` → `CLClusterBinningRedshiftRichnessRandoms` (binning copy) → new `CLClusterRandomsBinned`
  (`txpipe/extensions/cluster_counts/cluster_random_catalog.py`, registered in `__init__.py`). Random bin k uses the
  same (zbin, richbin) as lens bin k.
- Footprint-cut clusters: `/global/cfs/cdirs/m1727/yyzhang/dp2_cluster_overlap_jul23_dp2footprint.csv`
  (1,122 of 54,610 clusters whose centre is inside the DP2 mask, registry id 151). Both the ΔΣ and gglens pipelines
  read it, and the gglens TXTwoPoint was rerun with it.
- Config: `n_jackknife: 20` (30 or more fails for lens bin 0) and `source_bins: [0]`.

## 1. Get a first ΔΣ run through (now)
- [ ] Resubmit `sbatch examples/dp2/Cluster_pipelines/dp2-deltasigma-rubin-nersc.sub`.
- [ ] Check `delta_sigma.sacc`: 3 blocks (source_0 × lens_0..2), a covariance, and boost ≥ 1 at small R.
      Also check `delta_sigma_plot.png`.
- [ ] Look at the new gglens g_t (`twopoint_data_real_raw.sacc`) with the cut catalog: is g_t > 0 and g_× ≈ 0?

## 2. Correctness (needed before trusting ΔΣ)
- [x] **g2 sign (checked 2026-11-16): no flip needed.** TXDeltaSigma passes the stored DP2 g1/g2 to dsigma,
      and that is correct: dsigma's e_t = −e_1 cos2φ + e_2 sin2φ (φ from East) matches CLMM `euclidean`.
      Test runs in `outputs_ds/rubin`, with χ² vs 0 for 10 points:
      - stored g2: clean positive profile (source_0×lens_1 χ² 191);
      - cross-shear null test (shears rotated 45°): consistent with 0 (χ² 3.9–21.6, sum 65.7 for 60);
      - g2 flipped: no clean signal (positive at small R, negative at 1.5–5 Mpc/h).
      `TXDeltaSigmaPlots` clips at 0, which hides negative points; plot with negatives when comparing.
      The test stages (`CLFlipShearG2`, `CLRotateShear45`, in `txpipe/extensions/cluster_counts/flip_shear.py`)
      were removed from the pipeline afterwards.
- [ ] **Jackknife estimator.** The covariance is for `ds_raw`: `jackknife_resampling` is called without
      boost/random-subtraction (`txpipe/delta_sigma.py:143-145`). Pass the same keyword arguments as the measurement.
- [ ] **Randoms vs. cluster footprint.** The randoms cover the whole DP2 mask, but each cluster survey
      (HSC, ACT, DES, …) covers only part of it. Use per-survey footprints, or restrict to one survey.
- [ ] **Mixed catalogs.** Richness definitions differ between surveys, and the same cluster may appear twice.
      Decide on deduplication, or select by `catalog_source`.
- [ ] **Random count.** Raise `randoms_per_cluster` (10 → ~50), which is cheap now that there are only ~500 lenses in the bins.
- [ ] **Jackknife count.** Bin 0 has only 81 clusters (29 linked). Check that 20 regions give a stable covariance.

## 3. Pipeline clean-up
- [ ] Replace the hand-made CSV with a pipeline step: a footprint-cut stage, or a cut inside `CLClusterRandoms`.
      It should use the same footprint as the randoms.
- [ ] Two source bins: regenerate the source files (tomography settings already in the config), preferably in a
      separate `output_dir`. Then set `source_bins: [0, 1]`.
- [ ] Give the ΔΣ randoms/lens outputs their own tags, or a separate `output_dir`, so the gglens/ΔΣ runs stop
      sharing files. Add "delete these to rerun" notes to the `.sub` files.
- [ ] Fix stale comments: the config header ("copied unchanged"), the `TXSourceTomography` comment, and the
      pipeline header about randoms.
- [ ] Plot: `TXDeltaSigmaPlots` sets `set_ylim(0, None)`, which hides ΔΣ ≤ 0. Theory is off, because
      `TXDeltaSigmaTheory` is a galaxy HOD model.

## 4. Housekeeping
- [ ] Commit the new files (pipeline/config/sub, `cluster_random_catalog.py`, the `__init__.py` line) on
      `CL-dp2-gglens-523`.
- [ ] Tidy the untracked files in the repo root: CSVs, `slurm-*.out`, `.swp`.
