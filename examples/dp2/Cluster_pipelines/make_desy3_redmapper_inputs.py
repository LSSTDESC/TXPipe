"""
Make the inputs for pipeline-dp2-CL-deltasigma-desy3-redmapper-nersc.yml
(DES Y3 redMaPPer clusters x DES Y3 shear).

Writes
  - the DES Y3 shear mask as a healsparse .hsp file, the footprint CLClusterRandoms
    needs (cluster_footprint); the registry copy is a TXPipe maps file
  - the DES Y3 redMaPPer rows of the cluster cross-match CSV, cut to that mask, so
    clusters and randoms cover the same area (cluster_catalog_csv)

From the TXPipe directory:
    python examples/dp2/Cluster_pipelines/make_desy3_redmapper_inputs.py
"""

import argparse
import os
import pandas as pd
from txpipe.data_types import MapsFile

REG = "/global/cfs/cdirs/lsst/utilities/data-registry/lsst_desc_working"
DESY3_MASK = f"{REG}/project/wlss-dp2-desi-delta-sigma/.gen_paths/desy3_shear_mask_1.0.0/desy3_mask.h5"
CLUSTERS = "/global/cfs/cdirs/m1727/yyzhang/dp2_cluster_overlap_jul23.csv"
OUT_DIR = "/pscratch/sd/y/yyzhang/dp2/inputs_desy3"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--desy3-mask", default=DESY3_MASK)
    parser.add_argument("--clusters", default=CLUSTERS)
    parser.add_argument("--catalog-source", default="DES Y3 RedMaPPer")
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with MapsFile(args.desy3_mask, "r") as f:
        mask = f.read_mask("mask", returnbool=True)
    print(f"DES Y3 shear mask: nside {mask.nside_sparse}, {mask.get_valid_area():.1f} deg^2")
    footprint_path = os.path.join(args.out_dir, "desy3_shear_footprint.hsp")
    mask.write(footprint_path, clobber=True)
    print(f"Wrote {footprint_path}")

    clusters = pd.read_csv(args.clusters)
    sel = clusters["catalog_source"] == args.catalog_source
    sel &= mask.get_values_pos(clusters["ra"].values, clusters["dec"].values, lonlat=True)
    cut = clusters[sel]
    csv_path = os.path.join(args.out_dir, "desy3_redmapper_in_desy3_shear_mask.csv")
    cut.to_csv(csv_path, index=False)
    print(f"Kept {len(cut)} / {len(clusters)} clusters ({args.catalog_source}, inside the mask); wrote {csv_path}")


if __name__ == "__main__":
    main()
