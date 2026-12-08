import h5py
import numpy as np
import argparse
parser = argparse.ArgumentParser(description='Cut out a subset')
parser.add_argument('input_file', help='Input HDF5 catalog file')
parser.add_argument('output_file', help='Output HDF5 file to write the cut-out to')
parser.add_argument('--ra-min', type=float, default=60)
parser.add_argument('--ra-max', type=float, default=61)
parser.add_argument('--dec-min', type=float, default=-31)
parser.add_argument('--dec-max', type=float, default=-30)
parser.add_argument('--thin', type=int, default=5)


def copy_group(group_in, group_out, thin, bounds, parent_mask=None):
    # A group with its own ra/dec is cut using them. Otherwise it uses the
    # cut from the nearest parent group that had ra/dec, if any.
    if "ra" in group_in.keys():
        ra = group_in['ra'][:]
        dec = group_in['dec'][:]
        ra_min, ra_max, dec_min, dec_max = bounds
        mask = (ra > ra_min) & (ra < ra_max)
        mask &= (dec > dec_min) & (dec < dec_max)
        if thin != 1:
            mask[np.arange(mask.size) % thin > 0] = False
    else:
        mask = parent_mask

    for key, value in group_in.attrs.items():
        group_out.attrs[key] = value

    for name, item in group_in.items():
        if isinstance(item, h5py.Group):
            print("Subgroup", name)
            subgroup_out = group_out.create_group(name)
            copy_group(item, subgroup_out, thin, bounds, mask)
        else:
            data = item[()]
            # Only cut columns whose length matches the ra/dec columns;
            # anything else (or anything with no ra/dec cut) is copied in full
            if mask is not None and data.ndim > 0 and data.shape[0] == mask.size:
                data = data[mask]
            print("Copying", name, data.size, item.size)
            dataset_out = group_out.create_dataset(name, data=data)
            for key, value in item.attrs.items():
                dataset_out.attrs[key] = value


def trim_file(input_file, output_file, thin,
              ra_min, ra_max, dec_min, dec_max):
    bounds = (ra_min, ra_max, dec_min, dec_max)
    with h5py.File(input_file, 'r') as file_in:
        with h5py.File(output_file, 'w') as file_out:
            for key, value in file_in.attrs.items():
                file_out.attrs[key] = value

            for name, item in file_in.items():
                if name == 'provenance' or not isinstance(item, h5py.Group):
                    # Copy provenance and any top-level datasets unchanged
                    file_in.copy(name, file_out)
                else:
                    print("Group", name)
                    group_out = file_out.create_group(name)
                    copy_group(item, group_out, thin, bounds)


if __name__ == '__main__':
    args = parser.parse_args()
    trim_file(args.input_file, args.output_file, args.thin,
              args.ra_min, args.ra_max, args.dec_min, args.dec_max)
