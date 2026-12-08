import numpy as np
from ...base_stage import PipelineStage
from ...data_types import PickleFile, SACCFile
import pickle as pkl

class CLClusterSACC(PipelineStage):
    """Convert cluster ensemble profiles into a SACC file."""
    name = "CLClusterSACC"
    inputs = [
        ("cluster_profiles",  PickleFile),
    ]

    outputs = [
        ("cluster_sacc_catalog",  SACCFile),
    ]

    config_options = {
        "cov_component": "tan_jk", #tan_jk, tan_bs, tan_sc
        "survey_name" : "test_survey", #survey tracer name, free choice
        "area" : 20.0, #survey area
    }

    def run(self):
        import sacc
        print(self.get_input("cluster_profiles"))
        data = pkl.load(open(self.get_input("cluster_profiles"), "rb"))            
        print(data)
        my_configs = self.config
        survey_name = my_configs['survey_name']
        area = my_configs['area']
        output_filename = self.get_output("cluster_sacc_catalog", final_name=True)
        for bin_comb, bin_data in data.items():
            if bin_data["clmm_cluster_ensemble"] is None:
                raise ValueError(f"No ensemble profile for {bin_comb}, which has {bin_data['n_cl']} cluster(s). Each bin needs at least two clusters with sources.")
        first_bin = next(iter(data.values()))
        profile_type = first_bin["profile_type"]        
        sacc_obj = sacc.Sacc()
        self.add_tracers(sacc_obj, data, survey_name, area)
        self.add_counts_data(sacc_obj, data, survey_name)
        self.add_shear_data(sacc_obj, data, survey_name, profile_type)
        self.add_covariance_data(sacc_obj, data)

        sacc_obj.to_canonical_order()
        sacc_obj.save_fits(output_filename, overwrite=True)

    def transform_bin_string(self, bin_string: str) -> tuple:
        """
        Transforms a string like 'bin_zbin_X_richbin_Y' into ('bin_z_X', 'bin_rich_Y').
        """
        import re
        zbin_match = re.search(r'zbin_(\d+)', bin_string)
        richbin_match = re.search(r'richbin_(\d+)', bin_string)
        
        if zbin_match and richbin_match:
            return f'bin_z_{zbin_match.group(1)}', f'bin_rich_{richbin_match.group(1)}'
        
        raise ValueError("Input string is not in the expected format.")

    def get_bins(self, data: dict):
        """
        Retrieves and organizes the bin edges and centers.
        Returns:
            tuple: (z_bins, rich_bins, radius_bins)
        """
        bin_z_dict, bin_rich_dict, bin_radius_dict = {}, {}, {}

        for bin_comb, bin_data in data.items():
            bin_z, bin_rich = self.transform_bin_string(bin_comb)
            z_edges = (bin_data['cluster_bin_edges']['z_min'], bin_data['cluster_bin_edges']['z_max'])
            rich_edges = (bin_data['cluster_bin_edges']['rich_min'], bin_data['cluster_bin_edges']['rich_max'])
            bin_z_dict[bin_z] = z_edges
            bin_rich_dict[bin_rich] = rich_edges

        radial_bin_centers = np.array(data['bin_zbin_0_richbin_0']['clmm_cluster_ensemble'].stacked_data['radius'])
        logc = np.log10(radial_bin_centers)

        log10_edges = np.empty(len(radial_bin_centers) + 1)
        log10_edges[1:-1] = 0.5 * (logc[:-1] + logc[1:])
        log10_edges[0] = logc[0] - 0.5 * (logc[1] - logc[0])
        log10_edges[-1] = logc[-1] + 0.5 * (logc[-1] - logc[-2])

        radial_bin_edges = 10 ** log10_edges        

        for i in range(len(radial_bin_edges) - 1):
            bin_radius_dict[f'radius_{i}'] = (radial_bin_edges[i], radial_bin_edges[i+1], radial_bin_centers[i])

        return bin_z_dict, bin_rich_dict, bin_radius_dict

    def add_tracers(self, sacc_obj, data: dict, survey_name: str, area: float):
        """
        Adds tracer data to the SACC object.
        """
        import sacc
        z_bins, rich_bins, radius_bins = self.get_bins(data)
        bin_units = np.array(data['bin_zbin_0_richbin_0']['clmm_cluster_ensemble'].data.meta["bin_units"])
        for bin_comb in data:
            bin_z, bin_rich = self.transform_bin_string(bin_comb)
            sacc_obj.add_tracer("bin_z", bin_z, *z_bins[bin_z])
            sacc_obj.add_tracer("bin_richness", bin_rich, np.log10(rich_bins[bin_rich][0]), np.log10(rich_bins[bin_rich][1]))

        for radius_bin, radius_edges in radius_bins.items():
            sacc_obj.add_tracer("bin_radius", radius_bin, *radius_edges, metadata = {"bin_units" : bin_units})
        sacc_obj.add_tracer("survey", survey_name, area)

    def add_counts_data(self, sacc_obj, data: dict, survey_name: str):
        """
        Adds cluster count data to the SACC object.
        """
        import sacc
        cluster_count = sacc.standard_types.cluster_counts

        for bin_comb, bin_data in data.items():
            bin_z, bin_rich = self.transform_bin_string(bin_comb)
            sacc_obj.add_data_point(cluster_count, (survey_name, bin_rich, bin_z), int(bin_data['n_cl']))

    def add_shear_data(self, sacc_obj, data: dict, survey_name: str, profile_type: str):
        """
        Adds cluster reduced shear or delta sigma (depending on profile_type) profile to the SACC object.
        """
        import sacc
        print(profile_type)
        if profile_type == 'reduced_shear':
            cluster_shear = sacc.standard_types.cluster_shear
        elif profile_type == 'delta_sigma':
            cluster_shear = sacc.standard_types.cluster_delta_sigma    
        _, _, radius_bins = self.get_bins(data)

        for bin_comb, bin_data in data.items():
            bin_z, bin_rich = self.transform_bin_string(bin_comb)
            for i, bin_radius in enumerate(radius_bins):
                tangential_comp = bin_data['clmm_cluster_ensemble'].stacked_data[i]['tangential_comp']
                sacc_obj.add_data_point(cluster_shear, (survey_name, bin_rich, bin_z, bin_radius), tangential_comp)

    def add_covariance_data(self, sacc_obj, data: dict):
        """
        Adds full block-diagonal covariance data to the SACC object.
        """
        import sacc
        from scipy.linalg import block_diag
        cov_str = self.config["cov_component"]
        cluster_count = sacc.standard_types.cluster_counts
        counts_points = sacc_obj.get_data_points(cluster_count)
    
        counts_values = np.array([point.value for point in counts_points])
        counts_cov_block = np.diag(counts_values) 

        ds_blocks = [
            bin_data['clmm_cluster_ensemble'].cov[cov_str]
            for bin_data in data.values()
        ]
        full_cov = block_diag(counts_cov_block, *ds_blocks)
        sacc_obj.add_covariance(full_cov)
