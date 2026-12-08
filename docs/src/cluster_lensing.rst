Cluster lensing profiles
========================

TXPipe measures the stacked weak lensing profiles of galaxy clusters in bins of redshift and richness: the excess surface density :math:`\Delta\Sigma(R)` or the reduced tangential shear :math:`g_t(\theta)` of their background sources. With the number of clusters in each bin, the profiles make the data vector of a cluster counts and weak lensing analysis, saved in a SACC file for `CLPipe <https://github.com/LSSTDESC/CLPipeline>`_ and firecrown.

The cluster stages are in ``txpipe/extensions/cluster_counts``. Pipelines that use them list ``txpipe.extensions`` in their ``modules``. They need two catalogs: a cluster catalog (positions, redshifts and richness, for example from redMaPPer, see :ref:`Cluster catalogs`) and a shear catalog with the source selection and tomographic bins made by the usual source stages (see :ref:`Source selection and tomography`).

The quickest way to see them working is the tutorial notebook ``notebooks/cluster_counts/CL_tutorial.ipynb``, which runs the example below and looks at every output.


How the stages fit together
---------------------------

.. code-block:: text

    cluster_catalog ──► CLClusterBinningRedshiftRichness ──► cluster_catalog_tomography (the stacks)
                                                                          │
    shear_catalog                                                         │
    shear_selection         ──► CLClusterSourceSelect ──► cluster_shear_selection (the pairs)
    shear_bin_assignments                                       │                │
    source_photoz_pdfs                                          │                ▼
                                                                │    CLClusterShearCalibrator (optional)
                                                                │                │
                                                                │                ▼
                                                                │      cluster_shear_response
                                                                ▼                │
                                            CLClusterEnsembleProfiles ◄──────────┘
                                                    │
                            cluster_profiles, cluster_source_quantities
                                                    │
                                                    ▼
                                              CLClusterSACC ──► cluster_sacc_catalog

#. :py:class:`~txpipe.extensions.cluster_counts.bin_cluster.CLClusterBinningRedshiftRichness` splits the clusters into bins of redshift and richness, the *stacks*.
#. :py:class:`~txpipe.extensions.cluster_counts.sources_select.CLClusterSourceSelect` finds the background sources of each cluster: the objects of the source sample that are near the cluster and behind it. It saves pairs (the row of the source in the shear catalog and its distance to the cluster), not a copy of the catalog.
#. :py:class:`~txpipe.extensions.cluster_counts.cluster_shear_calibrator.CLClusterShearCalibrator` measures the shear response of the sources of each stack. It is only needed for catalogs whose shears must be calibrated with a response (metadetect, scalar metadetect and AnaCal).
#. :py:class:`~txpipe.extensions.cluster_counts.make_ensemble_profile.CLClusterEnsembleProfiles` calibrates the shears of the sources, computes their tangential and cross components and weights, and the profile of each cluster and the stacked profile and covariance of each stack, with `CLMM <https://github.com/LSSTDESC/CLMM>`_.
#. :py:class:`~txpipe.extensions.cluster_counts.convert_to_sacc.CLClusterSACC` saves the number of clusters and the stacked profile of each stack in a SACC file.


Which stages does each catalog need?
------------------------------------

The cluster stages are the same for every shear catalog, but the source stages before them, and the calibration of the shears, depend on the catalog type:

.. list-table::
    :header-rows: 1

    * - Catalog type
      - Source stages
      - Shear calibration of the profiles
    * - Metadetect
      - :py:class:`~txpipe.selection.source_selection.TXMetaDetectSelection` (or the DP2 selections) and a tomography stage
      - ``CLClusterShearCalibrator`` with ``variant_pairs``, and ``shear_calibration: cluster_stack``
    * - Scalar metadetect
      - :py:class:`~txpipe.selection.source_selection.TXScalarMetaDetectSelection` (or :py:class:`~txpipe.selection.source_selection.TXDP2DESCSelection`) and a tomography stage
      - As metadetect
    * - AnaCal
      - :py:class:`~txpipe.selection.source_selection.TXAnacalSelection` and a tomography stage
      - As metadetect
    * - Simulations with true shears
      - Any selection and tomography
      - ``use_true_shear: true`` and ``shear_calibration: none``
    * - Simple (no calibration needed)
      - :py:class:`~txpipe.selection.source_selection.TXSimpleSelection` and a tomography stage
      - ``shear_calibration: none``

There is no cluster calibration for metacal shears yet, and the multiplicative and additive terms of lensfit and HSC catalogs are not applied by the cluster stages. The tomography stage is needed even with a redshift cut that does not use bins: by default (``require_tomo_bin``) the sources are the objects of the source sample that are in a tomographic bin, as in the 3x2pt analysis.

Inputs that a pipeline does not need can be set to ``none`` in its ``inputs`` section:

- ``source_photoz_pdfs``, when neither the redshift cut nor the weights use the photo-z file;
- ``shear_bin_assignments``, when neither ``require_tomo_bin`` nor the ``tomo_bins`` cut is used;
- ``cluster_shear_response``, with ``shear_calibration: none``.


Running the example
-------------------

The example pipeline ``examples/test/metadetect_cluster/pipeline.yml`` runs every stage on the 1 square degree metadetect example data (see :ref:`Running an example pipeline`) and its 75 redMaPPer clusters, in about a minute. It uses a version of the example catalog whose sheared versions have other lengths than the main one, as in real metadetect data. From the TXPipe directory:

.. code-block:: bash

    python bin/make_metadetect_file_different_lengths.py
    ceci examples/test/metadetect_cluster/pipeline.yml

The outputs are in ``data/test/metadetect_cluster/outputs_metadetect_cluster``.

The other example pipelines with the cluster stages are:

.. list-table::
    :header-rows: 1

    * - Pipeline
      - Data
      - Profiles
    * - ``examples/mocks/cosmodc2/Cluster_pipelines/pipeline-{1deg2,20deg2}-CL-{in2p3,nersc}.yml``
      - CosmoDC2, 1 or 20 square degrees, at CC-IN2P3 or NERSC, with random forest tomography. At NERSC the 20 square degree catalogs come from the data registry.
      - Reduced tangential shear, calibrated
    * - ``examples/mocks/cosmodc2/Cluster_pipelines/pipeline-440deg2-CL-in2p3.yml``
      - The cosmoDC2 set-up of the CLPipe paper: redMaPPer clusters, true shears and redshifts
      - :math:`\Delta\Sigma`
    * - ``examples/dp2/Cluster_pipelines/{anacal,rubin_metadetect,desc_metadetect}/pipeline.yml``
      - Rubin DP2 at NERSC with the AnaCal, Rubin metadetect and DESC metadetect catalogs, from the data registry
      - Reduced tangential shear, calibrated

The site pipelines are run with the job scripts next to them, from the TXPipe directory:

.. code-block:: bash

    sbatch examples/mocks/cosmodc2/Cluster_pipelines/20deg2-in2p3.sub
    sbatch examples/dp2/Cluster_pipelines/nersc.sub rubin_metadetect

The notebooks in ``notebooks/cluster_counts`` go through each stage in more detail.


The cluster stacks
------------------

``CLClusterBinningRedshiftRichness`` puts each cluster in the bin of ``zedge`` and ``richedge`` that contains its redshift and richness (lower edges included). Clusters outside the edges are in no stack. The stacks are the groups ``cluster_bin/bin_zbin_<i>_richbin_<j>`` of ``cluster_catalog_tomography``, with their edges as attributes.


The background sources
----------------------

``CLClusterSourceSelect`` reads the shear catalog in chunks. The sources are the objects that pass the cuts of ``shear_selection`` and, with ``require_tomo_bin`` (the default), have a tomographic bin in ``shear_bin_assignments``. For each cluster it keeps those:

- within ``max_radius`` Mpc of the cluster (``use_radius: true``, with the angular diameter distance of the fiducial cosmology at the cluster redshift), or within ``max_angle`` arcmin (``use_radius: false``);
- behind the cluster, according to ``redshift_cut_criterion``:

.. list-table::
    :header-rows: 1

    * - ``redshift_cut_criterion``
      - Sources kept
      - Needs
    * - ``ztrue``
      - True redshift above :math:`z_{\rm cl} + \Delta z`
      - The true redshift column of the shear catalog
    * - ``zmode``, ``zmean``, ``zmedian``
      - Photo-z point estimate above :math:`z_{\rm cl} + \Delta z`
      - ``source_photoz_pdfs`` (``ancil`` group)
    * - ``pdf``
      - Fraction of the photo-z PDF above :math:`z_{\rm cl} + \Delta z` larger than ``redshift_cut_criterion_pdf_fraction``
      - ``source_photoz_pdfs``
    * - ``catalog_redshift``
      - The column ``catalog_redshift_column`` of the shear catalog above :math:`z_{\rm cl} + \Delta z` (for example ``mean_z`` of AnaCal)
      - The column in the shear catalog
    * - ``tomo_bins``
      - Sources in the tomographic bins whose lower edge is above :math:`z_{\rm cl} + \Delta z`. When :math:`z_{\rm cl} + \Delta z` is inside the last bin, the last bin is kept.
      - ``shear_bin_assignments`` and its ``bin_edges``

with :math:`\Delta z` = ``delta_z``. A source behind several clusters makes a pair with each of them.

With ``variant_pairs: true``, the stage also finds the sources of each sheared version of the catalog (``1p``, ``1m``, ``2p``, ``2m``, or ``1p`` and ``1m`` for scalar metadetect), with the positions, cuts, tomographic bin and redshift of that version. ``CLClusterShearCalibrator`` needs them for the response of the selection. The profiles only use the pairs of the main catalog. Metadetect versions are separate catalogs whose rows are not those of the photo-z file, so they need the ``tomo_bins`` cut. AnaCal versions are columns of the same rows, and can use ``catalog_redshift`` with the redshift columns of each version (``mean_z_1p``, ...).

The stage runs in parallel with MPI. The layout of its output, ``cluster_shear_selection``, is described in :ref:`Cluster Source Selection`.


The shear response of each stack
--------------------------------

Metadetect and AnaCal shears are calibrated with the response :math:`R` of an ensemble of sources, measured from the sheared versions of the catalog, as for the tomographic bins of the 3x2pt analysis (see :ref:`Shear calibration guide`). The sources behind clusters are not a random subset of the source sample, so their response is measured on its own (see McClintock et al. 2019, arXiv:1805.00039). ``CLClusterShearCalibrator`` measures it for the pairs of each stack within ``r_min`` and ``r_max``, with the calculator of the catalog type:

- the response is a 2x2 matrix for metadetect, and a number for scalar metadetect and AnaCal;
- ``delta_gamma`` is the same value as ``delta_gamma`` of the ``TXComputeShearCalibration*`` stage of the catalog: the shear difference between the 1p and 1m versions for metadetect, and the shear of each version (half the difference) for AnaCal;
- with ``radial_calibration: true`` there is one response per radial bin of the stack, since the response can change towards the cluster centre (Zhou et al. 2026, arXiv:2606.21141);
- its error is the scatter over ``n_bootstrap`` resamplings of the clusters of the stack.

With the pairs of each version (``variant_pairs``), the response includes the response of the selection cuts. Without them, every version uses the pairs of the main catalog and the stage warns that the selection term is missing. This only works when the versions are the same objects in the same rows (AnaCal, or simulations). The stage stops when a version has another length than the main catalog, as real metadetect versions do. It cannot detect versions of the same length with other objects.

The response is averaged with the weights of the profiles. By default (``delta_sigma: false``) every pair has the same weight, as in the reduced shear profiles. With ``delta_sigma: true`` each pair is weighted with :math:`\Sigma_{\rm crit}^{-2}`, from the redshift given by ``redshift_weight_criterion`` and ``catalog_redshift_column``, as in the :math:`\Delta\Sigma` profiles. Put these options in the ``global`` section of the config, so that both stages read the same values:

.. code-block:: yaml

    global:
        delta_sigma: true
        redshift_weight_criterion: catalog_redshift
        catalog_redshift_column: mean_z

``CLClusterEnsembleProfiles`` stops if the response was made with other weights than its profiles. The weights of a sheared version need a redshift for each of its objects. AnaCal versions have their own redshift columns (``mean_z_1p``, ... with ``catalog_redshift``). The sheared metadetect catalogs have no redshift, so ``CLClusterShearCalibrator`` stops for metadetect with both ``variant_pairs`` and ``delta_sigma``, and the calibrated metadetect examples measure the reduced tangential shear.

The radial bins (``r_min``, ``r_max``, ``nbins``, ``bin_units``) must also be those of ``CLClusterEnsembleProfiles``, which checks them. The output, ``cluster_shear_response``, is described in :ref:`Cluster Shear Response`.


The stacked profiles
--------------------

``CLClusterEnsembleProfiles`` reads the pairs of the clusters in the stacks within the outer radial bin, and the shear catalog. For each source:

- the shears are calibrated with the response of its stack (``shear_calibration: cluster_stack``), or used as they are (``none``), for example with ``use_true_shear: true``. Measured metadetect, scalar metadetect, AnaCal and metacal shears cannot be used without calibration;
- with ``delta_sigma: true`` the profile is :math:`\Delta\Sigma`: the tangential and cross components are multiplied by :math:`\Sigma_{\rm crit}`, computed with the fiducial cosmology from the redshift given by ``redshift_weight_criterion`` (``ztrue``, ``zmode``, ``zmean``, ``zmedian``, ``pdf`` or ``catalog_redshift``), and the weight of the source is :math:`\Sigma_{\rm crit}^{-2}`;
- with ``delta_sigma: false`` (the default) the profile is the reduced tangential shear, with uniform weights. ``redshift_weight_criterion: none`` then reads no redshift, for catalogs with only tomographic bins;
- ``coordinate_system`` is the convention of the shear components: ``celestial`` for the sky convention (the cosmoDC2 catalogs) and ``euclidean`` for the DP2 metadetect and AnaCal catalogs, whose ``g2`` has the other sign. On DP2 the stacked tangential shear is clearly positive with ``euclidean`` and consistent with zero with ``celestial``.

CLMM then computes the profile of each cluster in ``nbins`` logarithmic bins from ``r_min`` to ``r_max`` (in ``bin_units``, ``mpc`` or ``arcmin``), the stacked profile of each stack and its covariance (``cov_type``: ``sample_covariance``, ``jackknife_covariance`` in HEALPix regions of ``jackknife_nside``, or ``bootstrap_covariance``). Clusters without sources are skipped, and a stack with fewer than two clusters with sources has no profile. On small areas all the clusters can fall in one jackknife region. Use the sample or bootstrap covariance there.

The stage writes the profiles in ``cluster_profiles`` and the quantities of every source in ``cluster_source_quantities`` (see :ref:`Cluster Source Quantities`).


The SACC file
-------------

``CLClusterSACC`` saves the number of clusters of each stack (``cluster_counts``) and its stacked profile (``cluster_delta_sigma`` or ``cluster_shear``), with tracers for the redshift, richness and radial bins and for the survey (``survey_name``, ``area`` in square degrees). The covariance is block diagonal: Poisson for the counts, and the component ``cov_component`` of the ensemble covariance for each profile (``tan_sc``, ``tan_jk`` or ``tan_bs``, as ``cov_type``). Every stack needs a profile, so every stack needs at least two clusters with sources.


Reading the outputs
-------------------

``cluster_source_quantities`` has, for each cluster of the stacks, its sources with their calibrated shears, tangential and cross components, weights and :math:`\Sigma_{\rm crit}`:

.. code-block:: python

    import h5py

    with h5py.File("cluster_source_quantities.hdf5", "r") as f:
        cluster_id = f["catalog/cluster_id"][:]
        start = f["catalog/cluster_sample_start"][:]
        count = f["catalog/cluster_sample_count"][:]
        # the sources of the first cluster
        rows = slice(start[0], start[0] + count[0])
        distance = f["index/distance_arcmin"][rows]
        tangential = f["index/tangential_comp"][rows]
        weight = f["index/weight"][rows]

``cluster_profiles`` is a pickle file with a dictionary: one entry per stack, with its edges, number of clusters, profile type, and a CLMM ``ClusterEnsemble`` (``None`` for a stack with no profile):

.. code-block:: python

    import pickle

    profiles = pickle.load(open("cluster_profiles.pkl", "rb"))
    ensemble = profiles["bin_zbin_0_richbin_0"]["clmm_cluster_ensemble"]
    stacked = ensemble.stacked_data          # radius, tangential_comp, cross_comp
    covariance = ensemble.cov["tan_sc"]      # or tan_jk, tan_bs

The SACC file is read with ``sacc.Sacc.load_fits``.
