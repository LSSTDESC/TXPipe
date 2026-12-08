"""
Generate the stage-listing rst files (src/stages.rst and src/stages/*.rst).

This is run automatically from src/conf.py whenever the docs are built (locally
or on ReadTheDocs), so the generated files are not kept in version control.
It can also be run by hand from anywhere: python docs/make-stages.py
"""
import os
import sys
import yaml
import collections
import html

DOCS_DIR = os.path.dirname(os.path.abspath(__file__))

sections = yaml.safe_load("""
Ingestion:
    blurb: |
        These stages import data into TXPipe input formats from general-purpose
        or survey-independent sources.
    stages:
        - TXIngestCatalogBase
        - TXIngestCatalogFits
        - TXIngestCatalogH5
        - TXIngestMapsBase
        - TXIngestMapsHsp
        - TXIngestRedmagic
        - TXExposureInfo
        - TXIngestStars
        - TXIngestStarCatalog
        - TXMetacalGCRInput
        - TXIngestDataPreview02
        - TXIngestDataPreview1
        - TXIngestDESI
        - TXIngestDESIRandoms

Rubin DP2 Ingestion:
    blurb: |
        These stages ingest Rubin Data Preview 2 data, and the DESC-processed
        versions of it, into TXPipe formats.
    stages:
        - TXDP2Ingestion
        - TXGenerateTractList
        - TXIngestRubinMetaDetect
        - TXIngestDESCMetaDetectV1_1
        - TXIngestDP2Photometry
        - TXIngestHealsparseMask

DES Y3 Ingestion:
    blurb: |
        These stages ingest Dark Energy Survey Year 3 data products.
    stages:
        - TXIngestDESY3Footprint
        - TXIngestDESY3Gold
        - TXIngestDESY3Shear
        - TXIngestDESY3SourceRedshift
        - TXIngestDESY3SpeczCat

Mock Catalogs:
    blurb: |
        These stages generate mock data from simpler input catalogs or from
        simulations.
    stages:
        - TXCosmoDC2Mock
        - TXBuzzardMock
        - TXGaussianSimsMock
        - TXSimpleMock
        - TXMockTruthPZ
        - TXLogNormalGlass
        - TXIngestFlagshipMocks
        - TXIngestFlagshipMasks

Selection:
    blurb: |
        These stages decide which objects in a shear catalog are good enough to
        be in the source sample, before they are assigned to tomographic bins. They
        write a catalog selection file. See :ref:`Source selection and tomography`.
    stages:
        - TXSimpleSelection
        - TXMetaDetectSelection
        - TXScalarMetaDetectSelection
        - TXMetacalSelection
        - TXLensfitSelection
        - TXHSCSelection
        - TXDP2RubinMetadetectSelection
        - TXDP2DESCSelection

Tomography:
    blurb: |
        These stages assign objects in a shear catalog to tomographic bins,
        independently of the source selection. They write a bin assignments file.
        See :ref:`Source selection and tomography`.
    stages:
        - TXTrainRandomForestTomography
        - TXComputeSourceTomography
        - TXApplyRandomForestSourceTomography
        - TXSimpleRedshiftSourceTomography
        - PZCollateRailAssignmentsMetadetect
        - PZCollateRailAssignmentsScalarMetadetect
        - PZGenerateSOMInformerSubsample

Lens Selection:
    blurb: |
        These stages deal with selecting lens objects and assigning them to
        tomographic bins.
    stages:
        - TXBaseLensSelector
        - TXTruthLensSelector
        - TXMeanLensSelector
        - TXModeLensSelector
        - TXRandomForestLensSelector
        - TXCustomLensSelector
        - TXDESISelector
        - TXDESIMockSelector
        - TXDESIMultiMockSelector

Calibration and Splitting:
    blurb: |
        These stages compute the shear calibration of each tomographic bin from
        the source selection and bin assignments, apply it, and split up catalogs
        into sub-catalogs. See :ref:`Shear calibration guide`.
    stages:
        - TXComputeShearCalibration
        - TXComputeShearCalibrationSimple
        - TXComputeShearCalibrationMetacal
        - TXComputeShearCalibrationMetadetect
        - TXComputeShearCalibrationScalarMetadetect
        - TXComputeShearCalibrationLensfit
        - TXComputeShearCalibrationHSC
        - TXComputeShearCalibrationDESY3
        - TXShearCalibration
        - TXStarCatalogSplitter
        - TXLensCatalogSplitter
        - TXExternalLensCatalogSplitter
        - TXTruthLensCatalogSplitter
        - TXTruthLensCatalogSplitterWeighted

Weights:
    blurb: |
        These stages deal with weighting the lens sample
    stages:
        - TXLSSWeights
        - TXLSSWeightsLinBinned
        - TXLSSWeightsLinPix
        - TXLSSWeightsUnit
        - TXLSSDensityBase
        - TXLSSDensityNullTests

Masks and Cuts:
    blurb: |
        These stages make masks, and cut catalogs down to sub-samples.
    stages:
        - TXBaseMask
        - TXSimpleMask
        - TXSimpleMaskSource
        - TXSimpleMaskFrac
        - TXCustomMask
        - TXJointMask
        - TXDESIJointMask
        - TXCutCatalog
        - TXCutShearCatalog

Maps:
    blurb: |
        These stages deal with making different kinds of maps for analysis and
        plotting.
    stages:
        - TXBaseMaps
        - TXSourceMaps
        - TXLensMaps
        - TXDensityMaps
        - TXSourceNoiseMaps
        - TXLensNoiseMaps
        - TXExternalLensNoiseMaps
        - TXNoiseMapsJax
        - TXConvergenceMaps
        - TXMapCorrelations
        - TXSourceAuxMapsBase
        - TXPSFMaps
        - TXFlagMaps
        - TXDepthMaps
        - TXBrightObjectMaps
        - TXPredictDensitySelectionFunction
        - TXUniformDepthMap

Ensemble Photo-z:
    blurb: |
        These stages compute ensemble redshift histograms n(z) for bins
    stages:
        - TXPhotozStack
        - TXTruePhotozStack
        - TXMockGaussianPhotozStack
        - PZRailSummarizeBase
        - PZRailSummarize
        - PZRailPZSummarize
        - PZAddNonTomographicNZ

Two-Point:
    blurb: |
        These stages deal with measuring or predicting two-point statistics.
    stages:
        - TXJackknifeCenters
        - TXJackknifeCentersSource
        - TXTwoPointFourier
        - TXTwoPointFourierCatalog
        - TXTwoPoint
        - TXRandomCat
        - TXSubsampleRandoms
        - TXTwoPointTheoryReal
        - TXTwoPointTheoryFourier
        - TXTwoPointPixel
        - TXTwoPointPixelExtCross

Delta Sigma:
    blurb: |
        These stages measure and predict the excess surface density
    stages:
        - TXDeltaSigma
        - TXDeltaSigmaTheory
        - TXDeltaSigmaPlots

Covariance:
    blurb: |
        These stages compute covariances of measurements
    stages:
        - TXFourierGaussianCovariance
        - TXRealGaussianCovariance
        - TXFourierTJPCovariance
        - TXFourierNamasterCovariance
        - TXRealNamasterCovariance

Blinding:
    blurb: |
        These stages deal with blinding measurements. TXSmokescreenBlinding blinds
        data with the DESC Smokescreen library, and TXNullBlinding copies data
        without blinding it. See :doc:`/blinding` for how to use them.
    stages:
        - TXSmokescreenBlinding
        - TXNullBlinding

Plots:
    blurb: |
        These stages make plots out TXPipe output data
    stages:
        - TXTwoPointPlots
        - TXTwoPointPlotsFourier
        - TXConvergenceMapPlots
        - TXMapPlots
        - PZRealizationsPlot
        - TXTwoPointPlotsTheory
        - TXPhotozPlot

Diagnostics:
    blurb: |
        These stages compute and/or plot diagnostics of catalogs or other data
    stages:
        - TXDiagnosticQuantiles
        - TXSourceDiagnosticPlots
        - TXLensDiagnosticPlots
        - TXResponseInBins
        - TXPSFDiagnostics
        - TXPSFMomentCorr
        - TXRoweStatistics
        - TXTauStatistics
        - TXGalaxyStarShear
        - TXGalaxyStarDensity
        - TXBrighterFatterPlot
        - TXGammaTFieldCenters
        - TXGammaTStars
        - TXGammaTRandoms
        - TXApertureMass
        - TXFocalPlanePlot

Source Injection:
    blurb: |
        These stages ingest and use synthetic source injection information
    stages:
        - TXIngestSSIGCR
        - TXMatchSSI
        - TXIngestSSIMatchedDESBalrog
        - TXSSIMagnification
        - TXAuxiliarySSIMaps
        - TXMapPlotsSSI
        - TXIngestSSIDESBalrog
        - TXIngestSSIDetectionDESBalrog

Cluster Lensing:
    blurb: |
        These stages measure the stacked weak lensing profiles of clusters, in the
        extension module txpipe.extensions; see :ref:`Cluster lensing profiles`.
    stages:
        - CLClusterBinningRedshiftRichness
        - CLClusterSourceSelect
        - CLClusterShearCalibrator
        - CLClusterEnsembleProfiles
        - CLClusterSACC

Extensions:
    blurb: |
        These stages are written for TXPipe extension projects. They are not imported
        by default; see :ref:`TXPipe Stages`.
    stages:
        - TXTwoPointSCIA
        - TXTwoPointSCIAArc
        - TXTwoPointSourcePixel
        - TXTwoPointCluster
        - TXIngestPlanckLensingMaps
        - TXIngestQuaia
        - TXCMBLensingCrossMonteCarloCorrection
        - TXTwoPointFourierCMBLensingCrossDensity
        - HOSStage
        - HOSFSB

New and Miscellaneous:
    blurb: |
        These stages either don't fit into a category above or have not yet been
        assigned to one.
    stages:
        - TXTracerMetadata
        - TXParqetToHDF

""")

def generate():
    # Imported here so that callers (e.g. conf.py) can mock heavy dependencies first.
    root = os.path.dirname(DOCS_DIR)
    if root not in sys.path:
        sys.path.append(root)
    import txpipe
    # The extension stages are not imported by default, but we want to document them
    import txpipe.extensions
    import ceci

    stages = {}
    files = {}

    for name, section_data in sections.items():
        stages_in_section = section_data["stages"]
        for stage in stages_in_section:
            stages[stage] = name

    def get_doc_line(stage):
        # find the first non-empty doc line, if there is one.
        try:
            doc_lines = [s.strip() for s in stage.__doc__.split("\n")]
            doc_lines = [d for d in doc_lines if d]
            doc = doc_lines[0]
        except (AttributeError, IndexError):
            doc = ""
        if len(doc) > 100:
            doc = doc[:96] + " ..."
        return doc

    def get_name(cls):
        module = cls.__module__
        if module is None or module == str.__class__.__module__:
            return cls.__name__
        return module + '.' + cls.__name__

    qual_names = collections.defaultdict(list)

    def describe_config(cls):
        lines = ["            <UL>"]
        for name, val in cls.config_options.items():
            if isinstance(val, ceci.config.StageParameter):
                req = val.required
                default = val.default
                if val.dtype is None:
                    dt = "any"
                else:
                    dt = val.dtype.__name__
                help = val._help
            else:
                help = ""
                if isinstance(val, type):
                    dt = val.__name__
                    req = True
                    default = None
                else:
                    dt = type(val).__name__
                    req = False
                    default = val
            # The help text can contain characters that are special in HTML
            help = html.escape(str(help)) if help else ""
            if req:
                lines.append(f"            <LI><strong>{name}</strong>: ({dt}) Required. {help}</LI>")
            else:
                lines.append(f"            <LI><strong>{name}</strong>: ({dt}) Default={html.escape(str(default))}. {help}</LI>")
        lines.append("            </UL>")
        return "\n".join(lines)


    def describe_inputs_or_outputs(d):
        if not d:
            return "None"
        out = ["\n"]
        for tag, ftype in d:
            out.append(f"    - {tag}: {ftype.__name__}")
        return "\n".join(out)



    for class_name, (cls, path) in txpipe.PipelineStage.pipeline_stages.items():
        if class_name == "BaseStageDoNotRunDirectly":
            continue
        if class_name not in stages:
            print("Warning - update the section list for ", class_name)

        qual_name = get_name(cls)
        section = stages.get(class_name, "New and Miscellaneous")
        doc = get_doc_line(cls)
        qual_names[section].append((qual_name, doc, cls))


    for name, section_data in sections.items():
        with open(os.path.join(DOCS_DIR, "src", "stages", f"{name}.rst"), "w") as f:
            f.write(name + "\n")
            f.write(("=" * len(name)) + "\n\n")
            f.write(section_data["blurb"] + "\n")
            files[name] = f

            for qual_name, doc, _ in qual_names[name]:
                f.write(f"* :py:class:`~{qual_name}` - {doc}\n\n")
            f.write("\n")

            for qual_name, _, cls in qual_names[name]:
                if cls.dask_parallel:
                    par_text = "Yes - Dask"
                elif cls.parallel:
                    par_text = "Yes - MPI"
                else:
                    par_text = "No - Serial"

                config_text = describe_config(cls)

                inputs_text = describe_inputs_or_outputs(cls.inputs)
                outputs_text = describe_inputs_or_outputs(cls.outputs)



                f.write(f"""
.. autotxclass:: {qual_name}
    :members:
    :exclude-members: run

    Inputs: {inputs_text}

    Outputs: {outputs_text}

    Parallel: {par_text}


    .. collapse:: Configuration

        .. raw:: html

{config_text}


""")



    with open(os.path.join(DOCS_DIR, "src", "stages.rst"), "w") as f:
        f.write(""".. Autogenerated by make-stages.py

TXPipe Stage Listing
====================

.. toctree::
   :maxdepth: 1
   :caption: Contents:

""")
        f.write("   stages/base\n")
        for s, sd in sections.items():
            f.write("   stages/" + s + "\n")
        f.write("\n")

if __name__ == "__main__":
    generate()
