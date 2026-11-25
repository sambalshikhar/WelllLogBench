# ======================================================================
#  Updated Multi-Well QA Category Map – Based on Expert Review
#  (All questions can reference two or more wells in a single formation)
# ======================================================================

# Key changes based on expert feedback:
# 1. Enhanced mineral volumetric approach for carbonate complexity
# 2. Added rock type/texture dependent parameters (especially for Archie)
# 3. Enhanced external data requirements (diagenetic models, SEM, thin sections)
# 4. Added comprehensive geochemical and petrographic data requirements
# 5. Emphasized production data for validation and cutoff determination
# 6. Added variable matrix properties for carbonates
# 7. Enhanced core analysis and SCAL data requirements

lithology_multi_well_categories = {
    # --------------------------------------------------------------
    # 1. Lithology & Mineralogy
    # --------------------------------------------------------------
    "LITHOLOGY_AND_MINERALOGY_ID": {
        "description": (
            "Identify main rock types present and explain how mineralogy drives their log responses "
            "across multiple wells in a single formation using advanced mineral volumetric approaches."
        ),
        "subcategories": {
            "MINERALOGICAL_INFLUENCES_ON_LOGS": {
                "minimum_input": [
                    "GR", "CGR", "THOR", "URAN", "POTA", "PEF", "RHOB", "NPHI", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "ideal_input": [
                    "GR", "CGR", "THOR", "URAN", "POTA", "RHOB", "NPHI",
                    "DTC", "VP_VS_RATIO", "SP", "PEF", "UMAA_CALC", "M", "N", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "additional_extra_external_information": [
                    "Core XRD/XRF analysis", "Elemental-capture spectroscopy (ECS)",
                    "Thin-section petrography - HIGHLY RECOMMENDED", "SEM-EDX analysis",
                    "Core diffraction analysis for clay typing", "Stratigraphic context",
                    "Drilling mud composition records", "Wellbore quality logs (DRHO, CALI, BS)",
                    "Geochemical logs - ESSENTIAL for mineral identification",
                    "Calcimetry from mud logs", "Cuttings description"
                ],
                "carbonate_considerations": [
                    "Abu Dhabi carbonate reservoirs have variety of minerals",
                    "Complex mineralogy affects porosity and saturation calculations",
                    "Mineral volumetric approach essential over simple lithology",
                    "PEF log crucial for complex mineralogy settings"
                ],
                "example_question_style": [
                    "Between {WELL_1} and {WELL_2} in the {FORMATION} formation, which mineralogical factors inferred from CGR and PE explain the different gamma ray responses?",
                    "How do THOR/URAN ratios differ between clay-rich shale in {WELL_1} and clean sandstone in {WELL_2} within the {FORMATION} formation, and what minerals do they imply?",
                    "Which well in {WELL_LIST} shows PE spikes that suggest heavy-mineral layers (e.g., pyrite-rich shales or anhydritic carbonates) in the {FORMATION} formation?",
                    "Compare mineralogy variations (calcite, dolomite, anhydrite, chert) and their effects on log responses between {WELL_1} and {WELL_2} in the {FORMATION} formation.",
                    "How do specific mineralogical factors explain the observed gamma ray responses in both carbonates and shales across {WELL_LIST} within the {FORMATION} formation?"
                ]
            }
        }
    },

    # --------------------------------------------------------------
    # 2. Carbonate Classification & Identification
    # --------------------------------------------------------------
    "CARBONATE_CLASSIFICATION_AND_IDENTIFICATION": {
        "description": (
            "Classify and characterise carbonate rock types (limestone, dolomite, chalk, etc.) and their "
            "textures across multiple wells in a single formation."
        ),
        "subcategories": {
            "CARBONATE_LITHOLOGY_IDENTIFICATION": {
                "minimum_input": [
                    "RHOB", "NPHI", "PEF", "GR", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "ideal_input": [
                    "RHOB", "NPHI", "DTC", "VP_VS_RATIO", "GR", "SP", "PEF",
                    "UMAA_CALC", "PHIT_AVG", "RDEP", "RMED", "RXO", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "additional_extra_external_information": [
                    "Core Dunham/Embry-Klovan textures", "Thin sections analysis",
                    "Facies models", "Borehole image logs", "NMR logs",
                    "Geochemical logs for mineralogy identification - ESSENTIAL",
                    "SEM analysis", "Core and mineral information for calibration",
                    "XRD analysis for mineral composition", "Calcimetry from mud logs"
                ],
                "example_question_style": [
                    "Differentiate dolomite in {WELL_1} from limestone in {WELL_2} in the {FORMATION} formation using RHOB–NPHI separation and PE values.",
                    "Which depths show chalky versus vuggy carbonate textures when comparing {WELL_1} and {WELL_2} in the {FORMATION} formation, and how are they expressed on sonic and neutron logs?",
                    "Identify zones of dolomitisation in {WELL_1} and explain their effect on RHOB, NPHI and PE relative to undolomitised carbonates in {WELL_2} within the {FORMATION} formation.",
                    "What are the main carbonate lithologies (limestone, dolomite, chalk) across {WELL_LIST} in the {FORMATION} formation?"
                ]
            }
        }
    },

    # --------------------------------------------------------------
    # 3. Lithology–Petrophysics Interactions
    # --------------------------------------------------------------
    "LITHOLOGY_PETROPHYSICS_INTERACTIONS": {
        "description": (
            "Quantify how lithology governs porosity, permeability and resistivity behaviour "
            "when comparing multiple wells in a single formation using mineral volumetric approach."
        ),
        "subcategories": {
            "POROSITY_PERMEABILITY_LITHOLOGY_LINK": {
                "minimum_input": [
                    "GR", "RHOB", "NPHI", "RDEP", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "ideal_input": [
                    "GR", "RHOB", "NPHI", "DTC", "VP_VS_RATIO", "RDEP",
                    "RXO", "RMED", "SP", "PHIE_AVG", "VSHALE_GR", "CALI",
                    "NMR_LOGS", "PEF", "DEPT", "Lithology Attribute", "WELL_LIST"
                ],
                "additional_extra_external_information": [
                    "Core poro-perm data", "NMR porosity & T2", "Pressure-transient tests",
                    "Image-log fracture density", "SCAL data - CRUCIAL",
                    "Cuttings description", "Core description",
                    "Routine core analysis (RCAL)", "Mineral volumetric curves"
                ],
                "example_question_style": [
                    "Compare total versus effective porosity in sandstone across {WELL_1} and {WELL_2} within the {FORMATION} formation.",
                    "Within sandstone of {WELL_1} in the {FORMATION} formation, where is RXO–RDEP separation greatest and how does this compare to {WELL_2}?",
                    "How does lithology impact porosity and permeability differences between {WELL_1} and {WELL_2} in the {FORMATION} formation?",
                    "Are specific facies/lithologies controlling reservoir quality differently across {WELL_LIST} in the {FORMATION} formation?"
                ]
            },
            "CLAY_CONTENT_ELECTRICAL_PROPERTIES": {
                "minimum_input": [
                    "GR", "RDEP", "RHOB", "NPHI", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "ideal_input": [
                    "GR", "SP", "RDEP", "RSHA", "RXO", "RMED", "RHOB",
                    "NPHI", "VSHALE_GR", "CGR", "THOR", "URAN", "POTA", "PEF",
                    "DEPT", "Lithology Attribute", "WELL_LIST"
                ],
                "additional_extra_external_information": [
                    "XRD clay typing", "CEC measurements", "Qv data",
                    "Thin-section clay texture", "Dielectric logs",
                    "Image logs", "Core data", "Depositional setting knowledge"
                ],
                "example_question_style": [
                    "In clay-rich shale (VSHALE > 0.35) within the {FORMATION} formation, how does clay volume affect shallow vs deep resistivity in {WELL_1} compared with {WELL_2}?",
                    "Using THOR/URAN, contrast clay-mineral variations between shales of {WELL_1} and {WELL_2} in the {FORMATION} formation, and discuss their RHOB–NPHI crossover effects.",
                    "Compare clay-rich or marl intervals and their effects on electrical properties between {WELL_1} and {WELL_2} in the {FORMATION} formation."
                ]
            }
        }
    },

    # --------------------------------------------------------------
    # 4. Facies, Reservoir Quality & Stratigraphy
    # --------------------------------------------------------------
    "FACIES_RESERVOIR_QUALITY_AND_STRATIGRAPHY": {
        "description": (
            "Relate depositional facies and stratigraphic stacking to reservoir quality across multiple "
            "wells in a single formation, always referencing controlling lithologies."
        ),
        "subcategories": {
            "FACIES_CONTROL_ON_RESERVOIR_QUALITY": {
                "minimum_input": [
                    "GR", "RHOB", "NPHI", "RDEP", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "ideal_input": [
                    "GR", "CGR", "K_TH_RATIO", "RHOB", "NPHI", "RDEP",
                    "PHIE_AVG", "VSHALE_GR", "DTC", "PEF", "SP", "NMR_LOGS",
                    "DEPT", "Lithology Attribute", "WELL_LIST"
                ],
                "additional_extra_external_information": [
                    "Core-defined facies", "Sedimentological logs", "Biostratigraphy",
                    "Seismic facies", "Image logs", "Cuttings description",
                    "Core data RCAL", "SCAL data", "XRD (clay analysis)",
                    "Geochemical logs"
                ],
                "example_question_style": [
                    "Which sandstone lithofacies in {WELL_LIST} offers the best combination of high PHIE_AVG and high RDEP in the {FORMATION} formation?",
                    "How does increasing clay content degrade reservoir quality proxies in sandstone across {WELL_1} versus {WELL_2} in the {FORMATION} formation?",
                    "Rank lithofacies (clean sandstone, argillaceous sandstone, shale) from best to poorest reservoir quality in each well within the {FORMATION} formation."
                ]
            },
            "LITHOLOGY_SEQUENCE_TREND": {
                "minimum_input": [
                    "GR", "SP", "RDEP", "RHOB", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "ideal_input": [
                    "GR", "CGR", "K_TH_RATIO", "RHOB", "NPHI",
                    "DTC", "VP_VS_RATIO", "SP", "RDEP", "PEF",
                    "DEPT", "Lithology Attribute", "WELL_LIST"
                ],
                "additional_extra_external_information": [
                    "Core sequence framework", "Biostratigraphy",
                    "Chemostratigraphy", "Seismic sequences",
                    "Image/dipmeter logs", "Core lithological description"
                ],
                "example_question_style": [
                    "Describe fining-upward vs coarsening-upward trends in {WELL_1} and compare with {WELL_2} within the {FORMATION} formation.",
                    "Identify flooding surfaces marked by GR shifts across {WELL_LIST} in the {FORMATION} formation.",
                    "How do stacking patterns of sandstone and shale reflect energy changes between wells in the {FORMATION} formation?"
                ]
            },
        }
    },

    # --------------------------------------------------------------
    # 5. Lithofacies Discrimination by Logs
    # --------------------------------------------------------------
    "LITHOFACIES_DISCRIMINATION_BY_LOGS": {
        "description": (
            "Test how log combinations separate lithofacies across multiple wells in a single formation, explicitly "
            "referencing each lithology involved."
        ),
        "subcategories": {
            "LOG_AND_CROSSPLOT_LITHOFACIES_DIFFERENTIATION": {
                "minimum_input": [
                    "GR", "NPHI", "RHOB", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "ideal_input": [
                    "GR", "NPHI", "RHOB", "DTC", "VP_VS_RATIO", "SP",
                    "RDEP", "PEF", "UMAA_CALC", "CGR", "THOR", "URAN",
                    "POTA", "DEPT", "Lithology Attribute", "WELL_LIST"
                ],
                "additional_extra_external_information": [
                    "Calibrated core facies", "Petrographic analyses",
                    "ML facies models", "VSH derived logs",
                    "Cuttings information", "Geochemical logs for mineralogy identification",
                    "XRD analysis"
                ],
                "example_question_style": [
                    "On an NPHI–RHOB cross-plot, which clusters correspond to mudstone, siltstone and sandstone in each well of {WELL_LIST} within the {FORMATION} formation?",
                    "Which two-log combination best separates carbonate from siliciclastic lithologies across wells in the {FORMATION} formation?",
                    "Suggest GR and PE thresholds that delineate shale from sand-rich lithofacies in {WELL_LIST} within the {FORMATION} formation.",
                    "How well do logs (gamma ray, photoelectric factor, crossplots) distinguish lithofacies across {WELL_LIST} in the {FORMATION} formation?"
                ]
            }
        }
    }
}

# ======================================================================
#  Multi-Well QA Category Map – Numerical & Statistical Analysis
# ======================================================================

numerical_statistical_multi_well_categories = {
    "NUMERICAL_AND_STATISTICAL_ANALYSIS": {
        "description": (
            "Covers direct-value look-ups, summary statistics, trend and deviation detection, "
            "cross-plot correlations, simple equation-based calculations and thorough log-quality "
            "control — all performed **across multiple wells** in a single formation."
        ),
        "subcategories": {
            "DIRECT_VALUE_LOOKUP": {
                "description": "Returns one or more log values at requested depths in the wells listed.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                "example_question_style": [
                    "What is the {LOG_CURVE} value at X m in {WELL_1} and at the equivalent depth in {WELL_2} within the {FORMATION} formation?",
                    "Give the {LOG_CURVE} reading at Y m for every well in {WELL_LIST} in the {FORMATION} formation."
                ]
            },
            "STATISTICAL_ANALYSIS": {
                "description": "Supplies mean, st-dev or variance for a log **in each well** with enhanced conditional analysis.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "Lithology Attribute", "Rock_Type_Classification", "WELL_LIST"],
                "additional_extra_external_information": [
                    "All derived logs apply", "Multiple log curves for conditional analysis",
                    "Rock type classification for meaningful statistics"
                ],
                "example_question_style": [
                    "Report mean and standard deviation of {LOG_CURVE} for every well in {WELL_LIST} within the {FORMATION} formation.",
                    "Which well shows the highest variance of {LOG_CURVE} in the {FORMATION} formation?",
                    "Calculate statistical parameters of {LOG_CURVE} restricted to specific lithology types across {WELL_LIST} in the {FORMATION} formation."
                ]
            },
            "RANGE_MIN_MAX": {
                "description": "Gives minimum and maximum values of a curve per well.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                "example_question_style": [
                    "State min–max {LOG_CURVE} for each well in {WELL_LIST} within the {FORMATION} formation.",
                    "Which well has the widest {LOG_CURVE} range in the {FORMATION} formation?"
                ]
            },
            "NOTABLE_DEVIATIONS": {
                "description": "Flags spikes or outliers relative to each well's own statistics with enhanced trend detection.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                "additional_extra_external_information": [
                    "All derived logs apply", "User-defined moving average windows",
                    "Multiple log curves for contextual analysis"
                ],
                "example_question_style": [
                    "List depths where {LOG_CURVE} exceeds its mean by >2 σ in {WELL_1} within the {FORMATION} formation; does {WELL_2} show similar anomalies?",
                    "Identify {LOG_CURVE} drops >Z units versus a 0.5 m moving average in any well of {WELL_LIST} in the {FORMATION} formation."
                ]
            },
            "TREND_ANALYSIS": {
                "description": "Examines monotonic trends or slopes within each well and crossplot relationships.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "Lithology Attribute", "WELL_LIST"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "Multiple log combinations for crossplot analysis"
                ],
                "example_question_style": [
                    "Does {LOG_CURVE} increase or decrease overall through {WELL_1} in the {FORMATION} formation? Compare the linear slope with {WELL_2}.",
                    "Calculate linear slope of {LOG_CURVE} for every well in {WELL_LIST} within the {FORMATION} formation."
                ]
            },
            "CROSS_PLOT_CORRELATION": {
                "description": "Quantifies correlation or regression between two curves in each well.",
                "minimum_input": ["<Log_A>", "<Log_B>", "DEPT", "WELL_LIST"],
                "ideal_input": ["<Log_A>", "<Log_B>", "DEPT", "WELL_LIST"],
                "example_question_style": [
                    "What is the Pearson correlation between {LOG_A} and {LOG_B} in {WELL_1} versus {WELL_2} within the {FORMATION} formation?",
                    "Compute slope of the best-fit {LOG_A}-{LOG_B} line for every well in {WELL_LIST} in the {FORMATION} formation."
                ]
            },
            "NUMERICAL_COMPARISON": {
                "description": "Compares numerical properties between intervals or lithologies **across wells**.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "Lithology Attribute", "WELL_LIST"],
                "example_question_style": [
                    "Compare mean {LOG_CURVE} in the upper half of each well in {WELL_LIST} within the {FORMATION} formation.",
                    "By how much does average {LOG_CURVE} differ between sandstone and shale across {WELL_LIST} in the {FORMATION} formation?"
                ]
            },
            "CALCULATED_PARAMETERS": {
                "description": "Computes derived parameters (e.g., AI, Vp/Vs) for each well with enhanced calibration requirements.",
                "minimum_input": ["DEPT", "RHOB", "DTC", "WELL_LIST"],
                "ideal_input": ["DEPT", "RHOB", "DTC", "DTS", "GR", "WELL_LIST"],
                "additional_extra_external_information": [
                    "Alternative VSH calculation methods (neutron/density, Clavier method)",
                    "Core data for calibration", "Cuttings data for validation",
                    "Formation-specific parameter calibration"
                ],
                "derived_logs_needed": {
                    "AI_PROXY": ["RHOB", "DTC"],
                    "VP_VS_RATIO": ["DTC", "DTS"],
                    "VSHALE_GR": ["GR"]
                },
                "example_question_style": [
                    "Compute Acoustic Impedance (AI_PROXY) at X m in all wells of {WELL_LIST} within the {FORMATION} formation.",
                    "What is Vp/Vs at depth X m in {WELL_1} and {WELL_2} in the {FORMATION} formation?",
                    "Provide VSHALE_GR at depth X m for every well in the {FORMATION} formation."
                ]
            },
            "LOG_QUALITY_CONTROL": {
                "description": "Quick QC checks for borehole condition and log integrity across wells with enhanced validation.",
                "minimum_input": ["DEPT", "CALI", "BS", "WELL_LIST"],
                "ideal_input": ["DEPT", "CALI", "BS", "DRHO", "RDEP", "RMED", "RXO", "DTC", "WELL_LIST"],
                "additional_extra_external_information": [
                    "Semblance plots", "Sonic correction and despiking analysis",
                    "Lithology context for variation validation"
                ],
                "subcategories": {
                    "DEPTH_ALIGNMENT_CHECK": {
                        "description": "Finds depth shifts between curves in each well.",
                        "minimum_input": ["DEPT", "<Any_Log_1>", "<Any_Log_2>", "WELL_LIST"],
                        "ideal_input": ["DEPT", "<Any_Log_1>", "<Any_Log_2>", "CALI", "WELL_LIST"],
                        "example_question_style": [
                            "At X m, what are {LOG_A} and {LOG_B} in {WELL_1} and {WELL_2} in the {FORMATION} formation? Do peaks align?",
                            "If {LOG_A} peaks at X m in {WELL_1} but at Y m in {WELL_2} within the {FORMATION} formation, what depth shift is implied?"
                        ]
                    },
                    "DATA_GAP_AND_NULL_DETECTION": {
                        "description": "Lists missing or constant sections in each well.",
                        "minimum_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                        "ideal_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                        "example_question_style": [
                            "What % of {LOG_CURVE} is missing in each well of {WELL_LIST} within the {FORMATION} formation?",
                            "Are there >Z m sections where {LOG_CURVE} is constant in any well within the {FORMATION} formation?"
                        ]
                    },
                    "SPIKE_AND_OUTLIER_FLAGGING": {
                        "description": "Identifies spikes/outliers in each well.",
                        "minimum_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                        "ideal_input": ["<Any_Log_Curve>", "DEPT", "WELL_LIST"],
                        "example_question_style": [
                            "Locate spikes (>Z units change) in {LOG_CURVE} for {WELL_1} within the {FORMATION} formation and compare with {WELL_2}.",
                            "Does {LOG_CURVE} exceed 3 σ from its mean in any well within the {FORMATION} formation? Report one instance."
                        ]
                    }
                }
            }
        }
    }
}

# ================================================================
#  Multi-Well QA Category Map – Porosity & Pore Systems
# ================================================================

porosity_multi_well_categories = {
    "POROSITY_AND_PORE_SYSTEMS": {
        "description": (
            "Quantifies total and effective porosity with mineral volumetric approach for "
            "carbonate complexity, classifies dominant pore types, evaluates vertical/facies-controlled "
            "porosity trends, benchmarks log-derived porosities against core data, and assesses "
            "porosity-based hydrocarbon indications across multiple wells in a single formation."
        ),
        "subcategories": {
            "TOTAL_POROSITY_DISTRIBUTION": {
                "minimum_input": [
                    "RHOB", "NPHI", "DEPT", "WELL_LIST"
                ],
                "ideal_input": [
                    "RHOB", "NPHI", "DTC", "GR", "PEF", "DEPT",
                    "PHIT_AVG", "PHI_D", "PHI_S", "PHIN_SHC", "PHID_SHC",
                    "Mineral_Volumetric_Curves", "Matrix_Density_Variable", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PHI_D": ["RHOB", "Variable_Matrix_Density"],
                    "PHI_S": ["DTC", "Variable_Matrix_Transit_Time"],
                    "PHIT_AVG": ["NPHI", "PHI_D"],
                    "VSHALE_GR": ["GR"],
                    "PHIN_SHC": ["NPHI", "VSHALE_GR"],
                    "PHID_SHC": ["RHOB", "VSHALE_GR", "Variable_Matrix_Density"]
                },
                "additional_extra_external_information": [
                    "Core porosity data", "NMR porosity data", "Full core analysis reports",
                    "Geochemical logs - ESSENTIAL for mineral identification",
                    "XRD analysis for mineral composition", "Calcimetry from mud logs",
                    "Cuttings description", "Production data for cutoff validation",
                    "Mineral volumetric curves (VQTZ, VDOL, VANHY, VCAL, VCLA, etc.)",
                    "Variable matrix density/transit time with depth"
                ],
                "carbonate_considerations": [
                    "Matrix density critical - varies with mineral composition",
                    "Ground-truth lithology inadequate for complex carbonate mineralogy",
                    "Mineral volumetric approach essential over simple lithology",
                    "PEF log crucial for complex mineralogy settings"
                ],
                "porosity_definition_clarification": [
                    "Shale-corrected porosity = Effective porosity",
                    "Total porosity includes all pore space including clay-bound water",
                    "Effective porosity excludes clay-bound water"
                ],
                "example_question_style": [
                    "Compare average shale-corrected total porosity (PHIT_AVG) between {WELL_1} and {WELL_2} in the {FORMATION} formation.",
                    "Identify depth ranges in {WELL_1} where PHID_SHC exceeds 15 p.u.; does {WELL_2} show similar high-porosity streaks in the {FORMATION} formation?",
                    "Describe vertical variation of PHIN_SHC across {WELL_LIST} in the {FORMATION} formation and discuss implications for reservoir quality.",
                    "Provide P10, P50 and P90 values of PHIT_AVG for each well in {WELL_LIST} within the {FORMATION} formation.",
                    "Which well in {WELL_LIST} displays the greatest thickness of PHIT_AVG > 20 p.u. in the {FORMATION} formation?"
                ]
            },
            "PORE_TYPE_CLASSIFICATION": {
                "minimum_input": ["NPHI", "RHOB", "DTC", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "NPHI", "RHOB", "DTC", "PEF", "RDEP", "DTS",
                    "VP_VS_RATIO", "DEPT", "PHIT_AVG", "PHIT_GAS_CORR_AVG",
                    "PHI_D", "PHI_S", "PHIN_SHC", "PHID_SHC", "UMAA_CALC",
                    "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PHI_D": ["RHOB", "Variable_Matrix_Density"],
                    "PHI_S": ["DTC", "Variable_Matrix_Transit_Time"],
                    "PHIT_AVG": ["NPHI", "PHI_D"],
                    "VP_VS_RATIO": ["DTC", "DTS"],
                    "UMAA_CALC": ["PEF", "RHOB"],
                    "PHIN_SHC": ["NPHI", "VSHALE_GR"],
                    "PHID_SHC": ["RHOB", "VSHALE_GR", "Variable_Matrix_Density"],
                    "PHIT_GAS_CORR_AVG": ["NPHI", "PHI_D"]
                },
                "additional_extra_external_information": [
                    "Image logs - HIGHLY RECOMMENDED", "Thin sections/micro-CT - HIGHLY RECOMMENDED",
                    "NMR T2 distributions", "MICP/cap-pressure data - HIGHLY RECOMMENDED",
                    "Production data for validation - HIGHLY RECOMMENDED",
                    "Geochemical logs for mineral identification", "SEM analysis for pore structure"
                ],
                "example_question_style": [
                    "Does the separation between PHIN_SHC and PHID_SHC differ markedly between {WELL_1} and {WELL_2} in the {FORMATION} formation? What does that imply about pore fluids or structure?",
                    "Are vuggy or fracture porosity signatures more common in {WELL_1} than in {WELL_2} within the {FORMATION} formation based on PHI_S anomalies?",
                    "Compare secondary-porosity indicators (PHIT_AVG vs PHIT_GAS_CORR_AVG) across {WELL_LIST} in the {FORMATION} formation.",
                    "Which well in {WELL_LIST} shows Vp/Vs anomalies suggestive of distinct pore geometries within the {FORMATION} formation?",
                    "How might microporosity affect PHIN_SHC relative to PHID_SHC in each well within the {FORMATION} formation?"
                ]
            },
            "POROSITY_VARIATION_ANALYSIS": {
                "minimum_input": ["RHOB", "NPHI", "GR", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "RHOB", "NPHI", "GR", "DTC", "DEPT",
                    "Lithology Attribute", "Facies", "PEF", "K_TH_RATIO",
                    "PHIT_AVG", "PHIE_AVG", "VSHALE_GR", "SP", "BVW",
                    "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PHI_D": ["RHOB", "Variable_Matrix_Density"],
                    "PHIT_AVG": ["NPHI", "PHI_D"],
                    "VSHALE_GR": ["GR"],
                    "K_TH_RATIO": ["POTA", "THOR"],
                    "PHIE_AVG": ["PHIT_AVG", "VSHALE_GR"],
                    "BVW": ["PHIE_AVG", "SW_ARCHIE"]
                },
                "additional_extra_external_information": [
                    "Core descriptions and facies analysis", "Diagenetic studies (XRD, SEM) - HIGHLY RECOMMENDED",
                    "Geochemical logs to identify diagenetic byproduct minerals", "Sequence-stratigraphic context",
                    "Thin sections analysis - HIGHLY RECOMMENDED", "Petrography - HIGHLY RECOMMENDED",
                    "Diagenetic models - HIGHLY RECOMMENDED", "UCS analysis on cores"
                ],
                "example_question_style": [
                    "How does PHIE_AVG trend with depth in {WELL_1} versus {WELL_2} in the {FORMATION} formation; what does that imply about compaction/diagenesis?",
                    "Compare variability (std-dev) of PHIN_SHC between the wells in {WELL_LIST} within the {FORMATION} formation.",
                    "Discuss the relationship between VSHALE_GR and PHIE_AVG in each well in the {FORMATION} formation; does BVW show a parallel trend?",
                    "Identify anomalous PHIT_AVG behaviour in {WELL_LIST} within the {FORMATION} formation that might signal diagenetic overprints.",
                    "Summarise mean, median and range of PHIE_AVG and BVW for every well in {WELL_LIST} in the {FORMATION} formation."
                ]
            },
            "LOG_CORE_POROSITY_ACCURACY": {
                "minimum_input": ["PHI", "RHOB", "NPHI", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "PHI", "RHOB", "NPHI", "DTC", "DEPT",
                    "Lithology Attribute", "PHIT_AVG", "PHIE_AVG",
                    "PHI_D", "PHI_S", "PHIN_SHC", "PHID_SHC",
                    "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PHI_D": ["RHOB", "Variable_Matrix_Density"],
                    "PHI_S": ["DTC", "Variable_Matrix_Transit_Time"],
                    "PHIT_AVG": ["NPHI", "PHI_D"],
                    "PHIN_SHC": ["NPHI", "VSHALE_GR"],
                    "PHID_SHC": ["RHOB", "VSHALE_GR", "Variable_Matrix_Density"],
                    "PHIE_AVG": ["PHIT_AVG", "VSHALE_GR"]
                },
                "additional_extra_external_information": [
                    "Core analysis reports", "Depth-shift details", "NMR core porosity",
                    "High-res core CT", "Image logs - HIGHLY RECOMMENDED",
                    "Thin section analysis - HIGHLY RECOMMENDED", "Geochemical logs",
                    "XRD analysis", "Calcimetry from mud logs", "Cuttings description",
                    "Core porosity correction methodology documentation"
                ],
                "example_question_style": [
                    "How well does PHIT_AVG correlate with core porosity in {WELL_1} compared with {WELL_2} in the {FORMATION} formation?",
                    "Locate depths where |PHI–PHIE_AVG| > 3 p.u. in each well within the {FORMATION} formation.",
                    "Report R² between PHI and PHID_SHC for wells in {WELL_LIST} for the {FORMATION} formation.",
                    "If systematic offset exists in {WELL_1}, propose a linear calibration; is the same needed for {WELL_2} in the {FORMATION} formation?",
                    "Compare scatter of PHI vs PHIT_GAS_CORR_AVG across {WELL_LIST} in the {FORMATION} formation and suggest reasons for mismatch."
                ]
            },
        }
    }
}

# ================================================================
#  Multi-Well QA Category Map – Permeability & Flow Units
# ================================================================

permeability_multi_well_categories = {
    "PERMEABILITY_AND_FLOW_UNITS": {
        "description": (
            "Estimates and interprets log-derived permeability with enhanced focus on "
            "rock type/HFU-based analysis, classifies flow units (FZI, RQI), evaluates "
            "vertical or facies-controlled permeability trends, benchmarks against core data "
            "with carbonate-specific calibration, and combines invasion profiles to judge "
            "moveable-fluid potential across multiple wells in a single formation."
        ),
        "subcategories": {
            "LOG_DERIVED_PERMEABILITY_DISTRIBUTION": {
                "minimum_input": [
                    "PHIE_AVG", "RDEP", "DEPT", "SW_ARCHIE", "WELL_LIST"
                ],
                "ideal_input": [
                    "PHIE_AVG", "PHI_D", "PHI_S", "NPHI", "SW_ARCHIE",
                    "RDEP", "RMED", "RXO", "GR", "DTC", "DEPT",
                    "Lithology Attribute", "K_CORE", "VSHALE_GR", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
                    "VSHALE_GR": ["GR"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
                    "PHIE_AVG": ["PHIT_AVG", "VSHALE_GR"]
                },
                "additional_extra_external_information": [
                    "Core permeability data - ESSENTIAL for carbonate calibration",
                    "Rock fabric classification from core description",
                    "Hydraulic Flow Unit (HFU) models", "NMR permeability",
                    "Mini-permeameter / MICP data", "SCAL for relative permeability",
                    "Production data for validation", "Irreducible water saturation data",
                    "Carbonate-specific empirical model calibration factors"
                ],
                "carbonate_considerations": [
                    "Empirical models require significant modification in carbonates",
                    "Ground-truth lithologies based on most abundant mineral may be inadequate",
                    "Core data mandatory for reliable fudge factor calibration",
                    "Rock type dependent permeability cutoffs essential"
                ],
                "example_question_style": [
                    "Compare average PERM_TIXIER between {WELL_1} and {WELL_2} in the {FORMATION} formation.",
                    "Which well in {WELL_LIST} has the greatest net thickness where PERM_WYK_EXP > 100 mD in the {FORMATION} formation?",
                    "Give P10, P50, P90 for PERM_TIXIER in each well of {WELL_LIST} within the {FORMATION} formation, and compute KH (mD·m) per well.",
                    "Identify depths where VSHALE_GR < 0.2 and PERM_TIXIER > 50 mD in {WELL_1}; does {WELL_2} show similar sweet spots in the {FORMATION} formation?",
                    "Report the full PERM_WYK_EXP range and Dykstra-Parsons coefficient for every well in the {FORMATION} formation."
                ]
            },
            "FLOW_UNIT_CLASSIFICATION": {
                "minimum_input": ["PHIE_AVG", "PERM_TIXIER", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "PHIE_AVG", "PERM_TIXIER", "PERM_WYK_EXP",
                    "FZI", "RQI", "Lithology Attribute", "DEPT", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "FZI": ["PHIE_AVG", "PERM_TIXIER"],
                    "RQI": ["PHIE_AVG", "PERM_TIXIER"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Core φ-K plots", "HFU calibration", "Grain-size data",
                    "NMR pore-size distributions", "PLT data for flow validation",
                    "Production data for HFU model validation", "Sedimentological core descriptions"
                ],
                "rock_type_approach": [
                    "Better to analyze based on rock fabrics/rock types from core data",
                    "Machine learning approach for rock type extrapolation to uncored wells",
                    "HFU characterization critical for carbonate heterogeneity"
                ],
                "example_question_style": [
                    "How many hydraulic flow units (HFUs) are recognised from the FZI log in {WELL_1} vs {WELL_2} in the {FORMATION} formation, and what are their mean FZI and RQI?",
                    "Rank lithologies by median FZI separately for each well in {WELL_LIST} within the {FORMATION} formation.",
                    "Do φ-K cross-plots indicate one or several flow fabrics across {WELL_LIST} in the {FORMATION} formation? Summarise FZI for each fabric.",
                    "Which well in the {FORMATION} formation hosts more intervals with FZI > 4 µm and PERM_TIXIER > 100 mD?",
                    "Give depth ranges of high-quality flow units in {WELL_1}; are similar depths present in {WELL_2} within the {FORMATION} formation?"
                ]
            },
            "PERMEABILITY_VARIATION_ANALYSIS": {
                "minimum_input": ["PERM_TIXIER", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "PERM_TIXIER", "PERM_WYK_EXP", "PHIE_AVG", "VSHALE_GR",
                    "RDEP", "RMED", "RXO", "Lithology Attribute",
                    "Facies", "DEPT", "FZI", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "VSHALE_GR": ["GR"],
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
                    "FZI": ["PHIE_AVG", "PERM_TIXIER"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Sequence-strat picks", "Core sedimentary structures",
                    "Diagenetic models - HIGHLY RECOMMENDED", "SEM analysis - HIGHLY RECOMMENDED",
                    "ECS/geochemical logs - HIGHLY RECOMMENDED", "Thin sections analysis",
                    "XRD (clay type analysis)", "Sedimentological input", "HFU model for calibration context"
                ],
                "calibration_approach": [
                    "Better correlations achieved based on rock fabric concepts",
                    "Include sedimentology, core data, diagenetic models",
                    "Estimate R² for each HFU independently",
                    "Calibration factors should be HFU/rock type specific"
                ],
                "example_question_style": [
                    "Describe vertical PERM_TIXIER trends in {WELL_1} versus {WELL_2} in the {FORMATION} formation; how does FZI track these changes?",
                    "Do diagenetic jumps in PERM_WYK_EXP appear in both wells or only in one? Relate to PHIE_AVG in the {FORMATION} formation.",
                    "Assess impact of VSHALE_GR on PERM_TIXIER distribution across wells in the {FORMATION} formation; are trends consistent?",
                    "Locate permeability sweet spots (> 200 mD) in each well within the {FORMATION} formation and report their VDP.",
                    "Summarise mean, median, range of PERM_TIXIER for every FZI class within each well in the {FORMATION} formation."
                ]
            },
            "LOG_CORE_PERMEABILITY_ACCURACY": {
                "minimum_input": ["K_CORE", "PHIE_AVG", "RDEP", "DEPT", "SW_ARCHIE", "WELL_LIST"],
                "ideal_input": [
                    "K_CORE", "PERM_TIXIER", "PERM_WYK_EXP",
                    "Lithology Attribute", "DEPT", "PHIE_AVG",
                    "SW_ARCHIE", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Core QA/QC files", "Depth shifts", "Stressed-K data",
                    "Probe permeameter measurements"
                ],
                "example_question_style": [
                    "Report R² between K_CORE and PERM_TIXIER for each well in {WELL_LIST} within the {FORMATION} formation.",
                    "Locate depths where |K_CORE–PERM_WYK_EXP| > 1 log unit in {WELL_1}; is {WELL_2} better matched in the {FORMATION} formation?",
                    "Suggest calibration to align PERM_WYK_EXP with K_CORE in each well within the {FORMATION} formation.",
                    "Is there a lithology-dependent bias between K_CORE and PERM_TIXIER across wells in the {FORMATION} formation?",
                    "Provide RMSE (log10 units) between K_CORE and PERM_TIXIER for every well in the {FORMATION} formation."
                ]
            },
            "INVASION_PROFILE_PERMEABILITY_HINTS": {
                "description": (
                    "Uses RXO, RMED and RDEP contrasts (plus SP) to infer permeability, filtrate invasion "
                    "depth and moveable-fluid potential across wells with formation water salinity validation."
                ),
                "minimum_input": ["RDEP", "RMED", "RXO", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "SP", "RMIC",
                    "PHIE_AVG", "Lithology Attribute", "DEPT",
                    "PERM_TIXIER", "Formation_Water_Salinity_Data", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Mud filtrate properties (Rmf, salinity)",
                    "Formation water salinity - ESSENTIAL for analysis",
                    "Formation water sample tests at reservoir level - PREFERRED",
                    "Pressure/mobility data (MDT/RCI)", "Imaging-log invasion diameters"
                ],
                "critical_requirements": [
                    "Water salinities must be known for reliable interpretation",
                    "Formation water sample tests preferred over estimates",
                    "Rmf/Rw relationships critical for invasion analysis"
                ],
                "example_question_style": [
                    "Where do large RXO/RDEP ratios indicate deep invasion in {WELL_1}, and how does PERM_TIXIER compare with {WELL_2} at similar depths in the {FORMATION} formation?",
                    "Identify minimal-invasion zones in each well within the {FORMATION} formation and discuss permeability implications.",
                    "How does RMED-RDEP separation vary with lithology across {WELL_LIST} in the {FORMATION} formation?",
                    "Do SP deflections corroborate invasion-based permeability trends equally in all wells within the {FORMATION} formation?",
                    "List depths where invasion profiles plus PERM_TIXIER > 10 mD suggest moveable hydrocarbons in each well within the {FORMATION} formation."
                ]
            },
        }
    }
}

# =================================================================
#  Multi-Well QA Category Map – Saturation & Fluid Distribution
# =================================================================

saturation_multi_well_categories = {
    "SATURATION_AND_FLUID_DISTRIBUTION": {
        "description": (
            "Calculates and interprets water saturation (Sw) with rock type dependent "
            "Archie parameters, evaluates bulk-volume-of-water (BVW) and hydrocarbon "
            "movability, identifies fluid contacts, analyses gas indicators, and supplies "
            "rock type specific statistical look-ups for saturation-related curves "
            "across multiple wells in a single formation."
        ),
        "subcategories": {
            "WATER_SATURATION_ESTIMATION": {
                "minimum_input": ["RDEP", "PHIE_AVG", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "PHIE_AVG", "PHIT_AVG",
                    "RDEP_TEMPERATURE_CORR", "RW_EST_FROM_SP",
                    "Lithology Attribute", "DEPT", "VSHALE_GR", "RSHA",
                    "Variable_Archie_Parameters", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "RW_EST_FROM_SP": ["SP", "RMIC", "TEMP"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
                    "SW_SIMANDOUX": ["RDEP", "PHIE_AVG", "VSHALE_GR",
                                     "RW_EST_FROM_SP", "RSHA"]
                },
                "additional_extra_external_information": [
                    "Formation-temperature chart",
                    "Core Rw or formation-tester samples - ESSENTIAL",
                    "SCAL data for a,m,n parameter estimation - CRUCIAL",
                    "Capillary pressure data - ESSENTIAL for field development",
                    "NMR logs for saturation validation - HIGHLY RECOMMENDED",
                    "Dielectric logs for independent Sw estimation - HIGHLY RECOMMENDED"
                ],
                "archie_parameters_requirements": [
                    "Variable a,m,n parameters essential for carbonate complexity",
                    "Parameters highly variable in complex mineralogy settings",
                    "Different parameters for different rock types/textures/fabrics",
                    "SCAL crucial for lab-measured a,m,n parameters"
                ],
                "example_question_style": [
                    "Compare average Archie water saturation (SW_ARCHIE) between {WELL_1} and {WELL_2} in the {FORMATION} formation.",
                    "Identify depth intervals where SW_ARCHIE < 0.30 in {WELL_1}; does {WELL_2} show similar lows in the same formation?",
                    "Contrast SW_ARCHIE and SW_SIMANDOUX trends across {WELL_LIST} within the {FORMATION} formation. What causes the differences?",
                    "Provide P10, P50 and P90 values for SW_ARCHIE in each well of {WELL_LIST} for the {FORMATION} formation.",
                    "Which lithologies in the {FORMATION} formation display the lowest SW_SIMANDOUX values across {WELL_LIST}?"
                ]
            },
            "BVW_AND_POROSITY_SATURATION_INTEGRATION": {
                "minimum_input": ["PHIE_AVG", "SW_ARCHIE", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "PHIE_AVG", "SW_ARCHIE", "SW_SIMANDOUX", "BVW",
                    "PHIT_AVG", "PHI_D", "PHI_S",
                    "Lithology Attribute", "DEPT", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "BVW": ["PHIE_AVG", "SW_ARCHIE"]
                },
                "additional_extra_external_information": [
                    "Core cap-pressure data",
                    "Relative-permeability curves",
                    "NMR logs for validation - HIGHLY RECOMMENDED",
                    "SCAL data - CRUCIAL"
                ],
                "example_question_style": [
                    "Does BVW stay roughly constant with depth in both {WELL_1} and {WELL_2} in the {FORMATION} formation, suggesting irreducible water saturation?",
                    "Locate zones where BVW is noticeably lower in {WELL_1} than in {WELL_2} within the {FORMATION} formation.",
                    "How does BVW vary among the main lithofacies within the {FORMATION} formation across {WELL_LIST}?",
                    "Compare implications of BVW trends for hydrocarbon movability between {WELL_1} and {WELL_2} in the same formation.",
                    "Give the mean and range of BVW for each well in {WELL_LIST} within the {FORMATION} formation."
                ]
            },
            "HYDROCARBON_MOVABILITY_AND_INVASION": {
                "minimum_input": ["RDEP", "RXO", "RMED", "DEPT", "SW_ARCHIE", "WELL_LIST"],
                "ideal_input": [
                    "RDEP", "RXO", "RMED", "SW_ARCHIE", "BVW", "PHIE_AVG",
                    "TGAS", "DRHO", "ROP", "Lithology Attribute",
                    "DEPT", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
                    "BVW": ["PHIE_AVG", "SW_ARCHIE"]
                },
                "additional_extra_external_information": [
                    "Wireline formation-tester mobility / pressure",
                    "Mud-gas chromatography",
                    "Production-test or DST results"
                ],
                "example_question_style": [
                    "Where do large RDEP/RXO ratios with low SW_ARCHIE (< 0.40) indicate moveable hydrocarbons in {WELL_1}, and are similar signatures present in {WELL_2} within the {FORMATION} formation?",
                    "Do negative DRHO deflections align with low SW_ARCHIE and high RDEP in both wells within the {FORMATION} formation?",
                    "List depths where TGAS peaks overlap with resistive (high RDEP) and porous (high PHIE_AVG) intervals across {WELL_LIST} in the {FORMATION} formation.",
                    "Compare invasion profiles (RXO vs RMED vs RDEP) between {WELL_1} and {WELL_2} for the {FORMATION} formation.",
                    "Identify intervals showing minimal invasion and low SW_ARCHIE across {WELL_LIST} in the {FORMATION} formation; what does this say about permeability and fluid type?"
                ]
            },
            "FLUID_CONTACT_DETECTION": {
                "minimum_input": ["RDEP", "RMED", "DEPT", "SW_ARCHIE", "WELL_LIST"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "SP", "GR", "PHIE_AVG",
                    "SW_ARCHIE", "SW_SIMANDOUX", "BVW", "TGAS", "ROP",
                    "Lithology Attribute", "DEPT", "NPHI", "RHOB",
                    "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Pressure-gradient data",
                    "Formation-tester fluid gradients",
                    "Seismic flat-spots or AVO indications"
                ],
                "example_question_style": [
                    "Where does RDEP drop sharply and SW_ARCHIE rise toward 1.0, suggesting a water contact in {WELL_1}, and is a comparable contact visible in {WELL_2} within the {FORMATION} formation?",
                    "Do SP or GR shifts corroborate any inferred fluid contacts across {WELL_LIST} in the {FORMATION} formation?",
                    "Identify potential gas-oil or oil-water contacts using RDEP, NPHI-RHOB and SW_ARCHIE signatures across {WELL_LIST} in the {FORMATION} formation.",
                    "Which logs provide the clearest evidence of fluid transitions, and how do they differ between {WELL_1} and {WELL_2} within the {FORMATION} formation?",
                    "Discuss uncertainties in contact depth given the RDEP, SW_ARCHIE and PHIE_AVG data across {WELL_LIST} in the {FORMATION} formation."
                ]
            },
        }
    }
}

# ======================================================================
#  Multi-Well QA Category Map – Hydrocarbon Indication & Fluid Evaluation
# ======================================================================

hydrocarbon_multi_well_categories = {
    "HYDROCARBON_INDICATION_AND_FLUID_EVALUATION": {
        "description": (
            "Identifies and evaluates hydrocarbon shows using log responses, fluid indicators, "
            "and petrophysical properties across multiple wells in a single formation. Assesses "
            "hydrocarbon type (oil vs gas), mobility, and commercial potential."
        ),
        "subcategories": {
            "DIRECT_HYDROCARBON_INDICATORS_QUALITATIVE": {
                "minimum_input": [
                    "RDEP", "NPHI", "RHOB", "GR", "DEPT",
                    "Lithology Attribute", "WELL_LIST"
                ],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "NPHI", "RHOB", "GR",
                    "DRHO", "SP", "DTC", "DTS", "VP_VS_RATIO",
                    "TGAS", "DEPT", "Lithology Attribute", "WELL_LIST"
                ],
                "additional_extra_external_information": [
                    "Mud-log gas readings", "Formation-fluid samples",
                    "PVT analyses", "Cased-hole logs"
                ],
                "example_question_style": [
                    "Within sandstone reservoir intervals in the {FORMATION} formation, does neutron–density crossover suggest gas pay more prominently in {WELL_1} or {WELL_2}?",
                    "List sandstone intervals across {WELL_LIST} in the {FORMATION} formation where high RDEP coincides with low NPHI, indicating hydrocarbons.",
                    "Do shale lithologies show SP reversals that might trap hydrocarbons adjacent to sands in any well within the {FORMATION} formation?",
                    "Compare resistivity anomalies (high RDEP) across {WELL_LIST} in the {FORMATION} formation that indicate hydrocarbon presence.",
                    "Which well in {WELL_LIST} shows the strongest hydrocarbon indicators in the {FORMATION} formation?"
                ]
            },
            "HYDROCARBON_TYPE_DISCRIMINATION": {
                "description": "Differentiates between oil and gas using log response combinations and fluid property indicators.",
                "minimum_input": ["RDEP", "NPHI", "RHOB", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "RDEP", "NPHI", "RHOB", "DTC", "DTS", "VP_VS_RATIO", "DRHO",
                    "CROSSOVER_FLAG", "PEF", "TGAS", "SW_ARCHIE", "PHIE_AVG",
                    "DEPT", "Lithology Attribute", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "VP_VS_RATIO": ["DTC", "DTS"],
                    "CROSSOVER_FLAG": ["NPHI", "RHOB"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Gas chromatography data", "Formation pressure data", "PVT analysis",
                    "Fluid sampling results", "NMR fluid typing logs"
                ],
                "example_question_style": [
                    "Based on neutron-density separation and VP_VS_RATIO, what hydrocarbon type (oil vs gas) is indicated in {WELL_1} versus {WELL_2} in the {FORMATION} formation?",
                    "How do CROSSOVER_FLAG and DRHO responses differentiate gas zones from oil zones across {WELL_LIST} in the {FORMATION} formation?",
                    "Which log combination best distinguishes light oil from gas across {WELL_LIST} in the {FORMATION} formation?",
                    "Compare VP_VS_RATIO and neutron-density responses to classify hydrocarbon types across {WELL_LIST} in the {FORMATION} formation."
                ]
            },
            "WATER_SATURATION_ESTIMATION": {
                "minimum_input": ["RDEP", "PHIE_AVG", "VSHALE_GR", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "RDEP", "NPHI", "RHOB", "GR", "SP", "PHIE_AVG",
                    "VSHALE_GR", "RW_EST_FROM_SP", "RSHA", "TEMP",
                    "RMIC", "DEPT", "Lithology Attribute", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
                    "SW_SIMANDOUX": ["RDEP", "PHIE_AVG", "VSHALE_GR", "RW_EST_FROM_SP", "RSHA"]
                },
                "additional_extra_external_information": [
                    "Measured formation-water Rw", "Core cap-pressure data",
                    "SCAL Archie's parameters by lithology", "PVT data",
                    "Dielectric logs"
                ],
                "example_question_style": [
                    "Assuming Rw = 0.08 Ω·m, estimate Sw for clean sandstone at depth Z m in {WELL_1} and compare with {WELL_2} in the {FORMATION} formation.",
                    "How do shaly-sand corrections alter Sw estimates across wells in {WELL_LIST} within the {FORMATION} formation?",
                    "Highlight the three lowest Sw zones in the primary sandstone reservoir across {WELL_LIST} in the {FORMATION} formation.",
                    "Compare water saturation calculations between {WELL_1} and {WELL_2} in the {FORMATION} formation.",
                    "Which well shows the most promising low water saturation zones in the {FORMATION} formation?"
                ]
            },
            "INVASION_PROFILE_ANALYSIS": {
                "description": "Analyzes resistivity invasion profiles to assess hydrocarbon mobility and filtrate effects.",
                "minimum_input": ["RDEP", "RMED", "RXO", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "RMIC", "SP", "PHIE_AVG", "SW_ARCHIE",
                    "SXO", "MHI", "Lithology Attribute", "DEPT", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "MHI": ["SXO", "SW_ARCHIE"],
                    "SXO": ["RXO", "PHIE_AVG", "RW_EST_FROM_SP"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Mud filtrate properties (Rmf)", "Formation pressure data",
                    "Image log invasion profiles", "MDT/RCI mobility measurements"
                ],
                "example_question_style": [
                    "Where do large RXO/RDEP ratios across {WELL_LIST} in the {FORMATION} formation indicate deep invasion and potential hydrocarbon mobility?",
                    "How does the invasion profile (RXO-RMED-RDEP relationship) vary across different lithologies in {WELL_1} compared to {WELL_2} in the {FORMATION} formation?",
                    "Which intervals show minimal invasion (RXO ≈ RDEP) that might indicate tight zones across {WELL_LIST} in the {FORMATION} formation?",
                    "Calculate and interpret Movable Hydrocarbon Index (MHI) for identifying mobile hydrocarbons across {WELL_LIST} in the {FORMATION} formation."
                ]
            },
            "COMMERCIAL_HYDROCARBON_ASSESSMENT": {
                "description": "Integrates all hydrocarbon indicators to assess commercial viability and production potential.",
                "minimum_input": ["PAY_FLAG_PETROPHYSICAL", "PHIE_AVG", "SW_ARCHIE", "DEPT", "WELL_LIST"],
                "ideal_input": [
                    "PAY_FLAG_PETROPHYSICAL", "PHIE_AVG", "PERM_TIXIER", "SW_ARCHIE",
                    "BVW", "MHI", "CROSSOVER_FLAG", "RDEP", "FZI", "RQI",
                    "VSHALE_GR", "Lithology Attribute", "DEPT", "WELL_LIST"
                ],
                "derived_logs_needed": {
                    "PAY_FLAG_PETROPHYSICAL": ["VSHALE_GR", "PHIE_AVG", "SW_ARCHIE"],
                    "MHI": ["SXO", "SW_ARCHIE"],
                    "FZI": ["PHIE_AVG", "PERM_TIXIER"],
                    "BVW": ["PHIE_AVG", "SW_ARCHIE"]
                },
                "additional_extra_external_information": [
                    "Economic cutoff values", "Completion design parameters",
                    "Production analogs", "Development planning constraints"
                ],
                "example_question_style": [
                    "What is the net pay thickness across {WELL_LIST} in the {FORMATION} formation based on standard petrophysical cutoffs?",
                    "Which well in {WELL_LIST} represents the highest quality commercial hydrocarbon target in the {FORMATION} formation?",
                    "How do PAY_FLAG_PETROPHYSICAL results compare with other hydrocarbon indicators across {WELL_LIST} in the {FORMATION} formation?",
                    "What is the integrated assessment of hydrocarbon potential across {WELL_LIST} in the {FORMATION} formation?",
                    "Rank the wells in {WELL_LIST} for potential hydrocarbon production in the {FORMATION} formation based on all available indicators."
                ]
            }
        }
    }
}