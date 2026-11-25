# ======================================================================
#  Updated Cross-Formation QA Category Maps
#  Based on Expert Review and Single Formation Category Maps
#  (All questions reference two or more formations in a single well)
# ======================================================================

# ============================================================================
#  Cross-Formation QA Category Map – Numerical & Statistical Analysis
# ============================================================================

numerical_statistical_cross_form_categories = {
    "NUMERICAL_AND_STATISTICAL_ANALYSIS": {
        "description": (
            "Covers direct-value look-ups, summary statistics, trend and deviation detection, "
            "cross-plot correlations, simple equation-based calculations and thorough log-quality "
            "control — all performed **across multiple formations** in a single well."
        ),

        "subcategories": {
            "DIRECT_VALUE_LOOKUP": {
                "description": "Returns one or more log values at requested depths in the formations listed.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "What is the {LOG_CURVE} value at X m in {FORMATION_1} and at the equivalent depth in {FORMATION_2}?",
                    "Give the {LOG_CURVE} reading at Y m for every formation in {FORMATION_LIST}."
                ]
            },

            "STATISTICAL_ANALYSIS": {
                "description": "Supplies mean, st-dev or variance for a log **in each formation** with enhanced conditional analysis capabilities.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "Multiple log curves for conditional analysis"
                ],
                "example_question_style": [
                    "Report mean and standard deviation of {LOG_CURVE} for every formation in {FORMATION_LIST}.",
                    "Which formation shows the highest variance of {LOG_CURVE}?",
                    "Calculate statistical parameters of {LOG_CURVE} restricted to specific lithology types across {FORMATION_LIST}."
                ]
            },
            "RANGE_MIN_MAX": {
                "description": "Gives minimum and maximum values of a curve per formation with conditional range analysis.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "Additional log curves for conditional range analysis"
                ],
                "example_question_style": [
                    "State min–max {LOG_CURVE} for each formation in {FORMATION_LIST}.",
                    "Which formation has the widest {LOG_CURVE} range?",
                    "Report min-max range of {LOG_CURVE} considering restrictions from other log values across {FORMATION_LIST}."
                ]
            },

            "NOTABLE_DEVIATIONS": {
                "description": "Flags spikes or outliers relative to each formation's own statistics with enhanced trend detection capabilities.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "User-defined moving average windows",
                    "Multiple log curves for contextual analysis"
                ],
                "example_question_style": [
                    "List depths where {LOG_CURVE} exceeds its mean by >2 σ in {FORMATION_1}; does {FORMATION_2} show similar anomalies?",
                    "Identify {LOG_CURVE} deviations from user-defined moving average to detect logging artifacts across {FORMATION_LIST}.",
                    "Generate smoothed versions of {LOG_CURVE} using moving averages for log editing and trend analysis across formations."
                ]
            },

            "TREND_ANALYSIS": {
                "description": "Examines relationships between logs in crossplot space and depth trends within each formation.",
                "minimum_input": ["<Log_A>", "<Log_B>", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["<Log_A>", "<Log_B>", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "Multiple log combinations for crossplot analysis"
                ],
                "example_question_style": [
                    "Does {LOG_CURVE} increase or decrease overall through {FORMATION_1}? Compare the linear slope with {FORMATION_2}.",
                    "Analyze depth trends in {LOG_CURVE} through each formation in {FORMATION_LIST} with visual trend confirmation.",
                    "Calculate crossplot relationships between key petrophysical logs within each formation."
                ]
            },

            "CROSS_PLOT_CORRELATION": {
                "description": "Quantifies correlation or regression between two curves in each formation.",
                "minimum_input": ["<Log_A>", "<Log_B>", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["<Log_A>", "<Log_B>", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "What is the Pearson correlation between {LOG_A} and {LOG_B} in {FORMATION_1} versus {FORMATION_2}?",
                    "Compute slope of the best-fit {LOG_A}-{LOG_B} line for every formation in {FORMATION_LIST}."
                ]
            },

            "NUMERICAL_COMPARISON": {
                "description": "Compares numerical properties between intervals or lithologies **across formations** with enhanced flexibility.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "User-defined depth windows",
                    "Multiple log curves for conditional analysis"
                ],
                "example_question_style": [
                    "Compare mean {LOG_CURVE} in the upper half of each formation in {FORMATION_LIST}.",
                    "By how much does average {LOG_CURVE} differ between sandstone and shale across {FORMATION_LIST}?",
                    "Calculate means with additional restrictions based on other log values within each formation."
                ]
            },

            "CALCULATED_PARAMETERS": {
                "description": "Computes derived parameters (e.g., AI, Vp/Vs) for each formation with enhanced calibration requirements.",
                "minimum_input": ["DEPT", "RHOB", "DTC", "FORMATION_LIST"],
                "ideal_input": ["DEPT", "RHOB", "DTC", "DTS", "GR", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "Alternative VSH calculation methods (neutron/density, Clavier method)",
                    "Core data for calibration",
                    "Cuttings data for validation",
                    "Formation-specific parameter calibration"
                ],
                "derived_logs_needed": {
                    "AI_PROXY": ["RHOB", "DTC"],
                    "VP_VS_RATIO": ["DTC", "DTS"],
                    "VSHALE_GR": ["GR"]
                },
                "example_question_style": [
                    "Compute Acoustic Impedance (AI_PROXY) at X m in all formations of {FORMATION_LIST}.",
                    "What is Vp/Vs ratio at depth X m in {FORMATION_1} and {FORMATION_2}?",
                    "Calculate shale volume using formation-specific parameters at depth X m for every formation, with calibration against alternative methods."
                ]
            }
        }
    },

    # Enhanced Log Quality Control with flag-based outputs
    "LOG_QUALITY_CONTROL": {
        "description": "Comprehensive QC checks for borehole condition and log integrity across formations with enhanced flag-based outputs.",
        "subcategories": {
            "DEPTH_ALIGNMENT_CHECK": {
                "description": "Finds depth shifts between curves with enhanced feature comparison capabilities across formations.",
                "minimum_input": ["DEPT", "<Any_Log_1>", "<Any_Log_2>", "FORMATION_LIST"],
                "ideal_input": ["DEPT", "<Any_Log_1>", "<Any_Log_2>", "CALI", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "Multiple benchmark logs for feature comparison"
                ],
                "example_question_style": [
                    "At X m, what are {LOG_A} and {LOG_B} in {FORMATION_1} and {FORMATION_2}? Do peaks align?",
                    "Compare features between log curves and benchmark logs at specific depths across {FORMATION_LIST} to assess alignment quality."
                ]
            },

            "DATA_GAP_AND_NULL_DETECTION": {
                "description": "Lists missing or constant sections with enhanced flag-based reporting across formations.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "What % of {LOG_CURVE} is missing in each formation of {FORMATION_LIST}?",
                    "Create a flag curve to identify intervals where {LOG_CURVE} is constant for sections longer than specified length across formations."
                ]
            },

            "SPIKE_AND_OUTLIER_FLAGGING": {
                "description": "Identifies spikes/outliers with flag-based outputs for QC across formations.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "Create a flag curve to highlight {LOG_CURVE} spikes across {FORMATION_LIST}.",
                    "Generate flag-based identification of {LOG_CURVE} values more than 3 standard deviations from mean in each formation."
                ]
            },

            "DENSITY_NEUTRON_CORRECTION_CHECK": {
                "description": "Checks DRHO anomalies with flag-based outputs for density/neutron QC across formations.",
                "minimum_input": ["DRHO", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["DRHO", "NPHI", "RHOB", "CALI", "BS", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": ["Bit size for validation"],
                "example_question_style": [
                    "What is max |DRHO| in each formation?",
                    "Create a flag curve identifying zones where density correction exceeds threshold values for specified length continuously across {FORMATION_LIST}."
                ]
            },

            "SONIC_LOG_QUALITY": {
                "description": "Flags cycle skipping with lithology context and enhanced validation across formations.",
                "minimum_input": ["DTC", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["DTC", "DTS", "CALI", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "Semblance plots",
                    "Sonic correction and despiking analysis",
                    "Lithology context for variation validation"
                ],
                "example_question_style": [
                    "Are DTC values <40 µs/ft or >200 µs/ft present in any formation of {FORMATION_LIST}?",
                    "Create a flag curve identifying sonic values outside expected ranges for typical formations across {FORMATION_LIST}."
                ]
            },

            "HOLE_SIZE_AND_TOOL_STANDOFF": {
                "description": "Compares CALI to bit size with density correction validation across formations.",
                "minimum_input": ["CALI", "BS", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["CALI", "BS", "DCAL", "DRHO", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": ["Density correction for borehole condition validation"],
                "example_question_style": [
                    "Average CALI–BS difference for each formation in {FORMATION_LIST}.",
                    "List depths where caliper exceeds bit size by specified units with density correction validation across formations."
                ]
            },

            "RESISTIVITY_INVERSION_CHECK": {
                "description": "Looks for RXO–RMED–RDEP order violations across formations.",
                "minimum_input": ["RDEP", "RMED", "RXO", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["RDEP", "RMED", "RXO", "RSHA", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "Depths where RXO ≫ RDEP (factor > 2) occur in each formation of {FORMATION_LIST}.",
                    "Identify zones where medium resistivity is not between shallow and deep resistivity across formations, suggesting potential tool problems."
                ]
            }
        }
    }
}

# =======================================================================
#  Cross-Formation QA Category Map – Lithology & Related Disciplines
# =======================================================================

lithology_cross_form_categories = {
    "LITHOLOGY_AND_MINERALOGY_ID": {
        "description": (
            "Identify main rock types present and explain how mineralogy drives their log responses "
            "across multiple formations in a single well."
        ),
        "subcategories": {
            "MINERALOGICAL_INFLUENCES_ON_LOGS": {
                "minimum_input": [
                    "GR", "CGR", "THOR", "URAN", "POTA", "PEF", "RHOB", "NPHI", "DEPT",
                    "Lithology Attribute", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "GR", "CGR", "THOR", "URAN", "POTA", "RHOB", "NPHI", "DTC", "VP_VS_RATIO",
                    "SP", "PEF", "UMAA_CALC", "M", "N", "DEPT", "Lithology Attribute", "FORMATION_LIST"
                ],
                "additional_extra_external_information": [
                    "Core XRD/XRF",
                    "Elemental capture spectroscopy (ECS)",
                    "Thin-section petrography",
                    "SEM-EDX",
                    "Core diffraction analysis for clay typing",
                    "Stratigraphic context",
                    "Drilling mud composition records",
                    "Wellbore quality logs (DRHO, CALI, BS)"
                ],
                "example_question_style": [
                    "Between {FORMATION_1} and {FORMATION_2}, which mineralogical factors explain the different gamma ray responses in carbonates versus shales?",
                    "How do thorium/uranium ratios differ between clay-rich intervals in {FORMATION_1} and clean lithologies in {FORMATION_2}, and what minerals do they indicate?",
                    "Which formation in {FORMATION_LIST} shows photoelectric factor spikes indicative of heavy-mineral layers (e.g., pyrite-bearing shales or anhydritic carbonates)?"
                ]
            }
        }
    },

    "BASIC_LITHOLOGY_ANALYSIS": {
        "description": "Fundamental lithology identification and analysis across multiple formations.",
        "subcategories": {
            "DIRECT_LITHOLOGY_LOOKUP": {
                "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "Image logs",
                    "Core photographs",
                    "Core description",
                    "Cuttings description",
                    "Geochemical logs",
                    "Thin sections",
                    "SEM analysis"
                ],
                "example_question_style": [
                    "What are the dominant lithologies in each formation of {FORMATION_LIST}?",
                    "Compare the main carbonate lithologies (mudstone, wackestone, packstone, grainstone) between {FORMATION_1} and {FORMATION_2}.",
                    "Identify the prevailing lithology at specific depth intervals across {FORMATION_LIST}."
                ]
            },

            "LITHOLOGY_BOUNDARY_IDENTIFICATION": {
                "minimum_input": ["Lithology Attribute", "GR", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "SP", "RDEP", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "Image logs",
                    "Core photographs",
                    "Core description",
                    "Stratigraphic framework"
                ],
                "example_question_style": [
                    "Compare lithological continuity between {FORMATION_1} and {FORMATION_2} - which shows more variation?",
                    "Identify major lithological boundaries across {FORMATION_LIST}.",
                    "Are there clay-rich or marl intervals more prominent in {FORMATION_1} or {FORMATION_2}?"
                ]
            }
        }
    },

    "LITHOLOGY_QUANTIFICATION": {
        "description": "Quantitative analysis of lithology distribution and thickness across formations.",
        "subcategories": {
            "LITHOLOGY_THICKNESS": {
                "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "Lithology derived logs",
                    "Core description",
                    "Stratigraphic tops"
                ],
                "example_question_style": [
                    "Compare the net thickness of distinct lithological units between formations in {FORMATION_LIST}.",
                    "Which formation has the greatest net thickness of sandstone layers?",
                    "Calculate the net thickness of shale layers in each formation of {FORMATION_LIST}."
                ]
            },

            "LITHOLOGY_PROPORTION": {
                "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION_LIST"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "Lithology derived logs",
                    "Core description"
                ],
                "example_question_style": [
                    "Compare the relative abundance of different lithologies across {FORMATION_LIST}.",
                    "Which formation shows the highest proportion of carbonate rocks?",
                    "Calculate the proportional distribution of rock types in each formation."
                ]
            }
        }
    },

    "LOG_LITHOLOGY_INTEGRATION": {
        "description": "Integration of log responses with lithology for petrophysical analysis across formations.",
        "subcategories": {
            "LOG_SIGNATURE_LITHOLOGY": {
                "minimum_input": ["GR", "CGR", "PEF", "RHOB", "NPHI", "DTC", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "ideal_input": ["GR", "SGR", "CGR", "SP", "PEF", "DTC", "TGAS", "NPHI", "RDEP", "DTS", "RHOB", "DRHO", "CALI", "BS", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "ECS-type or Geochemical logs",
                    "VSH derived logs",
                    "UMAA derived logs",
                    "M and N derived logs",
                    "Cuttings description",
                    "Core lithological description"
                ],
                "example_question_style": [
                    "Compare characteristic log signatures between different lithologies across {FORMATION_LIST}.",
                    "How does neutron-density separation behave across the main lithologies in {FORMATION_1} versus {FORMATION_2}?",
                    "Which log combination best distinguishes lithofacies across all formations in {FORMATION_LIST}?"
                ]
            },

            "LITHOLOGY_SEQUENCE_TREND": {
                "minimum_input": ["GR", "SP", "RDEP", "RHOB", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "ideal_input": ["GR", "SP", "RDEP", "RHOB", "NPHI", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "PHI derived logs",
                    "VSH derived logs",
                    "Stratigraphy data",
                    "Seismic data",
                    "Core data",
                    "Depositional environment maps",
                    "Biostratigraphy"
                ],
                "example_question_style": [
                    "Compare lithological sequences and depositional trends between {FORMATION_1} and {FORMATION_2}.",
                    "Which formations in {FORMATION_LIST} show fining-upward versus coarsening-upward sequences?",
                    "Describe depositional pattern differences across {FORMATION_LIST}."
                ]
            }
        }
    },

    "CARBONATE_CLASSIFICATION_AND_IDENTIFICATION": {
        "description": "Classify and characterise carbonate rock types across multiple formations.",
        "subcategories": {
            "CARBONATE_LITHOLOGY_IDENTIFICATION": {
                "minimum_input": ["RHOB", "NPHI", "PEF", "GR", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "ideal_input": ["RHOB", "NPHI", "DTC", "VP_VS_RATIO", "GR", "SP", "PEF", "UMAA_CALC", "PHIT_AVG", "RDEP", "RMED", "RXO", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
                "additional_extra_external_information": [
                    "Core Dunham / Embry–Klovan textures",
                    "Thin sections",
                    "Facies models",
                    "Borehole image logs",
                    "NMR logs",
                    "Geochemical logs for mineralogy identification",
                    "SEM analysis",
                    "Core and mineral information for calibration"
                ],
                "example_question_style": [
                    "Compare carbonate lithologies (limestone, dolomite, chalk) between {FORMATION_1} and {FORMATION_2}.",
                    "Differentiate dolomite zones across {FORMATION_LIST} using density-neutron separation and photoelectric factor values.",
                    "Which formations show evidence of dolomitisation and how do their log responses differ from undolomitised carbonates?"
                ]
            }
        }
    },
    # "FACIES_RESERVOIR_QUALITY_AND_STRATIGRAPHY": {
    #     "description": "Relate depositional facies and stratigraphic stacking to reservoir quality across formations.",
    #     "subcategories": {
    #         "FACIES_CONTROL_ON_RESERVOIR_QUALITY": {
    #             "minimum_input": ["GR", "RHOB", "NPHI", "RDEP", "PHIE_AVG", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
    #             "ideal_input": ["GR", "CGR", "K_TH_RATIO", "RHOB", "NPHI", "RDEP", "PHIE_AVG", "VSHALE_GR", "DTC", "PEF", "SP", "NMR_LOGS", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
    #             "additional_extra_external_information": [
    #                 "Core-defined facies",
    #                 "Sedimentological logs",
    #                 "Biostratigraphy",
    #                 "Seismic facies",
    #                 "Image logs",
    #                 "Cuttings description",
    #                 "Core data RCAL",
    #                 "SCAL data",
    #                 "XRD (clay analysis)",
    #                 "Geochemical logs"
    #             ],
    #             "example_question_style": [
    #                 "Which formations in {FORMATION_LIST} have facies that best control reservoir quality?",
    #                 "Compare reservoir quality proxies between sandstone lithofacies across {FORMATION_LIST}.",
    #                 "Rank lithofacies from best to poorest reservoir quality across all formations."
    #             ]
    #         },

    #         "LITHOLOGY_SEQUENCE_TREND": {
    #             "minimum_input": ["GR", "SP", "RDEP", "RHOB", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
    #             "ideal_input": ["GR", "CGR", "K_TH_RATIO", "RHOB", "NPHI", "DTC", "VP_VS_RATIO", "SP", "RDEP", "PEF", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
    #             "additional_extra_external_information": [
    #                 "Core sequence framework",
    #                 "Biostratigraphy",
    #                 "Chemostratigraphy",
    #                 "Seismic sequences",
    #                 "Image/dipmeter logs",
    #                 "Core lithological description"
    #             ],
    #             "example_question_style": [
    #                 "Compare fining-upward versus coarsening-upward trends across {FORMATION_LIST}.",
    #                 "Identify sequence boundaries marked by lithology changes between formations.",
    #                 "How do stacking patterns reflect depositional energy changes across formations?"
    #             ]
    #         },

    #         "LITHOLOGY_FAULTS_RESERVOIR_QUALITY": {
    #             "minimum_input": ["CALI", "GR", "RHOB", "RDEP", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
    #             "ideal_input": ["CALI", "DCAL", "GR", "RHOB", "NPHI", "DTC", "DTS", "VP_VS_RATIO", "RDEP", "DRHO", "DTE", "PEF", "URAN", "DEPT", "Lithology Attribute", "FORMATION_LIST"],
    #             "additional_extra_external_information": [
    #                 "3-D seismic faults",
    #                 "Fault-seal analysis",
    #                 "Core fault rocks",
    #                 "Image logs",
    #                 "Stoneley data",
    #                 "Extended well tests",
    #                 "Production data",
    #                 "Core data",
    #                 "XRD analysis"
    #             ],
    #             "example_question_style": [
    #                 "Compare fracturing indicators between formations using caliper enlargements and sonic responses.",
    #                 "How do porosity and resistivity changes across fault zones differ between {FORMATION_1} and {FORMATION_2}?",
    #                 "Identify formations most affected by structural disruption based on log responses."
    #             ]
    #         }
    #     }
    # }
}

# ======================================================================
#  Cross-Formation QA Category Map – Saturation & Fluid Distribution
# ======================================================================

saturation_cross_form_categories = {
    "SATURATION_AND_FLUID_DISTRIBUTION": {
        "description": (
            "Calculates and interprets water saturation (Sw) with rock type dependent "
            "Archie parameters, evaluates bulk-volume-of-water (BVW) and hydrocarbon "
            "movability, identifies fluid contacts, analyses gas indicators, and supplies "
            "rock type specific statistical look-ups across multiple formations."
        ),

        "subcategories": {
            "WATER_SATURATION_ESTIMATION": {
                "minimum_input": [
                    "RDEP", "PHIE_AVG", "DEPT", "RW_ESTIMATION", 
                    "Rock_Type_Archie_Parameters", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "PHIE_AVG", "PHIT_AVG",
                    "RDEP_TEMPERATURE_CORR", "RW_EST_FROM_SP", "RW_FROM_SAMPLES",
                    "Lithology Attribute", "Rock_Type_Classification", "DEPT", 
                    "VSHALE_GR", "RSHA", "Variable_Archie_Parameters", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "RW_EST_FROM_SP": ["SP", "RMIC", "TEMP"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"],
                    "SW_SIMANDOUX": ["RDEP", "PHIE_AVG", "VSHALE_GR", "RW_EST_FROM_SP", "RSHA"]
                },
                "additional_extra_external_information": [
                    "Formation-temperature chart",
                    "Core Rw or formation-tester samples - ESSENTIAL",
                    "Water sample information converted to curves using temperature",
                    "Waxman-Smits CEC data",
                    "NMR logs for saturation validation - HIGHLY RECOMMENDED",
                    "Dielectric logs for independent Sw estimation - HIGHLY RECOMMENDED",
                    "SCAL data for a,m,n parameter estimation - CRUCIAL",
                    "Capillary pressure data - ESSENTIAL for field development",
                    "Core description for rock type identification - ESSENTIAL",
                    "Thin sections for texture analysis",
                    "Production data for validation",
                    "Saturation height models (SHM) for field development"
                ],
                "archie_parameters_requirements": [
                    "Variable a,m,n parameters essential for carbonate complexity",
                    "Parameters highly variable in complex mineralogy settings",
                    "Different parameters for different rock types/textures/fabrics",
                    "m can vary from 1-1.2 (highly fractured) to 3-4+ (microporous)",
                    "Core analysis essential to link rock types to log responses",
                    "SCAL crucial for lab-measured a,m,n parameters"
                ],
                "example_question_style": [
                    "Compare average Archie water saturation (SW_ARCHIE) using rock type dependent parameters across {FORMATION_LIST}.",
                    "Identify depths where SW_ARCHIE < 0.30 in {FORMATION_1}; does {FORMATION_2} show similar lows?",
                    "Contrast SW_ARCHIE and SW_SIMANDOUX across {FORMATION_LIST}, considering variable Archie parameters.",
                    "Which rock fabric types display the lowest calculated Sw across all formations?"
                ]
            },

            "BVW_AND_POROSITY_SATURATION_INTEGRATION": {
                "minimum_input": [
                    "PHIE_AVG", "SW_ARCHIE", "DEPT", 
                    "Rock_Type_Archie_Parameters", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "PHIE_AVG", "SW_ARCHIE", "SW_SIMANDOUX", "BVW",
                    "PHIT_AVG", "PHI_D", "PHI_S", 
                    "Lithology Attribute", "Rock_Type_Classification", "DEPT", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "BVW": ["PHIE_AVG", "SW_ARCHIE"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"]
                },
                "additional_extra_external_information": [
                    "Core cap-pressure data",
                    "Relative-permeability curves",
                    "NMR logs for validation - HIGHLY RECOMMENDED",
                    "Dielectric logs - HIGHLY RECOMMENDED",
                    "SCAL data - CRUCIAL",
                    "Core description for rock type identification",
                    "Thin sections analysis",
                    "Production data for validation",
                    "Saturation height models (SHM) for field development"
                ],
                "rock_type_approach": [
                    "More meaningful to analyze BVW by rock type",
                    "Formation-wide statistics may be misleading in heterogeneous carbonates",
                    "Rock fabric classification essential for meaningful analysis"
                ],
                "example_question_style": [
                    "Does BVW stay roughly constant across {FORMATION_LIST}, suggesting irreducible water saturation for each rock type?",
                    "Compare BVW variations between main rock fabric types across formations.",
                    "How do BVW trends differ between {FORMATION_1} and {FORMATION_2} in terms of hydrocarbon movability?",
                    "Provide mean and range of BVW by rock type for each formation in {FORMATION_LIST}."
                ]
            },

            "HYDROCARBON_MOVABILITY_AND_INVASION": {
                "minimum_input": [
                    "RDEP", "RXO", "RMED", "DEPT", "SW_ARCHIE",
                    "Rock_Type_Parameters", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "RDEP", "RXO", "RMED", "SW_ARCHIE", "BVW", "PHIE_AVG",
                    "TGAS", "DRHO", "ROP", "Lithology Attribute", 
                    "Rock_Type_Classification", "DEPT", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"],
                    "BVW": ["PHIE_AVG", "SW_ARCHIE"]
                },
                "additional_extra_external_information": [
                    "Wireline formation-tester mobility/pressure",
                    "Mud-gas chromatography",
                    "Production-test or DST results",
                    "Core data for permeability context",
                    "Relative permeability curves",
                    "NMR logs for fluid characterization",
                    "SCAL data for capillary pressure analysis"
                ],
                "carbonate_limitations": [
                    "Sw estimation limitations affect BVW and movability analysis",
                    "Rock type dependent parameters critical for reliable interpretation",
                    "Carbonate heterogeneity requires careful analysis approach"
                ],
                "example_question_style": [
                    "Where do large RDEP/RXO ratios with low SW_ARCHIE indicate moveable hydrocarbons in {FORMATION_1}, and are similar signatures present in {FORMATION_2}?",
                    "Compare invasion profiles (RXO vs RMED vs RDEP) between rock fabric types across {FORMATION_LIST}.",
                    "Identify intervals showing minimal invasion and low SW_ARCHIE across formations; what does this imply about permeability?"
                ]
            },

            "FLUID_CONTACT_DETECTION": {
                "minimum_input": [
                    "RDEP", "RMED", "GR", "DEPT", "SW_ARCHIE",
                    "Rock_Type_Classification", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "SP", "GR", "PHIE_AVG", 
                    "SW_ARCHIE", "SW_SIMANDOUX", "BVW", "TGAS", "ROP", 
                    "Lithology Attribute", "Rock_Type_Classification", 
                    "DEPT", "NPHI", "RHOB", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"]
                },
                "additional_extra_external_information": [
                    "Pressure-gradient data",
                    "Formation-tester fluid gradients",
                    "Seismic flat-spots or AVO indications",
                    "NMR logs for fluid characterization",
                    "Image logs for structural context",
                    "Core data for rock type validation"
                ],
                "uncertainty_considerations": [
                    "GR essential for assessing uncertainty in contact depth",
                    "Helps distinguish lithology effects from fluid contacts",
                    "Rock typing important for reducing interpretation uncertainty",
                    "Multiple log validation needed for reliable contact identification"
                ],
                "example_question_style": [
                    "Compare fluid contact signatures between {FORMATION_LIST} using RDEP and SW_ARCHIE changes, validated against lithology effects.",
                    "Which formations show clearer evidence of fluid transitions and what are the characteristic signatures?",
                    "Identify potential gas-oil or oil-water contacts across {FORMATION_LIST} using multiple log indicators."
                ]
            },

            "GAS_INDICATOR_ANALYSIS": {
                "description": "Uses neutron–density crossover, sonic-density separation, DRHO and other indicators to assess pore system characteristics with rock type considerations across formations.",
                "minimum_input": [
                    "NPHI", "RHOB", "DEPT", "Rock_Type_Classification", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "NPHI", "RHOB", "DRHO", "DTC", "VP_VS_RATIO", 
                    "PHIE_AVG", "ROP", 
                    "PHIT_GAS_CORR_AVG", "PHIT_AVG",
                    "Lithology Attribute", "Rock_Type_Classification", "DEPT", "FORMATION_LIST"
                ],
                "derived_logs_needed": { 
                    "PHIT_GAS_CORR_AVG": ["NPHI", "PHI_D"], 
                    "PHIT_AVG": ["NPHI", "PHI_D"], 
                    "PHI_D": ["RHOB", "Variable_Matrix_Density"]
                },
                "additional_extra_external_information": [
                    "NMR logs for validation - HIGHLY RECOMMENDED",
                    "Rock type specific matrix parameters"
                ],
                "rock_type_considerations": [
                    "Ground-truth lithology definition critical for indicator reliability",
                    "Rock type heterogeneity affects indicator interpretation",
                    "Proper shale correction essential for reliable PHIT analysis"
                ],
                "example_question_style": [
                    "Compare neutron-density crossover patterns across {FORMATION_LIST} using appropriate rock type parameters.",
                    "Which formations show distinct pore system characteristics when validated with rock type classification?",
                    "Estimate pore system effects on porosity by comparing PHIT_AVG and PHIT_GAS_CORR_AVG across formations."
                ]
            }
        }
    },
}

# =================================================================
#  Cross-Formation QA Category Map – Porosity & Pore Systems
# =================================================================

porosity_cross_form_categories = {
    "POROSITY_AND_PORE_SYSTEMS": {
        "description": (
            "Quantifies total and effective porosity with mineral volumetric approach for "
            "carbonate complexity, classifies dominant pore types, evaluates vertical/facies-controlled "
            "porosity trends, benchmarks log-derived porosities against core data, and assesses "
            "porosity-based hydrocarbon indications across multiple formations."
        ),

        "subcategories": {
            "TOTAL_POROSITY_DISTRIBUTION": {
                "minimum_input": [
                    "RHOB", "NPHI", "PEF", "DEPT", 
                    "Mineral_Volumetric_Data", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "RHOB", "NPHI", "DTC", "GR", "PEF", "DEPT", 
                    "PHIT_AVG", "PHI_D", "PHI_S", "PHIN_SHC", "PHID_SHC",
                    "Mineral_Volumetric_Curves", "Matrix_Density_Variable", "FORMATION_LIST"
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
                    "Core porosity data",
                    "NMR porosity data",
                    "Full core analysis reports",
                    "Geochemical logs - ESSENTIAL for mineral identification",
                    "XRD analysis for mineral composition",
                    "Calcimetry from mud logs",
                    "Cuttings description",
                    "Production data for cutoff validation",
                    "Mineral volumetric curves (VQTZ, VDOL, VANHY, VCAL, VCLA, etc.)",
                    "Variable matrix density/transit time with depth"
                ],
                "carbonate_considerations": [
                    "Matrix density critical - varies with mineral composition",
                    "Ground-truth lithology inadequate for complex carbonate mineralogy",
                    "Mineral volumetric approach essential over simple lithology",
                    "PEF log crucial for complex mineralogy settings",
                    "Production data needed for field-specific porosity cutoffs"
                ],
                "example_question_style": [
                    "Compare total porosity distribution across {FORMATION_LIST} considering mineral volumetric variations.",
                    "Identify high-porosity streaks (> production-validated cutoff) and compare their distribution across formations.",
                    "Describe vertical variation of shale-corrected neutron porosity across {FORMATION_LIST}."
                ]
            },

            "PORE_TYPE_CLASSIFICATION": {
                "minimum_input": [
                    "NPHI", "RHOB", "DTC", "PEF", "DEPT",
                    "Mineral_Volumetric_Data", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "NPHI", "RHOB", "DTC", "PEF", "RDEP", "DTS", "VP_VS_RATIO", 
                    "DEPT", "PHIT_AVG", "PHIT_GAS_CORR_AVG", "PHI_D", "PHI_S", 
                    "PHIN_SHC", "PHID_SHC", "UMAA_CALC",
                    "Mineral_Volumetric_Curves", "Variable_Matrix_Properties", "FORMATION_LIST"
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
                    "Image logs - HIGHLY RECOMMENDED",
                    "Thin sections or micro-CT - HIGHLY RECOMMENDED",
                    "NMR T2 distributions",
                    "MICP or cap-pressure data - HIGHLY RECOMMENDED",
                    "Production data for validation - HIGHLY RECOMMENDED",
                    "Geochemical logs for mineral identification",
                    "XRD analysis",
                    "Calcimetry from mud logs",
                    "Cuttings description",
                    "SEM analysis for pore structure characterization"
                ],
                "matrix_requirements": [
                    "Variable matrix density/transit time essential for carbonates",
                    "Mineral composition affects porosity log responses",
                    "Core data needed for matrix calibration"
                ],
                "example_question_style": [
                    "Compare dominant pore types (interparticle, moldic, vuggy, fracture) across {FORMATION_LIST}.",
                    "Does separation between shale-corrected neutron and density porosity differ between formations, indicating different pore structures?",
                    "Which formations show stronger indications of secondary porosity based on sonic versus density porosity?"
                ]
            },

            "POROSITY_VARIATION_ANALYSIS": {
                "minimum_input": [
                    "RHOB", "NPHI", "GR", "PEF", "DEPT",
                    "Mineral_Volumetric_Data", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "RHOB", "NPHI", "GR", "DTC", "PEF", "DEPT", 
                    "Lithology Attribute", "Facies", "K_TH_RATIO", 
                    "PHIT_AVG", "PHIE_AVG", "VSHALE_GR", "SP", "BVW",
                    "Mineral_Volumetric_Curves", "FORMATION_LIST"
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
                    "Core descriptions and facies analysis",
                    "Diagenetic studies (XRD, SEM) - HIGHLY RECOMMENDED",
                    "Geochemical logs to identify diagenetic byproduct minerals",
                    "Sequence-stratigraphic context",
                    "Thin sections analysis - HIGHLY RECOMMENDED",
                    "Petrography - HIGHLY RECOMMENDED", 
                    "Diagenetic models - HIGHLY RECOMMENDED",
                    "UCS analysis on cores",
                    "Geochemical data",
                    "XRD analysis",
                    "Calcimetry from mud logs",
                    "Cuttings description"
                ],
                "analysis_approach": [
                    "Trends must be coupled with core data and petrographic analysis",
                    "Diagenetic overprints require comprehensive external data",
                    "Mineral volumetric approach essential for accurate interpretation"
                ],
                "example_question_style": [
                    "Compare how porosity varies with depth and diagenetic overprint across {FORMATION_LIST}.",
                    "Discuss relationship between shale volume and effective porosity across formations - does BVW show parallel trends?",
                    "Identify formations showing anomalous porosity behavior that might signal diagenetic effects."
                ]
            },

            "LOG_CORE_POROSITY_ACCURACY": {
                "minimum_input": [
                    "PHI", "RHOB", "NPHI", "PEF", "DEPT",
                    "Core_Porosity_Correction_Status", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "PHI", "RHOB", "NPHI", "DTC", "PEF", "DEPT", 
                    "Lithology Attribute", "PHIT_AVG", "PHIE_AVG", 
                    "PHI_D", "PHI_S", "PHIN_SHC", "PHID_SHC",
                    "Mineral_Volumetric_Curves", "Core_Analysis_Details", "FORMATION_LIST"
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
                    "Core analysis reports",
                    "Depth-shift details for core–log match",
                    "NMR core porosity",
                    "High-resolution core CT scans",
                    "Image logs - HIGHLY RECOMMENDED",
                    "Thin section analysis - HIGHLY RECOMMENDED",
                    "Geochemical logs",
                    "XRD analysis",
                    "Calcimetry from mud logs",
                    "Cuttings description",
                    "Core porosity correction methodology documentation",
                    "Pore expansion correction status"
                ],
                "core_porosity_considerations": [
                    "Core porosity may undergo correction due to pore expansion at surface",
                    "Important to know if deviation analysis is before/after correction",
                    "Rock type/mineral composition dependent relationships",
                    "Matrix property variations affect log-core correlations"
                ],
                "example_question_style": [
                    "Compare log-derived porosity accuracy against core measurements across {FORMATION_LIST}.",
                    "Which formation shows better correlation between shale-corrected porosity and core data?",
                    "Identify formations where core-log porosity discrepancies exceed 3 porosity units, considering mineral volumetric variations."
                ]
            }
        }
    }
}

# ================================================================
#  Cross-Formation QA Category Map – Permeability & Flow Units
# ================================================================

permeability_cross_form_categories = {
    "PERMEABILITY_AND_FLOW_UNITS": {
        "description": (
            "Estimates and interprets log-derived permeability with enhanced focus on "
            "rock type/HFU-based analysis, classifies flow units (FZI, RQI), evaluates "
            "vertical or facies-controlled permeability trends, benchmarks against core data "
            "with carbonate-specific calibration, and combines invasion profiles to judge "
            "moveable-fluid potential across multiple formations."
        ),

        "subcategories": {
            "LOG_DERIVED_PERMEABILITY_DISTRIBUTION": {
                "minimum_input": [
                    "PHIE_AVG", "RDEP", "DEPT", "SW_ARCHIE", 
                    "Irreducible_Water_Saturation_Data", "FORMATION_LIST"
                ],
                "ideal_input": [
                    "PHIE_AVG", "PHI_D", "PHI_S", "NPHI", "SW_ARCHIE",
                    "RDEP", "RMED", "RXO", "GR", "DTC", "DEPT", 
                    "Lithology Attribute", "K_CORE", "VSHALE_GR", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
                    "VSHALE_GR": ["GR"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
                    "PHIE_AVG": ["PHIT_AVG", "VSHALE_GR"]
                },
                "additional_extra_external_information": [
                    "Core permeability (K curve) - ESSENTIAL for carbonate calibration",
                    "Rock fabric classification from core description",
                    "Hydraulic Flow Unit (HFU) models",
                    "NMR permeability",
                    "Mini-permeameter or MICP data",
                    "Special core analysis (SCAL) for relative permeability",
                    "Production data for validation",
                    "Irreducible water saturation data",
                    "Carbonate-specific empirical model calibration factors"
                ],
                "carbonate_considerations": [
                    "Empirical models require significant modification in carbonates",
                    "Ground-truth lithologies based on most abundant mineral may be inadequate",
                    "Core data mandatory for reliable fudge factor calibration",
                    "Rock type dependent permeability cutoffs essential"
                ],
                "example_question_style": [
                    "Compare average log-derived permeability across {FORMATION_LIST} with carbonate-specific calibration factors.",
                    "Which formation has the greatest net thickness where permeability exceeds rock-type dependent cutoffs?",
                    "Provide P10, P50, P90 permeability values for each formation and calculate total KH.",
                    "Identify formations where low shale volume coincides with high permeability."
                ]
            },

            "FLOW_UNIT_CLASSIFICATION": {
                "minimum_input": ["PHIE_AVG", "PERM_TIXIER", "DEPT", "FORMATION_LIST"],
                "ideal_input": [
                    "PHIE_AVG", "PERM_TIXIER", "PERM_WYK_EXP",
                    "FZI", "RQI", "Lithology Attribute", "DEPT", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "FZI": ["PHIE_AVG", "PERM_TIXIER"],
                    "RQI": ["PHIE_AVG", "PERM_TIXIER"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Core porosity–permeability plots",
                    "Cap-pressure HFU calibration",
                    "Rock fabric analysis from core description",
                    "Thin-section grain-size analysis",
                    "NMR-derived pore size distributions",
                    "PLT (Production Logging Tool) data for flow validation",
                    "Production data for HFU model validation",
                    "Sedimentological core descriptions"
                ],
                "rock_type_approach": [
                    "Better to analyze based on rock fabrics/rock types from core data",
                    "Machine learning approach for rock type extrapolation to uncored wells",
                    "HFU characterization critical for carbonate heterogeneity"
                ],
                "example_question_style": [
                    "Compare distinct hydraulic flow units (HFUs) across {FORMATION_LIST} using flow zone indicator profiles.",
                    "Rank main rock fabric types by median flow zone indicator values across formations.",
                    "Which formations host more intervals with high-quality flow units (FZI > 4 µm)?"
                ]
            },

            "PERMEABILITY_VARIATION_ANALYSIS": {
                "minimum_input": ["PERM_TIXIER", "DEPT", "FORMATION_LIST"],
                "ideal_input": [
                    "PERM_TIXIER", "PERM_WYK_EXP", "PHIE_AVG", "VSHALE_GR",
                    "RDEP", "RMED", "RXO", "Lithology Attribute", "Facies", 
                    "DEPT", "FZI", "NMR_LOGS", "PEF", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "VSHALE_GR": ["GR"],
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
                    "FZI": ["PHIE_AVG", "PERM_TIXIER"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Sequence-stratigraphic picks",
                    "Core sedimentary structures and descriptions",
                    "Diagenetic models - HIGHLY RECOMMENDED",
                    "SEM analysis - HIGHLY RECOMMENDED",
                    "ECS/geochemical logs - HIGHLY RECOMMENDED",
                    "Thin sections analysis",
                    "XRD (clay type analysis)",
                    "Sedimentological input",
                    "HFU model for calibration context"
                ],
                "calibration_approach": [
                    "Better correlations achieved based on rock fabric concepts",
                    "Include sedimentology, core data, diagenetic models",
                    "Estimate R² for each HFU independently", 
                    "Calibration factors should be HFU/rock type specific",
                    "Critical for carbonate complexity management"
                ],
                "example_question_style": [
                    "Compare R² between core and log-derived permeability for each HFU across {FORMATION_LIST}.",
                    "Identify formations where core permeability differs significantly from log-derived values.",
                    "Suggest HFU/rock type specific calibration factors for each formation in {FORMATION_LIST}."
                ]
            },

            "INVASION_PROFILE_PERMEABILITY": {
                "description": "Uses resistivity contrasts to infer permeability and invasion depth across formations for reservoir characterization.",
                "minimum_input": ["RDEP", "RMED", "RXO", "DEPT", "FORMATION_LIST"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "SP", "RMIC",
                    "PHIE_AVG", "Lithology Attribute", "DEPT", "PERM_TIXIER",
                    "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"]
                },
                "additional_extra_external_information": [
                    "Mud filtrate properties (Rmf, salinity)",
                    "Formation pressure/mobility data (MDT/RCI)",
                    "Imaging-log invasion diameters (e.g., from FMI/OBMI)",
                    "NMR logs for invasion characterization",
                    "Core data for validation"
                ],
                "example_question_style": [
                    "Compare large resistivity ratios indicating deep invasion across {FORMATION_LIST} - which correlate with higher permeability?",
                    "Identify formations with minimal invasion and discuss permeability implications.",
                    "How does resistivity separation vary with lithology across formations for reservoir characterization?"
                ]
            },

            "PERMEABILITY_AS_RESERVOIR_QUALITY": {
                "description": "Combines permeability estimates with resistivity and invasion logs to evaluate reservoir flow capacity across formations.",
                "minimum_input": ["PERM_TIXIER", "RDEP", "DEPT", "PHIE_AVG", "FORMATION_LIST"],
                "ideal_input": [
                    "PERM_TIXIER", "PERM_WYK_EXP", "PHIE_AVG",
                    "RDEP", "RMED", "RXO", "GR", "SP", "ROP",
                    "Lithology Attribute", "DEPT", "FZI", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
                    "VSHALE_GR": ["GR"],
                    "FZI": ["PHIE_AVG", "PERM_TIXIER"]
                },
                "additional_extra_external_information": [
                    "Formation-test permeability/pressure and fluid samples",
                    "NMR permeability and BVI/FFI",
                    "Core data for validation"
                ],
                "example_question_style": [
                    "Which formations show the best combination of high permeability and good invasion characteristics?",
                    "Compare permeability vs. porosity relationships across {FORMATION_LIST} for reservoir quality assessment.",
                    "Locate formations where high permeability aligns with drilling indicators of good reservoir quality."
                ]
            }
        }
    },
}

# ================================================================
#  Cross-Formation QA Category Map – Hydrocarbon Indication
# ================================================================

hydrocarbon_cross_form_categories = {
    "HYDROCARBON_INDICATION_AND_EVALUATION": {
        "description": (
            "Identifies and evaluates hydrocarbon shows using log responses, fluid indicators, "
            "and petrophysical properties across multiple formations, assessing hydrocarbon type, "
            "mobility, and commercial potential."
        ),
        "subcategories": {
            "DIRECT_HYDROCARBON_INDICATORS": {
                "description": "Identifies primary log-based hydrocarbon indicators across formations.",
                "minimum_input": ["RDEP", "NPHI", "RHOB", "DEPT", "FORMATION_LIST"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "NPHI", "RHOB", "DRHO", "DTC", "DTS", 
                    "SP", "GR", "TGAS", "ROP", "VP_VS_RATIO", "CROSSOVER_FLAG", 
                    "DEPT", "FORMATION_LIST", "Lithology Attribute"
                ],
                "derived_logs_needed": {
                    "CROSSOVER_FLAG": ["NPHI", "RHOB"],
                    "VP_VS_RATIO": ["DTC", "DTS"],
                    "DRHO": ["RHOB"]
                },
                "additional_extra_external_information": [
                    "Mud log gas shows", "Formation fluid samples", "Drilling parameters",
                    "Cased hole production logs", "PVT analysis"
                ],
                "example_question_style": [
                    "Compare resistivity anomalies indicating hydrocarbon presence across {FORMATION_LIST}.",
                    "Which formations show the clearest neutron-density crossover gas indicators?",
                    "Identify formations where negative DRHO deflections coincide with high resistivity."
                ]
            },

            "HYDROCARBON_TYPE_DISCRIMINATION": {
                "description": "Differentiates between oil and gas across formations.",
                "minimum_input": ["RDEP", "NPHI", "RHOB", "DEPT", "FORMATION_LIST"],
                "ideal_input": [
                    "RDEP", "NPHI", "RHOB", "DTC", "DTS", "VP_VS_RATIO", "DRHO",
                    "CROSSOVER_FLAG", "PEF", "TGAS", "SW_ARCHIE", "PHIE_AVG",
                    "DEPT", "FORMATION_LIST", "Lithology Attribute"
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
                    "Compare hydrocarbon type indicators (oil vs gas) across {FORMATION_LIST} using neutron-density and VP_VS_RATIO.",
                    "Which formations show gas signatures versus oil signatures based on log responses?",
                    "How do CROSSOVER_FLAG and DRHO responses differentiate fluid types across formations?"
                ]
            },

            "INVASION_PROFILE_ANALYSIS": {
                "description": "Analyzes resistivity invasion profiles across formations.",
                "minimum_input": ["RDEP", "RMED", "RXO", "DEPT", "FORMATION_LIST"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "RMIC", "SP", "PHIE_AVG", "SW_ARCHIE",
                    "SXO", "MHI", "Lithology Attribute", "DEPT", "FORMATION_LIST"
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
                    "Compare invasion profiles across {FORMATION_LIST} - which show deep invasion indicating mobile hydrocarbons?",
                    "How does the RXO-RMED-RDEP relationship vary across different formations?",
                    "Calculate and compare Movable Hydrocarbon Index (MHI) across formations."
                ]
            },

            "WATER_SATURATION_HYDROCARBON_CONTEXT": {
                "description": "Interprets water saturation in hydrocarbon context across formations.",
                "minimum_input": ["SW_ARCHIE", "PHIE_AVG", "RDEP", "DEPT", "FORMATION_LIST"],
                "ideal_input": [
                    "SW_ARCHIE", "SW_SIMANDOUX", "BVW", "PHIE_AVG", "RDEP",
                    "PAY_FLAG_PETROPHYSICAL", "MHI", "VSHALE_GR", "Lithology Attribute",
                    "DEPT", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
                    "BVW": ["PHIE_AVG", "SW_ARCHIE"],
                    "PAY_FLAG_PETROPHYSICAL": ["VSHALE_GR", "PHIE_AVG", "SW_ARCHIE"]
                },
                "additional_extra_external_information": [
                    "Core capillary pressure data", "Relative permeability curves",
                    "Formation water analysis", "SCAL irreducible saturation data"
                ],
                "example_question_style": [
                    "Compare zones with SW_ARCHIE < 0.5 across {FORMATION_LIST} indicating hydrocarbon saturation.",
                    "How does BVW behavior help distinguish hydrocarbon zones across formations?",
                    "Which formations meet PAY_FLAG_PETROPHYSICAL criteria for commercial hydrocarbons?"
                ]
            },

            "RESERVOIR_QUALITY_FOR_HYDROCARBONS": {
                "description": "Evaluates reservoir quality for hydrocarbon storage across formations.",
                "minimum_input": ["PHIE_AVG", "PERM_TIXIER", "VSHALE_GR", "DEPT", "FORMATION_LIST"],
                "ideal_input": [
                    "PHIE_AVG", "PERM_TIXIER", "PERM_WYK_EXP", "FZI", "RQI",
                    "VSHALE_GR", "SW_ARCHIE", "BVW", "PAY_FLAG_PETROPHYSICAL",
                    "Lithology Attribute", "DEPT", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "FZI": ["PHIE_AVG", "PERM_TIXIER"],
                    "RQI": ["PHIE_AVG", "PERM_TIXIER"],
                    "PAY_FLAG_PETROPHYSICAL": ["VSHALE_GR", "PHIE_AVG", "SW_ARCHIE"]
                },
                "additional_extra_external_information": [
                    "Core permeability data", "NMR permeability", "Flow unit analysis",
                    "Production test data", "Pressure transient analysis"
                ],
                "example_question_style": [
                    "Compare reservoir quality (porosity-permeability) with hydrocarbon indicators across {FORMATION_LIST}.",
                    "Which formations combine best reservoir quality with hydrocarbon saturation?",
                    "Rank formations by commercial hydrocarbon potential using integrated petrophysical criteria."
                ]
            },

            "FLUID_CONTACT_IDENTIFICATION": {
                "description": "Identifies fluid contacts across formations.",
                "minimum_input": ["RDEP", "SW_ARCHIE", "PHIE_AVG", "DEPT", "FORMATION_LIST"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "SW_ARCHIE", "BVW", "PHIE_AVG",
                    "SP", "GR", "NPHI", "RHOB", "CROSSOVER_FLAG",
                    "TGAS", "Lithology Attribute", "DEPT", "FORMATION_LIST"
                ],
                "derived_logs_needed": {
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
                    "BVW": ["PHIE_AVG", "SW_ARCHIE"],
                    "CROSSOVER_FLAG": ["NPHI", "RHOB"]
                },
                "additional_extra_external_information": [
                    "Pressure gradient data", "Formation tester fluid samples",
                    "Seismic flat spots", "Production log fluid entries",
                    "Capillary pressure transition zone modeling"
                ],
                "example_question_style": [
                    "Compare fluid contact signatures across {FORMATION_LIST} using RDEP and SW_ARCHIE changes.",
                    "Which formations show clearer evidence of fluid transitions and what are the characteristic signatures?",
                    "Identify the interpreted depth and character of main fluid contacts across formations."
                ]
            },
        }
    }
}

# ================================================================
# Summary Note:
# 
# This updated cross-formation category map incorporates all the enhancements
# from the single formation maps including:
#
# 1. Enhanced input requirements with spectral gamma ray logs
# 2. Rock type dependent Archie parameters for saturation analysis
# 3. Mineral volumetric approach for carbonate complexity
# 4. Comprehensive external data recommendations (NMR, image logs, geochemical data)
# 5. Enhanced calibration requirements with core data
# 6. Flag-based outputs for quality control
# 7. Production data validation requirements
# 8. SCAL and capillary pressure data integration
# 9. Variable matrix properties for accurate porosity calculations
# 10. Rock fabric classification for meaningful statistics
#
# All categories maintain the cross-formation comparison structure while
# incorporating the expert feedback and enhanced requirements from the
# single formation analysis.
# ================================================================