# # Updated Lithology Category Map Based on Expert Review
# # Key changes based on JB's feedback:
# # 1. Added lithology derived logs as minimum input for basic questions
# # 2. Enhanced input requirements with spectral gamma ray logs
# # 3. Added comprehensive external data recommendations
# # 4. Updated question phrasings based on expert suggestions
# # 5. Added NMR, image logs, and geochemical data where recommended

# lithology_advanced_categories = {
#     "LITHOLOGY_AND_MINERALOGY_ID": {
#         "description": "Identify the main rock types present and explain how mineralogy drives their log responses within a specific formation.",
#         "subcategories": {
#             "MINERALOGICAL_INFLUENCES_ON_LOGS": {
#                 "minimum_input": ["GR", "CGR", "THOR", "URAN", "POTA", "PEF", "RHOB", "NPHI", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["GR", "CGR", "THOR", "URAN", "POTA", "RHOB", "NPHI", "DTC", "VP_VS_RATIO", "SP", "PEF", "UMAA_CALC", "M", "N", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Core XRD/XRF", 
#                     "Elemental capture spectroscopy (ECS)", 
#                     "Thin-section petrography", 
#                     "SEM-EDX",
#                     "Core diffraction analysis for clay typing",
#                     "Stratigraphic context",
#                     "Drilling mud composition records",
#                     "Wellbore quality logs (DRHO, CALI, BS)"
#                 ],
#                 "example_question_style": [
#                     "What is the main lithology in the {FORMATION_NAME} formation?",
#                     "How do mineralogy variations (calcite, dolomite, anhydrite, chert) affect log responses in the {FORMATION_NAME} formation?",
#                     "What specific mineralogical factors explain the observed gamma ray responses in both carbonates and shales within the {FORMATION_NAME} formation?",
#                     "How do thorium/uranium ratios differ between clay-rich and clean lithologies in the {FORMATION_NAME} formation, and what minerals do they indicate?",
#                     "Which lithologies display photoelectric factor spikes indicative of heavy-mineral layers (e.g., pyrite-bearing shales or anhydritic carbonates) in the {FORMATION_NAME} formation?"
#                 ]
#             }
#         }
#     },
#     "BASIC_LITHOLOGY_ANALYSIS": {
#         "description": "Fundamental lithology identification and analysis within a formation.",
#         "subcategories": {
#             "DIRECT_LITHOLOGY_LOOKUP": {
#                 "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
#                 "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Image logs", 
#                     "Core photographs", 
#                     "Core description", 
#                     "Cuttings description", 
#                     "Geochemical logs", 
#                     "Thin sections", 
#                     "SEM analysis"
#                 ],
#                 "example_question_style": [
#                     "What is the likely dominant lithology in the {FORMATION_NAME} formation?",
#                     "What are the main carbonate lithologies (mudstone, wackestone, packstone, grainstone, boundstone, limestone, dolomite) in the {FORMATION_NAME} formation?",
#                     "Identify the prevailing lithology at specific depth intervals within the {FORMATION_NAME} formation.",
#                     "What rock types are present in the {FORMATION_NAME} formation?",
#                     "Determine the primary lithology encountered in the {FORMATION_NAME} formation."
#                 ]
#             },
#             "LITHOLOGY_BOUNDARY_IDENTIFICATION": {
#                 "minimum_input": ["Lithology Attribute", "GR", "DEPT", "FORMATION"],
#                 "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "SP", "RDEP", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Image logs", 
#                     "Core photographs", 
#                     "Core description",
#                     "Stratigraphic framework"
#                 ],
#                 "example_question_style": [
#                     "Is the {FORMATION_NAME} formation's lithology continuous, or are there variations that indicate the presence of more than one lithology?",
#                     "Identify any major lithological boundaries observed within the {FORMATION_NAME} formation.",
#                     "Describe the variation in rock types across the {FORMATION_NAME} formation.",
#                     "Are there clay-rich or marl intervals in the {FORMATION_NAME} formation, and how do they differ from the main lithology?"
#                 ]
#             }
#         }
#     },
#     "LITHOLOGY_QUANTIFICATION": {
#         "description": "Quantitative analysis of lithology distribution and thickness within a formation.",
#         "subcategories": {
#             "LITHOLOGY_THICKNESS": {
#                 "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
#                 "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Lithology derived logs",
#                     "Core description",
#                     "Stratigraphic tops"
#                 ],
#                 "example_question_style": [
#                     "Estimate the total net thickness of distinct lithological units within the {FORMATION_NAME} formation.",
#                     "Calculate the net thickness of sandstone layers in the {FORMATION_NAME} formation.",
#                     "What is the net thickness of shale layers present in the {FORMATION_NAME} formation?"
#                 ]
#             },
#             "LITHOLOGY_PROPORTION": {
#                 "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
#                 "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Lithology derived logs",
#                     "Core description"
#                 ],
#                 "example_question_style": [
#                     "List each lithology present in the {FORMATION_NAME} formation, and their relative percent abundance.",
#                     "Calculate the proportional distribution of rock types in the {FORMATION_NAME} formation.",
#                     "What is the relative abundance of different lithologies in the {FORMATION_NAME} formation?"
#                 ]
#             }
#         }
#     },
#     "LOG_LITHOLOGY_INTEGRATION": {
#         "description": "Integration of log responses with lithology for petrophysical analysis of a formation.",
#         "subcategories": {
#             "LOG_SIGNATURE_LITHOLOGY": {
#                 "minimum_input": ["GR", "CGR", "PEF", "RHOB", "NPHI", "DTC", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["GR", "SGR", "CGR", "SP", "PEF", "DTC", "TGAS", "NPHI", "RDEP", "DTS", "RHOB", "DRHO", "CALI", "BS", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "ECS-type or Geochemical logs",
#                     "VSH derived logs",
#                     "UMAA derived logs",
#                     "M and N derived logs",
#                     "Cuttings description",
#                     "Core lithological description"
#                 ],
#                 "example_question_style": [
#                     "How do key log responses vary between the different lithologies identified in the {FORMATION_NAME} formation using crossplot spaces?",
#                     "Describe the characteristic gamma ray response for each major rock type in the {FORMATION_NAME} formation.",
#                     "What are the characteristic log signatures for the primary rock types present in the {FORMATION_NAME} formation?",
#                     "How does the neutron-density separation behave across the main lithologies within the {FORMATION_NAME} formation?",
#                     # "How well do logs (e.g., gamma ray, photoelectric factor, crossplots) distinguish lithofacies in the {FORMATION_NAME} formation?"
#                 ]
#             },
#             "LITHOLOGY_SEQUENCE_TREND": {
#                 "minimum_input": ["GR", "SP", "RDEP", "RHOB", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["GR", "SP", "RDEP", "RHOB", "NPHI", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "PHI derived logs",
#                     "VSH derived logs", 
#                     "Stratigraphy data",
#                     "Seismic data",
#                     "Core data",
#                     "Depositional environment maps",
#                     "Biostratigraphy"
#                 ],
#                 "example_question_style": [
#                     "Describe the lithological sequence from top to bottom observed within the {FORMATION_NAME} formation and identify any apparent depositional trends.",
#                     "Does the {FORMATION_NAME} formation show fining-upward or coarsening-upward sequences internally?",
#                     "What depositional patterns are evident from the lithological succession in the {FORMATION_NAME} formation?"
#                 ]
#             }
#         }
#     },
#     "CARBONATE_CLASSIFICATION_AND_IDENTIFICATION": {
#         "description": "Classify and characterise carbonate rock types (limestone, dolomite, chalk, etc.) and their textures within a specific formation.",
#         "subcategories": {
#             "CARBONATE_LITHOLOGY_IDENTIFICATION": {
#                 "minimum_input": ["RHOB", "NPHI", "PEF", "GR", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["RHOB", "NPHI", "DTC", "VP_VS_RATIO", "GR", "SP", "PEF", "UMAA_CALC", "PHIT_AVG", "RDEP", "RMED", "RXO", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Core Dunham / Embry–Klovan textures", 
#                     "Thin sections", 
#                     "Facies models", 
#                     "Borehole image logs", 
#                     "NMR logs",
#                     "Geochemical logs for mineralogy identification",
#                     "SEM analysis",
#                     "Core and mineral information for calibration"
#                 ],
#                 "example_question_style": [
#                     "What are the main carbonate lithologies (limestone, dolomite, chalk) in the {FORMATION_NAME} formation?",
#                     "Differentiate dolomite from limestone lithologies using density-neutron separation and photoelectric factor values in the {FORMATION_NAME} formation.",
#                     "Which depths exhibit chalky versus vuggy carbonate textures, and how are these expressed on sonic and neutron logs in the {FORMATION_NAME} formation?",
#                     "Identify zones of dolomitisation and explain their effect on density, neutron and photoelectric factor compared with adjacent undolomitised carbonates in the {FORMATION_NAME} formation."
#                 ]
#             }
#         }
#     },
#     "LITHOLOGY_PETROPHYSICS_INTERACTIONS": {
#         "description": "Quantify how lithology governs porosity, permeability and resistivity behaviour within a specific formation.",
#         "subcategories": {
#             "POROSITY_PERMEABILITY_LITHOLOGY_LINK": {
#                 "minimum_input": ["GR", "RHOB", "NPHI", "RDEP", "PHIT", "PHIE", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["GR", "RHOB", "NPHI", "DTC", "VP_VS_RATIO", "RDEP", "RXO", "RMED", "SP", "PHIE_AVG", "VSHALE_GR", "CALI", "NMR_LOGS", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Core poro-perm data", 
#                     "NMR porosity and T2", 
#                     "Pressure-transient tests", 
#                     "Image-log fracture density", 
#                     "SCAL data",
#                     "Cuttings description",
#                     "Core description",
#                     "Routine core analysis (RCAL)"
#                 ],
#                 "example_question_style": [
#                     "How does lithology impact porosity and permeability in the {FORMATION_NAME} formation?",
#                     "Compare total versus effective porosity across different lithologies (sandstone, siltstone, shale) in the {FORMATION_NAME} formation.",
#                     "Within sandstone lithology, where is the resistivity invasion separation greatest, indicating the best permeability in the {FORMATION_NAME} formation?",
#                     "How does increasing shale content within mixed lithologies influence estimated permeability proxies in the {FORMATION_NAME} formation?",
#                     "Are specific facies/lithologies controlling reservoir quality in the {FORMATION_NAME} formation?"
#                 ]
#             },
#             "CLAY_CONTENT_ELECTRICAL_PROPERTIES": {
#                 "minimum_input": ["GR", "CGR", "THOR", "URAN", "POTA", "RDEP", "RHOB", "NPHI", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["GR", "SP", "RDEP", "RSHA", "RXO", "RMED", "RHOB", "NPHI", "VSHALE_GR", "CGR", "THOR", "URAN", "POTA", "PEF", "TRIAXIAL_RESISTIVITY", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "XRD clay typing", 
#                     "CEC measurements", 
#                     "Qv data", 
#                     "Thin-section clay texture", 
#                     "Dielectric logs",
#                     "Image logs",
#                     "Core data",
#                     "Depositional setting knowledge"
#                 ],
#                 "example_question_style": [
#                     "Are there clay-rich or marl intervals, and how do they affect electrical properties in the {FORMATION_NAME} formation?",
#                     "Within clay-rich shale lithology, how does clay volume impact shallow versus deep resistivity in the {FORMATION_NAME} formation?",
#                     "Using spectral gamma ray data, infer clay mineral variations within shale lithologies and discuss their effect on density-neutron crossover in the {FORMATION_NAME} formation.",
#                     "Identify sandstone intervals where neighbouring shale lithology lowers resistivity below hydrocarbon cut-off despite good porosity in the {FORMATION_NAME} formation."
#                 ]
#             }
#         }
#     },
#     "FACIES_RESERVOIR_QUALITY_AND_STRATIGRAPHY": {
#         "description": "Relate depositional facies and stratigraphic stacking to reservoir quality within a specific formation, always referencing the controlling lithologies.",
#         "subcategories": {
#             "FACIES_CONTROL_ON_RESERVOIR_QUALITY": {
#                 "minimum_input": ["GR", "RHOB", "NPHI", "RDEP", "PHIE_AVG", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["GR", "CGR", "K_TH_RATIO", "RHOB", "NPHI", "RDEP", "PHIE_AVG", "VSHALE_GR", "DTC", "PEF", "SP", "NMR_LOGS", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Core-defined facies", 
#                     "Sedimentological logs", 
#                     "Biostratigraphy", 
#                     "Seismic facies", 
#                     "Image logs",
#                     "Cuttings description",
#                     "Core data RCAL",
#                     "SCAL data",
#                     "XRD (clay analysis)",
#                     "Geochemical logs"
#                 ],
#                 "example_question_style": [
#                     "Are specific facies/lithologies controlling reservoir quality in the {FORMATION_NAME} formation?",
#                     "Which lithofacies (sandstone versus siltstone) offer the best combination of high effective porosity and high resistivity in the {FORMATION_NAME} formation?",
#                     "How does rising clay content within the sandstone lithofacies degrade its reservoir quality proxies in the {FORMATION_NAME} formation?",
#                     "Rank the identified lithofacies (e.g., clean sandstone, argillaceous sandstone, shale) from best to poorest reservoir quality using log evidence in the {FORMATION_NAME} formation."
#                 ]
#             },
#             "LITHOLOGY_SEQUENCE_TREND": {
#                 "minimum_input": ["GR", "SP", "RDEP", "RHOB", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["GR", "CGR", "K_TH_RATIO", "RHOB", "NPHI", "DTC", "VP_VS_RATIO", "SP", "RDEP", "PEF", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Core sequence framework", 
#                     "Biostratigraphy", 
#                     "Chemostratigraphy", 
#                     "Seismic sequences", 
#                     "Image/dipmeter logs",
#                     "Core lithological description"
#                 ],
#                 "example_question_style": [
#                     "Describe vertical fining-upward or coarsening-upward trends in sandstone versus shale lithologies in the {FORMATION_NAME} formation.",
#                     "Identify flooding or sequence-boundary surfaces marked by abrupt gamma ray shifts between contrasting lithologies within the {FORMATION_NAME} formation.",
#                     "How do stacking patterns of sandstone and shale lithologies reflect changes in depositional energy in the {FORMATION_NAME} formation?"
#                 ]
#             },
#             "LITHOLOGY_FAULTS_RESERVOIR_QUALITY": {
#                 "minimum_input": ["CALI", "GR", "RHOB", "RDEP", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["CALI", "DCAL", "GR", "RHOB", "NPHI", "DTC", "DTS", "VP_VS_RATIO", "RDEP", "DRHO", "DTE", "PEF", "URAN", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "3-D seismic faults", 
#                     "Fault-seal analysis", 
#                     "Core fault rocks", 
#                     "Image logs", 
#                     "Stoneley data",
#                     "Extended well tests",
#                     "Production data",
#                     "Core data",
#                     "XRD analysis"
#                 ],
#                 "example_question_style": [
#                     "In sandstone lithology, where do caliper enlargements and sonic slowdowns indicate fracturing or faulting in the {FORMATION_NAME} formation?",
#                     "Compare porosity and resistivity of each lithology (shale and sandstone separately) inside versus outside inferred fault zones in the {FORMATION_NAME} formation.",
#                     "How abruptly do log responses and lithology change across suspected fault breaks, and what does this mean for reservoir continuity in the {FORMATION_NAME} formation?"
#                 ]
#             }
#         }
#     },
# #     "LITHOFACIES_DISCRIMINATION_BY_LOGS": {
# #         "description": "Test how log combinations separate lithofacies within a specific formation, explicitly referencing each lithology involved.",
# #         "subcategories": {
# #             "LITHOFACIES_DISCRIMINATION_BY_LOGS": {
# #                 "minimum_input": ["GR", "NPHI", "RHOB", "PEF", "DEPT", "Lithology Attribute", "FORMATION"],
# #                 "ideal_input": ["GR", "NPHI", "RHOB", "DTC", "VP_VS_RATIO", "SP", "RDEP", "PEF", "UMAA_CALC", "CGR", "THOR", "URAN", "POTA", "DEPT", "Lithology Attribute", "FORMATION"],
# #                 "additional_extra_external_information": [
# #                     "Calibrated core facies", 
# #                     "Petrographic analyses", 
# #                     "ML facies models",
# #                     "VSH derived logs",
# #                     "Cuttings information",
# #                     "Geochemical logs for mineralogy identification",
# #                     "XRD analysis"
# #                 ],
# #                 "example_question_style": [
# #                     "How well do logs (gamma ray, photoelectric factor, crossplots) distinguish lithofacies in the {FORMATION_NAME} formation?",
# #                     "On a neutron-density cross-plot, which clusters correspond to mudstone, siltstone and sandstone lithofacies in the {FORMATION_NAME} formation?",
# #                     "Which log combination best separates carbonate from siliciclastic lithologies in the {FORMATION_NAME} formation?",
# #                     "What gamma ray and photoelectric factor threshold values delineate shale lithofacies from sand-rich lithofacies within the {FORMATION_NAME} formation?"
# #                 ]
# #             }
# #         }
# #     }
# }

# ###############################################################################################################################################

# lithology_basic_categories = {
#     "BASIC_LITHOLOGY_ANALYSIS": {
#         "description": "Fundamental lithology identification and analysis within a formation.",
#         "subcategories": {
#             "DIRECT_LITHOLOGY_LOOKUP": {
#                 "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
#                 "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Image logs", 
#                     "Core photographs", 
#                     "Core description", 
#                     "Cuttings description", 
#                     "Geochemical logs", 
#                     "Thin sections", 
#                     "SEM analysis"
#                 ],
#                 "example_question_style": [
#                     "What is the likely dominant lithology in the {FORMATION_NAME} formation?",
#                     "What are the main carbonate lithologies (mudstone, wackestone, packstone, grainstone, boundstone, limestone, dolomite) in the {FORMATION_NAME} formation?",
#                     "Identify the prevailing lithology at specific depth intervals within the {FORMATION_NAME} formation.",
#                     "What rock types are present in the {FORMATION_NAME} formation?",
#                     "Determine the primary lithology encountered in the {FORMATION_NAME} formation."
#                 ]
#             },
#             "LITHOLOGY_BOUNDARY_IDENTIFICATION": {
#                 "minimum_input": ["Lithology Attribute", "GR", "DEPT", "FORMATION"],
#                 "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "SP", "RDEP", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Image logs", 
#                     "Core photographs", 
#                     "Core description"
#                 ],
#                 "example_question_style": [
#                     "Is the {FORMATION_NAME} formation's lithology continuous, or are there variations that indicate the presence of more than one lithology?",
#                     "Identify any major lithological boundaries observed within the {FORMATION_NAME} formation.",
#                     "Describe the variation in rock types across the {FORMATION_NAME} formation.",
#                     "Are there clay-rich or marl intervals in the {FORMATION_NAME} formation, and how do they differ from the main lithology?"
#                 ]
#             }
#         }
#     },
#     "LITHOLOGY_QUANTIFICATION": {
#         "description": "Quantitative analysis of lithology distribution and thickness within a formation.",
#         "subcategories": {
#             "LITHOLOGY_THICKNESS": {
#                 "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
#                 "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Lithology derived logs"
#                 ],
#                 "example_question_style": [
#                     "Estimate the total net thickness of distinct lithological units within the {FORMATION_NAME} formation.",
#                     "Calculate the net thickness of sandstone layers in the {FORMATION_NAME} formation.",
#                     "What is the net thickness of shale layers present in the {FORMATION_NAME} formation?"
#                 ]
#             },
#             "LITHOLOGY_PROPORTION": {
#                 "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
#                 "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Lithology derived logs"
#                 ],
#                 "example_question_style": [
#                     "List each lithology present in the {FORMATION_NAME} formation, and their relative percent abundance.",
#                     "Calculate the proportional distribution of rock types in the {FORMATION_NAME} formation.",
#                     "What is the relative abundance of different lithologies in the {FORMATION_NAME} formation?"
#                 ]
#             }
#         }
#     },
#     "LOG_LITHOLOGY_INTEGRATION": {
#         "description": "Integration of log responses with lithology for petrophysical analysis of a formation.",
#         "subcategories": {
#             "LOG_SIGNATURE_LITHOLOGY": {
#                 "minimum_input": ["GR", "SGR", "CGR", "PEF", "RHOB", "NPHI", "DTC", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["GR", "SGR", "CGR", "SP", "ROP", "PEF", "DTC", "TGAS", "NPHI", "RDEP", "DTS", "RHOB", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "ECS-type or Geochemical logs",
#                     "VSH derived logs",
#                     "UMAA derived logs", 
#                     "M and N derived logs"
#                 ],
#                 "example_question_style": [
#                     "How do key log responses vary between the different lithologies identified in the {FORMATION_NAME} formation?",
#                     "Describe the characteristic gamma ray response for each major rock type in the {FORMATION_NAME} formation.",
#                     "What are the characteristic log signatures for the primary rock types present in the {FORMATION_NAME} formation?",
#                     "How does the neutron-density separation behave across the main lithologies within the {FORMATION_NAME} formation?",
#                     "How well do logs distinguish lithofacies in the {FORMATION_NAME} formation?"
#                 ]
#             },
#             "LITHOLOGY_SEQUENCE_TREND": {
#                 "minimum_input": ["GR", "SP", "RDEP", "RHOB", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "ideal_input": ["GR", "SP", "RDEP", "RHOB", "NPHI", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "PHI derived logs",
#                     "VSH derived logs",
#                     "Stratigraphy data",
#                     "Seismic data", 
#                     "Core data"
#                 ],
#                 "example_question_style": [
#                     "Describe the lithological sequence from top to bottom observed within the {FORMATION_NAME} formation and identify any apparent depositional trends.",
#                     "Does the {FORMATION_NAME} formation show fining-upward or coarsening-upward sequences internally?",
#                     "What depositional patterns are evident from the lithological succession in the {FORMATION_NAME} formation?"
#                 ]
#             }
#         }
#     }
# }
# #**********************************************************************************************************************************************************
# numerical_statistical_categories = {
#     "NUMERICAL_AND_STATISTICAL_ANALYSIS": {
#         "description": "Covers direct-value look-ups, summary statistics, trend and deviation detection, cross-plot correlations, simple equation-based calculations, and thorough log-quality control. Questions are short and largely non-interpretive, focusing on numerical aspects within a specific formation.",
#         "subcategories": {
#             # "DIRECT_VALUE_LOOKUP": {
#             #     "description": "Returns a single log value at a requested depth within the {FORMATION_NAME} formation.",
#             #     "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"], 
#             #     "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#             #     "additional_extra_external_information": ["All derived logs apply"],
#             #     "example_question_style": [
#             #         "What is the log curve value at specific depth in the {FORMATION_NAME} formation?",    
#             #         "Give the log curve reading at specified depth within the {FORMATION_NAME} formation."    
#             #     ]
#             # },
#             # "STATISTICAL_ANALYSIS": {
#             #     "description": "Supplies mean, st-dev, variance or other basic stats for one log within the {FORMATION_NAME} formation, with enhanced conditional analysis capabilities.",
#             #     "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#             #     "ideal_input": ["<Any_Log_Curve>", "DEPT", "Lithology Attribute", "FORMATION"],
#             #     "additional_extra_external_information": [
#             #         "All derived logs apply",
#             #         "Multiple log curves for conditional analysis"
#             #     ],
#             #     "example_question_style": [
#             #         "Report the mean and standard deviation of the log curve for the {FORMATION_NAME} formation.",
#             #         "What is the variance of the log curve in the {FORMATION_NAME} formation?",
#             #         "Report the mean, variance, and standard deviation of log curve considering values where another log curve meets specific criteria in the {FORMATION_NAME} formation.",
#             #         "Calculate statistical parameters of log curve restricted to specific lithology types in the {FORMATION_NAME} formation."
#             #     ]
#             # },
#             # "RANGE_MIN_MAX": {
#             #     "description": "Gives minimum and maximum values for a curve in the {FORMATION_NAME} formation, with conditional range analysis.",
#             #     "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#             #     "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#             #     "additional_extra_external_information": [
#             #         "All derived logs apply",
#             #         "Additional log curves for conditional range analysis"
#             #     ],
#             #     "example_question_style": [
#             #         "What are the minimum and maximum log curve values in the {FORMATION_NAME} formation?",    
#             #         "State min–max log curve for the {FORMATION_NAME} formation.",
#             #         "Report min-max range of log curve considering restrictions from other log values in the {FORMATION_NAME} formation."
#             #     ]
#             # },
#             "NOTABLE_DEVIATIONS": {
#                 "description": "Flags spikes or data points that exceed chosen thresholds within the {FORMATION_NAME} formation, with enhanced trend detection capabilities.",
#                 "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#                 "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "All derived logs apply",
#                     "User-defined moving average windows",
#                     "Multiple log curves for contextual analysis"
#                 ],
#                 "example_question_style": [
#                     "Create a flag to highlight zones where log curve exceeds threshold values potentially indicating anomalous mineral concentrations in the {FORMATION_NAME} formation.",
#                     "Identify log curve deviations from user-defined moving average to detect logging artifacts, cycle skipping, or geological trends in the {FORMATION_NAME} formation.",
#                     "Generate smoothed versions of log curve using moving averages for log editing and trend analysis in the {FORMATION_NAME} formation."
#                 ]
#             },
#             "TREND_ANALYSIS": {
#                 "description": "Examines relationships between logs in crossplot space and depth trends within the {FORMATION_NAME} formation.",
#                 "minimum_input": ["<Log_A>", "<Log_B>", "DEPT", "FORMATION"],
#                 "ideal_input": ["<Log_A>", "<Log_B>", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "All derived logs apply",
#                     "Multiple log combinations for crossplot analysis"
#                 ],
#                 "example_question_style": [
#                     "Estimate linear and non-linear slopes between log curves in crossplot space for the {FORMATION_NAME} formation.",
#                     "Analyze depth trends in log curve through the {FORMATION_NAME} formation with visual trend confirmation.",
#                     "Calculate crossplot relationships between key petrophysical logs within the {FORMATION_NAME} formation."
#                 ]
#             },
#             "CROSS_PLOT_CORRELATION": {
#                 "description": "Quantifies correlation or regression between two curves within the {FORMATION_NAME} formation.",
#                 "minimum_input": ["<Log_A>", "<Log_B>", "DEPT", "FORMATION"],    
#                 "ideal_input": ["<Log_A>", "<Log_B>", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": ["All derived logs apply"],
#                 "example_question_style": [
#                     "What is the Pearson correlation between the two log curves in the {FORMATION_NAME} formation?",
#                     "Compute the slope of the log curve best-fit line for the {FORMATION_NAME} formation."
#                 ]
#             },
#             "NUMERICAL_COMPARISON": {    
#                 "description": "Compares numerical properties between user-defined intervals or groups with enhanced flexibility for restrictions based on multiple logs.",
#                 "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#                 "ideal_input": ["<Any_Log_Curve>", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "All derived logs apply",
#                     "User-defined depth windows",
#                     "Multiple log curves for conditional analysis"
#                 ],
#                 "example_question_style": [
#                     "Compare mean log curve between user-defined depth windows of the {FORMATION_NAME} formation.",
#                     "By how much does average log curve differ between different lithologies in the {FORMATION_NAME} formation?",
#                     "Calculate means with additional restrictions based on other log values within the {FORMATION_NAME} formation."
#                 ]
#             },
#             # "CALCULATED_PARAMETERS": {
#             #     "description": "Requests explicit computation of derived logs or simple transforms within the {FORMATION_NAME} formation, with enhanced calibration requirements.",
#             #     "minimum_input": ["DEPT", "RHOB", "DTC", "FORMATION"],    
#             #     "ideal_input": ["DEPT", "RHOB", "DTC", "DTS", "GR", "FORMATION"],
#             #     "additional_extra_external_information": [
#             #         "Alternative VSH calculation methods (neutron/density, Clavier method)",
#             #         "Core data for calibration",
#             #         "Cuttings data for validation",
#             #         "Formation-specific parameter calibration"
#             #     ],
#             #     "derived_logs_needed": {    
#             #         "AI_PROXY": ["RHOB", "DTC"],
#             #         "VP_VS_RATIO": ["DTC", "DTS"],
#             #         "VSHALE_GR": ["GR"]
#             #     },
#             #     "example_question_style": [
#             #         "Compute Acoustic Impedance using density and sonic logs at specific depth within the {FORMATION_NAME} formation.",
#             #         "What is Vp/Vs ratio at depth in the {FORMATION_NAME} formation?",
#             #         "Calculate shale volume using formation-specific parameters at depth in the {FORMATION_NAME} formation, with calibration against alternative methods and core/cuttings data."
#             #     ]
#             # }
#         }
#     },
#     "LOG_QUALITY_CONTROL": {    
#         "description": "Offers comprehensive QC checks for borehole condition and log integrity within the {FORMATION_NAME} formation, with enhanced flag-based outputs and validation requirements.",
#         "subcategories": { 
#             "DEPTH_ALIGNMENT_CHECK": {
#                 "description": "Finds depth shifts between curves with enhanced feature comparison capabilities within the {FORMATION_NAME} formation.",
#                 "minimum_input": ["DEPT", "<Any_Log_Curve_1>", "<Any_Log_Curve_2>", "FORMATION"],
#                 "ideal_input": ["DEPT", "<Any_Log_Curve_1>", "<Any_Log_Curve_2>", "CALI", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "All derived logs apply",
#                     "Multiple benchmark logs for feature comparison"
#                 ],
#                 "example_question_style": [
#                     "Compare features between log curves and benchmark logs at specific depth in the {FORMATION_NAME} formation to assess alignment quality.",
#                     "If one log shows a feature pattern and benchmark logs show similar patterns at different depths within the {FORMATION_NAME} formation, what are the apparent depth shifts?"
#                 ]
#             },
#             "DATA_GAP_AND_NULL_DETECTION": {
#                 "description": "Lists missing or constant data sections with enhanced flag-based reporting within the {FORMATION_NAME} formation.",
#                 "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#                 "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": ["All derived logs apply"],
#                 "example_question_style": [
#                     "What percentage of log curve data is missing in the {FORMATION_NAME} formation?",
#                     "Create a flag curve to identify intervals where log curve is constant for sections longer than specified length in the {FORMATION_NAME} formation."
#                 ]
#             },
#             "SPIKE_AND_OUTLIER_FLAGGING": {    
#                 "description": "Identifies single-point spikes or statistical outliers with flag-based outputs for QC within the {FORMATION_NAME} formation.",
#                 "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#                 "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": ["All derived logs apply"],
#                 "example_question_style": [
#                     "Create a flag curve to highlight log curve spikes in the {FORMATION_NAME} formation.",
#                     "Generate flag-based identification of log curve values more than 3 standard deviations from mean in the {FORMATION_NAME} formation."
#                 ]
#             },
#             "DENSITY_NEUTRON_CORRECTION_CHECK": {
#                 "description": "Checks density correction or delta-phi anomalies with flag-based outputs for density/neutron QC within the {FORMATION_NAME} formation.",
#                 "minimum_input": ["DRHO", "DEPT", "FORMATION"],    
#                 "ideal_input": ["DRHO", "NPHI", "RHOB", "CALI", "BS", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": ["Bit size for validation"],
#                 "example_question_style": [
#                     "What is the maximum absolute value of density correction in the {FORMATION_NAME} formation?",
#                     "Create a flag curve identifying zones in the {FORMATION_NAME} formation where density correction exceeds threshold values for specified length continuously."
#                 ]
#             },
#             "SONIC_LOG_QUALITY": {
#                 "description": "Flags cycle skipping or bad slowness points with lithology context and enhanced validation within the {FORMATION_NAME} formation.",
#                 "minimum_input": ["DTC", "DEPT", "FORMATION"],
#                 "ideal_input": ["DTC", "DTS", "CALI", "DEPT", "Lithology Attribute", "FORMATION"],
#                 "additional_extra_external_information": [
#                     "Semblance plots",
#                     "Sonic correction and despiking analysis",
#                     "Lithology context for variation validation"
#                 ],
#                 "example_question_style": [
#                     "Create a flag curve identifying sonic values in the {FORMATION_NAME} formation that are outside expected ranges for typical formations.",
#                     "Identify sonic changes by more than specified units from adjacent points within the same lithology type in the {FORMATION_NAME} formation, potentially indicating cycle skips rather than geological variations."
#                 ]
#             },
#             "HOLE_SIZE_AND_TOOL_STANDOFF": {
#                 "description": "Compares caliper/borehole size to bit size with density correction validation within the {FORMATION_NAME} formation.",
#                 "minimum_input": ["CALI", "BS", "DEPT", "FORMATION"],
#                 "ideal_input": ["CALI", "BS", "DCAL", "DRHO", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": ["Density correction for borehole condition validation"],
#                 "example_question_style": [
#                     "What is the average difference between caliper and bit size in the {FORMATION_NAME} formation?",
#                     "List depths where caliper exceeds bit size by specified units with density correction validation in the {FORMATION_NAME} formation."
#                 ]
#             },
#             "RESISTIVITY_INVERSION_CHECK": {
#                 "description": "Looks for physically unlikely resistivity ordering within the {FORMATION_NAME} formation.",
#                 "minimum_input": ["RDEP", "RMED", "RXO", "DEPT", "FORMATION"],
#                 "ideal_input": ["RDEP", "RMED", "RXO", "RSHA", "DEPT", "FORMATION"],
#                 "additional_extra_external_information": ["All derived logs apply"],
#                 "example_question_style": [
#                     "Identify any depths in the {FORMATION_NAME} formation where shallow resistivity is significantly greater than deep resistivity, which might indicate an unusual invasion profile or tool issue.",
#                     "Are there zones in the {FORMATION_NAME} formation where medium resistivity is not between shallow and deep resistivity, suggesting potential shoulder bed effects or tool problems?"
#                 ]
#             }
#         }
#     }
# }
# #**********************************************************************************************************************************************************
# permeability_categories = {
#     "PERMEABILITY_AND_FLOW_UNITS": {
#         "description": (
#             "Estimates and interprets log-derived permeability with enhanced focus on "
#             "rock type/HFU-based analysis, classifies flow units (FZI, RQI), evaluates "
#             "vertical or facies-controlled permeability trends, benchmarks against core data "
#             "with carbonate-specific calibration, and combines invasion profiles to judge "
#             "moveable-fluid potential."
#         ),
#         "subcategories": {
#             "LOG_DERIVED_PERMEABILITY_DISTRIBUTION": {
#                 "minimum_input": [
#                     "PHIE_AVG", "RDEP", "DEPT", "SW_ARCHIE", 
#                     "Irreducible_Water_Saturation_Data"
#                 ],
#                 "ideal_input": [
#                     "PHIE_AVG", "PHI_D", "PHI_S", "NPHI", "SW_ARCHIE",
#                     "RDEP", "RMED", "RXO", "GR", "DTC", "DEPT", 
#                     "Lithology Attribute", "K_CORE", "VSHALE_GR"
#                 ],
#                 "derived_logs_needed": {
#                     "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
#                     "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
#                     "VSHALE_GR": ["GR"],
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
#                     "PHIE_AVG": ["PHIT_AVG", "VSHALE_GR"]
#                 },
#                 "additional_extra_external_information": [
#                     "Core permeability (K curve) - ESSENTIAL for carbonate calibration",
#                     "Rock fabric classification from core description",
#                     "Hydraulic Flow Unit (HFU) models",
#                     "NMR permeability",
#                     "Mini-permeameter or MICP data",
#                     "Special core analysis (SCAL) for relative permeability",
#                     "Production data for validation",
#                     "Irreducible water saturation data",
#                     "Carbonate-specific empirical model calibration factors"
#                 ],
#                 "carbonate_considerations": [
#                     "Empirical models require significant modification in carbonates",
#                     "Ground-truth lithologies based on most abundant mineral may be inadequate",
#                     "Core data mandatory for reliable fudge factor calibration",
#                     "Rock type dependent permeability cutoffs essential"
#                 ],
#                 "example_question_style": [
#                     "What is the relationship between porosity and permeability in the {FORMATION_NAME} formation?",
#                     "What is the permeability anisotropy (horizontal vs. vertical permeability) in the {FORMATION_NAME} formation?",
#                     "Are high-permeability zones associated with fractures, vugs, or matrix in the {FORMATION_NAME} formation?",
#                     "Where are the low-permeability barriers or baffles in the {FORMATION_NAME} formation?",
#                     "Are there high permeability streaks in the {FORMATION_NAME} formation?",
#                     "What is the average log-derived permeability in the {FORMATION_NAME} formation, with carbonate-specific calibration factors applied?",
#                     "Which depth zones within the {FORMATION_NAME} formation exceed rock-type dependent permeability cutoffs and what is their cumulative thickness? Report the Dykstra-Parsons coefficient.",
#                     "Provide P10, P50, P90 values for permeability in the {FORMATION_NAME} formation and calculate the total KH.",
#                     "Identify depths within the {FORMATION_NAME} formation where low shale volume coincides with high permeability."
#                 ]
#             },
#             "FLOW_UNIT_CLASSIFICATION": {
#                 "minimum_input": ["PHIE_AVG", "PERM_TIXIER", "DEPT"],
#                 "ideal_input": [
#                     "PHIE_AVG", "PERM_TIXIER", "PERM_WYK_EXP",
#                     "FZI", "RQI", "Lithology Attribute", "DEPT"
#                 ],
#                 "derived_logs_needed": {
#                     "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
#                     "FZI": ["PHIE_AVG", "PERM_TIXIER"],
#                     "RQI": ["PHIE_AVG", "PERM_TIXIER"],
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
#                 },
#                 "additional_extra_external_information": [
#                     "Core porosity–permeability plots",
#                     "Cap-pressure HFU calibration",
#                     "Rock fabric analysis from core description",
#                     "Thin-section grain-size analysis",
#                     "NMR-derived pore size distributions",
#                     "PLT (Production Logging Tool) data for flow validation",
#                     "Production data for HFU model validation",
#                     "Sedimentological core descriptions"
#                 ],
#                 "rock_type_approach": [
#                     "Better to analyze based on rock fabrics/rock types from core data",
#                     "Machine learning approach for rock type extrapolation to uncored wells",
#                     "HFU characterization critical for carbonate heterogeneity"
#                 ],
#                 "example_question_style": [
#                     "How many distinct hydraulic flow units (HFUs) can be recognised from the flow zone indicator log profile versus depth in the {FORMATION_NAME} formation?",
#                     "Compare the average reservoir quality indicator for the main rock fabric types in the {FORMATION_NAME} formation.",
#                     "Do porosity–permeability cross-plots indicate one or several rock fabric types in the {FORMATION_NAME} formation? How does flow zone indicator vary across these rock types?",
#                     "Rank available rock fabric types by their median flow zone indicator values within the {FORMATION_NAME} formation and discuss the implications for flow unit quality.",
#                     "Which depth intervals within the {FORMATION_NAME} formation fall into a high-quality flow unit?"
#                 ]
#             },
#             "PERMEABILITY_VARIATION_ANALYSIS": {
#                 "minimum_input": ["PERM_TIXIER", "DEPT"],
#                 "ideal_input": [
#                     "PERM_TIXIER", "PERM_WYK_EXP", "PHIE_AVG", "VSHALE_GR",
#                     "RDEP", "RMED", "RXO", "Lithology Attribute", "Facies", 
#                     "DEPT", "FZI", "NMR_LOGS", "PEF"
#                 ],
#                 "derived_logs_needed": {
#                     "VSHALE_GR": ["GR"],
#                     "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
#                     "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
#                     "FZI": ["PHIE_AVG", "PERM_TIXIER"],
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
#                 },
#                 "additional_extra_external_information": [
#                     "Sequence-stratigraphic picks",
#                     "Core sedimentary structures and descriptions",
#                     "Diagenetic models - HIGHLY RECOMMENDED",
#                     "SEM analysis - HIGHLY RECOMMENDED",
#                     "ECS/geochemical logs - HIGHLY RECOMMENDED",
#                     "Thin sections analysis",
#                     "XRD (clay type analysis)",
#                     "Sedimentological input",
#                     "HFU model for calibration context"
#                 ],
#                 "calibration_approach": [
#                     "Better correlations achieved based on rock fabric concepts",
#                     "Include sedimentology, core data, diagenetic models",
#                     "Estimate R² for each HFU independently", 
#                     "Calibration factors should be HFU/rock type specific",
#                     "Critical for carbonate complexity management"
#                 ],
#                 "example_question_style": [
#                     "What is the R² (coefficient of determination) between core permeability and log-derived permeability in the {FORMATION_NAME} formation when plotted on a log-log scale for each HFU separately?",
#                     "Identify depth zones within the {FORMATION_NAME} formation where core permeability is more than an order of magnitude different from log-derived permeability. What are the corresponding rock fabric types?",
#                     "Suggest HFU/rock type specific calibration factors to align log-derived permeability with core data in the {FORMATION_NAME} formation.",
#                     "Discuss any rock fabric type-dependent bias observed between core and log-derived permeability within the {FORMATION_NAME} formation.",
#                     "Provide the average absolute error and Root Mean Squared Error between core and log-derived permeability for each HFU in the {FORMATION_NAME} formation."
#                 ]
#             },
#             "INVASION_PROFILE_PERMEABILITY": {
#                 "description": (
#                     "Uses resistivity contrasts (plus SP where available) to infer "
#                     "permeability, filtrate invasion depth and moveable-fluid potential, "
#                     "with formation water salinity validation."
#                 ),
#                 "minimum_input": ["RDEP", "RMED", "RXO", "DEPT"],
#                 "ideal_input": [
#                     "RDEP", "RMED", "RXO", "SP", "RMIC",
#                     "PHIE_AVG", "Lithology Attribute", "DEPT", "PERM_TIXIER",
#                     "Formation_Water_Salinity_Data"
#                 ],
#                 "derived_logs_needed": {
#                     "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
#                 },
#                 "additional_extra_external_information": [
#                     "Mud filtrate properties (Rmf, salinity)",
#                     "Formation water salinity - ESSENTIAL for analysis",
#                     "Formation water sample tests at reservoir level - PREFERRED",
#                     "Formation pressure/mobility data (MDT/RCI)",
#                     "Imaging-log invasion diameters (e.g., from FMI/OBMI)",
#                     "NMR logs for invasion characterization",
#                     "Dielectric logs for resistivity-independent analysis",
#                     "Core data for validation"
#                 ],
#                 "critical_requirements": [
#                     "Water salinities must be known for reliable interpretation",
#                     "Formation water sample tests preferred over estimates",
#                     "Rmf/Rw relationships critical for invasion analysis"
#                 ],
#                 "example_question_style": [
#                     "Where do large resistivity ratios indicate deep filtrate invasion, potentially linked to higher permeability, in the {FORMATION_NAME} formation? Validate using known formation water salinity data.",
#                     "Identify zones with minimal invasion within the {FORMATION_NAME} formation and discuss the permeability implications.",
#                     "How does the resistivity separation vary with lithology or with permeability across the {FORMATION_NAME} formation?",
#                     "Do SP deflections corroborate invasion-based permeability trends suggested by resistivity profiles in the {FORMATION_NAME} formation?",
#                     "List depths within the {FORMATION_NAME} formation where resistivity invasion profiles suggest moveable hydrocarbons, particularly if these zones also have high permeability."
#                 ]
#             },
#             "PERMEABILITY_AS_HYDROCARBON_INDICATOR": {
#                 "description": (
#                     "Combines permeability estimates with resistivity, BVW and invasion logs "
#                     "to highlight zones that pair good flow capacity with hydrocarbon indicators."
#                 ),
#                 "minimum_input": ["PERM_TIXIER", "RDEP", "DEPT", "PHIE_AVG", "SW_ARCHIE"],
#                 "ideal_input": [
#                     "PERM_TIXIER", "PERM_WYK_EXP", "PHIE_AVG",
#                     "RDEP", "RMED", "RXO", "BVW", "SW_ARCHIE",
#                     "GR", "SP", "TGAS", "ROP",
#                     "Lithology Attribute", "DEPT", "FZI"
#                 ],
#                 "derived_logs_needed": {
#                     "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
#                     "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
#                     "VSHALE_GR": ["GR"],
#                     "RW_EST_FROM_SP": ["SP", "RMIC", "TEMP"],
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
#                     "BVW": ["PHIE_AVG", "SW_ARCHIE"],
#                     "FZI": ["PHIE_AVG", "PERM_TIXIER"]
#                 },
#                 "additional_extra_external_information": [
#                     "Mud-log gas shows (TGAS, ROP)",
#                     "Formation-test permeability/pressure and fluid samples",
#                     "NMR permeability and BVI/FFI",
#                     "Dielectric logs for Sw in fresh/unknown Rw",
#                     "Production or DST data (flow rates, GOR, WOR)",
#                     "Formation water salinity data"
#                 ],
#                 "example_question_style": [
#                     "Which zones show a clear indication of hydrocarbon presence based on the log responses in the {FORMATION_NAME} formation?",
#                     "What log signatures suggest hydrocarbon mobility in the reservoir in the {FORMATION_NAME} formation?",
#                     "Which intervals within the {FORMATION_NAME} formation combine high permeability with low Bulk Volume Water, suggesting zones with potential for moveable hydrocarbons?",
#                     "Do depths with deep conductive filtrate invasion coincide with the highest permeability values in the {FORMATION_NAME} formation, indicating good quality pay?",
#                     "How do permeability vs. porosity cross-plots, colored by water saturation, relate to hydrocarbon saturation and producibility in the {FORMATION_NAME} formation?",
#                     "Locate zones within the {FORMATION_NAME} formation where high permeability aligns with gas shows or drilling breaks.",
#                     "In highly resistive zones within the {FORMATION_NAME} formation, do different permeability methods generally agree on the potential pay quality?"
#                 ]
#             },
#             # "AVERAGE_PERMEABILITY_VALUE": {
#             #     "minimum_input": ["PHIE_AVG", "RDEP", "DEPT", "SW_ARCHIE"],
#             #     "ideal_input": ["PERM_TIXIER", "PERM_WYK_EXP", "DEPT", "PHIE_AVG", "RDEP", "SW_ARCHIE"],
#             #     "derived_logs_needed": {
#             #         "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
#             #         "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
#             #         "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
#             #     },
#             #     "additional_extra_external_information": [
#             #         "Pre-computed statistical summary tables",
#             #         "Rock type/HFU classification for meaningful averages"
#             #     ],
#             #     "carbonate_considerations": [
#             #         "Better to express permeability averages by rock types/HFU",
#             #         "Formation-wide averages may be misleading in heterogeneous carbonates"
#             #     ],
#             #     "example_question_style": [
#             #         "What is the mean permeability in the {FORMATION_NAME} formation, expressed by rock type/HFU for carbonate heterogeneity?",
#             #         "Report the average log-derived permeability for the {FORMATION_NAME} formation.",
#             #         "State the average log-derived permeability over the {FORMATION_NAME} formation."
#             #     ]
#             # },

#     }
#     }
# }
# #*******************************************************************************************************************************************************************
# # Updated Porosity Categories Based on Expert Review (JB's feedback)
# # Key changes:
# # 1. Enhanced mineral volumetric approach for carbonate complexity
# # 2. Added PEF log requirements for complex mineralogy settings
# # 3. Emphasized production data for cutoff validation
# # 4. Enhanced external data requirements (diagenetic models, SEM, thin sections)
# # 5. Added rock type specific analysis approach
# # 6. Included core porosity correction considerations
# # 7. Removed questions with fundamental limitations per expert feedback
# # 8. Added comprehensive geochemical and petrographic data requirements
# porosity_categories = {
#     "POROSITY_AND_PORE_SYSTEMS": { 
#         "description": (
#             "Quantifies total and effective porosity with mineral volumetric approach for "
#             "carbonate complexity, classifies dominant pore types, evaluates vertical/facies-controlled "
#             "porosity trends, benchmarks log-derived porosities against core data, and assesses "
#             "porosity-based hydrocarbon indications."
#         ),
#         "subcategories": {
#             "TOTAL_POROSITY_DISTRIBUTION": {
#                 "minimum_input": [
#                     "RHOB", "NPHI", "PEF", "DEPT", 
#                     "Mineral_Volumetric_Data"
#                 ],
#                 "ideal_input": [
#                     "RHOB", "NPHI", "DTC", "GR", "PEF", "DEPT", 
#                     "PHIT_AVG", "PHI_D", "PHI_S", "PHIN_SHC", "PHID_SHC",
#                     "Mineral_Volumetric_Curves", "Matrix_Density_Variable"
#                 ],
#                 "derived_logs_needed": {
#                     "PHI_D": ["RHOB", "Variable_Matrix_Density"],
#                     "PHI_S": ["DTC", "Variable_Matrix_Transit_Time"],
#                     "PHIT_AVG": ["NPHI", "PHI_D"],
#                     "VSHALE_GR": ["GR"],
#                     "PHIN_SHC": ["NPHI", "VSHALE_GR"],
#                     "PHID_SHC": ["RHOB", "VSHALE_GR", "Variable_Matrix_Density"]
#                 },
#                 "additional_extra_external_information": [
#                     "Core porosity data",
#                     "NMR porosity data",
#                     "Full core analysis reports",
#                     "Geochemical logs - ESSENTIAL for mineral identification",
#                     "XRD analysis for mineral composition",
#                     "Calcimetry from mud logs",
#                     "Cuttings description",
#                     "Production data for cutoff validation",
#                     "Mineral volumetric curves (VQTZ, VDOL, VANHY, VCAL, VCLA, etc.)",
#                     "Variable matrix density/transit time with depth"
#                 ],
#                 "carbonate_considerations": [
#                     "Matrix density critical - varies with mineral composition",
#                     "Ground-truth lithology inadequate for complex carbonate mineralogy",
#                     "Mineral volumetric approach essential over simple lithology",
#                     "PEF log crucial for complex mineralogy settings",
#                     "Production data needed for field-specific porosity cutoffs"
#                 ],
#                 "porosity_definition_clarification": [
#                     "Shale-corrected porosity = Effective porosity",
#                     "Total porosity includes all pore space including clay-bound water",
#                     "Effective porosity excludes clay-bound water"
#                 ],
#                 "example_question_style": [
#                     "What is the total porosity distribution across the reservoir in the {FORMATION_NAME} formation?",
#                     "Describe the vertical variation of shale-corrected neutron porosity and discuss any implications for mineral composition changes in the {FORMATION_NAME} formation.",
#                     "Are there any significant high-porosity streaks (e.g., total porosity > production-validated cutoff)? If so, provide their P10, P50, and P90 porosity values in the {FORMATION_NAME} formation.",
#                     "Provide the P10, P50 and P90 values of average total porosity for the {FORMATION_NAME} formation, considering mineral volumetric variations."
#                 ]
#             },
#             "PORE_TYPE_CLASSIFICATION": { 
#                 "minimum_input": [
#                     "NPHI", "RHOB", "DTC", "PEF", "DEPT",
#                     "Mineral_Volumetric_Data"
#                 ],
#                 "ideal_input": [
#                     "NPHI", "RHOB", "DTC", "PEF", "RDEP", "DTS", "VP_VS_RATIO", 
#                     "DEPT", "PHIT_AVG", "PHIT_GAS_CORR_AVG", "PHI_D", "PHI_S", 
#                     "PHIN_SHC", "PHID_SHC", "UMAA_CALC",
#                     "Mineral_Volumetric_Curves", "Variable_Matrix_Properties"
#                 ],
#                 "derived_logs_needed": {
#                     "PHI_D": ["RHOB", "Variable_Matrix_Density"],
#                     "PHI_S": ["DTC", "Variable_Matrix_Transit_Time"],
#                     "PHIT_AVG": ["NPHI", "PHI_D"],
#                     "VP_VS_RATIO": ["DTC", "DTS"],
#                     "UMAA_CALC": ["PEF", "RHOB"],
#                     "PHIN_SHC": ["NPHI", "VSHALE_GR"],
#                     "PHID_SHC": ["RHOB", "VSHALE_GR", "Variable_Matrix_Density"],
#                     "PHIT_GAS_CORR_AVG": ["NPHI", "PHI_D"]
#                 },
#                 "additional_extra_external_information": [
#                     "Image logs - HIGHLY RECOMMENDED",
#                     "Thin sections or micro-CT - HIGHLY RECOMMENDED",
#                     "NMR T2 distributions",
#                     "MICP or cap-pressure data - HIGHLY RECOMMENDED",
#                     "Production data for validation - HIGHLY RECOMMENDED",
#                     "Geochemical logs for mineral identification",
#                     "XRD analysis",
#                     "Calcimetry from mud logs",
#                     "Cuttings description",
#                     "SEM analysis for pore structure characterization"
#                 ],
#                 "matrix_requirements": [
#                     "Variable matrix density/transit time essential for carbonates",
#                     "Mineral composition affects porosity log responses",
#                     "Core data needed for matrix calibration"
#                 ],
#                 "example_question_style": [
#                     "What are the dominant pore types (interparticle, moldic, vuggy, fracture, microporosity) in the {FORMATION_NAME} formation?",
#                     "Based on the separation between shale-corrected neutron porosity and shale-corrected density porosity, what general inferences can be made about the dominant pore fluids or complex pore structures in the {FORMATION_NAME} formation, considering mineral volumetric variations?",
#                     "Are there indications of vuggy or fracture porosity, potentially suggested by differences between sonic porosity and other porosity indicators like shale-corrected density or neutron porosity, validated with appropriate matrix parameters in the {FORMATION_NAME} formation?",
#                     "Evaluate whether the primary porosity system appears to be intergranular or if there are significant contributions from secondary porosity within the {FORMATION_NAME} formation, based on comparisons between total porosity and gas-corrected total porosity.",
#                     "How might microporosity, if present, affect the shale-corrected neutron porosity readings compared to shale-corrected density porosity in the {FORMATION_NAME} formation?"
#                 ]
#             },
#             "POROSITY_VARIATION_ANALYSIS": { 
#                 "minimum_input": [
#                     "RHOB", "NPHI", "GR", "PEF", "DEPT",
#                     "Mineral_Volumetric_Data"
#                 ],
#                 "ideal_input": [
#                     "RHOB", "NPHI", "GR", "DTC", "PEF", "DEPT", 
#                     "Lithology Attribute", "Facies", "K_TH_RATIO", 
#                     "PHIT_AVG", "PHIE_AVG", "VSHALE_GR", "SP", "BVW",
#                     "Mineral_Volumetric_Curves"
#                 ],
#                 "derived_logs_needed": {
#                     "PHI_D": ["RHOB", "Variable_Matrix_Density"],
#                     "PHIT_AVG": ["NPHI", "PHI_D"],
#                     "VSHALE_GR": ["GR"],
#                     "K_TH_RATIO": ["POTA", "THOR"],
#                     "PHIE_AVG": ["PHIT_AVG", "VSHALE_GR"],
#                     "BVW": ["PHIE_AVG", "SW_ARCHIE"]
#                 },
#                 "additional_extra_external_information": [
#                     "Core descriptions and facies analysis",
#                     "Diagenetic studies (XRD, SEM) - HIGHLY RECOMMENDED",
#                     "Geochemical logs to identify diagenetic byproduct minerals",
#                     "Sequence-stratigraphic context",
#                     "Thin sections analysis - HIGHLY RECOMMENDED",
#                     "Petrography - HIGHLY RECOMMENDED", 
#                     "Diagenetic models - HIGHLY RECOMMENDED",
#                     "UCS analysis on cores",
#                     "Geochemical data",
#                     "XRD analysis",
#                     "Calcimetry from mud logs",
#                     "Cuttings description"
#                 ],
#                 "analysis_approach": [
#                     "Trends must be coupled with core data and petrographic analysis",
#                     "Diagenetic overprints require comprehensive external data",
#                     "Mineral volumetric approach essential for accurate interpretation"
#                 ],
#                 "example_question_style": [
#                     "How does porosity vary with depth, facies, or diagenetic overprint in the {FORMATION_NAME} formation?",
#                     "Discuss the observed relationship between calculated shale volume and effective porosity in the {FORMATION_NAME} formation. Does bulk volume of water show a corresponding trend?",
#                     "Summarize the key statistical characteristics (mean, median, range) of effective porosity and bulk volume of water within the {FORMATION_NAME} formation."
#                 ]
#             },
#             "LOG_CORE_POROSITY_ACCURACY": { 
#                 "minimum_input": [
#                     "PHI", "RHOB", "NPHI", "PEF", "DEPT",
#                     "Core_Porosity_Correction_Status"
#                 ],
#                 "ideal_input": [
#                     "PHI", "RHOB", "NPHI", "DTC", "PEF", "DEPT", 
#                     "Lithology Attribute", "PHIT_AVG", "PHIE_AVG", 
#                     "PHI_D", "PHI_S", "PHIN_SHC", "PHID_SHC",
#                     "Mineral_Volumetric_Curves", "Core_Analysis_Details"
#                 ],
#                 "derived_logs_needed": {
#                     "PHI_D": ["RHOB", "Variable_Matrix_Density"],
#                     "PHI_S": ["DTC", "Variable_Matrix_Transit_Time"],
#                     "PHIT_AVG": ["NPHI", "PHI_D"],
#                     "PHIN_SHC": ["NPHI", "VSHALE_GR"],
#                     "PHID_SHC": ["RHOB", "VSHALE_GR", "Variable_Matrix_Density"],
#                     "PHIE_AVG": ["PHIT_AVG", "VSHALE_GR"]
#                 },
#                 "additional_extra_external_information": [
#                     "Core analysis reports",
#                     "Depth-shift details for core–log match",
#                     "NMR core porosity",
#                     "High-resolution core CT scans",
#                     "Image logs - HIGHLY RECOMMENDED",
#                     "Thin section analysis - HIGHLY RECOMMENDED",
#                     "Geochemical logs",
#                     "XRD analysis",
#                     "Calcimetry from mud logs",
#                     "Cuttings description",
#                     "Core porosity correction methodology documentation",
#                     "Pore expansion correction status"
#                 ],
#                 "core_porosity_considerations": [
#                     "Core porosity may undergo correction due to pore expansion at surface",
#                     "Important to know if deviation analysis is before/after correction",
#                     "Rock type/mineral composition dependent relationships",
#                     "Matrix property variations affect log-core correlations"
#                 ],
#                 "classification_approach": [
#                     "Better to classify intervals by mineralogy, texture, diagenetic features",
#                     "Simple lithology classification inadequate for carbonates",
#                     "Different core-log relationships expected for different rock types"
#                 ],
#                 "example_question_style": [
#                     "How accurate are log-derived porosities compared to core measurements in the {FORMATION_NAME} formation?",
#                     "How well does the shale-corrected total porosity (e.g., average from shale-corrected neutron and density porosity) correlate with available core porosity data in the {FORMATION_NAME} formation, considering mineral volumetric variations?",
#                     "Identify specific depth zones where discrepancies between core porosity and effective porosity exceed 3 porosity units in the {FORMATION_NAME} formation, noting whether core porosity corrections for pore expansion have been applied.",
#                     "What is the coefficient of determination (R²) between core porosity and shale-corrected density porosity across the {FORMATION_NAME} formation?",
#                     "If a systematic offset exists between log-derived effective porosity and core porosity, suggest a simple linear calibration approach considering mineral complexity in the {FORMATION_NAME} formation.",
#                     "Describe the nature of the scatter when comparing core porosity with gas-corrected total porosity and discuss potential causes for any observed mismatch in the {FORMATION_NAME} formation."
#                 ]
#             },
#             # "AVERAGE_POROSITY_VALUE": {
#             #     "minimum_input": [
#             #         "RHOB", "NPHI", "PEF", "DEPT",
#             #         "Mineral_Volumetric_Data"
#             #     ],
#             #     "ideal_input": [
#             #         "PHIT_AVG", "PHI_D", "NPHI", "PHI_S", "PHIN_SHC", 
#             #         "PHID_SHC", "PHIE_AVG", "PEF", "DEPT",
#             #         "Mineral_Volumetric_Curves"
#             #     ],
#             #     "derived_logs_needed": {
#             #         "PHI_D": ["RHOB", "Variable_Matrix_Density"],
#             #         "PHI_S": ["DTC", "Variable_Matrix_Transit_Time"],
#             #         "PHIT_AVG": ["NPHI", "PHI_D"],
#             #         "PHIN_SHC": ["NPHI", "VSHALE_GR"],
#             #         "PHID_SHC": ["RHOB", "VSHALE_GR", "Variable_Matrix_Density"],
#             #         "PHIE_AVG": ["PHIT_AVG", "VSHALE_GR"]
#             #     },
#             #     "additional_extra_external_information": [
#             #         "Pre-computed statistical summaries table",
#             #         "Rock type classification for meaningful statistics",
#             #         "Mineral volumetric analysis results"
#             #     ],
#             #     "carbonate_considerations": [
#             #         "More meaningful to provide statistics by rock types in carbonates",
#             #         "Ground-truth lithology definition critical for meaningful averages",
#             #         "Mineral volumetric approach needed for accurate matrix parameters"
#             #     ],
#             #     "example_question_style": [
#             #         "What is the mean (average) value of the shale-corrected neutron porosity log in the {FORMATION_NAME} formation, expressed by rock type for carbonate heterogeneity?",
#             #         "Report the average shale-corrected density porosity for the {FORMATION_NAME} formation, considering mineral volumetric variations.",
#             #         "What is the average effective porosity for the {FORMATION_NAME} formation?",
#             #         "State the mean sonic porosity (specifying matrix methodology) over the {FORMATION_NAME} formation."
#             #     ]
#             # },
#         }
#     }
# }
# #******************************************************************************************************************************************************


# # Updated Saturation Categories Based on Expert Review (JB's feedback)
# # Key changes:
# # 1. Added critical Archie parameters (a,m,n) as rock type/texture dependent
# # 2. Made Rw estimation essential for minimum input requirements
# # 3. Enhanced with NMR and dielectric logs for validation
# # 4. Added SCAL data requirements for parameter estimation
# # 5. Emphasized rock type specific analysis over formation-wide statistics
# # 6. Enhanced external data requirements for carbonate complexity
# # 7. Added production data for validation
# # 8. Included comprehensive core analysis requirements

# saturation_categories = {
#     "SATURATION_AND_FLUID_DISTRIBUTION": {
#         "description": (
#             "Calculates and interprets water saturation (Sw) with rock type dependent "
#             "Archie parameters, evaluates bulk-volume-of-water (BVW) and hydrocarbon "
#             "movability, identifies fluid contacts, analyses gas indicators, and supplies "
#             "rock type specific statistical look-ups for saturation-related curves."
#         ),
#         "subcategories": {
#             # "WATER_SATURATION_ESTIMATION": {
#             #     "minimum_input": [
#             #         "RDEP", "PHIE_AVG", "DEPT", "RW_ESTIMATION", 
#             #         "Rock_Type_Archie_Parameters"
#             #     ],
#             #     "ideal_input": [
#             #         "RDEP", "RMED", "RXO", "PHIE_AVG", "PHIT_AVG",
#             #         "RDEP_TEMPERATURE_CORR", "RW_EST_FROM_SP", "RW_FROM_SAMPLES",
#             #         "Lithology Attribute", "Rock_Type_Classification", "DEPT", 
#             #         "VSHALE_GR", "RSHA", "Variable_Archie_Parameters"
#             #     ],
#             #     "derived_logs_needed": {
#             #         "RW_EST_FROM_SP": ["SP", "RMIC", "TEMP"],
#             #         "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"],
#             #         "SW_SIMANDOUX": ["RDEP", "PHIE_AVG", "VSHALE_GR", "RW_EST_FROM_SP", "RSHA"]
#             #     },
#             #     "additional_extra_external_information": [
#             #         "Formation-temperature chart",
#             #         "Core Rw or formation-tester samples - ESSENTIAL",
#             #         "Water sample information converted to curves using temperature",
#             #         "Waxman-Smits CEC data",
#             #         "NMR logs for saturation validation - HIGHLY RECOMMENDED",
#             #         "Dielectric logs for independent Sw estimation - HIGHLY RECOMMENDED",
#             #         "SCAL data for a,m,n parameter estimation - CRUCIAL",
#             #         "Capillary pressure data - ESSENTIAL for field development",
#             #         "Core description for rock type identification - ESSENTIAL",
#             #         "Thin sections for texture analysis",
#             #         "Production data for validation",
#             #         "Saturation height models (SHM) for field development"
#             #     ],
#             #     "archie_parameters_requirements": [
#             #         "Variable a,m,n parameters essential for carbonate complexity",
#             #         "Parameters highly variable in complex mineralogy settings",
#             #         "Different parameters for different rock types/textures/fabrics",
#             #         "m can vary from 1-1.2 (highly fractured) to 3-4+ (microporous)",
#             #         "Core analysis essential to link rock types to log responses",
#             #         "SCAL crucial for lab-measured a,m,n parameters"
#             #     ],
#             #     "rw_estimation_requirements": [
#             #         "Rw from water samples preferred over estimates",
#             #         "Temperature curve needed for Rw conversion",
#             #         "SP-based Rw estimation requires validation",
#             #         "Pickett plot analysis useful for Rw estimation",
#             #         "Formation water resistivity critical for reliable Sw"
#             #     ],
#             #     "carbonate_considerations": [
#             #         "Abu Dhabi carbonate reservoirs have variety of minerals",
#             #         "Impacts porosity estimations and water saturation calculations",
#             #         "Rock type definition critical for parameter assignment",
#             #         "Variable parameters customary for carbonates"
#             #     ],
#             #     "example_question_style": [
#             #         "What is the average water saturation in {FORMATION_NAME} using rock type dependent parameters?",
#             #         "Identify depths within {FORMATION_NAME} where Archie Sw drops below 30% using appropriate rock fabric parameters.",
#             #         # "Compare Sw_Archie and Sw_Simandoux and discuss the differences in {FORMATION_NAME}, considering variable Archie parameters.",
#             #         # "Provide P10, P50 and P90 values for water saturation (e.g. SW_ARCHIE) across {FORMATION_NAME} by rock type.",
#             #         "Which rock fabric types display the lowest calculated Sw in {FORMATION_NAME}?"
#             #     ]
#             # },
#             "BVW_AND_POROSITY_SATURATION_INTEGRATION": {
#                 "minimum_input": [
#                     "PHIE_AVG", "SW_ARCHIE", "DEPT", 
#                     "Rock_Type_Archie_Parameters"
#                 ],
#                 "ideal_input": [
#                     "PHIE_AVG", "SW_ARCHIE", "SW_SIMANDOUX", "BVW",
#                     "PHIT_AVG", "PHI_D", "PHI_S", 
#                     "Lithology Attribute", "Rock_Type_Classification", "DEPT"
#                 ],
#                 "derived_logs_needed": {
#                     "BVW": ["PHIE_AVG", "SW_ARCHIE"],
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"]
#                 },
#                 "additional_extra_external_information": [
#                     "Core cap-pressure data",
#                     "Relative-permeability curves",
#                     "NMR logs for validation - HIGHLY RECOMMENDED",
#                     "Dielectric logs - HIGHLY RECOMMENDED",
#                     "SCAL data - CRUCIAL",
#                     "Core description for rock type identification",
#                     "Thin sections analysis",
#                     "Production data for validation",
#                     "Saturation height models (SHM) for field development"
#                 ],
#                 "rock_type_approach": [
#                     "More meaningful to analyze BVW by rock type",
#                     "Formation-wide statistics may be misleading in heterogeneous carbonates",
#                     "Rock fabric classification essential for meaningful analysis"
#                 ],
#                 "example_question_style": [
#                     "Does BVW remain roughly constant with depth within {FORMATION_NAME}, suggesting Sw at irreducible conditions for each rock type?",
#                     "Identify zones within {FORMATION_NAME} where BVW is noticeably lower than adjacent intervals.",
#                     "How does BVW vary between the main rock fabric types within {FORMATION_NAME}?",
#                     "What do BVW trends imply about hydrocarbon movability within {FORMATION_NAME}?",
#                     "Provide mean and range of BVW for {FORMATION_NAME} by rock type for meaningful carbonate analysis."
#                 ]
#             },
#             "HYDROCARBON_MOVABILITY_AND_INVASION": {
#                 "minimum_input": [
#                     "RDEP", "RXO", "RMED", "DEPT", "SW_ARCHIE",
#                     "Rock_Type_Parameters"
#                 ],
#                 "ideal_input": [
#                     "RDEP", "RXO", "RMED", "SW_ARCHIE", "BVW", "PHIE_AVG",
#                     "TGAS", "DRHO", "ROP", "Lithology Attribute", 
#                     "Rock_Type_Classification", "DEPT"
#                 ],
#                 "derived_logs_needed": {
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"],
#                     "BVW": ["PHIE_AVG", "SW_ARCHIE"]
#                 },
#                 "additional_extra_external_information": [
#                     "Wireline formation-tester mobility/pressure",
#                     "Mud-gas chromatography",
#                     "Production-test or DST results",
#                     "Core data for permeability context",
#                     "Relative permeability curves",
#                     "NMR logs for fluid characterization",
#                     "SCAL data for capillary pressure analysis"
#                 ],
#                 "carbonate_limitations": [
#                     "Sw estimation limitations affect BVW and movability analysis",
#                     "Rock type dependent parameters critical for reliable interpretation",
#                     "Carbonate heterogeneity requires careful analysis approach"
#                 ],
#                 "example_question_style": [
#                     "Where do large RDEP/RXO ratios coincide with low SW(e.g., <0.4) and low BVW (e.g., <0.05) to indicate moveable hydrocarbons within {FORMATION_NAME}?",
#                     "Do negative DRHO deflections coincide with low Sw (SW) and high RDEP in {FORMATION_NAME}?",
#                     "List depths where TGAS peaks overlap with resistive (high RDEP), porous (high PHIE_AVG), and low SW  zones within {FORMATION_NAME}.",
#                     "Discuss how invasion profiles (RXO vs RMED vs RDEP) vary with rock fabric type and SW across {FORMATION_NAME}.",
#                     "Identify intervals within {FORMATION_NAME} showing minimal invasion in conjunction with low SW; what does this imply about permeability and fluid type?"
#                 ]
#             },
#             "FLUID_CONTACT_DETECTION": {
#                 "minimum_input": [
#                     "RDEP", "RMED", "GR", "DEPT", "SW",
#                     "Rock_Type_Classification"
#                 ],
#                 "ideal_input": [
#                     "RDEP", "RMED", "RXO", "SP", "GR", "PHIE_AVG", 
#                     "SW", "SW_SIMANDOUX", "BVW", "TGAS", "ROP", 
#                     "Lithology Attribute", "Rock_Type_Classification", 
#                     "DEPT", "NPHI", "RHOB"
#                 ],
#                 "derived_logs_needed": {
#                     "SW": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"]
#                 },
#                 "additional_extra_external_information": [
#                     "Pressure-gradient data",
#                     "Formation-tester fluid gradients",
#                     "Seismic flat-spots or AVO indications",
#                     "NMR logs for fluid characterization",
#                     "Image logs for structural context",
#                     "Core data for rock type validation"
#                 ],
#                 "uncertainty_considerations": [
#                     "GR essential for assessing uncertainty in contact depth",
#                     "Helps distinguish lithology effects from fluid contacts",
#                     "Rock typing important for reducing interpretation uncertainty",
#                     "Multiple log validation needed for reliable contact identification"
#                 ],
#                 "example_question_style": [
#                     "Is there a depth where RDEP drops sharply and SW increases towards 1.0, suggesting a water contact in {FORMATION_NAME}, validated against lithology changes using GR?",
#                     "Do SP or GR shifts corroborate any inferred fluid contacts based on RDEP and SW changes within {FORMATION_NAME}, ensuring changes are not due to lithology effects?",
#                     "Identify potential gas-oil or oil-water contact signatures based on RDEP, NPHI-RHOB, and SW logs in {FORMATION_NAME}.",
#                     "Which logs provide the clearest evidence of a fluid transition in {FORMATION_NAME}? Describe the signature.",
#                     "Discuss uncertainty in contact depth based on available RDEP, SW, GR, and PHIE_AVG logs for {FORMATION_NAME}, considering rock type variations."
#                 ]
#             },
#             "GAS_INDICATOR_ANALYSIS": {
#                 "description": "Uses neutron–density crossover, sonic-density separation, DRHO and gas-show data to confirm or refute gas presence with rock type considerations.",
#                 "minimum_input": [
#                     "NPHI", "RHOB", "DEPT", "RDEP", "SW_ARCHIE",
#                     "Rock_Type_Classification"
#                 ],
#                 "ideal_input": [
#                     "NPHI", "RHOB", "DRHO", "DTC", "VP_VS_RATIO", 
#                     "RDEP", "SW_ARCHIE", "PHIE_AVG", "TGAS", "ROP", 
#                     "PHIT_GAS_CORR_AVG", "PHIT_AVG",
#                     "Lithology Attribute", "Rock_Type_Classification", "DEPT"
#                 ],
#                 "derived_logs_needed": { 
#                     "PHIT_GAS_CORR_AVG": ["NPHI", "PHI_D"], 
#                     "PHIT_AVG": ["NPHI", "PHI_D"], 
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"],
#                     "PHI_D": ["RHOB", "Variable_Matrix_Density"]
#                 },
#                 "additional_extra_external_information": [
#                     "Mud-log gas chromatograms",
#                     "Downhole gas-sampling tool data",
#                     "Sonic shear (DTS) for VP/VS ratio",
#                     "NMR logs for gas validation - HIGHLY RECOMMENDED",
#                     "Production data for validation",
#                     "Rock type specific matrix parameters"
#                 ],
#                 "rock_type_considerations": [
#                     "Ground-truth lithology definition critical for gas indicator reliability",
#                     "Rock type heterogeneity affects indicator interpretation",
#                     "Proper shale correction essential for reliable PHIT analysis"
#                 ],
#                 "example_question_style": [
#                     "Where does neutron-density crossover (NPHI significantly lower than PHI_D from RHOB) indicate gas in {FORMATION_NAME}? Does SW support this using appropriate rock type parameters?",
#                     "Do sonic-density separations (if DTC available) or VP/Vs anomalies confirm these gas zones in {FORMATION_NAME}?",
#                     "Which DRHO deflections align with mud-gas peaks (TGAS) and low SW in {FORMATION_NAME}?",
#                     "Estimate gas effect on porosity by comparing properly shale-corrected PHIT_AVG and PHIT_GAS_CORR_AVG in potential gas zones in {FORMATION_NAME}.",
#                     "Discuss the reliability of gas indicators (N-D crossover, DRHO) given rock type classification and SW  values in {FORMATION_NAME}."
#                 ]
#             }
#         }
#     }
# }
# #################################################################################################################################################################################################################

# hydrocarbon_categories = {
#     "HYDROCARBON_INDICATION_AND_EVALUATION": {
#         "description": (
#             "Identifies and evaluates hydrocarbon shows using log responses, fluid indicators, "
#             "and petrophysical properties. Assesses hydrocarbon type (oil vs gas), mobility, "
#             "and commercial potential within specific formations."
#         ),
#         "subcategories": {
#             "DIRECT_HYDROCARBON_INDICATORS": {
#                 "description": "Identifies primary log-based hydrocarbon indicators including resistivity anomalies, neutron-density effects, and invasion profiles.",
#                 "minimum_input": ["RDEP", "NPHI", "RHOB", "DEPT", "FORMATION"],
#                 "ideal_input": [
#                     "RDEP", "RMED", "RXO", "NPHI", "RHOB", "DRHO", "DTC", "DTS", 
#                     "SP", "GR", "TGAS", "ROP", "VP_VS_RATIO", "CROSSOVER_FLAG", 
#                     "DEPT", "FORMATION", "Lithology Attribute"
#                 ],
#                 "derived_logs_needed": {
#                     "CROSSOVER_FLAG": ["NPHI", "RHOB"],
#                     "VP_VS_RATIO": ["DTC", "DTS"],
#                     "DRHO": ["RHOB"]  # If not directly available
#                 },
#                 "additional_extra_external_information": [
#                     "Mud log gas shows", "Formation fluid samples", "Drilling parameters",
#                     "Cased hole production logs", "PVT analysis"
#                 ],
#                 "example_question_style": [
#                     "Which zones in the {FORMATION_NAME} formation show clear resistivity anomalies (high RDEP) that indicate hydrocarbon presence?",
#                     "Identify depths where neutron-density crossover (CROSSOVER_FLAG = 1) suggests gas-bearing zones in the {FORMATION_NAME} formation.",
#                     "Where do negative DRHO deflections coincide with high resistivity in the {FORMATION_NAME} formation, indicating potential gas effects?",
#                     "List intervals in the {FORMATION_NAME} formation where VP_VS_RATIO < 1.8 suggests light hydrocarbon presence.",
#                     "Which depths show mud gas peaks (TGAS spikes) aligned with resistivity anomalies in the {FORMATION_NAME} formation?"
#                 ]
#             },
            
#             "HYDROCARBON_TYPE_DISCRIMINATION": {
#                 "description": "Differentiates between oil and gas using log response combinations and fluid property indicators.",
#                 "minimum_input": ["RDEP", "NPHI", "RHOB", "DEPT", "FORMATION"],
#                 "ideal_input": [
#                     "RDEP", "NPHI", "RHOB", "DTC", "DTS", "VP_VS_RATIO", "DRHO",
#                     "CROSSOVER_FLAG", "PEF", "TGAS", "SW_ARCHIE", "PHIE_AVG",
#                     "DEPT", "FORMATION", "Lithology Attribute"
#                 ],
#                 "derived_logs_needed": {
#                     "VP_VS_RATIO": ["DTC", "DTS"],
#                     "CROSSOVER_FLAG": ["NPHI", "RHOB"],
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
#                 },
#                 "additional_extra_external_information": [
#                     "Gas chromatography data", "Formation pressure data", "PVT analysis",
#                     "Fluid sampling results", "NMR fluid typing logs"
#                 ],
#                 "example_question_style": [
#                     "Based on neutron-density separation and VP_VS_RATIO, what hydrocarbon type (oil vs gas) is indicated in the {FORMATION_NAME} formation?",
#                     "How do CROSSOVER_FLAG and DRHO responses differentiate gas zones from oil zones in the {FORMATION_NAME} formation?",
#                     "Which log combination best distinguishes light oil from gas in the {FORMATION_NAME} formation?",
#                     "Compare VP_VS_RATIO and neutron-density responses to classify hydrocarbon types across the {FORMATION_NAME} formation.",
#                     "What does the relationship between TGAS composition and log responses suggest about fluid types in the {FORMATION_NAME} formation?"
#                 ]
#             },
            
#             "INVASION_PROFILE_ANALYSIS": {
#                 "description": "Analyzes resistivity invasion profiles to assess hydrocarbon mobility and filtrate effects.",
#                 "minimum_input": ["RDEP", "RMED", "RXO", "DEPT", "FORMATION"],
#                 "ideal_input": [
#                     "RDEP", "RMED", "RXO", "RMIC", "SP", "PHIE_AVG", "SW_ARCHIE",
#                     "SXO", "MHI", "Lithology Attribute", "DEPT", "FORMATION"
#                 ],
#                 "derived_logs_needed": {
#                     "MHI": ["SXO", "SW_ARCHIE"],
#                     "SXO": ["RXO", "PHIE_AVG", "RW_EST_FROM_SP"],
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
#                 },
#                 "additional_extra_external_information": [
#                     "Mud filtrate properties (Rmf)", "Formation pressure data",
#                     "Image log invasion profiles", "MDT/RCI mobility measurements"
#                 ],
#                 "example_question_style": [
#                     "Where do large RXO/RDEP ratios in the {FORMATION_NAME} formation indicate deep invasion and potential hydrocarbon mobility?",
#                     "How does the invasion profile (RXO-RMED-RDEP relationship) vary across different lithologies in the {FORMATION_NAME} formation?",
#                     "Which intervals show minimal invasion (RXO ≈ RDEP) that might indicate tight zones or matched fluid resistivities in the {FORMATION_NAME} formation?",
#                     "Calculate and interpret Movable Hydrocarbon Index (MHI) for identifying mobile hydrocarbons in the {FORMATION_NAME} formation.",
#                     "Where do invasion profiles suggest water-based mud filtrate displacement of hydrocarbons in the {FORMATION_NAME} formation?"
#                 ]
#             },
            
#             "WATER_SATURATION_HYDROCARBON_CONTEXT": {
#                 "description": "Interprets water saturation in the context of hydrocarbon presence and reservoir quality.",
#                 "minimum_input": ["SW_ARCHIE", "PHIE_AVG", "RDEP", "DEPT", "FORMATION"],
#                 "ideal_input": [
#                     "SW_ARCHIE", "SW_SIMANDOUX", "BVW", "PHIE_AVG", "RDEP",
#                     "PAY_FLAG_PETROPHYSICAL", "MHI", "VSHALE_GR", "Lithology Attribute",
#                     "DEPT", "FORMATION"
#                 ],
#                 "derived_logs_needed": {
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
#                     "BVW": ["PHIE_AVG", "SW_ARCHIE"],
#                     "PAY_FLAG_PETROPHYSICAL": ["VSHALE_GR", "PHIE_AVG", "SW_ARCHIE"]
#                 },
#                 "additional_extra_external_information": [
#                     "Core capillary pressure data", "Relative permeability curves",
#                     "Formation water analysis", "SCAL irreducible saturation data"
#                 ],
#                 "example_question_style": [
#                     "Which zones in the {FORMATION_NAME} formation have SW < 0.5 indicating potential hydrocarbon saturation?",
#                     "How does BVW behavior help distinguish hydrocarbon zones from water zones in the {FORMATION_NAME} formation?",
#                     "Where do PAY_FLAG_PETROPHYSICAL criteria (low Vsh, good porosity, low Sw) identify commercial hydrocarbon zones in the {FORMATION_NAME} formation?",
#                     "Compare SW_ARCHIE and SW_SIMANDOUX to assess clay effects on saturation calculations in the {FORMATION_NAME} formation.",
#                     "What do constant BVW trends suggest about fluid contacts and transition zones in the {FORMATION_NAME} formation?"
#                 ]
#             },
            
#             "RESERVOIR_QUALITY_FOR_HYDROCARBONS": {
#                 "description": "Evaluates reservoir quality parameters specifically for hydrocarbon storage and flow capacity.",
#                 "minimum_input": ["PHIE_AVG", "PERM_TIXIER", "VSHALE_GR", "DEPT", "FORMATION"],
#                 "ideal_input": [
#                     "PHIE_AVG", "PERM_TIXIER", "PERM_WYK_EXP", "FZI", "RQI",
#                     "VSHALE_GR", "SW_ARCHIE", "BVW", "PAY_FLAG_PETROPHYSICAL",
#                     "Lithology Attribute", "DEPT", "FORMATION"
#                 ],
#                 "derived_logs_needed": {
#                     "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
#                     "FZI": ["PHIE_AVG", "PERM_TIXIER"],
#                     "RQI": ["PHIE_AVG", "PERM_TIXIER"],
#                     "PAY_FLAG_PETROPHYSICAL": ["VSHALE_GR", "PHIE_AVG", "SW_ARCHIE"]
#                 },
#                 "additional_extra_external_information": [
#                     "Core permeability data", "NMR permeability", "Flow unit analysis",
#                     "Production test data", "Pressure transient analysis"
#                 ],
#                 "example_question_style": [
#                     "Which intervals in the {FORMATION_NAME} formation combine good reservoir quality (high PHIE_AVG, high PERM_TIXIER) with hydrocarbon indicators?",
#                     "How do Flow Zone Indicator (FZI) values correlate with hydrocarbon shows in the {FORMATION_NAME} formation?",
#                     "Rank reservoir quality zones in the {FORMATION_NAME} formation based on porosity-permeability relationships and hydrocarbon saturation.",
#                     "Where do PAY_FLAG_PETROPHYSICAL criteria identify the highest quality hydrocarbon-bearing intervals in the {FORMATION_NAME} formation?",
#                     "What is the relationship between RQI values and commercial hydrocarbon potential in the {FORMATION_NAME} formation?"
#                 ]
#             },
            
#             "FLUID_CONTACT_IDENTIFICATION": {
#                 "description": "Identifies and characterizes fluid contacts including oil-water and gas-oil transitions.",
#                 "minimum_input": ["RDEP", "SW_ARCHIE", "PHIE_AVG", "DEPT", "FORMATION"],
#                 "ideal_input": [
#                     "RDEP", "RMED", "RXO", "SW_ARCHIE", "BVW", "PHIE_AVG",
#                     "SP", "GR", "NPHI", "RHOB", "CROSSOVER_FLAG",
#                     "TGAS", "Lithology Attribute", "DEPT", "FORMATION"
#                 ],
#                 "derived_logs_needed": {
#                     "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
#                     "BVW": ["PHIE_AVG", "SW_ARCHIE"],
#                     "CROSSOVER_FLAG": ["NPHI", "RHOB"]
#                 },
#                 "additional_extra_external_information": [
#                     "Pressure gradient data", "Formation tester fluid samples",
#                     "Seismic flat spots", "Production log fluid entries",
#                     "Capillary pressure transition zone modeling"
#                 ],
#                 "example_question_style": [
#                     "Where does a sharp increase in SW toward 100% indicate a water contact in the {FORMATION_NAME} formation?",
#                     "How do RDEP and BVW trends help identify the depth of fluid contacts in the {FORMATION_NAME} formation?",
#                     "Which log responses best define the oil-water transition zone in the {FORMATION_NAME} formation?",
#                     "Do CROSSOVER_FLAG patterns help distinguish gas-oil from oil-water contacts in the {FORMATION_NAME} formation?",
#                     "What is the interpreted depth and character of the main fluid contact in the {FORMATION_NAME} formation based on log evidence?"
#                 ]
#             },
#         }
#     }
# }





############ NEW ONE #################

# Updated Lithology Category Map Based on Expert Review
# Key changes based on JB's feedback:
# 1. Added lithology derived logs as minimum input for basic questions
# 2. Enhanced input requirements with spectral gamma ray logs
# 3. Added comprehensive external data recommendations
# 4. Updated question phrasings based on expert suggestions
# 5. Added NMR, image logs, and geochemical data where recommended

lithology_advanced_categories = {
    "LITHOLOGY_AND_MINERALOGY_ID": {
        "description": "Identify the main rock types present and explain how mineralogy drives their log responses within a specific formation.",
        "subcategories": {
            "MINERALOGICAL_INFLUENCES_ON_LOGS": {
                "minimum_input": ["GR", "CGR", "THOR", "URAN", "POTA", "PEF", "RHOB", "NPHI", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["GR", "CGR", "THOR", "URAN", "POTA", "RHOB", "NPHI", "DTC", "VP_VS_RATIO", "SP", "PEF", "UMAA_CALC", "M", "N", "DEPT", "Lithology Attribute", "FORMATION"],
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
                    "What is the main lithology in the {FORMATION_NAME} formation?",
                    "How do mineralogy variations (calcite, dolomite, anhydrite, chert) affect log responses in the {FORMATION_NAME} formation?",
                    "What specific mineralogical factors explain the observed gamma ray responses in both carbonates and shales within the {FORMATION_NAME} formation?",
                    "How do thorium/uranium ratios differ between clay-rich and clean lithologies in the {FORMATION_NAME} formation, and what minerals do they indicate?",
                    "Which lithologies display photoelectric factor spikes indicative of heavy-mineral layers (e.g., pyrite-bearing shales or anhydritic carbonates) in the {FORMATION_NAME} formation?",
                    "Do elevated uranium values in the {FORMATION_NAME} formation correlate with stylolitic tight streaks or with organic-rich intervals, and how can other logs help discriminate?",
                    "Where does high gamma ray occur despite low clay volume in the {FORMATION_NAME} formation, and what does the thorium-to-uranium ratio suggest about the source of radioactivity?",
                    "In the {FORMATION_NAME} formation, do intervals with anomalously high thorium (greater than 12 ppm) correlate with specific lithologies or diagenetic features?",
                    "Where does total matrix volume (limestone + dolomite + sand) plus total porosity plus clay volume fail to sum to unity in the {FORMATION_NAME} formation, suggesting unresolved mineral components like anhydrite or chert?",
                    "How do changes in photoelectric factor and density logs distinguish quartz-rich intervals from carbonate-rich intervals in the {FORMATION_NAME} formation?"
                ]
            }
        }
    },
    "BASIC_LITHOLOGY_ANALYSIS": {
        "description": "Fundamental lithology identification and analysis within a formation.",
        "subcategories": {
            "DIRECT_LITHOLOGY_LOOKUP": {
                "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "DEPT", "FORMATION"],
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
                    "What is the likely dominant lithology in the {FORMATION_NAME} formation?",
                    "What are the main carbonate lithologies (mudstone, wackestone, packstone, grainstone, boundstone, limestone, dolomite) in the {FORMATION_NAME} formation?",
                    "Identify the prevailing lithology at specific depth intervals within the {FORMATION_NAME} formation.",
                    "What rock types are present in the {FORMATION_NAME} formation?",
                    "Determine the primary lithology encountered in the {FORMATION_NAME} formation.",
                    "Which interpreted lithology in the {FORMATION_NAME} formation is associated with the highest average permeability, and does this align with geological expectations?",
                    "Are there intervals where lithology log indicates carbonate but sand volume shows significant values in the {FORMATION_NAME} formation, suggesting sandy carbonate or miscoded lithology?",
                    "Does the lithology log distribution suggest the {FORMATION_NAME} formation is lithologically homogeneous or heterolithic?",
                    "Which lithology code in the {FORMATION_NAME} formation corresponds to potential seal intervals, and is this lithology capable of providing top seal?",
                    "Where do rapid vertical alternations in lithology log occur in the {FORMATION_NAME} formation, and what does this imply for vertical flow connectivity?"
                ]
            },
            "LITHOLOGY_BOUNDARY_IDENTIFICATION": {
                "minimum_input": ["Lithology Attribute", "GR", "DEPT", "FORMATION"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "SP", "RDEP", "DEPT", "FORMATION"],
                "additional_extra_external_information": [
                    "Image logs", 
                    "Core photographs", 
                    "Core description",
                    "Stratigraphic framework"
                ],
                "example_question_style": [
                    "Is the {FORMATION_NAME} formation's lithology continuous, or are there variations that indicate the presence of more than one lithology?",
                    "Identify any major lithological boundaries observed within the {FORMATION_NAME} formation.",
                    "Describe the variation in rock types across the {FORMATION_NAME} formation.",
                    "Are there clay-rich or marl intervals in the {FORMATION_NAME} formation, and how do they differ from the main lithology?",
                    "Where does the spontaneous potential baseline shift in the {FORMATION_NAME} formation, and do these shifts correlate with changes in lithology log or formation water salinity?",
                    "Are lithology boundaries in the {FORMATION_NAME} formation associated with borehole instability (poor borehole conditions or caliper enlargement), suggesting mechanically weak contacts?",
                    "Do resistivity curve separations (shallow-medium-deep resistivity) change character abruptly at lithology boundaries in the {FORMATION_NAME} formation, indicating permeability contrasts?",
                    "Where do gamma-ray-derived clay volume and neutron-density-derived clay volume diverge significantly at lithology contacts in the {FORMATION_NAME} formation, and what does this suggest about the boundary character?",
                    "In the {FORMATION_NAME} formation, are carbonate-siliciclastic contacts (limestone volume/dolomite volume to sand volume transitions) sharp or gradational, and what depositional interpretation does this support?"
                ]
            }
        }
    },
    "LITHOLOGY_QUANTIFICATION": {
        "description": "Quantitative analysis of lithology distribution and thickness within a formation.",
        "subcategories": {
            "LITHOLOGY_THICKNESS": {
                "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION"],
                "additional_extra_external_information": [
                    "Lithology derived logs",
                    "Core description",
                    "Stratigraphic tops"
                ],
                "example_question_style": [
                    "Estimate the total net thickness of distinct lithological units within the {FORMATION_NAME} formation.",
                    "Calculate the net thickness of sandstone layers in the {FORMATION_NAME} formation.",
                    "What is the net thickness of shale layers present in the {FORMATION_NAME} formation?",
                    "What is the maximum continuous thickness of reservoir-quality rock in the {FORMATION_NAME} formation without intervening baffles (sealing intervals or tight rock)?",
                    "How does the aggregate thickness of reservoir rock compare to tight rock in the {FORMATION_NAME} formation?",
                    "Are shale interbeds in the {FORMATION_NAME} formation thick enough (greater than 2-3 feet) to act as flow barriers, or thin enough to be ineffective baffles?"
                ]
            },
            "LITHOLOGY_PROPORTION": {
                "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION"],
                "additional_extra_external_information": [
                    "Lithology derived logs",
                    "Core description"
                ],
                "example_question_style": [
                    "List each lithology present in the {FORMATION_NAME} formation, and their relative percent abundance.",
                    "Calculate the proportional distribution of rock types in the {FORMATION_NAME} formation.",
                    "What is the relative abundance of different lithologies in the {FORMATION_NAME} formation?",
                    "What is the ratio of limestone volume to dolomite volume in the {FORMATION_NAME} formation, and does this vary systematically with depth suggesting dolomitization gradients?",
                    "How does the proportion of sand volume change from base to top of the {FORMATION_NAME} formation—does it suggest progradation or retrogradation?",
                    "What fraction of the {FORMATION_NAME} formation has both reservoir-quality and water saturation below 50%, representing actual pay versus total reservoir?",
                    "In the {FORMATION_NAME} formation, is there more tight rock interbedded within the reservoir section or concentrated at specific stratigraphic positions?"
                ]
            }
        }
    },
    "LOG_LITHOLOGY_INTEGRATION": {
        "description": "Integration of log responses with lithology for petrophysical analysis of a formation.",
        "subcategories": {
            "LOG_SIGNATURE_LITHOLOGY": {
                "minimum_input": ["GR", "CGR", "PEF", "RHOB", "NPHI", "DTC", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["GR", "SGR", "CGR", "SP", "PEF", "DTC", "TGAS", "NPHI", "RDEP", "DTS", "RHOB", "DRHO", "CALI", "BS", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "ECS-type or Geochemical logs",
                    "VSH derived logs",
                    "UMAA derived logs",
                    "M and N derived logs",
                    "Cuttings description",
                    "Core lithological description"
                ],
                "example_question_style": [
                    "How do key log responses vary between the different lithologies identified in the {FORMATION_NAME} formation using crossplot spaces?",
                    "Describe the characteristic gamma ray response for each major rock type in the {FORMATION_NAME} formation.",
                    "What are the characteristic log signatures for the primary rock types present in the {FORMATION_NAME} formation?",
                    "How does the neutron-density separation behave across the main lithologies within the {FORMATION_NAME} formation?",
                    "Do reservoir rock intervals in the {FORMATION_NAME} formation show consistent photoelectric factor values, or is there mineralogical variability within the reservoir facies?",
                    "What is the characteristic neutron-density separation for water-bearing versus hydrocarbon-bearing intervals of the same lithology in the {FORMATION_NAME} formation?",
                    "Does the compressional sonic log distinguish between reservoir rock and tight rock in the {FORMATION_NAME} formation, or are acoustic properties similar?",
                    "In the {FORMATION_NAME} formation, do high-reservoir quality index intervals have a distinctive log signature (gamma ray, bulk density, neutron porosity combination) that could be used for prediction in uncored wells?"
                ]
            },
            "LITHOLOGY_SEQUENCE_TREND": {
                "minimum_input": ["GR", "SP", "RDEP", "RHOB", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["GR", "SP", "RDEP", "RHOB", "NPHI", "DEPT", "Lithology Attribute", "FORMATION"],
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
                    "Describe the lithological sequence from top to bottom observed within the {FORMATION_NAME} formation and identify any apparent depositional trends.",
                    "Does the {FORMATION_NAME} formation show fining-upward or coarsening-upward sequences internally?",
                    "What depositional patterns are evident from the lithological succession in the {FORMATION_NAME} formation?",
                    "Does the gamma ray profile in the {FORMATION_NAME} formation show serrated, blocky, or smooth character, and what depositional environment does this suggest?",
                    "Are there flooding surfaces identifiable from gamma ray maxima (highest clay volume) within the {FORMATION_NAME} formation, and how do they subdivide the interval?",
                    "Does the vertical succession of rock types in the {FORMATION_NAME} formation suggest a systematic facies progression or random interbedding?",
                    "How does the limestone volume/dolomite volume ratio evolve through the {FORMATION_NAME} formation—is there evidence of cycle-top dolomitization or deeper burial dolomitization?"
                ]
            }
        }
    },
    "CARBONATE_CLASSIFICATION_AND_IDENTIFICATION": {
        "description": "Classify and characterise carbonate rock types (limestone, dolomite, chalk, etc.) and their textures within a specific formation.",
        "subcategories": {
            "CARBONATE_LITHOLOGY_IDENTIFICATION": {
                "minimum_input": ["RHOB", "NPHI", "PEF", "GR", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["RHOB", "NPHI", "DTC", "VP_VS_RATIO", "GR", "SP", "PEF", "UMAA_CALC", "PHIT_AVG", "RDEP", "RMED", "RXO", "DEPT", "Lithology Attribute", "FORMATION"],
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
                    "What are the main carbonate lithologies (limestone, dolomite, chalk) in the {FORMATION_NAME} formation?",
                    "Differentiate dolomite from limestone lithologies using density-neutron separation and photoelectric factor values in the {FORMATION_NAME} formation.",
                    "Which depths exhibit chalky versus vuggy carbonate textures, and how are these expressed on sonic and neutron logs in the {FORMATION_NAME} formation?",
                    "Identify zones of dolomitisation and explain their effect on density, neutron and photoelectric factor compared with adjacent undolomitised carbonates in the {FORMATION_NAME} formation.",
                    "Based on photoelectric factor and matrix density relationships, are there intervals of nearly pure limestone (limestone volume above 90%) or pure dolomite (dolomite volume above 90%) in the {FORMATION_NAME} formation, or is it consistently mixed?",
                    "Where does photoelectric factor exceed 5.5 barns per electron in the {FORMATION_NAME} formation, suggesting anhydrite cement or nodules, and do these intervals correspond to low total porosity and low permeability?",
                    "In the {FORMATION_NAME} formation, do dolomite-rich intervals (high dolomite volume) systematically have higher permeability than limestone-rich intervals (high limestone volume) for equivalent total porosity?",
                    "Where does the neutron-density relationship indicate dolomite with intercrystalline porosity versus dolomite with vuggy/moldic porosity in the {FORMATION_NAME} formation?"
                ]
            }
        }
    },
    "LITHOLOGY_PETROPHYSICS_INTERACTIONS": {
        "description": "Quantify how lithology governs porosity, permeability and resistivity behaviour within a specific formation.",
        "subcategories": {
            "POROSITY_PERMEABILITY_LITHOLOGY_LINK": {
                "minimum_input": ["GR", "RHOB", "NPHI", "RDEP", "PHIT", "PHIE", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["GR", "RHOB", "NPHI", "DTC", "VP_VS_RATIO", "RDEP", "RXO", "RMED", "SP", "PHIE_AVG", "VSHALE_GR", "CALI", "NMR_LOGS", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "Core poro-perm data", 
                    "NMR porosity and T2", 
                    "Pressure-transient tests", 
                    "Image-log fracture density", 
                    "SCAL data",
                    "Cuttings description",
                    "Core description",
                    "Routine core analysis (RCAL)"
                ],
                "example_question_style": [
                    "How does lithology impact porosity and permeability in the {FORMATION_NAME} formation?",
                    "Compare total versus effective porosity across different lithologies (sandstone, siltstone, shale) in the {FORMATION_NAME} formation.",
                    "Within sandstone lithology, where is the resistivity invasion separation greatest, indicating the best permeability in the {FORMATION_NAME} formation?",
                    "How does increasing shale content within mixed lithologies influence estimated permeability proxies in the {FORMATION_NAME} formation?",
                    "Are specific facies/lithologies controlling reservoir quality in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, which has stronger control on permeability—lithology (limestone volume vs dolomite volume vs sand volume) or porosity (total porosity)?",
                    "Do tight rock intervals in the {FORMATION_NAME} formation have low permeability due to low total porosity, high clay volume, or unfavorable pore geometry (low flow zone indicator at given total porosity)?",
                    "Where does high total porosity (above 15%) occur with low permeability (below 1 mD) in the {FORMATION_NAME} formation, and what does the associated lithology/mineralogy suggest about pore throat restrictions?",
                    "In the {FORMATION_NAME} formation, do intervals with secondary porosity indicators (total porosity exceeds sonic porosity) have higher or lower permeability than primary porosity intervals?",
                    "How does the porosity-permeability relationship differ between limestone volume-dominated and dolomite volume-dominated intervals in the {FORMATION_NAME} formation?"
                ]
            },
            "CLAY_CONTENT_ELECTRICAL_PROPERTIES": {
                "minimum_input": ["GR", "CGR", "THOR", "URAN", "POTA", "RDEP", "RHOB", "NPHI", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["GR", "SP", "RDEP", "RSHA", "RXO", "RMED", "RHOB", "NPHI", "VSHALE_GR", "CGR", "THOR", "URAN", "POTA", "PEF", "TRIAXIAL_RESISTIVITY", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "XRD clay typing", 
                    "CEC measurements", 
                    "Qv data", 
                    "Thin-section clay texture", 
                    "Dielectric logs",
                    "Image logs",
                    "Core data",
                    "Depositional setting knowledge"
                ],
                "example_question_style": [
                    "Are there clay-rich or marl intervals, and how do they affect electrical properties in the {FORMATION_NAME} formation?",
                    "Within clay-rich shale lithology, how does clay volume impact shallow versus deep resistivity in the {FORMATION_NAME} formation?",
                    "Using spectral gamma ray data, infer clay mineral variations within shale lithologies and discuss their effect on density-neutron crossover in the {FORMATION_NAME} formation.",
                    "Identify sandstone intervals where neighbouring shale lithology lowers resistivity below hydrocarbon cut-off despite good porosity in the {FORMATION_NAME} formation.",
                    "Where does gamma-ray-derived clay volume significantly exceed neutron-density-derived clay volume in the {FORMATION_NAME} formation, suggesting dispersed clay (affecting both logs) rather than laminated shale (mainly affecting gamma ray)?",
                    "In clay-rich intervals (clay volume above 30%) of the {FORMATION_NAME} formation, does deep resistivity decrease proportionally with increasing clay volume, or is the relationship non-linear?",
                    "What does the spontaneous potential deflection magnitude in clean sands versus clay-rich sands indicate about clay effects on membrane potential in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, do intervals with high thorium and low uranium (suggesting illite-dominated clay) have different resistivity character than low thorium intervals?",
                    "Where does shallow resistivity/deep resistivity ratio approach unity in clay-rich intervals of the {FORMATION_NAME} formation, and does this indicate suppressed invasion due to low permeability or matched salinities?"
                ]
            }
        }
    },
    "FACIES_RESERVOIR_QUALITY_AND_STRATIGRAPHY": {
        "description": "Relate depositional facies and stratigraphic stacking to reservoir quality within a specific formation, always referencing the controlling lithologies.",
        "subcategories": {
            "FACIES_CONTROL_ON_RESERVOIR_QUALITY": {
                "minimum_input": ["GR", "RHOB", "NPHI", "RDEP", "PHIE_AVG", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["GR", "CGR", "K_TH_RATIO", "RHOB", "NPHI", "RDEP", "PHIE_AVG", "VSHALE_GR", "DTC", "PEF", "SP", "NMR_LOGS", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "Core-defined facies", 
                    "Sedimentological logs", 
                    "Biostratigraphy", 
                    "Seismic facies", 
                    "Image logs",
                    "Cuttings description",
                    "Core data RCAL",
                    "SCAL data",
                    "XRD (clay analysis)",
                    "Geochemical logs"
                ],
                "example_question_style": [
                    "Are specific facies/lithologies controlling reservoir quality in the {FORMATION_NAME} formation?",
                    "Which lithofacies (sandstone versus siltstone) offer the best combination of high effective porosity and high resistivity in the {FORMATION_NAME} formation?",
                    "How does rising clay content within the sandstone lithofacies degrade its reservoir quality proxies in the {FORMATION_NAME} formation?",
                    "Rank the identified lithofacies (e.g., clean sandstone, argillaceous sandstone, shale) from best to poorest reservoir quality using log evidence in the {FORMATION_NAME} formation.",
                    "Which rock type in the {FORMATION_NAME} formation contributes most to total flow capacity , even if it's not the volumetrically dominant rock type?",
                    "Do the best flow zone indicator values in the {FORMATION_NAME} formation occur in a specific lithology or at specific stratigraphic positions (e.g., cycle tops, transgressive bases)?",
                    "In the {FORMATION_NAME} formation, does the facies with highest total porosity also have the lowest water saturation, or are porosity and hydrocarbon saturation decoupled?",
                    "Where does movable hydrocarbon index indicate mobile hydrocarbons in the {FORMATION_NAME} formation, and is this restricted to specific facies or widespread?"
                ]
            },
            "LITHOLOGY_SEQUENCE_TREND": {
                "minimum_input": ["GR", "SP", "RDEP", "RHOB", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["GR", "CGR", "K_TH_RATIO", "RHOB", "NPHI", "DTC", "VP_VS_RATIO", "SP", "RDEP", "PEF", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "Core sequence framework", 
                    "Biostratigraphy", 
                    "Chemostratigraphy", 
                    "Seismic sequences", 
                    "Image/dipmeter logs",
                    "Core lithological description"
                ],
                "example_question_style": [
                    "Describe vertical fining-upward or coarsening-upward trends in sandstone versus shale lithologies in the {FORMATION_NAME} formation.",
                    "Identify flooding or sequence-boundary surfaces marked by abrupt gamma ray shifts between contrasting lithologies within the {FORMATION_NAME} formation.",
                    "How do stacking patterns of sandstone and shale lithologies reflect changes in depositional energy in the {FORMATION_NAME} formation?"
                ]
            },
            "LITHOLOGY_FAULTS_RESERVOIR_QUALITY": {
                "minimum_input": ["CALI", "GR", "RHOB", "RDEP", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["CALI", "DCAL", "GR", "RHOB", "NPHI", "DTC", "DTS", "VP_VS_RATIO", "RDEP", "DRHO", "DTE", "PEF", "URAN", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "3-D seismic faults", 
                    "Fault-seal analysis", 
                    "Core fault rocks", 
                    "Image logs", 
                    "Stoneley data",
                    "Extended well tests",
                    "Production data",
                    "Core data",
                    "XRD analysis"
                ],
                "example_question_style": [
                    "In sandstone lithology, where do caliper enlargements and sonic slowdowns indicate fracturing or faulting in the {FORMATION_NAME} formation?",
                    "Compare porosity and resistivity of each lithology (shale and sandstone separately) inside versus outside inferred fault zones in the {FORMATION_NAME} formation.",
                    "How abruptly do log responses and lithology change across suspected fault breaks, and what does this mean for reservoir continuity in the {FORMATION_NAME} formation?",
                    "Where does caliper show localized enlargement in otherwise competent reservoir rock in the {FORMATION_NAME} formation, potentially indicating natural fractures or fault damage zones?",
                    "Do intervals with anomalously high permeability (outliers above the main poro-perm trend) in the {FORMATION_NAME} formation correlate with evidence of fracturing (caliper anomalies, compressional sonic slowdown)?",
                    "Where does density correction show erratic values in competent carbonate of the {FORMATION_NAME} formation, potentially indicating vugs or fractures affecting pad contact?",
                    "In the {FORMATION_NAME} formation, are there intervals where compressional sonic is significantly slower than predicted from bulk density and lithology, suggesting fracture-related porosity?",
                    "Does Poisson's ratio show anomalously low values (below 0.2) in specific intervals of the {FORMATION_NAME} formation, potentially indicating fractured or mechanically altered rock?"
                ]
            }
        }
    }
}

###############################################################################################################################################

lithology_basic_categories = {
    "BASIC_LITHOLOGY_ANALYSIS": {
        "description": "Fundamental lithology identification and analysis within a formation.",
        "subcategories": {
            "DIRECT_LITHOLOGY_LOOKUP": {
                "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "DEPT", "FORMATION"],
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
                    "What is the likely dominant lithology in the {FORMATION_NAME} formation?",
                    "What are the main carbonate lithologies (mudstone, wackestone, packstone, grainstone, boundstone, limestone, dolomite) in the {FORMATION_NAME} formation?",
                    "Identify the prevailing lithology at specific depth intervals within the {FORMATION_NAME} formation.",
                    "What rock types are present in the {FORMATION_NAME} formation?",
                    "Determine the primary lithology encountered in the {FORMATION_NAME} formation.",
                    "Which interpreted lithology in the {FORMATION_NAME} formation is associated with the highest average permeability, and does this align with geological expectations?",
                    "Are there intervals where lithology log indicates carbonate but sand volume shows significant values in the {FORMATION_NAME} formation, suggesting sandy carbonate or miscoded lithology?",
                    "Does the lithology log distribution suggest the {FORMATION_NAME} formation is lithologically homogeneous or heterolithic?",
                    "Which lithology code in the {FORMATION_NAME} formation corresponds to potential seal intervals, and is this lithology capable of providing top seal?",
                    "Where do rapid vertical alternations in lithology log occur in the {FORMATION_NAME} formation, and what does this imply for vertical flow connectivity?"
                ]
            },
            "LITHOLOGY_BOUNDARY_IDENTIFICATION": {
                "minimum_input": ["Lithology Attribute", "GR", "DEPT", "FORMATION"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "PEF", "SP", "RDEP", "DEPT", "FORMATION"],
                "additional_extra_external_information": [
                    "Image logs", 
                    "Core photographs", 
                    "Core description"
                ],
                "example_question_style": [
                    "Is the {FORMATION_NAME} formation's lithology continuous, or are there variations that indicate the presence of more than one lithology?",
                    "Identify any major lithological boundaries observed within the {FORMATION_NAME} formation.",
                    "Describe the variation in rock types across the {FORMATION_NAME} formation.",
                    "Are there clay-rich or marl intervals in the {FORMATION_NAME} formation, and how do they differ from the main lithology?",
                    "Where does the spontaneous potential baseline shift in the {FORMATION_NAME} formation, and do these shifts correlate with changes in lithology log or formation water salinity?",
                    "Are lithology boundaries in the {FORMATION_NAME} formation associated with borehole instability (poor borehole conditions or caliper enlargement), suggesting mechanically weak contacts?",
                    "Do resistivity curve separations (shallow-medium-deep resistivity) change character abruptly at lithology boundaries in the {FORMATION_NAME} formation, indicating permeability contrasts?",
                    "Where do gamma-ray-derived clay volume and neutron-density-derived clay volume diverge significantly at lithology contacts in the {FORMATION_NAME} formation, and what does this suggest about the boundary character?",
                    "In the {FORMATION_NAME} formation, are carbonate-siliciclastic contacts (limestone volume/dolomite volume to sand volume transitions) sharp or gradational, and what depositional interpretation does this support?"
                ]
            }
        }
    },
    "LITHOLOGY_QUANTIFICATION": {
        "description": "Quantitative analysis of lithology distribution and thickness within a formation.",
        "subcategories": {
            "LITHOLOGY_THICKNESS": {
                "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION"],
                "additional_extra_external_information": [
                    "Lithology derived logs"
                ],
                "example_question_style": [
                    "Estimate the total net thickness of distinct lithological units within the {FORMATION_NAME} formation.",
                    "Calculate the net thickness of sandstone layers in the {FORMATION_NAME} formation.",
                    "What is the net thickness of shale layers present in the {FORMATION_NAME} formation?",
                    "What is the maximum continuous thickness of reservoir-quality rock in the {FORMATION_NAME} formation without intervening baffles (sealing intervals or tight rock)?",
                    "How does the aggregate thickness of reservoir rock compare to tight rock in the {FORMATION_NAME} formation?",
                    "Are shale interbeds in the {FORMATION_NAME} formation thick enough (greater than 2-3 feet) to act as flow barriers, or thin enough to be ineffective baffles?"
                ]
            },
            "LITHOLOGY_PROPORTION": {
                "minimum_input": ["Lithology Attribute", "DEPT", "FORMATION"],
                "ideal_input": ["Lithology Attribute", "GR", "RHOB", "NPHI", "DEPT", "FORMATION"],
                "additional_extra_external_information": [
                    "Lithology derived logs"
                ],
                "example_question_style": [
                    "List each lithology present in the {FORMATION_NAME} formation, and their relative percent abundance.",
                    "Calculate the proportional distribution of rock types in the {FORMATION_NAME} formation.",
                    "What is the relative abundance of different lithologies in the {FORMATION_NAME} formation?",
                    "What is the ratio of limestone volume to dolomite volume in the {FORMATION_NAME} formation, and does this vary systematically with depth suggesting dolomitization gradients?",
                    "How does the proportion of sand volume change from base to top of the {FORMATION_NAME} formation—does it suggest progradation or retrogradation?",
                    "What fraction of the {FORMATION_NAME} formation has both reservoir-quality and water saturation below 50%, representing actual pay versus total reservoir?",
                    "In the {FORMATION_NAME} formation, is there more tight rock interbedded within the reservoir section or concentrated at specific stratigraphic positions?"
                ]
            }
        }
    },
    "LOG_LITHOLOGY_INTEGRATION": {
        "description": "Integration of log responses with lithology for petrophysical analysis of a formation.",
        "subcategories": {
            "LOG_SIGNATURE_LITHOLOGY": {
                "minimum_input": ["GR", "SGR", "CGR", "PEF", "RHOB", "NPHI", "DTC", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["GR", "SGR", "CGR", "SP", "ROP", "PEF", "DTC", "TGAS", "NPHI", "RDEP", "DTS", "RHOB", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "ECS-type or Geochemical logs",
                    "VSH derived logs",
                    "UMAA derived logs", 
                    "M and N derived logs"
                ],
                "example_question_style": [
                    "How do key log responses vary between the different lithologies identified in the {FORMATION_NAME} formation?",
                    "Describe the characteristic gamma ray response for each major rock type in the {FORMATION_NAME} formation.",
                    "What are the characteristic log signatures for the primary rock types present in the {FORMATION_NAME} formation?",
                    "How does the neutron-density separation behave across the main lithologies within the {FORMATION_NAME} formation?",
                    "How well do logs distinguish lithofacies in the {FORMATION_NAME} formation?",
                    "Do reservoir rock intervals in the {FORMATION_NAME} formation show consistent photoelectric factor values, or is there mineralogical variability within the reservoir facies?",
                    "What is the characteristic neutron-density separation for water-bearing versus hydrocarbon-bearing intervals of the same lithology in the {FORMATION_NAME} formation?",
                    "Does the compressional sonic log distinguish between reservoir rock and tight rock in the {FORMATION_NAME} formation, or are acoustic properties similar?",
                    "In the {FORMATION_NAME} formation, do high-reservoir quality index intervals have a distinctive log signature (gamma ray, bulk density, neutron porosity combination) that could be used for prediction in uncored wells?"
                ]
            },
            "LITHOLOGY_SEQUENCE_TREND": {
                "minimum_input": ["GR", "SP", "RDEP", "RHOB", "DEPT", "Lithology Attribute", "FORMATION"],
                "ideal_input": ["GR", "SP", "RDEP", "RHOB", "NPHI", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "PHI derived logs",
                    "VSH derived logs",
                    "Stratigraphy data",
                    "Seismic data", 
                    "Core data"
                ],
                "example_question_style": [
                    "Describe the lithological sequence from top to bottom observed within the {FORMATION_NAME} formation and identify any apparent depositional trends.",
                    "Does the {FORMATION_NAME} formation show fining-upward or coarsening-upward sequences internally?",
                    "What depositional patterns are evident from the lithological succession in the {FORMATION_NAME} formation?",
                    "Does the gamma ray profile in the {FORMATION_NAME} formation show serrated, blocky, or smooth character, and what depositional environment does this suggest?",
                    "Are there flooding surfaces identifiable from gamma ray maxima (highest clay volume) within the {FORMATION_NAME} formation, and how do they subdivide the interval?",
                    "Does the vertical succession of rock types in the {FORMATION_NAME} formation suggest a systematic facies progression or random interbedding?",
                    "How does the limestone volume/dolomite volume ratio evolve through the {FORMATION_NAME} formation—is there evidence of cycle-top dolomitization or deeper burial dolomitization?"
                ]
            }
        }
    }
}
#**********************************************************************************************************************************************************
numerical_statistical_categories = {
    "NUMERICAL_AND_STATISTICAL_ANALYSIS": {
        "description": "Covers direct-value look-ups, summary statistics, trend and deviation detection, cross-plot correlations, simple equation-based calculations, and thorough log-quality control. Questions are short and largely non-interpretive, focusing on numerical aspects within a specific formation.",
        "subcategories": {
            "NOTABLE_DEVIATIONS": {
                "description": "Flags spikes or data points that exceed chosen thresholds within the {FORMATION_NAME} formation, with enhanced trend detection capabilities.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "User-defined moving average windows",
                    "Multiple log curves for contextual analysis"
                ],
                "example_question_style": [
                    "Create a flag to highlight zones where log curve exceeds threshold values potentially indicating anomalous mineral concentrations in the {FORMATION_NAME} formation.",
                    "Identify log curve deviations from user-defined moving average to detect logging artifacts, cycle skipping, or geological trends in the {FORMATION_NAME} formation.",
                    "Generate smoothed versions of log curve using moving averages for log editing and trend analysis in the {FORMATION_NAME} formation.",
                    "Where does bulk density fall below the fluid density (1.0 g/cc (water density)) in the {FORMATION_NAME} formation, indicating certain measurement failure requiring exclusion?",
                    "Are density correction excursions (above 0.1 g/cc) in the {FORMATION_NAME} formation randomly distributed or concentrated in specific lithologies, suggesting lithology-specific borehole problems?",
                    "Where do resistivity curves (deep resistivity, medium resistivity, shallow resistivity) show physically impossible relationships (e.g., negative values, medium resistivity exceeds shallow resistivity and medium resistivity exceeds deep resistivity simultaneously) in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, do neutron porosity spikes (above 45%) correlate with high gamma ray (shale) or occur in clean formations suggesting gas or tool issues?"
                ]
            },
            "TREND_ANALYSIS": {
                "description": "Examines relationships between logs in crossplot space and depth trends within the {FORMATION_NAME} formation.",
                "minimum_input": ["<Log_A>", "<Log_B>", "DEPT", "FORMATION"],
                "ideal_input": ["<Log_A>", "<Log_B>", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "Multiple log combinations for crossplot analysis"
                ],
                "example_question_style": [
                    "Estimate linear and non-linear slopes between log curves in crossplot space for the {FORMATION_NAME} formation.",
                    "Analyze depth trends in log curve through the {FORMATION_NAME} formation with visual trend confirmation.",
                    "Calculate crossplot relationships between key petrophysical logs within the {FORMATION_NAME} formation.",
                    "Does total porosity show a compaction trend (decreasing with depth) in the {FORMATION_NAME} formation, or are there porosity reversals suggesting secondary porosity or overpressure?",
                    "Is there a systematic change in apparent salinity (apparent formation water salinity) with depth in the {FORMATION_NAME} formation, suggesting a salinity gradient or hydrodynamic flow?",
                    "Does the water saturation profile in the {FORMATION_NAME} formation show a classic transition zone (increasing water saturation downward toward contact) or an abrupt change?",
                    "How does the reservoir quality index trend correlate with depositional cycles (gamma ray patterns) in the {FORMATION_NAME} formation—is best rock quality at cycle tops or bases?",
                    "In the {FORMATION_NAME} formation, does flow zone indicator improve or degrade with depth, and what does this suggest about diagenetic overprinting?"
                ]
            },
            "CROSS_PLOT_CORRELATION": {
                "description": "Quantifies correlation or regression between two curves within the {FORMATION_NAME} formation.",
                "minimum_input": ["<Log_A>", "<Log_B>", "DEPT", "FORMATION"],    
                "ideal_input": ["<Log_A>", "<Log_B>", "DEPT", "FORMATION"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "What is the Pearson correlation between the two log curves in the {FORMATION_NAME} formation?",
                    "Compute the slope of the log curve best-fit line for the {FORMATION_NAME} formation.",
                    "Within the {FORMATION_NAME} formation, how does effective porosity inferred from density compare qualitatively with that from neutron and sonic logs?",
                    "Are intervals where high porosity coincides with high resistivity consistently associated with better reservoir quality in the {FORMATION_NAME} formation?",
                    "Where do porosity and water saturation logs show the expected inverse relationship, and where do they not, within the {FORMATION_NAME} formation?",
                    "How does clay volume relate to effective porosity in the {FORMATION_NAME} formation based on the available logs?",
                    "Are there depth intervals where changes in one log are not accompanied by the expected response in related logs within the {FORMATION_NAME} formation?"
                ]
            },
            "NUMERICAL_COMPARISON": {    
                "description": "Compares numerical properties between user-defined intervals or groups with enhanced flexibility for restrictions based on multiple logs.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "User-defined depth windows",
                    "Multiple log curves for conditional analysis"
                ],
                "example_question_style": [
                    "Compare mean log curve between user-defined depth windows of the {FORMATION_NAME} formation.",
                    "By how much does average log curve differ between different lithologies in the {FORMATION_NAME} formation?",
                    "Calculate means with additional restrictions based on other log values within the {FORMATION_NAME} formation.",
                    "How do total porosity values in reservoir rock intervals compare to tight rock intervals in the {FORMATION_NAME} formation—is the difference primarily porosity or pore geometry?",
                    "Does the {FORMATION_NAME} formation show higher average permeability in dolomite-rich (dolomite volume above 50%) or limestone-rich (limestone volume above 50%) intervals?",
                    "How does bulk volume water differ between the transition zone (water saturation between 30% and 70%) and the hydrocarbon leg (water saturation below 30%) in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, do intervals with poor borehole conditions show systematically different total porosity or water saturation than adjacent good-hole intervals of the same lithology?",
                    "How does the gamma-ray-derived clay volume method compare to the neutron-density-derived clay volume method in clean carbonate versus clay-rich intervals of the {FORMATION_NAME} formation?"
                ]
            },
            # Remove the below for training data gen, required for evaluation
            "CALCULATED_PARAMETERS": {
                "description": "Requests explicit computation of derived logs or simple transforms within the {FORMATION_NAME} formation, with enhanced calibration requirements.",
                "minimum_input": ["DEPT", "RHOB", "DTC", "FORMATION"],    
                "ideal_input": ["DEPT", "RHOB", "DTC", "DTS", "GR", "FORMATION"],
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
                    "Compute Acoustic Impedance using density and sonic logs at specific depth within the {FORMATION_NAME} formation.",
                    "What is Vp/Vs ratio at depth in the {FORMATION_NAME} formation?",
                    "Calculate shale volume using formation-specific parameters at depth in the {FORMATION_NAME} formation, with calibration against alternative methods and core/cuttings data."
                ]
            },
            "RANGE_MIN_MAX": {
                "description": "Gives minimum and maximum values for a curve in the {FORMATION_NAME} formation, with conditional range analysis.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "Additional log curves for conditional range analysis"
                ],
                "example_question_style": [
                    "What are the minimum and maximum log curve values in the {FORMATION_NAME} formation?",    
                    "State min–max log curve for the {FORMATION_NAME} formation.",
                    "Report min-max range of log curve considering restrictions from other log values in the {FORMATION_NAME} formation."
                ]
            },
            "STATISTICAL_ANALYSIS": {
                "description": "Supplies mean, st-dev, variance or other basic stats for one log within the {FORMATION_NAME} formation, with enhanced conditional analysis capabilities.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "Multiple log curves for conditional analysis"
                ],
                "example_question_style": [
                    "Report the mean and standard deviation of the log curve for the {FORMATION_NAME} formation.",
                    "What is the variance of the log curve in the {FORMATION_NAME} formation?",
                    "Report the mean, variance, and standard deviation of log curve considering values where another log curve meets specific criteria in the {FORMATION_NAME} formation.",
                    "Calculate statistical parameters of log curve restricted to specific lithology types in the {FORMATION_NAME} formation."
                ]
            },
            "DIRECT_VALUE_LOOKUP": {
                "description": "Returns a single log value at a requested depth within the {FORMATION_NAME} formation.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"], 
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "What is the log curve value at specific depth in the {FORMATION_NAME} formation?",    
                    "Give the log curve reading at specified depth within the {FORMATION_NAME} formation."    
                ]
            },
        }
    },
    "LOG_QUALITY_CONTROL": {    
        "description": "Offers comprehensive QC checks for borehole condition and log integrity within the {FORMATION_NAME} formation, with enhanced flag-based outputs and validation requirements.",
        "subcategories": { 
            "DEPTH_ALIGNMENT_CHECK": {
                "description": "Finds depth shifts between curves with enhanced feature comparison capabilities within the {FORMATION_NAME} formation.",
                "minimum_input": ["DEPT", "<Any_Log_Curve_1>", "<Any_Log_Curve_2>", "FORMATION"],
                "ideal_input": ["DEPT", "<Any_Log_Curve_1>", "<Any_Log_Curve_2>", "CALI", "FORMATION"],
                "additional_extra_external_information": [
                    "All derived logs apply",
                    "Multiple benchmark logs for feature comparison"
                ],
                "example_question_style": [
                    "Compare features between log curves and benchmark logs at specific depth in the {FORMATION_NAME} formation to assess alignment quality.",
                    "If one log shows a feature pattern and benchmark logs show similar patterns at different depths within the {FORMATION_NAME} formation, what are the apparent depth shifts?",
                    "Where do key features on different logs appear at slightly different depths, suggesting possible depth misalignment in the {FORMATION_NAME} formation?",
                    "Do sharp lithologic markers seen on gamma-ray coincide with equivalent features on porosity and resistivity logs in the {FORMATION_NAME} formation?",
                    "Are there intervals where density and neutron logs mark lithologic breaks at different depths, indicating potential depth mismatch in the {FORMATION_NAME} formation?",
                    "Which zones show the most consistent alignment of log signatures across tool suites within the {FORMATION_NAME} formation?",
                    "Do tool-change depths or logging runs coincide with subtle shifts in depth alignment between logs in the {FORMATION_NAME} formation?"
                ]
            },
            "DATA_GAP_AND_NULL_DETECTION": {
                "description": "Lists missing or constant data sections with enhanced flag-based reporting within the {FORMATION_NAME} formation.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "What percentage of log curve data is missing in the {FORMATION_NAME} formation?",
                    "Create a flag curve to identify intervals where log curve is constant for sections longer than specified length in the {FORMATION_NAME} formation.",
                    "Which intervals in the {FORMATION_NAME} formation are missing key log curves, and how might this limit interpretation there?",
                    "Are there depth ranges where one or more logs carry constant or obviously invalid values in the {FORMATION_NAME} formation?",
                    "How extensive are the gaps in the porosity logs compared with the resistivity logs within the {FORMATION_NAME} formation?",
                    "Do data gaps coincide with zones of poor borehole conditions suggested by caliper or quality indicators in the {FORMATION_NAME} formation?",
                    "Which critical reservoir intervals lack reliable log coverage in the {FORMATION_NAME} formation?"
                ]
            },
            "SPIKE_AND_OUTLIER_FLAGGING": {    
                "description": "Identifies single-point spikes or statistical outliers with flag-based outputs for QC within the {FORMATION_NAME} formation.",
                "minimum_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "ideal_input": ["<Any_Log_Curve>", "DEPT", "FORMATION"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "Create a flag curve to highlight log curve spikes in the {FORMATION_NAME} formation.",
                    "Generate flag-based identification of log curve values more than 3 standard deviations from mean in the {FORMATION_NAME} formation.",
                    "Where do isolated spikes in resistivity or porosity logs likely reflect tool noise rather than real geological changes in the {FORMATION_NAME} formation?",
                    "Are log spikes concentrated near known operation-related depth intervals, such as bit trips or tool changes, within the {FORMATION_NAME} formation?",
                    "Which logs show the greatest number of anomalous single-point excursions in the {FORMATION_NAME} formation?",
                    "Do repeated spikes on multiple logs at the same depths suggest thin beds or measurement problems in the {FORMATION_NAME} formation?",
                    "How do apparent outliers in saturation or porosity logs affect the interpreted continuity of reservoir properties in the {FORMATION_NAME} formation?"
                ]
            },
            "DENSITY_NEUTRON_CORRECTION_CHECK": {
                "description": "Checks density correction or delta-phi anomalies with flag-based outputs for density/neutron QC within the {FORMATION_NAME} formation.",
                "minimum_input": ["DRHO", "DEPT", "FORMATION"],    
                "ideal_input": ["DRHO", "NPHI", "RHOB", "CALI", "BS", "DEPT", "FORMATION"],
                "additional_extra_external_information": ["Bit size for validation"],
                "example_question_style": [
                    "What is the maximum absolute value of density correction in the {FORMATION_NAME} formation?",
                    "Create a flag curve identifying zones in the {FORMATION_NAME} formation where density correction exceeds threshold values for specified length continuously.",
                    "Which depth intervals in the {FORMATION_NAME} formation show unusually large density corrections that may indicate poor borehole conditions?",
                    "Where does the density–neutron separation appear inconsistent with the expected lithology, suggesting possible logging problems in the {FORMATION_NAME} formation?",
                    "Are zones with large density corrections associated with caliper enlargements in the {FORMATION_NAME} formation?",
                    "Which parts of the {FORMATION_NAME} formation have the most reliable density–neutron responses for porosity interpretation?",
                    "Do any apparent gas-related density–neutron effects coincide instead with excessive corrections or bad hole indicators in the {FORMATION_NAME} formation?"
                ]
            },
            "SONIC_LOG_QUALITY": {
                "description": "Flags cycle skipping or bad slowness points with lithology context and enhanced validation within the {FORMATION_NAME} formation.",
                "minimum_input": ["DTC", "DEPT", "FORMATION"],
                "ideal_input": ["DTC", "DTS", "CALI", "DEPT", "Lithology Attribute", "FORMATION"],
                "additional_extra_external_information": [
                    "Semblance plots",
                    "Sonic correction and despiking analysis",
                    "Lithology context for variation validation"
                ],
                "example_question_style": [
                    "Create a flag curve identifying sonic values in the {FORMATION_NAME} formation that are outside expected ranges for typical formations.",
                    "Identify sonic changes by more than specified units from adjacent points within the same lithology type in the {FORMATION_NAME} formation, potentially indicating cycle skips rather than geological variations.",
                    "Where does Vp/Vs ratio fall outside the physically reasonable range (1.4 to 3.0) in the {FORMATION_NAME} formation, indicating compressional sonic or shear sonic quality problems?",
                    "In the {FORMATION_NAME} formation, do sonic-derived porosity values track density-derived porosity in clean formations, or is there a systematic offset suggesting incorrect matrix slowness?",
                    "Where does compressional sonic show step changes (greater than 15 microseconds per foot between adjacent samples) in the {FORMATION_NAME} formation, suggesting cycle skipping?",
                    "Does the computed Young's modulus show reasonable values (10 to 80 GPa for sedimentary rocks) throughout the {FORMATION_NAME} formation, or are there anomalies indicating sonic issues?",
                    "In carbonate intervals of the {FORMATION_NAME} formation, does compressional sonic correlate with total porosity as expected, or does scatter suggest vugs or fractures affecting the sonic response?"
                ]
            },
            "HOLE_SIZE_AND_TOOL_STANDOFF": {
                "description": "Compares caliper/borehole size to bit size with density correction validation within the {FORMATION_NAME} formation.",
                "minimum_input": ["CALI", "BS", "DEPT", "FORMATION"],
                "ideal_input": ["CALI", "BS", "DCAL", "DRHO", "DEPT", "FORMATION"],
                "additional_extra_external_information": ["Density correction for borehole condition validation"],
                "example_question_style": [
                    "What is the average difference between caliper and bit size in the {FORMATION_NAME} formation?",
                    "List depths where caliper exceeds bit size by specified units with density correction validation in the {FORMATION_NAME} formation.",
                    "What lithology (from lithology log) is most commonly associated with poor borehole conditions in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, does density correction magnitude correlate with caliper minus bit size difference, confirming that density corrections are tracking borehole enlargement?",
                    "Are there intervals in the {FORMATION_NAME} formation where undergauge hole (undergauge hole), and what might cause this—swelling clay, filter cake, or tool eccentricity?",
                    "Does the differential caliper indicate oval boreholes in specific lithologies or stress orientations in the {FORMATION_NAME} formation?",
                    "What percentage of pay intervals (water saturation below 50%, total porosity above 8%, clay volume below 30%) in the {FORMATION_NAME} formation have compromised log quality (poor borehole conditions)?"
                ]
            },
            "RESISTIVITY_INVERSION_CHECK": {
                "description": "Looks for physically unlikely resistivity ordering within the {FORMATION_NAME} formation.",
                "minimum_input": ["RDEP", "RMED", "RXO", "DEPT", "FORMATION"],
                "ideal_input": ["RDEP", "RMED", "RXO", "RSHA", "DEPT", "FORMATION"],
                "additional_extra_external_information": ["All derived logs apply"],
                "example_question_style": [
                    "Identify any depths in the {FORMATION_NAME} formation where shallow resistivity is significantly greater than deep resistivity, which might indicate an unusual invasion profile or tool issue.",
                    "Are there zones in the {FORMATION_NAME} formation where medium resistivity is not between shallow and deep resistivity, suggesting potential shoulder bed effects or tool problems?",
                    "Where does shallow resistivity exceed deep resistivity in water-bearing zones of the {FORMATION_NAME} formation, and is this consistent with fresh mud filtrate (mud filtrate resistivity exceeds formation water resistivity) invading more saline formation water?",
                    "In hydrocarbon zones of the {FORMATION_NAME} formation, does the expected invasion profile (shallow resistivity is less than deep resistivity) hold, or are there intervals showing unexpected relationships?",
                    "What does it indicate where all resistivity curves converging in the {FORMATION_NAME} formation—tight rock with no invasion, or similar resistivity fluids?",
                    "Where does apparent mud filtrate resistivity differ significantly from the measured mud filtrate resistivity in the {FORMATION_NAME} formation, suggesting invasion complications or parameter errors?"
                ]
            }
        }
    }
}
#**********************************************************************************************************************************************************
permeability_categories = {
    "PERMEABILITY_AND_FLOW_UNITS": {
        "description": (
            "Estimates and interprets log-derived permeability with enhanced focus on "
            "rock type/HFU-based analysis, classifies flow units (FZI, RQI), evaluates "
            "vertical or facies-controlled permeability trends, benchmarks against core data "
            "with carbonate-specific calibration, and combines invasion profiles to judge "
            "moveable-fluid potential."
        ),
        "subcategories": {
            "LOG_DERIVED_PERMEABILITY_DISTRIBUTION": {
                "minimum_input": [
                    "PHIE_AVG", "RDEP", "DEPT", "SW_ARCHIE", 
                    "Irreducible_Water_Saturation_Data"
                ],
                "ideal_input": [
                    "PHIE_AVG", "PHI_D", "PHI_S", "NPHI", "SW_ARCHIE",
                    "RDEP", "RMED", "RXO", "GR", "DTC", "DEPT", 
                    "Lithology Attribute", "K_CORE", "VSHALE_GR"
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
                    "What is the relationship between porosity and permeability in the {FORMATION_NAME} formation?",
                    "What is the permeability anisotropy (horizontal vs. vertical permeability) in the {FORMATION_NAME} formation?",
                    "Are high-permeability zones associated with fractures, vugs, or matrix in the {FORMATION_NAME} formation?",
                    "Where are the low-permeability barriers or baffles in the {FORMATION_NAME} formation?",
                    "Are there high permeability streaks in the {FORMATION_NAME} formation?",
                    "What is the average log-derived permeability in the {FORMATION_NAME} formation, with carbonate-specific calibration factors applied?",
                    "Which depth zones within the {FORMATION_NAME} formation exceed rock-type dependent permeability cutoffs and what is their cumulative thickness? Report the Dykstra-Parsons coefficient.",
                    "Provide P10, P50, P90 values for permeability in the {FORMATION_NAME} formation and calculate the total KH.",
                    "Identify depths within the {FORMATION_NAME} formation where low shale volume coincides with high permeability.",
                    "Where does permeability exceed 100 mD in the {FORMATION_NAME} formation, and are these high-perm streaks associated with specific lithologies, diagenetic features, or fractures?",
                    "Do permeability values in the {FORMATION_NAME} formation span more or less than 3 orders of magnitude, and what does this indicate about reservoir heterogeneity?",
                    "In the {FORMATION_NAME} formation, does permeability show log-normal distribution (typical for clastic) or bi-modal/multi-modal distribution (suggesting multiple rock types)?",
                    "Where does permeability drop below 0.1 mD within the reservoir section of the {FORMATION_NAME} formation, creating potential flow baffles?",
                    "How does the vertical distribution of permeability in the {FORMATION_NAME} formation affect the likely production profile—are high-perm zones at top, bottom, or distributed?"
                ]
            },
            "FLOW_UNIT_CLASSIFICATION": {
                "minimum_input": ["PHIE_AVG", "PERM_TIXIER", "DEPT"],
                "ideal_input": [
                    "PHIE_AVG", "PERM_TIXIER", "PERM_WYK_EXP",
                    "FZI", "RQI", "Lithology Attribute", "DEPT"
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
                    "How many distinct hydraulic flow units (HFUs) can be recognised from the flow zone indicator log profile versus depth in the {FORMATION_NAME} formation?",
                    "Compare the average reservoir quality indicator for the main rock fabric types in the {FORMATION_NAME} formation.",
                    "Do porosity–permeability cross-plots indicate one or several rock fabric types in the {FORMATION_NAME} formation? How does flow zone indicator vary across these rock types?",
                    "Rank available rock fabric types by their median flow zone indicator values within the {FORMATION_NAME} formation and discuss the implications for flow unit quality.",
                    "Which depth intervals within the {FORMATION_NAME} formation fall into a high-quality flow unit?",
                    "Based on flow zone indicator groupings, how many distinct flow units exist in the {FORMATION_NAME} formation, and what separates them (lithology, diagenesis, or depositional facies)?",
                    "Which flow unit (flow zone indicator class) in the {FORMATION_NAME} formation has the highest reservoir quality index, and what fraction of total thickness does it represent?",
                    "In the {FORMATION_NAME} formation, do rock type classifications align with flow zone indicator-based flow unit boundaries, or are they capturing different heterogeneity?",
                    "Are the highest-flow zone indicator intervals in the {FORMATION_NAME} formation concentrated at specific stratigraphic positions (e.g., parasequence tops) or randomly distributed?",
                    "Does the lowest-flow zone indicator flow unit in the {FORMATION_NAME} formation act as a baffle to vertical flow (if laterally continuous) or allow cross-flow (if discontinuous)?"
                ]
            },
            "PERMEABILITY_VARIATION_ANALYSIS": {
                "minimum_input": ["PERM_TIXIER", "DEPT"],
                "ideal_input": [
                    "PERM_TIXIER", "PERM_WYK_EXP", "PHIE_AVG", "VSHALE_GR",
                    "RDEP", "RMED", "RXO", "Lithology Attribute", "Facies", 
                    "DEPT", "FZI", "NMR_LOGS", "PEF"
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
                    "What is the R² (coefficient of determination) between core permeability and log-derived permeability in the {FORMATION_NAME} formation when plotted on a log-log scale for each HFU separately?",
                    "Identify depth zones within the {FORMATION_NAME} formation where core permeability is more than an order of magnitude different from log-derived permeability. What are the corresponding rock fabric types?",
                    "Suggest HFU/rock type specific calibration factors to align log-derived permeability with core data in the {FORMATION_NAME} formation.",
                    "Discuss any rock fabric type-dependent bias observed between core and log-derived permeability within the {FORMATION_NAME} formation.",
                    "Provide the average absolute error and Root Mean Squared Error between core and log-derived permeability for each HFU in the {FORMATION_NAME} formation.",
                    "What does the permeability/total porosity relationship in the {FORMATION_NAME} formation suggest about dominant pore type—is scatter around the trend narrow (uniform pore geometry) or wide (variable pore types)?",
                    "In the {FORMATION_NAME} formation, are low-permeability intervals (tight rock) due to low porosity, high clay content, or poor pore connectivity (low flow zone indicator at given total porosity)?",
                    "Where do step-changes in permeability (more than one order of magnitude over less than 2 feet) occur in the {FORMATION_NAME} formation, and do they correlate with lithology boundaries?",
                    "Does permeability increase, decrease, or stay constant with increasing clay volume in the {FORMATION_NAME} formation, and at what clay volume does permeability become negligible?",
                    "In the {FORMATION_NAME} formation, how does permeability vary within a single interpreted lithology—is the lithology internally homogeneous or variable in flow properties?"
                ]
            },
            "INVASION_PROFILE_PERMEABILITY": {
                "description": (
                    "Uses resistivity contrasts (plus SP where available) to infer "
                    "permeability, filtrate invasion depth and moveable-fluid potential, "
                    "with formation water salinity validation."
                ),
                "minimum_input": ["RDEP", "RMED", "RXO", "DEPT"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "SP", "RMIC",
                    "PHIE_AVG", "Lithology Attribute", "DEPT", "PERM_TIXIER",
                    "Formation_Water_Salinity_Data"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Mud filtrate properties (Rmf, salinity)",
                    "Formation water salinity - ESSENTIAL for analysis",
                    "Formation water sample tests at reservoir level - PREFERRED",
                    "Formation pressure/mobility data (MDT/RCI)",
                    "Imaging-log invasion diameters (e.g., from FMI/OBMI)",
                    "NMR logs for invasion characterization",
                    "Dielectric logs for resistivity-independent analysis",
                    "Core data for validation"
                ],
                "critical_requirements": [
                    "Water salinities must be known for reliable interpretation",
                    "Formation water sample tests preferred over estimates",
                    "Rmf/Rw relationships critical for invasion analysis"
                ],
                "example_question_style": [
                    "Where do large resistivity ratios indicate deep filtrate invasion, potentially linked to higher permeability, in the {FORMATION_NAME} formation? Validate using known formation water salinity data.",
                    "Identify zones with minimal invasion within the {FORMATION_NAME} formation and discuss the permeability implications.",
                    "How does the resistivity separation vary with lithology or with permeability across the {FORMATION_NAME} formation?",
                    "Do SP deflections corroborate invasion-based permeability trends suggested by resistivity profiles in the {FORMATION_NAME} formation?",
                    "List depths within the {FORMATION_NAME} formation where resistivity invasion profiles suggest moveable hydrocarbons, particularly if these zones also have high permeability.",
                    "In the {FORMATION_NAME} formation, do intervals with deep invasion (large shallow to deep resistivity separation) correlate with the highest permeability values as expected?",
                    "Where does minimal resistivity separation (shallow resistivity approximately equal to deep resistivity) occur in reservoir-quality rock of the {FORMATION_NAME} formation, suggesting either tight rock or no invasion time?",
                    "In the {FORMATION_NAME} formation, do hydrocarbon zones (low water saturation) show different invasion profiles than water zones of similar permeability?",
                    "Are there high-porosity zones with little invasion, suggesting lower permeability than expected in the {FORMATION_NAME} formation?",
                    "How do invasion patterns vary between different lithologies interpreted within the {FORMATION_NAME} formation?"
                ]
            },
            "PERMEABILITY_AS_HYDROCARBON_INDICATOR": {
                "description": (
                    "Combines permeability estimates with resistivity, BVW and invasion logs "
                    "to highlight zones that pair good flow capacity with hydrocarbon indicators."
                ),
                "minimum_input": ["PERM_TIXIER", "RDEP", "DEPT", "PHIE_AVG", "SW_ARCHIE"],
                "ideal_input": [
                    "PERM_TIXIER", "PERM_WYK_EXP", "PHIE_AVG",
                    "RDEP", "RMED", "RXO", "BVW", "SW_ARCHIE",
                    "GR", "SP", "TGAS", "ROP",
                    "Lithology Attribute", "DEPT", "FZI"
                ],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
                    "VSHALE_GR": ["GR"],
                    "RW_EST_FROM_SP": ["SP", "RMIC", "TEMP"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"],
                    "BVW": ["PHIE_AVG", "SW_ARCHIE"],
                    "FZI": ["PHIE_AVG", "PERM_TIXIER"]
                },
                "additional_extra_external_information": [
                    "Mud-log gas shows (TGAS, ROP)",
                    "Formation-test permeability/pressure and fluid samples",
                    "NMR permeability and BVI/FFI",
                    "Dielectric logs for Sw in fresh/unknown Rw",
                    "Production or DST data (flow rates, GOR, WOR)",
                    "Formation water salinity data"
                ],
                "example_question_style": [
                    "Which zones show a clear indication of hydrocarbon presence based on the log responses in the {FORMATION_NAME} formation?",
                    "What log signatures suggest hydrocarbon mobility in the reservoir in the {FORMATION_NAME} formation?",
                    "Which intervals within the {FORMATION_NAME} formation combine high permeability with low Bulk Volume Water, suggesting zones with potential for moveable hydrocarbons?",
                    "Do depths with deep conductive filtrate invasion coincide with the highest permeability values in the {FORMATION_NAME} formation, indicating good quality pay?",
                    "How do permeability vs. porosity cross-plots, colored by water saturation, relate to hydrocarbon saturation and producibility in the {FORMATION_NAME} formation?",
                    "Locate zones within the {FORMATION_NAME} formation where high permeability aligns with gas shows or drilling breaks.",
                    "In highly resistive zones within the {FORMATION_NAME} formation, do different permeability methods generally agree on the potential pay quality?",
                    "What is the relationship between flow zone indicator and hydrocarbon saturation (1-water saturation) in the {FORMATION_NAME} formation—do better flow units have more or less hydrocarbon?",
                    "In the {FORMATION_NAME} formation, are there intervals with good hydrocarbon indicators (low water saturation, low bulk volume water) but poor permeability, representing bypassed pay?",
                    "Do gas-affected intervals (where present, indicated by neutron porosity less than density porosity in clean rock) in the {FORMATION_NAME} formation correlate with higher-than-expected permeability?",
                    "How does the distribution of permeability influence the continuity of hydrocarbon-bearing intervals in the {FORMATION_NAME} formation?",
                    "Where do low-permeability streaks within hydrocarbon-bearing zones potentially act as internal flow barriers in the {FORMATION_NAME} formation?",
                    "Do gas-bearing intervals in the {FORMATION_NAME} formation correspond to particularly high or low inferred permeability relative to oil-bearing zones?"
                ]
            },
            # Remove for training, required for evaluation
            "AVERAGE_PERMEABILITY_VALUE": {
                "minimum_input": ["PHIE_AVG", "RDEP", "DEPT", "SW_ARCHIE"],
                "ideal_input": ["PERM_TIXIER", "PERM_WYK_EXP", "DEPT", "PHIE_AVG", "RDEP", "SW_ARCHIE"],
                "derived_logs_needed": {
                    "PERM_TIXIER": ["PHIE_AVG", "SW_ARCHIE"],
                    "PERM_WYK_EXP": ["PHIE_AVG", "RDEP", "PHI_D"],
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP"]
                },
                "additional_extra_external_information": [
                    "Pre-computed statistical summary tables",
                    "Rock type/HFU classification for meaningful averages"
                ],
                "carbonate_considerations": [
                    "Better to express permeability averages by rock types/HFU",
                    "Formation-wide averages may be misleading in heterogeneous carbonates"
                ],
                "example_question_style": [
                    "What is the mean permeability in the {FORMATION_NAME} formation, expressed by rock type/HFU for carbonate heterogeneity?",
                    "Report the average log-derived permeability for the {FORMATION_NAME} formation.",
                    "State the average log-derived permeability over the {FORMATION_NAME} formation."
                ]
            },
        }
    }
}


# Updated Porosity Categories Based on Expert Review (JB's feedback)
# Key changes:
# 1. Enhanced mineral volumetric approach for carbonate complexity
# 2. Added PEF log requirements for complex mineralogy settings
# 3. Emphasized production data for cutoff validation
# 4. Enhanced external data requirements (diagenetic models, SEM, thin sections)
# 5. Added rock type specific analysis approach
# 6. Included core porosity correction considerations
# 7. Removed questions with fundamental limitations per expert feedback
# 8. Added comprehensive geochemical and petrographic data requirements

porosity_categories = {
    "POROSITY_AND_PORE_SYSTEMS": { 
        "description": (
            "Quantifies total and effective porosity with mineral volumetric approach for "
            "carbonate complexity, classifies dominant pore types, evaluates vertical/facies-controlled "
            "porosity trends, benchmarks log-derived porosities against core data, and assesses "
            "porosity-based hydrocarbon indications."
        ),
        "subcategories": {
            "TOTAL_POROSITY_DISTRIBUTION": {
                "minimum_input": [
                    "RHOB", "NPHI", "PEF", "DEPT", 
                    "Mineral_Volumetric_Data"
                ],
                "ideal_input": [
                    "RHOB", "NPHI", "DTC", "GR", "PEF", "DEPT", 
                    "PHIT_AVG", "PHI_D", "PHI_S", "PHIN_SHC", "PHID_SHC",
                    "Mineral_Volumetric_Curves", "Matrix_Density_Variable"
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
                "porosity_definition_clarification": [
                    "Shale-corrected porosity = Effective porosity",
                    "Total porosity includes all pore space including clay-bound water",
                    "Effective porosity excludes clay-bound water"
                ],
                "example_question_style": [
                    "What is the total porosity distribution across the reservoir in the {FORMATION_NAME} formation?",
                    "Describe the vertical variation of shale-corrected neutron porosity and discuss any implications for mineral composition changes in the {FORMATION_NAME} formation.",
                    "Are there any significant high-porosity streaks (e.g., total porosity > production-validated cutoff)? If so, provide their P10, P50, and P90 porosity values in the {FORMATION_NAME} formation.",
                    "Provide the P10, P50 and P90 values of average total porosity for the {FORMATION_NAME} formation, considering mineral volumetric variations.",
                    "Which portions of the {FORMATION_NAME} formation show the highest total porosity according to the porosity logs?",
                    "Are high-porosity intervals in the {FORMATION_NAME} formation concentrated in a particular depth range or scattered throughout?",
                    "How does total porosity vary between clean and clay-rich zones within the {FORMATION_NAME} formation?",
                    "Do density-, neutron-, and sonic-derived porosities generally agree on the location of the most porous intervals in the {FORMATION_NAME} formation?",
                    "Where do porosity logs indicate tight or non-reservoir rock within the {FORMATION_NAME} formation?"
                ]
            },
            "PORE_TYPE_CLASSIFICATION": { 
                "minimum_input": [
                    "NPHI", "RHOB", "DTC", "PEF", "DEPT",
                    "Mineral_Volumetric_Data"
                ],
                "ideal_input": [
                    "NPHI", "RHOB", "DTC", "PEF", "RDEP", "DTS", "VP_VS_RATIO", 
                    "DEPT", "PHIT_AVG", "PHIT_GAS_CORR_AVG", "PHI_D", "PHI_S", 
                    "PHIN_SHC", "PHID_SHC", "UMAA_CALC",
                    "Mineral_Volumetric_Curves", "Variable_Matrix_Properties"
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
                    "What are the dominant pore types (interparticle, moldic, vuggy, fracture, microporosity) in the {FORMATION_NAME} formation?",
                    "Based on the separation between shale-corrected neutron porosity and shale-corrected density porosity, what general inferences can be made about the dominant pore fluids or complex pore structures in the {FORMATION_NAME} formation, considering mineral volumetric variations?",
                    "Are there indications of vuggy or fracture porosity, potentially suggested by differences between sonic porosity and other porosity indicators like shale-corrected density or neutron porosity, validated with appropriate matrix parameters in the {FORMATION_NAME} formation?",
                    "Evaluate whether the primary porosity system appears to be intergranular or if there are significant contributions from secondary porosity within the {FORMATION_NAME} formation, based on comparisons between total porosity and gas-corrected total porosity.",
                    "How might microporosity, if present, affect the shale-corrected neutron porosity readings compared to shale-corrected density porosity in the {FORMATION_NAME} formation?",
                    "What is the average secondary porosity (total porosity minus sonic-derived porosity) in reservoir intervals of the {FORMATION_NAME} formation, and is it significant enough to affect log-based volumetrics?",
                    "In the {FORMATION_NAME} formation, do intervals with inferred secondary porosity (total porosity significantly exceeds sonic porosity) have enhanced or diminished permeability compared to matrix-dominated intervals?",
                    "Where does neutron porosity significantly exceed density-derived porosity in clean (low clay volume) intervals of the {FORMATION_NAME} formation, suggesting gas effect versus microporosity?",
                    "Does the difference between neutron-derived porosity (lithology-corrected neutron) and density-derived porosity show systematic variation with lithology in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, is there evidence of significant microporosity (high neutron porosity relative to density-derived porosity in tight carbonates) that could trap water and affect Sw calculations?",
                    "Are there intervals where fracture-related porosity is suggested by sonic and density logs, such as localized velocity slowdowns without large increases in total porosity, in the {FORMATION_NAME} formation?"
                ]
            },
            "POROSITY_VARIATION_ANALYSIS": { 
                "minimum_input": [
                    "RHOB", "NPHI", "GR", "PEF", "DEPT",
                    "Mineral_Volumetric_Data"
                ],
                "ideal_input": [
                    "RHOB", "NPHI", "GR", "DTC", "PEF", "DEPT", 
                    "Lithology Attribute", "Facies", "K_TH_RATIO", 
                    "PHIT_AVG", "PHIE_AVG", "VSHALE_GR", "SP", "BVW",
                    "Mineral_Volumetric_Curves"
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
                    "How does porosity vary with depth, facies, or diagenetic overprint in the {FORMATION_NAME} formation?",
                    "Discuss the observed relationship between calculated shale volume and effective porosity in the {FORMATION_NAME} formation. Does bulk volume of water show a corresponding trend?",
                    "Summarize the key statistical characteristics (mean, median, range) of effective porosity and bulk volume of water within the {FORMATION_NAME} formation.",
                    "How does effective porosity change vertically through the {FORMATION_NAME} formation, and what patterns are evident?",
                    "Do porosity trends correlate with changes in lithology or clay volume within the {FORMATION_NAME} formation?",
                    "Which facies or log-defined units in the {FORMATION_NAME} formation show the largest spread in porosity values?",
                    "Are there zones where porosity decreases markedly toward the top or base of the {FORMATION_NAME} formation, suggesting compaction or cementation trends?",
                    "Where are abrupt porosity breaks that might represent barriers or transitions between reservoir layers in the {FORMATION_NAME} formation?"
                ]
            },
            "LOG_CORE_POROSITY_ACCURACY": { 
                "minimum_input": [
                    "PHI", "RHOB", "NPHI", "PEF", "DEPT",
                    "Core_Porosity_Correction_Status"
                ],
                "ideal_input": [
                    "PHI", "RHOB", "NPHI", "DTC", "PEF", "DEPT", 
                    "Lithology Attribute", "PHIT_AVG", "PHIE_AVG", 
                    "PHI_D", "PHI_S", "PHIN_SHC", "PHID_SHC",
                    "Mineral_Volumetric_Curves", "Core_Analysis_Details"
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
                "classification_approach": [
                    "Better to classify intervals by mineralogy, texture, diagenetic features",
                    "Simple lithology classification inadequate for carbonates",
                    "Different core-log relationships expected for different rock types"
                ],
                "example_question_style": [
                    "How accurate are log-derived porosities compared to core measurements in the {FORMATION_NAME} formation?",
                    "How well does the shale-corrected total porosity (e.g., average from shale-corrected neutron and density porosity) correlate with available core porosity data in the {FORMATION_NAME} formation, considering mineral volumetric variations?",
                    "Identify specific depth zones where discrepancies between core porosity and effective porosity exceed 3 porosity units in the {FORMATION_NAME} formation, noting whether core porosity corrections for pore expansion have been applied.",
                    "What is the coefficient of determination (R²) between core porosity and shale-corrected density porosity across the {FORMATION_NAME} formation?",
                    "If a systematic offset exists between log-derived effective porosity and core porosity, suggest a simple linear calibration approach considering mineral complexity in the {FORMATION_NAME} formation.",
                    "Describe the nature of the scatter when comparing core porosity with gas-corrected total porosity and discuss potential causes for any observed mismatch in the {FORMATION_NAME} formation.",
                    "In which depth intervals does log-derived porosity consistently exceed core-derived porosity in the {FORMATION_NAME} formation?",
                    "Are there rock types within the {FORMATION_NAME} formation where logs appear to systematically under-estimate porosity relative to core measurements?",
                    "How does the agreement between log and core porosity vary with lithology or clay content in the {FORMATION_NAME} formation?",
                    "Do discrepancies between log and core porosity cluster near particular diagenetic or facies boundaries in the {FORMATION_NAME} formation?",
                    "Which sections of the {FORMATION_NAME} formation provide the most reliable log-core porosity match for use in calibration?"
                ]
            },
            # Remove the below for training data gen, required for evaluation
            "AVERAGE_POROSITY_VALUE": {
                "minimum_input": [
                    "RHOB", "NPHI", "PEF", "DEPT",
                    "Mineral_Volumetric_Data"
                ],
                "ideal_input": [
                    "PHIT_AVG", "PHI_D", "NPHI", "PHI_S", "PHIN_SHC", 
                    "PHID_SHC", "PHIE_AVG", "PEF", "DEPT",
                    "Mineral_Volumetric_Curves"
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
                    "Pre-computed statistical summaries table",
                    "Rock type classification for meaningful statistics",
                    "Mineral volumetric analysis results"
                ],
                "carbonate_considerations": [
                    "More meaningful to provide statistics by rock types in carbonates",
                    "Ground-truth lithology definition critical for meaningful averages",
                    "Mineral volumetric approach needed for accurate matrix parameters"
                ],
                "example_question_style": [
                    "What is the mean (average) value of the shale-corrected neutron porosity log in the {FORMATION_NAME} formation, expressed by rock type for carbonate heterogeneity?",
                    "Report the average shale-corrected density porosity for the {FORMATION_NAME} formation, considering mineral volumetric variations.",
                    "What is the average effective porosity for the {FORMATION_NAME} formation?",
                    "State the mean sonic porosity (specifying matrix methodology) over the {FORMATION_NAME} formation."
                ]
            },
        }
    }
}



# Updated Saturation Categories Based on Expert Review (JB's feedback)
# Key changes:
# 1. Added critical Archie parameters (a,m,n) as rock type/texture dependent
# 2. Made Rw estimation essential for minimum input requirements
# 3. Enhanced with NMR and dielectric logs for validation
# 4. Added SCAL data requirements for parameter estimation
# 5. Emphasized rock type specific analysis over formation-wide statistics
# 6. Enhanced external data requirements for carbonate complexity
# 7. Added production data for validation
# 8. Included comprehensive core analysis requirements

saturation_categories = {
    "SATURATION_AND_FLUID_DISTRIBUTION": {
        "description": (
            "Calculates and interprets water saturation (Sw) with rock type dependent "
            "Archie parameters, evaluates bulk-volume-of-water (BVW) and hydrocarbon "
            "movability, identifies fluid contacts, analyses gas indicators, and supplies "
            "rock type specific statistical look-ups for saturation-related curves."
        ),
        "subcategories": {
            "BVW_AND_POROSITY_SATURATION_INTEGRATION": {
                "minimum_input": [
                    "PHIE_AVG", "SW_ARCHIE", "DEPT", 
                    "Rock_Type_Archie_Parameters"
                ],
                "ideal_input": [
                    "PHIE_AVG", "SW_ARCHIE", "SW_SIMANDOUX", "BVW",
                    "PHIT_AVG", "PHI_D", "PHI_S", 
                    "Lithology Attribute", "Rock_Type_Classification", "DEPT"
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
                    "Does BVW remain roughly constant with depth within {FORMATION_NAME}, suggesting Sw at irreducible conditions for each rock type?",
                    "Identify zones within {FORMATION_NAME} where BVW is noticeably lower than adjacent intervals.",
                    "How does BVW vary between the main rock fabric types within {FORMATION_NAME}?",
                    "What do BVW trends imply about hydrocarbon movability within {FORMATION_NAME}?",
                    "Provide mean and range of BVW for {FORMATION_NAME} by rock type for meaningful carbonate analysis.",
                    "Where does bulk volume water increase significantly while total porosity remains high in the {FORMATION_NAME} formation, indicating mobile water and transition zone conditions?",
                    "In the {FORMATION_NAME} formation, do reservoir rock and tight rock intervals have distinctly different bulk volume water at irreducible conditions?",
                    "Which intervals show increasing bulk volume water with decreasing porosity, indicating possible transition into water-bearing rock in the {FORMATION_NAME} formation?",
                    "Are there zones where relatively low bulk volume water and high porosity jointly indicate favorable hydrocarbon storage in the {FORMATION_NAME} formation?",
                    "Do any depths show unusually high bulk volume water despite good porosity, suggesting movable water and lower hydrocarbon productivity in the {FORMATION_NAME} formation?"
                ]
            },
            "HYDROCARBON_MOVABILITY_AND_INVASION": {
                "minimum_input": [
                    "RDEP", "RXO", "RMED", "DEPT", "SW_ARCHIE",
                    "Rock_Type_Parameters"
                ],
                "ideal_input": [
                    "RDEP", "RXO", "RMED", "SW_ARCHIE", "BVW", "PHIE_AVG",
                    "TGAS", "DRHO", "ROP", "Lithology Attribute", 
                    "Rock_Type_Classification", "DEPT"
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
                    "Where do large RDEP/RXO ratios coincide with low SW(e.g., <0.4) and low BVW (e.g., <0.05) to indicate moveable hydrocarbons within {FORMATION_NAME}?",
                    "Do negative DRHO deflections coincide with low Sw (SW) and high RDEP in {FORMATION_NAME}?",
                    "List depths where TGAS peaks overlap with resistive (high RDEP), porous (high PHIE_AVG), and low SW  zones within {FORMATION_NAME}.",
                    "Discuss how invasion profiles (RXO vs RMED vs RDEP) vary with rock fabric type and SW across {FORMATION_NAME}.",
                    "Identify intervals within {FORMATION_NAME} showing minimal invasion in conjunction with low SW; what does this imply about permeability and fluid type?",
                    "In the {FORMATION_NAME} formation, do low-movable hydrocarbon index intervals (best movable hydrocarbons) correlate with the highest permeability zones?",
                    "Where does flushed zone water saturation significantly exceed water saturation in the {FORMATION_NAME} formation, and does this occur in both oil and gas zones?",
                    "In the {FORMATION_NAME} formation, are there intervals where movable hydrocarbon index indicates moveable hydrocarbons but permeability is too low (below 0.1 mD) for practical production?",
                    "Which zones in the {FORMATION_NAME} formation show large differences between shallow and deep resistivity together with low water saturation, suggesting movable hydrocarbons?",
                    "How does the invasion profile change across different rock types within the {FORMATION_NAME} formation, and what does this imply about permeability?"
                ]
            },
            "FLUID_CONTACT_DETECTION": {
                "minimum_input": [
                    "RDEP", "RMED", "GR", "DEPT", "SW",
                    "Rock_Type_Classification"
                ],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "SP", "GR", "PHIE_AVG", 
                    "SW", "SW_SIMANDOUX", "BVW", "TGAS", "ROP", 
                    "Lithology Attribute", "Rock_Type_Classification", 
                    "DEPT", "NPHI", "RHOB"
                ],
                "derived_logs_needed": {
                    "SW": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"]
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
                    "Is there a depth where RDEP drops sharply and SW increases towards 1.0, suggesting a water contact in {FORMATION_NAME}, validated against lithology changes using GR?",
                    "Do SP or GR shifts corroborate any inferred fluid contacts based on RDEP and SW changes within {FORMATION_NAME}, ensuring changes are not due to lithology effects?",
                    "Identify potential gas-oil or oil-water contact signatures based on RDEP, NPHI-RHOB, and SW logs in {FORMATION_NAME}.",
                    "Which logs provide the clearest evidence of a fluid transition in {FORMATION_NAME}? Describe the signature.",
                    "Discuss uncertainty in contact depth based on available RDEP, SW, GR, and PHIE_AVG logs for {FORMATION_NAME}, considering rock type variations.",
                    "Does deep resistivity show a distinct drop at the interpreted fluid contact in the {FORMATION_NAME} formation, or is the resistivity change gradual?",
                    "In the {FORMATION_NAME} formation, do multiple resistivity and water saturation breaks suggest more than one fluid contact (e.g., gas-oil plus oil-water)?",
                    "Are there multiple fluid contacts suggested by separate changes in saturation and resistivity within the {FORMATION_NAME} formation?",
                    "How do gamma-ray and porosity logs help distinguish lithologic changes from true fluid contacts in the {FORMATION_NAME} formation?",
                    "Which intervals show conflicting indicators of contact depth among different saturation models in the {FORMATION_NAME} formation?"
                ]
            },
            "GAS_INDICATOR_ANALYSIS": {
                "description": "Uses neutron–density crossover, sonic-density separation, DRHO and gas-show data to confirm or refute gas presence with rock type considerations.",
                "minimum_input": [
                    "NPHI", "RHOB", "DEPT", "RDEP", "SW_ARCHIE",
                    "Rock_Type_Classification"
                ],
                "ideal_input": [
                    "NPHI", "RHOB", "DRHO", "DTC", "VP_VS_RATIO", 
                    "RDEP", "SW_ARCHIE", "PHIE_AVG", "TGAS", "ROP", 
                    "PHIT_GAS_CORR_AVG", "PHIT_AVG",
                    "Lithology Attribute", "Rock_Type_Classification", "DEPT"
                ],
                "derived_logs_needed": { 
                    "PHIT_GAS_CORR_AVG": ["NPHI", "PHI_D"], 
                    "PHIT_AVG": ["NPHI", "PHI_D"], 
                    "SW_ARCHIE": ["RDEP", "PHIE_AVG", "RW_EST_FROM_SP", "Variable_a_m_n"],
                    "PHI_D": ["RHOB", "Variable_Matrix_Density"]
                },
                "additional_extra_external_information": [
                    "Mud-log gas chromatograms",
                    "Downhole gas-sampling tool data",
                    "Sonic shear (DTS) for VP/VS ratio",
                    "NMR logs for gas validation - HIGHLY RECOMMENDED",
                    "Production data for validation",
                    "Rock type specific matrix parameters"
                ],
                "rock_type_considerations": [
                    "Ground-truth lithology definition critical for gas indicator reliability",
                    "Rock type heterogeneity affects indicator interpretation",
                    "Proper shale correction essential for reliable PHIT analysis"
                ],
                "example_question_style": [
                    "Where does neutron-density crossover (NPHI significantly lower than PHI_D from RHOB) indicate gas in {FORMATION_NAME}? Does SW support this using appropriate rock type parameters?",
                    "Do sonic-density separations (if DTC available) or VP/Vs anomalies confirm these gas zones in {FORMATION_NAME}?",
                    "Which DRHO deflections align with mud-gas peaks (TGAS) and low SW in {FORMATION_NAME}?",
                    "Estimate gas effect on porosity by comparing properly shale-corrected PHIT_AVG and PHIT_GAS_CORR_AVG in potential gas zones in {FORMATION_NAME}.",
                    "Discuss the reliability of gas indicators (N-D crossover, DRHO) given rock type classification and SW  values in {FORMATION_NAME}.",
                    "Which depth intervals in the {FORMATION_NAME} formation show pronounced neutron–density crossover together with high resistivity, consistent with gas effects?",
                    "Where do sonic slowdowns accompany density–neutron anomalies that support the presence of gas in the {FORMATION_NAME} formation?",
                    "Do gas indicators weaken or strengthen within different rock types across the {FORMATION_NAME} formation?",
                    "Which apparent gas zones in the {FORMATION_NAME} formation might instead be explained by lithology or borehole effects based on the logs?"
                ]
            },
            # Remove the below for training data gen, required for evaluation
            "WATER_SATURATION_ESTIMATION": {
                "minimum_input": [
                    "RDEP", "PHIE_AVG", "DEPT", "RW_ESTIMATION", 
                    "Rock_Type_Archie_Parameters"
                ],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "PHIE_AVG", "PHIT_AVG",
                    "RDEP_TEMPERATURE_CORR", "RW_EST_FROM_SP", "RW_FROM_SAMPLES",
                    "Lithology Attribute", "Rock_Type_Classification", "DEPT", 
                    "VSHALE_GR", "RSHA", "Variable_Archie_Parameters"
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
                "rw_estimation_requirements": [
                    "Rw from water samples preferred over estimates",
                    "Temperature curve needed for Rw conversion",
                    "SP-based Rw estimation requires validation",
                    "Pickett plot analysis useful for Rw estimation",
                    "Formation water resistivity critical for reliable Sw"
                ],
                "carbonate_considerations": [
                    "Abu Dhabi carbonate reservoirs have variety of minerals",
                    "Impacts porosity estimations and water saturation calculations",
                    "Rock type definition critical for parameter assignment",
                    "Variable parameters customary for carbonates"
                ],
                "example_question_style": [
                    "What is the average water saturation in {FORMATION_NAME} using rock type dependent parameters?",
                    "Identify depths within {FORMATION_NAME} where Archie Sw drops below 30% using appropriate rock fabric parameters.",
                    # "Compare Sw_Archie and Sw_Simandoux and discuss the differences in {FORMATION_NAME}, considering variable Archie parameters.",
                    # "Provide P10, P50 and P90 values for water saturation (e.g. SW_ARCHIE) across {FORMATION_NAME} by rock type.",
                    "Which rock fabric types display the lowest calculated Sw in {FORMATION_NAME}?"
                ]
            },
        }
    }
}

###############################################################################################################################################

hydrocarbon_categories = {
    "HYDROCARBON_INDICATION_AND_EVALUATION": {
        "description": (
            "Identifies and evaluates hydrocarbon shows using log responses, fluid indicators, "
            "and petrophysical properties. Assesses hydrocarbon type (oil vs gas), mobility, "
            "and commercial potential within specific formations."
        ),
        "subcategories": {
            "DIRECT_HYDROCARBON_INDICATORS": {
                "description": "Identifies primary log-based hydrocarbon indicators including resistivity anomalies, neutron-density effects, and invasion profiles.",
                "minimum_input": ["RDEP", "NPHI", "RHOB", "DEPT", "FORMATION"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "NPHI", "RHOB", "DRHO", "DTC", "DTS", 
                    "SP", "GR", "TGAS", "ROP", "VP_VS_RATIO", "CROSSOVER_FLAG", 
                    "DEPT", "FORMATION", "Lithology Attribute"
                ],
                "derived_logs_needed": {
                    "CROSSOVER_FLAG": ["NPHI", "RHOB"],
                    "VP_VS_RATIO": ["DTC", "DTS"],
                    "DRHO": ["RHOB"]  # If not directly available
                },
                "additional_extra_external_information": [
                    "Mud log gas shows", "Formation fluid samples", "Drilling parameters",
                    "Cased hole production logs", "PVT analysis"
                ],
                "example_question_style": [
                    "Which zones in the {FORMATION_NAME} formation show clear resistivity anomalies (high RDEP) that indicate hydrocarbon presence?",
                    "Identify depths where neutron-density crossover (CROSSOVER_FLAG = 1) suggests gas-bearing zones in the {FORMATION_NAME} formation.",
                    "Where do negative DRHO deflections coincide with high resistivity in the {FORMATION_NAME} formation, indicating potential gas effects?",
                    "List intervals in the {FORMATION_NAME} formation where VP_VS_RATIO < 1.8 suggests light hydrocarbon presence.",
                    "Which depths show mud gas peaks (TGAS spikes) aligned with resistivity anomalies in the {FORMATION_NAME} formation?",
                    "Which intervals in the {FORMATION_NAME} formation show the classic combination of high resistivity and good porosity indicative of hydrocarbons?",
                    "Where do mud-gas show spikes coincide with resistivity and porosity responses suggesting pay in the {FORMATION_NAME} formation?",
                    "Do any high-resistivity intervals lack supporting porosity or saturation evidence for hydrocarbons in the {FORMATION_NAME} formation?",
                    "Which depths display neutron–density signatures typical of gas-bearing zones together with supportive resistivity in the {FORMATION_NAME} formation?",
                    "Are there low-resistivity pay candidates in the {FORMATION_NAME} formation where other indicators still suggest hydrocarbons?"
                ]
            },
            
            "HYDROCARBON_TYPE_DISCRIMINATION": {
                "description": "Differentiates between oil and gas using log response combinations and fluid property indicators.",
                "minimum_input": ["RDEP", "NPHI", "RHOB", "DEPT", "FORMATION"],
                "ideal_input": [
                    "RDEP", "NPHI", "RHOB", "DTC", "DTS", "VP_VS_RATIO", "DRHO",
                    "CROSSOVER_FLAG", "PEF", "TGAS", "SW_ARCHIE", "PHIE_AVG",
                    "DEPT", "FORMATION", "Lithology Attribute"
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
                    "Based on neutron-density separation and VP_VS_RATIO, what hydrocarbon type (oil vs gas) is indicated in the {FORMATION_NAME} formation?",
                    "How do CROSSOVER_FLAG and DRHO responses differentiate gas zones from oil zones in the {FORMATION_NAME} formation?",
                    "Which log combination best distinguishes light oil from gas in the {FORMATION_NAME} formation?",
                    "Compare VP_VS_RATIO and neutron-density responses to classify hydrocarbon types across the {FORMATION_NAME} formation.",
                    "What does the relationship between TGAS composition and log responses suggest about fluid types in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, does the magnitude of the neutron-density crossover vary through the hydrocarbon column, suggesting fluid property gradients?",
                    "Where does bulk density in clean reservoir rock of the {FORMATION_NAME} formation fall below 2.3 g/cc, and is this consistent with gas versus oil saturation?",
                    "Is there evidence of a gas cap in the {FORMATION_NAME} formation based on stronger neutron-density crossover in the upper portion of the hydrocarbon column?",
                    "Which hydrocarbon-bearing intervals in the {FORMATION_NAME} formation exhibit log responses more consistent with gas than with oil?",
                    "Are there high-resistivity zones with minimal neutron–density separation that are more likely oil-bearing in the {FORMATION_NAME} formation?"
                ]
            },
            
            "INVASION_PROFILE_ANALYSIS": {
                "description": "Analyzes resistivity invasion profiles to assess hydrocarbon mobility and filtrate effects.",
                "minimum_input": ["RDEP", "RMED", "RXO", "DEPT", "FORMATION"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "RMIC", "SP", "PHIE_AVG", "SW_ARCHIE",
                    "SXO", "MHI", "Lithology Attribute", "DEPT", "FORMATION"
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
                    "Where do large RXO/RDEP ratios in the {FORMATION_NAME} formation indicate deep invasion and potential hydrocarbon mobility?",
                    "How does the invasion profile (RXO-RMED-RDEP relationship) vary across different lithologies in the {FORMATION_NAME} formation?",
                    "Which intervals show minimal invasion (RXO ≈ RDEP) that might indicate tight zones or matched fluid resistivities in the {FORMATION_NAME} formation?",
                    "Calculate and interpret Movable Hydrocarbon Index (MHI) for identifying mobile hydrocarbons in the {FORMATION_NAME} formation.",
                    "Where do invasion profiles suggest water-based mud filtrate displacement of hydrocarbons in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, does the typical invasion profile (shallow resistivity vs medium resistivity vs deep resistivity relationship) indicate water-based or oil-based mud was used?",
                    "In the {FORMATION_NAME} formation, does the invasion profile change character between high-permeability and low-permeability intervals as expected?",
                    "Where do invasion profiles suggest mud filtrate has displaced hydrocarbons only shallowly, indicating tighter rock in the {FORMATION_NAME} formation?",
                    "Are there intervals where invasion appears asymmetric or irregular across the {FORMATION_NAME} formation, possibly reflecting heterogeneity?",
                    "How do invasion depths differ between gas-bearing and oil-bearing intervals within the {FORMATION_NAME} formation?"
                ]
            },
            
            "WATER_SATURATION_HYDROCARBON_CONTEXT": {
                "description": "Interprets water saturation in the context of hydrocarbon presence and reservoir quality.",
                "minimum_input": ["SW_ARCHIE", "PHIE_AVG", "RDEP", "DEPT", "FORMATION"],
                "ideal_input": [
                    "SW_ARCHIE", "SW_SIMANDOUX", "BVW", "PHIE_AVG", "RDEP",
                    "PAY_FLAG_PETROPHYSICAL", "MHI", "VSHALE_GR", "Lithology Attribute",
                    "DEPT", "FORMATION"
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
                    "Which zones in the {FORMATION_NAME} formation have SW < 0.5 indicating potential hydrocarbon saturation?",
                    "How does BVW behavior help distinguish hydrocarbon zones from water zones in the {FORMATION_NAME} formation?",
                    "Where do PAY_FLAG_PETROPHYSICAL criteria (low Vsh, good porosity, low Sw) identify commercial hydrocarbon zones in the {FORMATION_NAME} formation?",
                    "Compare SW_ARCHIE and SW_SIMANDOUX to assess clay effects on saturation calculations in the {FORMATION_NAME} formation.",
                    "What do constant BVW trends suggest about fluid contacts and transition zones in the {FORMATION_NAME} formation?",
                    "Are there anomalously high water saturation values (above 70%) in good reservoir rock of the {FORMATION_NAME} formation that might indicate residual oil zone or water encroachment?",
                    "How does water saturation in the {FORMATION_NAME} formation vary between limestone volume-dominated and dolomite volume-dominated intervals at similar structural positions?",
                    "Where does water saturation show abrupt changes not associated with lithology changes in the {FORMATION_NAME} formation, potentially indicating barriers or compartments?",
                    "Where do saturation logs suggest transition from mobile hydrocarbons to residual or water-bearing zones in the {FORMATION_NAME} formation?",
                    "How does water saturation change from the top to the base of the {FORMATION_NAME} formation, and what does this imply about hydrocarbon column height?"
                ]
            },
            
            "RESERVOIR_QUALITY_FOR_HYDROCARBONS": {
                "description": "Evaluates reservoir quality parameters specifically for hydrocarbon storage and flow capacity.",
                "minimum_input": ["PHIE_AVG", "PERM_TIXIER", "VSHALE_GR", "DEPT", "FORMATION"],
                "ideal_input": [
                    "PHIE_AVG", "PERM_TIXIER", "PERM_WYK_EXP", "FZI", "RQI",
                    "VSHALE_GR", "SW_ARCHIE", "BVW", "PAY_FLAG_PETROPHYSICAL",
                    "Lithology Attribute", "DEPT", "FORMATION"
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
                    "Which intervals in the {FORMATION_NAME} formation combine good reservoir quality (high PHIE_AVG, high PERM_TIXIER) with hydrocarbon indicators?",
                    "How do Flow Zone Indicator (FZI) values correlate with hydrocarbon shows in the {FORMATION_NAME} formation?",
                    "Rank reservoir quality zones in the {FORMATION_NAME} formation based on porosity-permeability relationships and hydrocarbon saturation.",
                    "Where do PAY_FLAG_PETROPHYSICAL criteria identify the highest quality hydrocarbon-bearing intervals in the {FORMATION_NAME} formation?",
                    "What is the relationship between RQI values and commercial hydrocarbon potential in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, which is more limiting for pay—the porosity cutoff or the water saturation cutoff?",
                    "Where do high flow zone indicator and low water saturation coincide in the {FORMATION_NAME} formation, representing the highest-quality pay?",
                    "Are there intervals with excellent porosity but marginal saturation that may be non-commercial in the {FORMATION_NAME} formation?",
                    "How does reservoir quality vary between different lithologies or facies within the {FORMATION_NAME} formation based on logs?",
                    "Do permeability indicators suggest vertical connectivity between hydrocarbon-bearing layers in the {FORMATION_NAME} formation?"
                ]
            },
            
            "FLUID_CONTACT_IDENTIFICATION": {
                "description": "Identifies and characterizes fluid contacts including oil-water and gas-oil transitions.",
                "minimum_input": ["RDEP", "SW_ARCHIE", "PHIE_AVG", "DEPT", "FORMATION"],
                "ideal_input": [
                    "RDEP", "RMED", "RXO", "SW_ARCHIE", "BVW", "PHIE_AVG",
                    "SP", "GR", "NPHI", "RHOB", "CROSSOVER_FLAG",
                    "TGAS", "Lithology Attribute", "DEPT", "FORMATION"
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
                    "Where does a sharp increase in SW toward 100% indicate a water contact in the {FORMATION_NAME} formation?",
                    "How do RDEP and BVW trends help identify the depth of fluid contacts in the {FORMATION_NAME} formation?",
                    "Which log responses best define the oil-water transition zone in the {FORMATION_NAME} formation?",
                    "Do CROSSOVER_FLAG patterns help distinguish gas-oil from oil-water contacts in the {FORMATION_NAME} formation?",
                    "What is the interpreted depth and character of the main fluid contact in the {FORMATION_NAME} formation based on log evidence?",
                    "Based on water saturation profile, what is the best estimate of free water level depth in the {FORMATION_NAME} formation, and how confident is this pick?",
                    "What does the character of the transition zone (abrupt vs gradual, symmetric vs asymmetric) indicate about the capillary pressure system in the {FORMATION_NAME} formation?",
                    "In the {FORMATION_NAME} formation, is the interpreted oil-water contact or gas-water contact depth the same in high-quality and low-quality rock types, or does capillary variation cause apparent contact differences?",
                    "Does the {FORMATION_NAME} formation show evidence of a paleo-contact (residual hydrocarbons below current contact) based on saturation or resistivity anomalies?",
                    "Are separate contacts evident for gas–oil and oil–water transitions in the {FORMATION_NAME} formation?"
                ]
            }
        }
    }
}