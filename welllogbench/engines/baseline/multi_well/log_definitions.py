# log_metadata_definitions = {
#     # ── Raw / Input Logs (EXPECTED_PRIMARY_LOGS) ───────────────────────────────
#     'DEPT':              {'unit': 'm',      'descr': 'Measured depth'},
#     'DCAL':              {'unit': 'in',     'descr': 'Differential Caliper'},
#     'CALI':              {'unit': 'in',     'descr': 'Caliper (borehole diameter)'},
#     'BS':                {'unit': 'in',     'descr': 'Bit size'},
#     'DRHO':              {'unit': 'g/cm3',  'descr': 'Density correction'},
#     'NPHI':              {'unit': 'm3/m3',  'descr': 'Neutron porosity (raw)'},
#     'RHOB':              {'unit': 'g/cm3',  'descr': 'Bulk density'},
#     'GR':                {'unit': 'gAPI',   'descr': 'Gamma Ray'},
#     'DTC':               {'unit': 'us/ft',  'descr': 'Compressional sonic travel time'},
#     'RDEP':              {'unit': 'ohm.m',  'descr': 'Deep resistivity'},
#     'RMED':              {'unit': 'ohm.m',  'descr': 'Medium resistivity'},
#     'LITHOLOGY_GEOLINK': {'unit': '',       'descr': 'Lithology code (ground truth)'},
#     'RSHAL':             {'unit': 'ohm.m',  'descr': 'Shallow resistivity'},
#     'RMF':               {'unit': 'ohm.m',  'descr': 'Mud filtrate resistivity'},
#     'TMPC':              {'unit': 'degC',   'descr': 'Formation temperature'},
#     'RXO':               {'unit': 'ohm.m',  'descr': 'Invaded-zone resistivity'},
#     'PEF':               {'unit': 'b/e',    'descr': 'Photoelectric factor'},
#     'DTS':               {'unit': 'us/ft',  'descr': 'Shear sonic travel time'},
#     'ROP':               {'unit': 'm/h',    'descr': 'Rate of penetration'},

#     # ── Derived QC & Corrections ───────────────────────────────────────────────
#     'BADHOLEFLAG':       {'unit': '',       'descr': '1 = bad hole (|DRHO|>0.05 or CALI-BS>1.5)'},
#     'GRC':               {'unit': 'gAPI',   'descr': 'Gamma Ray corrected for hole size'},
#     'NPHIC':             {'unit': 'V/V',    'descr': 'Neutron porosity (percent normalized)'},
#     'RESFLAG':           {'unit': '',       'descr': '1 = reservoir quality (VSH < 0.4)'},
#     'SEALFLAG':          {'unit': '',       'descr': '1 = seal quality (VSH > 0.8)'},

#     # ── Porosity (computed) ───────────────────────────────────────────────────
#     'PHID':              {'unit': 'V/V',    'descr': 'Density porosity'},
#     'PHIN':              {'unit': 'V/V',    'descr': 'Neutron porosity (lithology-corrected)'},
#     'PHIND':             {'unit': 'V/V',    'descr': 'Neutron–density crossplot porosity'},
#     'PHIS':              {'unit': 'V/V',    'descr': 'Sonic porosity (uses lithology dtma)'},
#     'PHIRH':             {'unit': 'V/V',    'descr': 'Raw sonic porosity term (from DTC & dtma)'},
#     'PHIT':              {'unit': 'V/V',    'descr': 'Total porosity (final)'},

#     # ── Shale volumes ─────────────────────────────────────────────────────────
#     'VSH':               {'unit': 'V/V',    'descr': 'Shale volume (final)'},
#     'VSHGR':             {'unit': 'V/V',    'descr': 'Shale volume from GR'},
#     'VSHND':             {'unit': 'V/V',    'descr': 'Shale volume from neutron–density'},

#     # ── Matrix volumes ────────────────────────────────────────────────────────
#     'VLIM':              {'unit': 'V/V',    'descr': 'Limestone matrix fraction'},
#     'VDOL':              {'unit': 'V/V',    'descr': 'Dolomite matrix fraction'},
#     'VSAND':             {'unit': 'V/V',    'descr': 'Sandstone matrix fraction'},

#     # ── Saturation / Resistivity / Salinity ───────────────────────────────────
#     'SW':                {'unit': 'V/V',    'descr': 'Water saturation'},
#     'SWXO':              {'unit': 'V/V',    'descr': 'Flushed-zone water saturation'},
#     'SWA':               {'unit': 'V/V',    'descr': 'Water saturation (Archie)'},
#     'SWXOA':             {'unit': 'V/V',    'descr': 'Flushed-zone water saturation (Archie)'},
#     'RWA':               {'unit': 'ohm.m',  'descr': 'Apparent water resistivity'},
#     'RMFA':              {'unit': 'OHMM',   'descr': 'Apparent mud filtrate resistivity'},
#     'RW':                {'unit': 'ohm.m',  'descr': 'Formation water resistivity (Arps)'},
#     'SAL':               {'unit': 'ppm',    'descr': 'Depth-based default salinity'},
#     'SALAPP':            {'unit': 'ppm',    'descr': 'Apparent formation water salinity'},
#     'SALMUDAPP':         {'unit': 'ppm',    'descr': 'Apparent mud filtrate salinity'},

#     # ── Permeability & water volume ───────────────────────────────────────────
#     'PERM':              {'unit': 'mD',     'descr': 'Permeability (empirical, lithology-dependent)'},
#     'BVW':               {'unit': 'V/V',    'descr': 'Bulk volume water'},
#     'SXO':               {'unit': 'V/V',    'descr': 'Flushed-zone saturation (alias of SWXOA)'},
#     'MHI':               {'unit': 'V/V',    'descr': 'Movable hydrocarbon index'},

#     # ── Rock quality & typing ─────────────────────────────────────────────────
#     'RQI':               {'unit': 'um',     'descr': 'Rock Quality Index = sqrt(PERM/PHIT)'},
#     'FZI':               {'unit': 'um',     'descr': 'Flow Zone Indicator = RQI / (PHIT/(1-PHIT))'},
#     'ROCK_TYPE':         {'unit': '',       'descr': '1=Reservoir, 2=Tight, 3=Seal'},

#     # ── Geomechanics (basic) ──────────────────────────────────────────────────
#     'VP':                {'unit': 'm/s',    'descr': 'P-wave velocity (from DTC)'},
#     'POISSON':           {'unit': '',       'descr': "Poisson's ratio (approximation)"},
#     'YOUNG_MOD':         {'unit': 'GPa',    'descr': "Young's modulus (approximation)"},

#     # ── Additional logs found in actual data ──────────────────────────────────
#     'RMIC':              {'unit': 'ohm.m',  'descr': 'Micro resistivity'},
#     'SP':                {'unit': 'mV',     'descr': 'Spontaneous potential'},
#     'THOR':              {'unit': 'ppm',    'descr': 'Thorium content'},
#     'URAN':              {'unit': 'ppm',    'descr': 'Uranium content'},
#     'VP_VS_RATIO':       {'unit': '',       'descr': 'Vp/Vs Ratio'},

#     # ── Aggregates from helpers ───────────────────────────────────────────────
#     'MATRIX_VOL':        {'unit': 'V/V',    'descr': 'Sum of matrix fractions (VLIM+VDOL+VSAND)'}
# }

log_metadata_definitions = {
    # ── Depth / labels ────────────────────────────────────────────────────────
    'DEPT':              {'unit': 'm',         'descr': 'Measured depth'},
    'lithology':         {'unit': '',          'descr': 'Lithology label (ground truth / interpreted)'},
    'LITHOLOGY_GROUP':   {'unit': '',          'descr': 'Grouped lithology class'},
    'LITHOLOGY_NAME':    {'unit': '',          'descr': 'Grouped lithology name'},

    # ── Raw / input logs ──────────────────────────────────────────────────────
    'DCAL':              {'unit': 'in',        'descr': 'Differential caliper'},
    'CALI':              {'unit': 'in',        'descr': 'Caliper (borehole diameter)'},
    'BS':                {'unit': 'in',        'descr': 'Bit size'},
    'DRHO':              {'unit': 'g/cm3',     'descr': 'Density correction'},
    'NPHI':              {'unit': 'm3/m3',     'descr': 'Raw neutron porosity'},
    'RHOB':              {'unit': 'g/cm3',     'descr': 'Bulk density'},
    'GR':                {'unit': 'gAPI',      'descr': 'Gamma ray'},
    'SGR':               {'unit': 'gAPI',      'descr': 'Spectral gamma ray'},
    'DTC':               {'unit': 'us/ft',     'descr': 'Compressional sonic travel time'},
    'DTS':               {'unit': 'us/ft',     'descr': 'Shear sonic travel time'},
    'RDEP':              {'unit': 'ohm.m',     'descr': 'Deep resistivity'},
    'RMED':              {'unit': 'ohm.m',     'descr': 'Medium resistivity'},
    'RMIC':              {'unit': 'ohm.m',     'descr': 'Micro resistivity'},
    'RSHA':              {'unit': 'ohm.m',     'descr': 'Shallow resistivity'},
    'RSHAL':             {'unit': 'ohm.m',     'descr': 'Legacy alias for shallow resistivity'},
    'RXO':               {'unit': 'ohm.m',     'descr': 'Invaded-zone resistivity'},
    'RMF':               {'unit': 'ohm.m',     'descr': 'Mud filtrate resistivity'},
    'RW':                {'unit': 'ohm.m',     'descr': 'Formation water resistivity'},
    'FTSAL':             {'unit': 'ppm',       'descr': 'Mud filtrate salinity'},
    'WTSAL':             {'unit': 'ppm',       'descr': 'Formation water salinity'},
    'TMPC':              {'unit': 'degF',      'descr': 'Formation temperature'},
    'PEF':               {'unit': 'b/e',       'descr': 'Photoelectric factor'},
    'ROP':               {'unit': 'm/h',       'descr': 'Rate of penetration'},
    'SP':                {'unit': 'mV',        'descr': 'Spontaneous potential'},
    'THOR':              {'unit': 'ppm',       'descr': 'Thorium content'},
    'URAN':              {'unit': 'ppm',       'descr': 'Uranium content'},

    # ── Fluid resistivity / salinity helpers ─────────────────────────────────
    'RWA':               {'unit': 'ohm.m',     'descr': 'Apparent water resistivity'},
    'SAL':               {'unit': 'ppm',       'descr': 'Formation water salinity'},
    'SALAPP':            {'unit': 'ppm',       'descr': 'Apparent formation water salinity'},
    'SALMUDAPP':         {'unit': 'ppm',       'descr': 'Apparent mud-filtrate salinity'},

    # ── QC / flags ────────────────────────────────────────────────────────────
    'BAD_HOLE':          {'unit': '',          'descr': 'Bad-hole flag (1 = washout or large-hole condition)'},
    'RESFLAG':           {'unit': '',          'descr': 'Reservoir-quality flag'},
    'SEALFLAG':          {'unit': '',          'descr': 'Seal flag'},
    'NET_ROCK':          {'unit': '',          'descr': 'Net-rock flag'},
    'NET_RES':           {'unit': '',          'descr': 'Net-reservoir flag'},
    'NET_PAY':           {'unit': '',          'descr': 'Net-pay flag'},
    'CROSSOVER_FLAG':    {'unit': '',          'descr': 'Neutron-density crossover gas indicator flag'},
    'PRIME_OIL_TARGET':  {'unit': '',          'descr': 'Prime oil target flag'},
    'PRIME_GAS_TARGET':  {'unit': '',          'descr': 'Prime gas target flag'},

    # ── Porosity ──────────────────────────────────────────────────────────────
    'PHID':              {'unit': 'V/V',       'descr': 'Density porosity'},
    'PHIN':              {'unit': 'V/V',       'descr': 'Lithology-corrected neutron porosity'},
    'PHIS':              {'unit': 'V/V',       'descr': 'Sonic porosity'},
    'PHIT':              {'unit': 'V/V',       'descr': 'Total porosity'},
    'PHIE':              {'unit': 'V/V',       'descr': 'Log-derived effective porosity'},
    'PHIE_CC':           {'unit': 'V/V',       'descr': 'Core-corrected effective porosity'},
    'PHI_SEC':           {'unit': 'V/V',       'descr': 'Secondary porosity indicator'},
    'PHI_NORM':          {'unit': 'V/V',       'descr': 'Normalized porosity = PHIE / (1 - PHIE)'},
    'PHIT_GAS_CORR':     {'unit': 'V/V',       'descr': 'Gas-corrected total porosity'},
    'ND_SEPARATION':     {'unit': 'V/V',       'descr': 'Neutron-density separation (PHID - PHIN)'},
    'DS_SEPARATION':     {'unit': 'V/V',       'descr': 'Density-sonic separation (PHID - PHIS)'},
    'PORO_QUALITY_INDEX':{'unit': '',          'descr': 'Porosity quality index'},

    # ── Saturation / invasion / movability ───────────────────────────────────
    'SW':                {'unit': 'V/V',       'descr': 'Water saturation'},
    'SXO':               {'unit': 'V/V',       'descr': 'Flushed-zone water saturation'},
    'SWIRR_APP':         {'unit': 'V/V',       'descr': 'Apparent irreducible water saturation'},
    'BVW':               {'unit': 'V/V',       'descr': 'Bulk volume water'},
    'MHI':               {'unit': '',          'descr': 'Movable hydrocarbon index (SW / SXO)'},
    'INVASION_RATIO':    {'unit': '',          'descr': 'Invasion ratio (shallow resistivity / deep resistivity)'},
    'RXO_RDEP_RATIO':    {'unit': '',          'descr': 'Invaded-zone to deep-resistivity ratio'},

    # ── Permeability / flow quality ───────────────────────────────────────────
    'PERM':              {'unit': 'mD',        'descr': 'Log-derived permeability'},
    'PERM_CC':           {'unit': 'mD',        'descr': 'Core-calibrated permeability'},
    'RQI':               {'unit': '',          'descr': 'Rock quality index'},
    'FZI':               {'unit': '',          'descr': 'Flow zone indicator'},
    'KH':                {'unit': 'mD.m',        'descr': 'Permeability-thickness product'},
    'PERM_QUALITY_INDEX':{'unit': '',          'descr': 'Composite permeability quality index'},

    # ── Mineral / matrix volumes ──────────────────────────────────────────────
    'VCL':               {'unit': 'V/V',       'descr': 'Clay volume'},
    'VQUAR':             {'unit': 'V/V',       'descr': 'Quartz volume'},
    'VCALC':             {'unit': 'V/V',       'descr': 'Calcite volume'},
    'VDOLO':             {'unit': 'V/V',       'descr': 'Dolomite volume'},
    'VANHY':             {'unit': 'V/V',       'descr': 'Anhydrite volume'},

    # ── Elastic / geomechanics / advanced properties ─────────────────────────
    'VP_VS_RATIO':       {'unit': '',          'descr': 'Vp/Vs ratio'},
    'POISSON_RATIO':     {'unit': '',          'descr': "Poisson's ratio"},
    'YOUNG_MOD':         {'unit': 'GPa',       'descr': "Dynamic Young's modulus"},
    'ACOUSTIC_IMPEDANCE':{'unit': 'kg/m2/s',   'descr': 'Acoustic impedance'},
    'BRITTLENESS_INDEX': {'unit': '',          'descr': 'Brittleness index'},
    'PP_HYDROSTATIC':    {'unit': 'MPa',       'descr': 'Hydrostatic pore pressure'},
    'SH_MIN':            {'unit': 'MPa',       'descr': 'Minimum horizontal stress'},
    'S_V':               {'unit': 'MPa',       'descr': 'Vertical stress / overburden stress'},

    # ── Numerical / statistical / gradient features ──────────────────────────
    'DATA_COMPLETENESS': {'unit': 'fraction',  'descr': 'Fraction of numerical logs available at each depth'},
    'CONSISTENCY_RATIO': {'unit': 'fraction',  'descr': 'Fraction of expected petrophysical relationships satisfied'},
    'ELECTROFACIES':     {'unit': '',          'descr': 'Electrofacies cluster label'},
    'GR_GRAD':           {'unit': 'gAPI/m',    'descr': 'Gradient of gamma ray with depth'},
    'RHOB_GRAD':         {'unit': 'g/cm3/m',   'descr': 'Gradient of bulk density with depth'},
    'RDEP_GRAD':         {'unit': 'ohm.m/m',   'descr': 'Gradient of deep resistivity with depth'},
    'NPHI_GRAD':         {'unit': 'V/V/m',     'descr': 'Gradient of neutron porosity with depth'},
    'DTC_GRAD':          {'unit': 'us/ft/m',   'descr': 'Gradient of compressional sonic travel time with depth'},
}