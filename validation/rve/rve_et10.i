# ET-10 graphite RVE for the dataset-v2 pore layouts (pore_generator/examples/datasetv2_config.json,
# docs/et10-pore-statistics.md). Same phase-field model as rve_paper.i, which stays the validated
# replication of Chakraborty et al. (2016); only size, mesh, material and outputs change here.
#
# Units: micrometres and MPa, as in rve_paper.i (force per unit thickness MPa*um; stress = resid_y / Lrve).
# Loading: top pulled in y, left and bottom on symmetry (roller) BCs, right face free; pseudo-time
# t = top displacement in um (assumed rate 1 um/s, as in rve_paper.i).
#
# E and gc are calibrated (scripts/et10_calibration.sh, validation/rve/calibration_summary.py;
# rounds 1-2 in validation/DETAILS.md, "ET-10 calibration"):
#   E   = 21900 MPa : solid graphite between pores, not the bulk value, since the pores lower the
#                     stiffness again. Set so that the RVE modulus is ET-10's bulk 10.8 GPa (vendor value
#                     in ORNL, OSTI 1874664): round 2 gave 10.80 GPa (10.57-11.03 over seeds 0-2).
#                     The elastic response is linear in E: for another target X GPa, E = 21900 X / 10.8.
#   ell = 2.5 um    : ET-10 pores (median radius 2.5 um) are smaller than rve_paper.i's 10 um; the
#                     paper's rule h < ell/2 with h = 1 um allows 2.5 um.
#   gc  = 5.0 MPa*um: gives an RVE peak stress of about 25 MPa (round 2: 22.3-28.2 over seeds 0-2).
#                     25 MPa is a PLACEHOLDER (IG-110's tensile strength) until an ET-10 value is
#                     available; peak ~ sqrt(E gc), so for a strength S MPa, gc = 5.0 (S / 25)^2.
# Size and mesh: 250 um square with h = 1 um, the same 62,500 elements as rve_paper.i's 1 mm at 4 um.
# Loading keeps rve_paper.i's strains: u_end 1 um (strain 0.004), at most 0.005 um per step (2e-5).
# Snapshots for the particle model (trajectory_export/): c, disp_x, disp_y at every 0.01 um of top
# displacement (100 equally spaced frames), as the trajectory exporter requires.
# The stiffness map should be made on a 0.5 um grid: gunnar_to_moose.py --grid-um 0.5.

seed  = 0
h     = 1.0        # um
Lrve  = 250.0      # um
E     = 21900.0    # MPa   calibrated, round 2
nu    = 0.18
gc    = 5.0        # MPa*um   calibrated to a placeholder 25 MPa strength
ell   = 2.5        # um
visco = 1e-3       # paper's eta, as in rve_paper.i
kres  = 1e-6
u_end = 1.0        # um  (strain 0.004)
du    = 0.005      # um per step at most (strain 2e-5)
nl_its  = 30       # Newton iterations allowed per step before the step is cut in half (round 4)
opt_its = 15       # IterationAdaptiveDT: the step grows when a solve needs fewer iterations, shrinks when more
stop_frac = 0.5    # stop once the stress falls below this fraction of its peak (0 = run to u_end); after
                   # that the runs crawl through the last ligaments for hours (calibration round 4)

[Mesh]
  [gen]
    type = GeneratedMeshGenerator
    dim = 2
    xmax = ${Lrve}
    ymax = ${Lrve}
    nx = ${fparse ceil(Lrve / h)}
    ny = ${fparse ceil(Lrve / h)}
  []
[]

[GlobalParams]
  displacements = 'disp_x disp_y'
[]

[Functions]
  [efac]                                           # E/E0: 1 matrix, (1 - f) smeared cells, 1e-4 in pores
    type = PiecewiseMultilinear
    data_file = efactor_${seed}.txt
  []
[]

[Modules/PhaseField/Nonconserved/c]
  free_energy = F
  kappa = kappa_op
  mobility = L
[]

[Physics/SolidMechanics/QuasiStatic/mech]
  add_variables = true
  strain = SMALL                                   # plane strain
  additional_generate_output = 'stress_yy'
  save_in = 'resid_x resid_y'
[]

[AuxVariables]
  [resid_x]
  []
  [resid_y]
  []
  [efac_aux]                                       # stiffness map on the mesh, to check the pores landed right
    order = CONSTANT
    family = MONOMIAL
  []
[]

[AuxKernels]
  [efac_aux]
    type = FunctionAux
    variable = efac_aux
    function = efac
    execute_on = initial
  []
[]

[Kernels]
  [solid_x]
    type = PhaseFieldFractureMechanicsOffDiag
    variable = disp_x
    component = 0
    c = c
  []
  [solid_y]
    type = PhaseFieldFractureMechanicsOffDiag
    variable = disp_y
    component = 1
    c = c
  []
[]

[BCs]
  [pull_top]
    type = FunctionDirichletBC
    variable = disp_y
    boundary = top
    function = 't'
  []
  [sym_bottom]
    type = DirichletBC
    variable = disp_y
    boundary = bottom
    value = 0
  []
  [sym_left]
    type = DirichletBC
    variable = disp_x
    boundary = left
    value = 0
  []
[]

[Materials]
  [pfbulkmat]
    type = GenericConstantMaterial
    prop_names = 'gc_prop l visco'
    prop_values = '${gc} ${ell} ${visco}'
  []
  [define_mobility]
    type = ParsedMaterial
    enable_jit = false
    material_property_names = 'gc_prop visco'
    property_name = L
    expression = '1.0/(gc_prop * visco)'
  []
  [define_kappa]
    type = ParsedMaterial
    enable_jit = false
    material_property_names = 'gc_prop l'
    property_name = kappa_op
    expression = 'gc_prop * l'
  []
  [elasticity_tensor]
    type = ComputeElasticityTensor
    fill_method = symmetric_isotropic_E_nu
    C_ijkl = '${E} ${nu}'
    elasticity_tensor_prefactor = efac             # pores and smeared porosity scale the stiffness here
  []
  [damage_stress]
    type = ComputeLinearElasticPFFractureStress
    c = c
    E_name = 'elastic_energy'
    D_name = 'degradation'
    F_name = 'local_fracture_energy'
    decomposition_type = strain_spectral
  []
  [degradation]
    type = DerivativeParsedMaterial
    enable_jit = false
    property_name = degradation
    coupled_variables = 'c'
    expression = '(1.0-c)^2*(1.0 - eta) + eta'
    constant_names       = 'eta'
    constant_expressions = '${kres}'
    derivative_order = 2
  []
  [local_fracture_energy]
    type = DerivativeParsedMaterial
    enable_jit = false
    property_name = local_fracture_energy
    coupled_variables = 'c'
    material_property_names = 'gc_prop l'
    expression = 'c^2 * gc_prop / 2 / l'
    derivative_order = 2
  []
  [fracture_driving_energy]
    type = DerivativeSumMaterial
    coupled_variables = c
    sum_materials = 'elastic_energy local_fracture_energy'
    derivative_order = 2
    property_name = F
  []
[]

[Postprocessors]
  [top_disp]
    type = FunctionValuePostprocessor
    function = 't'
  []
  [resid_y]
    type = NodalSum
    variable = resid_y
    boundary = top
  []
  [max_c]
    type = ElementExtremeValue
    variable = c
  []
  [stress]                                         # MPa (Fig. 4 y-axis)
    type = ParsedPostprocessor
    pp_names = 'resid_y'
    expression = 'resid_y / ${Lrve}'
  []
  [strain]                                         # Fig. 4 x-axis
    type = ParsedPostprocessor
    pp_names = 'top_disp'
    expression = 'top_disp / ${Lrve}'
  []
  [damaged_area]                                   # um^2 of material with c > 0.9, a crack-length proxy
    type = ElementIntegralVariablePostprocessor
    variable = cracked
  []
  [peak_stress]                                    # highest stress so far (MPa), for the stop rule
    type = TimeExtremeValue
    postprocessor = stress
  []
[]

[UserObjects]
  [stop_after_peak]                                # ends the run once the RVE has lost stop_frac of its peak
    type = Terminator
    expression = 'stress < ${stop_frac} * peak_stress'
  []
[]

[AuxVariables]
  [cracked]
    order = CONSTANT
    family = MONOMIAL
  []
[]

[AuxKernels]
  [cracked]
    type = ParsedAux
    variable = cracked
    coupled_variables = 'c'
    expression = 'if(c > 0.9, 1, 0)'
    enable_jit = false
    execute_on = 'timestep_end'
  []
[]

[VectorPostprocessors]
  [field]                                          # nodal damage and displacement at the snapshot times
    type = NodalValueSampler
    variable = 'c disp_x disp_y'                   # positions for the trajectory exporter
    sort_by = id
    outputs = snap
  []
[]

[Preconditioning]
  [smp]
    type = SMP
    full = true
  []
[]

[Executioner]
  type = Transient
  solve_type = PJFNK
  petsc_options_iname = '-pc_type -ksp_gmres_restart -sub_ksp_type -sub_pc_type -pc_asm_overlap'
  petsc_options_value = 'asm      31                  preonly       lu           1'
  nl_rel_tol = 1e-6
  nl_abs_tol = 1e-10
  l_max_its = 50
  nl_max_its = ${nl_its}
  [TimeStepper]
    type = IterationAdaptiveDT
    dt = ${du}
    optimal_iterations = ${opt_its}
    growth_factor = 1.25
    cutback_factor = 0.5
  []
  dtmin = 1e-8
  dtmax = ${du}
  end_time = ${u_end}
  # Rounding in the summed time can leave a step a hair short of a snapshot time (sync_times); with the
  # default tolerance (1e-12) MOOSE then takes a ~1e-12 step to close the gap, which can fail to solve
  # and end the run (calibration round 3, visco 1e-1 F1 at t = 0.83). Gaps below 1e-8 now count as there.
  timestep_tolerance = 1e-8
[]

[Outputs]
  print_linear_residuals = false
  exodus = true
  csv = true
  [snap]                                           # 100 frames, every 0.01 um of top displacement
    type = CSV
    sync_times = '0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.11 0.12 0.13 0.14 0.15 0.16 0.17 0.18 0.19 0.20 0.21 0.22 0.23 0.24 0.25 0.26 0.27 0.28 0.29 0.30 0.31 0.32 0.33 0.34 0.35 0.36 0.37 0.38 0.39 0.40 0.41 0.42 0.43 0.44 0.45 0.46 0.47 0.48 0.49 0.50 0.51 0.52 0.53 0.54 0.55 0.56 0.57 0.58 0.59 0.60 0.61 0.62 0.63 0.64 0.65 0.66 0.67 0.68 0.69 0.70 0.71 0.72 0.73 0.74 0.75 0.76 0.77 0.78 0.79 0.80 0.81 0.82 0.83 0.84 0.85 0.86 0.87 0.88 0.89 0.90 0.91 0.92 0.93 0.94 0.95 0.96 0.97 0.98 0.99 1.00'
    sync_only = true
    time_data = true
    execute_postprocessors_on = none
  []
[]
