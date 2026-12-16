# PARKED: this file is not read by the build. It is the former list of
# the examples, kept with their sources (README.md here).
#
# The examples: one source per example, for both builds — a parallel
# program when MFEM has MPI, a serial one otherwise, with the genuine
# serial/parallel differences marked by #ifdef MFEM_USE_MPI blocks in the
# sources. The examples read their meshes from <build>/data, which the
# top-level CMakeLists.txt fills (CopyData and the meshes/ scripts).

set(EXAMPLES
    poisson_dtn                 # Poisson on the whole space: Neumann / DtN / multipole
    transformed_diffusion       # pull-back Laplacian on a mapped domain
    relabelled_elasticity       # one aspherical body, natural vs relabelled description
    adjoint_elasticity          # first-order sensitivity kernels (kappa, mu) + FD check + Riesz gradients
    viscoelastic_adjoint        # final-time observation kernels (kappa, mu, eta) via the time-reversed adjoint
    submesh_injection           # tour of SubMeshDofInjection
    coupled_poisson             # coupled Poisson pair across mesh / submesh
    elastogravity_layered       # LinearQuasiStaticMixedSelfGravitatingProblem: uniform, fluid core (+ inner core)
    quasi_static_elasticity     # quasi_static_problem.hpp driver
    finite_strain               # QuasiStaticClampedProblem: a clamped beam at finite strain, linear vs nonlinear
    finite_strain_gravity       # QuasiStaticSelfGravitatingProblem: a self-gravitating ball under a surface mass
    gauged_fluid_cavity         # gauged fluid region, purely elastic (SetGaugedFluid)
    sliding_fluid_ellipse       # sliding interface (displacement discontinuity) on an elliptical body
    slipping_interface          # self-gravitating slipping fluid core: every option, spherical or aspherical reference
    equilibrium_stress          # AW10 minimum-norm / minimum-deviatoric equilibrium stress generators
    equilibrium_density         # density restoration: the feasibility functional driven to its floor
    fluid_reference_state       # a fluid core by its pressure profile: potential, loads, equilibrium stress, pressure datum
    prestress_family            # the family of equilibrium stresses: a self-equilibrated lid stress and the response to a load
    fluid_core_response         # a fluid core by its pressure profile: the linear response about its equilibrium, and against the mantle's pre-stress
    nonlinear_fluid_core        # a fluid core by its pressure profile at finite amplitude: the nonlinear class with the core's level shift
    hydrostatic_figure          # the hydrostatic figure of a rotating Earth-like body by level matching
    prestress_loading           # does the deviatoric pre-stress matter for loading? (ellipse sweep)
    referential_elastogravity   # general referential problem vs the Eulerian one (self-benchmark)
    viscoelasticity             # ViscoelasticOperator driver
    viscoelastic_column         # two-layer Maxwell column vs exact: interface on a face or inside an element
    viscoelastic_loading        # load on, load off: layered Maxwell box, no gravity
    self_gravitating_relaxation # Maxwell mantle + fluid core under a Heaviside load
    lateral_viscosity           # self-gravitating disc relaxing faster on one side: transient asymmetry
    self_gravitating_solvers    # one problem, every linear-solver architecture: cost/agreement table
    love_numbers                # load and tidal Love numbers by degree, one solve each
    viscoelastic_love_numbers   # load Love-number histories of a Maxwell sphere vs the closed form
    anisotropic_elasticity      # ElasticTensorIntegrator, radial TI
    coseismic_deformation       # moment-tensor (stress-glut) point/finite-fault sources
    coseismic_fault             # meshed fault: slip as a displacement jump, glut comparison, slip-to-surface map + adjoint
    postseismic_deformation     # the same fault over an SLS: relaxation to the long-term limit
    rotational_feedback         # angular-momentum border on a loaded body: omega, feedback change
    generalised_rotation        # triaxial body: the traditional door's gauge ambiguity vs the Tisserand-pinned (M&A) door
    sea_level_fingerprint       # monolithic sea-level equation: ice-melt fingerprint + NetCDF export
    ice_age_loading
    gia_kernels
    shoreline_refinement             # ICE-7G deglaciation on a Maxwell planet: the surface exchange chain
)

foreach(ex IN LISTS EXAMPLES)
    add_executable(${ex} ${ex}.cpp)
    target_link_libraries(${ex} Calidore)
endforeach()


# The examples write their curves as CSV tables (visualisation.hpp) into
# the directory they run in; the plotting scripts sit beside them.
configure_file(plot_csv.py ${CMAKE_CURRENT_BINARY_DIR}/plot_csv.py COPYONLY)
configure_file(plot_fault_map.py ${CMAKE_CURRENT_BINARY_DIR}/plot_fault_map.py COPYONLY)
configure_file(plot_field_map.py ${CMAKE_CURRENT_BINARY_DIR}/plot_field_map.py COPYONLY)
