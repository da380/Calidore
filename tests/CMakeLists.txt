include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
# GoogleTest is for the tests alone: keep it out of the install prefix.
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)


# The tests of a gtest executable, with those that take a minute or more
# labelled "slow": ctest -LE slow leaves them out and ctest -L slow runs
# them alone. SLOW lists them by gtest's own names, as --gtest_filter
# takes them (a parameterised test by its index, or all of them by *).
function(calidore_discover_tests target)
    cmake_parse_arguments(arg "" "" "SLOW" ${ARGN})
    list(JOIN arg_SLOW ":" slow)
    gtest_discover_tests(${target} TEST_FILTER "-${slow}")
    gtest_discover_tests(${target} TEST_FILTER "${slow}"
                         PROPERTIES LABELS "slow")
endfunction()

add_executable(TestDomainLFDeformationGradientIntegrator TestDomainLFDeformationGradientIntegrator.cpp)
target_link_libraries(TestDomainLFDeformationGradientIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainLFDeformationGradientIntegrator)

add_executable(TestInterpolators TestInterpolators.cpp)
target_link_libraries(TestInterpolators PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestInterpolators)

add_executable(TestDomainVectorScalarIntegrator TestDomainVectorScalarIntegrator.cpp)
target_link_libraries(TestDomainVectorScalarIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainVectorScalarIntegrator)

add_executable(TestDomainVectorGradScalarIntegrator TestDomainVectorGradScalarIntegrator.cpp)
target_link_libraries(TestDomainVectorGradScalarIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainVectorGradScalarIntegrator)

add_executable(TestDomainDivVectorScalarIntegrator TestDomainDivVectorScalarIntegrator.cpp)
target_link_libraries(TestDomainDivVectorScalarIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainDivVectorScalarIntegrator)

add_executable(TestDomainDivVectorDivVectorIntegrator TestDomainDivVectorDivVectorIntegrator.cpp)
target_link_libraries(TestDomainDivVectorDivVectorIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainDivVectorDivVectorIntegrator)

add_executable(TestDomainVectorGradVectorIntegrator TestDomainVectorGradVectorIntegrator.cpp)
target_link_libraries(TestDomainVectorGradVectorIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainVectorGradVectorIntegrator)

add_executable(TestDomainVectorDivVectorIntegrator TestDomainVectorDivVectorIntegrator.cpp)
target_link_libraries(TestDomainVectorDivVectorIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainVectorDivVectorIntegrator)

add_executable(TestDomainMatrixDeformationGradientIntegrator TestDomainMatrixDeformationGradientIntegrator.cpp)
target_link_libraries(TestDomainMatrixDeformationGradientIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainMatrixDeformationGradientIntegrator)

add_executable(TestDomainSymmetricMatrixStrainIntegrator TestDomainSymmetricMatrixStrainIntegrator.cpp)
target_link_libraries(TestDomainSymmetricMatrixStrainIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainSymmetricMatrixStrainIntegrator)


add_executable(TestDomainTraceFreeSymmetricMatrixDeviatoricStrainIntegrator TestDomainTraceFreeSymmetricMatrixDeviatoricStrainIntegrator.cpp)
target_link_libraries(TestDomainTraceFreeSymmetricMatrixDeviatoricStrainIntegrator PRIVATE  Calidore gtest_main)
gtest_discover_tests(TestDomainTraceFreeSymmetricMatrixDeviatoricStrainIntegrator)

add_executable(TestElasticTensorIntegrator TestElasticTensorIntegrator.cpp)
target_link_libraries(TestElasticTensorIntegrator PRIVATE Calidore gtest_main)
gtest_discover_tests(TestElasticTensorIntegrator)

add_executable(TestElasticTensorPartialAssembly TestElasticTensorPartialAssembly.cpp)
target_link_libraries(TestElasticTensorPartialAssembly PRIVATE Calidore gtest_main)
gtest_discover_tests(TestElasticTensorPartialAssembly)

add_executable(TestGravitatingElasticityIntegrator TestGravitatingElasticityIntegrator.cpp)
target_link_libraries(TestGravitatingElasticityIntegrator PRIVATE Calidore gtest_main)
gtest_discover_tests(TestGravitatingElasticityIntegrator)

add_executable(TestDiffusionMassIntegrator TestDiffusionMassIntegrator.cpp)
target_link_libraries(TestDiffusionMassIntegrator PRIVATE Calidore gtest_main)
gtest_discover_tests(TestDiffusionMassIntegrator)

add_executable(TestGradientCouplingOperator TestGradientCouplingOperator.cpp)
target_link_libraries(TestGradientCouplingOperator PRIVATE Calidore gtest_main)
gtest_discover_tests(TestGradientCouplingOperator)

add_executable(TestStrainCouplingOperator TestStrainCouplingOperator.cpp)
target_link_libraries(TestStrainCouplingOperator PRIVATE Calidore gtest_main)
gtest_discover_tests(TestStrainCouplingOperator)

add_executable(TestBoundaryNormalIntegrators TestBoundaryNormalIntegrators.cpp)
target_link_libraries(TestBoundaryNormalIntegrators PRIVATE Calidore gtest_main)
gtest_discover_tests(TestBoundaryNormalIntegrators)

add_executable(TestSubMeshDofInjection TestSubMeshDofInjection.cpp)
target_link_libraries(TestSubMeshDofInjection PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSubMeshDofInjection)

if(USE_MPI)
    add_executable(TestMpiWorldPar TestMpiWorldPar.cpp)
    target_link_libraries(TestMpiWorldPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSubMeshDofInjectionPar TestSubMeshDofInjectionPar.cpp)
    target_link_libraries(TestSubMeshDofInjectionPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSubMeshMixedBilinearFormPar TestSubMeshMixedBilinearFormPar.cpp)
    target_link_libraries(TestSubMeshMixedBilinearFormPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestQuasiStaticProblemPar TestQuasiStaticProblemPar.cpp)
    target_link_libraries(TestQuasiStaticProblemPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSharedEntitiesPar TestSharedEntitiesPar.cpp)
    target_link_libraries(TestSharedEntitiesPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestPMultigridPar TestPMultigridPar.cpp)
    target_link_libraries(TestPMultigridPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestMatrixFreePMultigridPar TestMatrixFreePMultigridPar.cpp)
    target_link_libraries(TestMatrixFreePMultigridPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestMatrixFreeProblemPar TestMatrixFreeProblemPar.cpp)
    target_link_libraries(TestMatrixFreeProblemPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestMatrixFreeViscoelasticPar TestMatrixFreeViscoelasticPar.cpp)
    target_link_libraries(TestMatrixFreeViscoelasticPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestMatrixFreeAdjointPar TestMatrixFreeAdjointPar.cpp)
    target_link_libraries(TestMatrixFreeAdjointPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestStageDerivativesPar TestStageDerivativesPar.cpp)
    target_link_libraries(TestStageDerivativesPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestStageSecondOrderPar TestStageSecondOrderPar.cpp)
    target_link_libraries(TestStageSecondOrderPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestCvodesAdjointPar TestCvodesAdjointPar.cpp)
    target_link_libraries(TestCvodesAdjointPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestNonlinearClampedPar TestNonlinearClampedPar.cpp)
    target_link_libraries(TestNonlinearClampedPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestInternalVariableEvolutionPar TestInternalVariableEvolutionPar.cpp)
    target_link_libraries(TestInternalVariableEvolutionPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestNonlinearSelfGravitatingPar TestNonlinearSelfGravitatingPar.cpp)
    target_link_libraries(TestNonlinearSelfGravitatingPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestFreeRotationPar TestFreeRotationPar.cpp)
    target_link_libraries(TestFreeRotationPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSoftRegionMotionsPar TestSoftRegionMotionsPar.cpp)
    target_link_libraries(TestSoftRegionMotionsPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestNonlinearProfileFluidPar TestNonlinearProfileFluidPar.cpp)
    target_link_libraries(TestNonlinearProfileFluidPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestFaultProblemPar TestFaultProblemPar.cpp)
    target_link_libraries(TestFaultProblemPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestViscoelasticPar TestViscoelasticPar.cpp)
    target_link_libraries(TestViscoelasticPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestPressureSplitPar TestPressureSplitPar.cpp)
    target_link_libraries(TestPressureSplitPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestMixedProblemPar TestMixedProblemPar.cpp)
    target_link_libraries(TestMixedProblemPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestBoundaryNormalIntegratorsPar TestBoundaryNormalIntegratorsPar.cpp)
    target_link_libraries(TestBoundaryNormalIntegratorsPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestMixedProblemFluidPar TestMixedProblemFluidPar.cpp)
    target_link_libraries(TestMixedProblemFluidPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestFluidGaugePar TestFluidGaugePar.cpp)
    target_link_libraries(TestFluidGaugePar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestMixedProblemGaugedPar TestMixedProblemGaugedPar.cpp)
    target_link_libraries(TestMixedProblemGaugedPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSlidingInterfacePar TestSlidingInterfacePar.cpp)
    target_link_libraries(TestSlidingInterfacePar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestReferentialProblemPar TestReferentialProblemPar.cpp)
    target_link_libraries(TestReferentialProblemPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestNullSpacePar TestNullSpacePar.cpp)
    target_link_libraries(TestNullSpacePar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestCompositeRheologyPar TestCompositeRheologyPar.cpp)
    target_link_libraries(TestCompositeRheologyPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestModelCoefficientPar TestModelCoefficientPar.cpp)
    target_link_libraries(TestModelCoefficientPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestModelExportPar TestModelExportPar.cpp)
    target_link_libraries(TestModelExportPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSeaLevelPar TestSeaLevelPar.cpp)
    target_link_libraries(TestSeaLevelPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestRotationPar TestRotationPar.cpp)
    target_link_libraries(TestRotationPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSeaLevelCouplingPar TestSeaLevelCouplingPar.cpp)
    target_link_libraries(TestSeaLevelCouplingPar PRIVATE Calidore MPI::MPI_CXX)

    add_executable(TestSeaLevelReferentialPar TestSeaLevelReferentialPar.cpp)
    target_link_libraries(TestSeaLevelReferentialPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSeaLevelRotationPar TestSeaLevelRotationPar.cpp)
    target_link_libraries(TestSeaLevelRotationPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestShorelineMigrationPar TestShorelineMigrationPar.cpp)
    target_link_libraries(TestShorelineMigrationPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSeaLevelViscoelasticPar TestSeaLevelViscoelasticPar.cpp)
    target_link_libraries(TestSeaLevelViscoelasticPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestShorelineRefinementPar TestShorelineRefinementPar.cpp)
    target_link_libraries(TestShorelineRefinementPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestMonolithicBorderPar TestMonolithicBorderPar.cpp)
    target_link_libraries(TestMonolithicBorderPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestProfileBorderPar TestProfileBorderPar.cpp)
    target_link_libraries(TestProfileBorderPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestEquilibriumPotentialPar TestEquilibriumPotentialPar.cpp)
    target_link_libraries(TestEquilibriumPotentialPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestRadialContinuationPar TestRadialContinuationPar.cpp)
    target_link_libraries(TestRadialContinuationPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestHarmonicContinuationPar TestHarmonicContinuationPar.cpp)
    target_link_libraries(TestHarmonicContinuationPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestInnerCoreStatePar TestInnerCoreStatePar.cpp)
    target_link_libraries(TestInnerCoreStatePar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestMappedReferenceStatePar TestMappedReferenceStatePar.cpp)
    target_link_libraries(TestMappedReferenceStatePar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestHydrostaticFigurePar TestHydrostaticFigurePar.cpp)
    target_link_libraries(TestHydrostaticFigurePar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestRotatingReferenceStatePar TestRotatingReferenceStatePar.cpp)
    target_link_libraries(TestRotatingReferenceStatePar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestReferentialProfileFluidPar TestReferentialProfileFluidPar.cpp)
    target_link_libraries(TestReferentialProfileFluidPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestReferenceEquilibriumStressPar TestReferenceEquilibriumStressPar.cpp)
    target_link_libraries(TestReferenceEquilibriumStressPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestSphericalHarmonicsPar TestSphericalHarmonicsPar.cpp)
    target_link_libraries(TestSphericalHarmonicsPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestEquilibriumFiguresPar TestEquilibriumFiguresPar.cpp)
    target_link_libraries(TestEquilibriumFiguresPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestRieszPar TestRieszPar.cpp)
    target_link_libraries(TestRieszPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestDescentPar TestDescentPar.cpp)
    target_link_libraries(TestDescentPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestAdjointPar TestAdjointPar.cpp)
    target_link_libraries(TestAdjointPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestTangentPar TestTangentPar.cpp)
    target_link_libraries(TestTangentPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestDiscreteAdjointPar TestDiscreteAdjointPar.cpp)
    target_link_libraries(TestDiscreteAdjointPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestDiscreteSecondOrderPar TestDiscreteSecondOrderPar.cpp)
    target_link_libraries(TestDiscreteSecondOrderPar PRIVATE Calidore MPI::MPI_CXX)
    add_executable(TestAdjointFingerprintPar TestAdjointFingerprintPar.cpp)
    target_link_libraries(TestAdjointFingerprintPar PRIVATE Calidore MPI::MPI_CXX)
    # Its arrangement of ranks needs four.
    add_test(NAME TestSharedEntitiesPar_np4
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
                     $<TARGET_FILE:TestSharedEntitiesPar>)
    foreach(np 1 2 4)
        # First, so a broken launcher fails the batch at its first test.
        add_test(NAME TestMpiWorldPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMpiWorldPar> ${np})
        add_test(NAME TestSubMeshDofInjectionPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSubMeshDofInjectionPar>)
        add_test(NAME TestSubMeshMixedBilinearFormPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSubMeshMixedBilinearFormPar>)
        add_test(NAME TestPMultigridPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestPMultigridPar>)
        add_test(NAME TestMatrixFreePMultigridPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMatrixFreePMultigridPar>)
        add_test(NAME TestMatrixFreeProblemPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMatrixFreeProblemPar>)
        add_test(NAME TestMatrixFreeViscoelasticPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMatrixFreeViscoelasticPar>)
        add_test(NAME TestMatrixFreeAdjointPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMatrixFreeAdjointPar>)
        add_test(NAME TestStageDerivativesPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestStageDerivativesPar>)
        add_test(NAME TestStageSecondOrderPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestStageSecondOrderPar>)
        add_test(NAME TestCvodesAdjointPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestCvodesAdjointPar>)
        add_test(NAME TestInternalVariableEvolutionPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestInternalVariableEvolutionPar>)
        add_test(NAME TestNonlinearClampedPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestNonlinearClampedPar>)
        add_test(NAME TestNonlinearSelfGravitatingPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestNonlinearSelfGravitatingPar>)
        add_test(NAME TestFreeRotationPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestFreeRotationPar>)
        add_test(NAME TestSoftRegionMotionsPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSoftRegionMotionsPar>)
        add_test(NAME TestNonlinearProfileFluidPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestNonlinearProfileFluidPar>)
        add_test(NAME TestQuasiStaticProblemPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestQuasiStaticProblemPar>)
        add_test(NAME TestFaultProblemPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestFaultProblemPar>)
        add_test(NAME TestViscoelasticPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestViscoelasticPar>)
        add_test(NAME TestPressureSplitPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestPressureSplitPar>)
        add_test(NAME TestAdjointPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestAdjointPar>)
        add_test(NAME TestTangentPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestTangentPar>)
        add_test(NAME TestDiscreteAdjointPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestDiscreteAdjointPar>)
        add_test(NAME TestDiscreteSecondOrderPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestDiscreteSecondOrderPar>)
        add_test(NAME TestAdjointFingerprintPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestAdjointFingerprintPar>)
        add_test(NAME TestMixedProblemPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMixedProblemPar>)
        add_test(NAME TestBoundaryNormalIntegratorsPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestBoundaryNormalIntegratorsPar>)
        add_test(NAME TestMixedProblemFluidPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMixedProblemFluidPar>)
        add_test(NAME TestFluidGaugePar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestFluidGaugePar>)
        add_test(NAME TestMixedProblemGaugedPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMixedProblemGaugedPar>)
        add_test(NAME TestSlidingInterfacePar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSlidingInterfacePar>)
        add_test(NAME TestReferentialProblemPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestReferentialProblemPar>)
        add_test(NAME TestNullSpacePar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestNullSpacePar>)
        add_test(NAME TestCompositeRheologyPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestCompositeRheologyPar>)
        add_test(NAME TestModelCoefficientPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestModelCoefficientPar>)
        add_test(NAME TestModelExportPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestModelExportPar>)
        add_test(NAME TestSeaLevelPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSeaLevelPar>)
        add_test(NAME TestRotationPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestRotationPar>)
        add_test(NAME TestSeaLevelCouplingPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSeaLevelCouplingPar>)
        add_test(NAME TestSeaLevelReferentialPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSeaLevelReferentialPar>)
        add_test(NAME TestSeaLevelRotationPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSeaLevelRotationPar>)
        add_test(NAME TestShorelineMigrationPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestShorelineMigrationPar>)
        add_test(NAME TestShorelineRefinementPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestShorelineRefinementPar>)
        add_test(NAME TestSeaLevelViscoelasticPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSeaLevelViscoelasticPar>)
        add_test(NAME TestMonolithicBorderPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMonolithicBorderPar>)
        add_test(NAME TestProfileBorderPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestProfileBorderPar>)
        add_test(NAME TestEquilibriumPotentialPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestEquilibriumPotentialPar>)
        add_test(NAME TestRadialContinuationPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestRadialContinuationPar>)
        add_test(NAME TestHarmonicContinuationPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestHarmonicContinuationPar>)
        add_test(NAME TestInnerCoreStatePar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestInnerCoreStatePar>)
        add_test(NAME TestMappedReferenceStatePar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestMappedReferenceStatePar>)
        add_test(NAME TestHydrostaticFigurePar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestHydrostaticFigurePar>)
        add_test(NAME TestRotatingReferenceStatePar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestRotatingReferenceStatePar>)
        add_test(NAME TestReferentialProfileFluidPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestReferentialProfileFluidPar>)
        add_test(NAME TestReferenceEquilibriumStressPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestReferenceEquilibriumStressPar>)
        add_test(NAME TestSphericalHarmonicsPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestSphericalHarmonicsPar>)
        add_test(NAME TestEquilibriumFiguresPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestEquilibriumFiguresPar>)
        add_test(NAME TestRieszPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestRieszPar>)
        add_test(NAME TestDescentPar_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                         $<TARGET_FILE:TestDescentPar>)
    endforeach()

    # The expensive MPI binaries (3-D solves on the production meshes,
    # tens of seconds per instance) carry the "slow" label at np 2 and 4.
    # CI's MPI phase runs with -LE slow, so it keeps every path's np1
    # instance; the full rank sweep is a local run (plain ctest, or
    # ctest -L slow for the labelled set alone).
    foreach(np 2 4)
        set_tests_properties(
            TestAdjointPar_np${np}
            TestTangentPar_np${np}
            TestDiscreteAdjointPar_np${np}
            TestDiscreteSecondOrderPar_np${np}
            TestFluidGaugePar_np${np}
            TestBoundaryNormalIntegratorsPar_np${np}
            TestMixedProblemFluidPar_np${np}
            TestEquilibriumFiguresPar_np${np}
            TestFreeRotationPar_np${np}
            TestStageDerivativesPar_np${np}
            TestNonlinearProfileFluidPar_np${np}
            TestMatrixFreeAdjointPar_np${np}
            TestInnerCoreStatePar_np${np}
            PROPERTIES LABELS "slow")
    endforeach()
endif()


add_executable(TestNullSpace TestNullSpace.cpp)
target_link_libraries(TestNullSpace PRIVATE Calidore gtest_main)
gtest_discover_tests(TestNullSpace)

add_executable(TestRelaxationLaw TestRelaxationLaw.cpp)
target_link_libraries(TestRelaxationLaw PRIVATE Calidore gtest_main)
gtest_discover_tests(TestRelaxationLaw)

add_executable(TestManifest TestManifest.cpp)
target_link_libraries(TestManifest PRIVATE Calidore gtest_main)
gtest_discover_tests(TestManifest)

add_executable(TestModelCoefficient TestModelCoefficient.cpp)
target_link_libraries(TestModelCoefficient PRIVATE Calidore gtest_main)
gtest_discover_tests(TestModelCoefficient)

add_executable(TestModelExport TestModelExport.cpp)
target_link_libraries(TestModelExport PRIVATE Calidore gtest_main)
gtest_discover_tests(TestModelExport)


add_executable(TestSphericalHarmonics TestSphericalHarmonics.cpp)
target_link_libraries(TestSphericalHarmonics PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSphericalHarmonics)

add_executable(TestPoissonOperators TestPoissonOperators.cpp)
target_link_libraries(TestPoissonOperators PRIVATE Calidore gtest_main)
gtest_discover_tests(TestPoissonOperators)

add_executable(TestCompositeRheology TestCompositeRheology.cpp)
target_link_libraries(TestCompositeRheology PRIVATE Calidore gtest_main)
gtest_discover_tests(TestCompositeRheology)

add_executable(TestRheology TestRheology.cpp)
target_link_libraries(TestRheology PRIVATE Calidore gtest_main)
gtest_discover_tests(TestRheology)

add_executable(TestQuasiStaticProblem TestQuasiStaticProblem.cpp)
target_link_libraries(TestQuasiStaticProblem PRIVATE Calidore gtest_main)
gtest_discover_tests(TestQuasiStaticProblem)

add_executable(TestMaterialLaw TestMaterialLaw.cpp)
target_link_libraries(TestMaterialLaw PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMaterialLaw)

add_executable(TestInternalVariableLaw TestInternalVariableLaw.cpp)
target_link_libraries(TestInternalVariableLaw PRIVATE Calidore gtest_main)
gtest_discover_tests(TestInternalVariableLaw)

add_executable(TestNonlinearClampedHistory TestNonlinearClampedHistory.cpp)
target_link_libraries(TestNonlinearClampedHistory PRIVATE Calidore gtest_main)
gtest_discover_tests(TestNonlinearClampedHistory)

add_executable(TestInternalVariableEvolution TestInternalVariableEvolution.cpp)
target_link_libraries(TestInternalVariableEvolution PRIVATE Calidore gtest_main)
gtest_discover_tests(TestInternalVariableEvolution)

add_executable(TestNonlinearGravitatingHistory TestNonlinearGravitatingHistory.cpp)
target_link_libraries(TestNonlinearGravitatingHistory PRIVATE Calidore gtest_main)
calidore_discover_tests(TestNonlinearGravitatingHistory SLOW
    GravitatingHistory.OrdersInTime)

add_executable(TestRadialRelaxation TestRadialRelaxation.cpp)
target_link_libraries(TestRadialRelaxation PRIVATE Calidore gtest_main)
calidore_discover_tests(TestRadialRelaxation SLOW
    Dims/RadialRelaxation.AHeldLoadStepByStep/*)

add_executable(TestStaticSecondOrder TestStaticSecondOrder.cpp)
target_link_libraries(TestStaticSecondOrder PRIVATE Calidore gtest_main)
calidore_discover_tests(TestStaticSecondOrder SLOW
    StaticSecondOrder.TheSecondDerivativeOnADiscWithAFluidCore)

add_executable(TestStaticAdjoint TestStaticAdjoint.cpp)
target_link_libraries(TestStaticAdjoint PRIVATE Calidore gtest_main)
calidore_discover_tests(TestStaticAdjoint SLOW
    StaticAdjoint.TaylorTestsOnADiscWithAFluidCore)

add_executable(TestRigidPartners TestRigidPartners.cpp)
target_link_libraries(TestRigidPartners PRIVATE Calidore gtest_main)
calidore_discover_tests(TestRigidPartners SLOW
    RigidPartners.TheGeneralClassWithAnOcean)

add_executable(TestRelaxationAgainstLinearLayer TestRelaxationAgainstLinearLayer.cpp)
target_link_libraries(TestRelaxationAgainstLinearLayer PRIVATE Calidore gtest_main)
calidore_discover_tests(TestRelaxationAgainstLinearLayer SLOW
    RelaxationAgainstTheLinearLayer.TheDifferenceFallsWithTheOrderIn3D)

add_executable(TestNonlinearClamped TestNonlinearClamped.cpp)
target_link_libraries(TestNonlinearClamped PRIVATE Calidore gtest_main)
gtest_discover_tests(TestNonlinearClamped)

add_executable(TestNonlinearSelfGravitating TestNonlinearSelfGravitating.cpp)
target_link_libraries(TestNonlinearSelfGravitating PRIVATE Calidore gtest_main)
calidore_discover_tests(TestNonlinearSelfGravitating SLOW
    NonlinearSelfGravitatingRelabelled.SameBodyThroughAnotherMapping)

add_executable(TestPMultigrid TestPMultigrid.cpp)
target_link_libraries(TestPMultigrid PRIVATE Calidore gtest_main)
gtest_discover_tests(TestPMultigrid)

add_executable(TestMatrixFreePMultigrid TestMatrixFreePMultigrid.cpp)
target_link_libraries(TestMatrixFreePMultigrid PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMatrixFreePMultigrid)

add_executable(TestLocatePoints TestLocatePoints.cpp)
target_link_libraries(TestLocatePoints PRIVATE Calidore gtest_main)
gtest_discover_tests(TestLocatePoints)

add_executable(TestFaultProblem TestFaultProblem.cpp)
target_link_libraries(TestFaultProblem PRIVATE Calidore gtest_main)
gtest_discover_tests(TestFaultProblem)

add_executable(TestElasticTensor TestElasticTensor.cpp)
target_link_libraries(TestElasticTensor PRIVATE Calidore gtest_main)
gtest_discover_tests(TestElasticTensor)

add_executable(TestViscoelastic TestViscoelastic.cpp)
target_link_libraries(TestViscoelastic PRIVATE Calidore gtest_main)
gtest_discover_tests(TestViscoelastic)

add_executable(TestPressureSplit TestPressureSplit.cpp)
target_link_libraries(TestPressureSplit PRIVATE Calidore gtest_main)
gtest_discover_tests(TestPressureSplit)

add_executable(TestAdjoint TestAdjoint.cpp)
target_link_libraries(TestAdjoint PRIVATE Calidore gtest_main)
gtest_discover_tests(TestAdjoint)

add_executable(TestAdjointFingerprint TestAdjointFingerprint.cpp)
target_link_libraries(TestAdjointFingerprint PRIVATE Calidore gtest_main)
calidore_discover_tests(TestAdjointFingerprint SLOW
    AdjointFingerprint.PlaybackKernels
    AdjointFingerprint.IceKernels)

add_executable(TestAdjointLove TestAdjointLove.cpp)
target_link_libraries(TestAdjointLove PRIVATE Calidore gtest_main)
calidore_discover_tests(TestAdjointLove SLOW
    Adjoint.LoveNumberClosedForm
    Adjoint.LoveNumberRadialProfile)

add_executable(TestShorelineRefinement TestShorelineRefinement.cpp)
target_link_libraries(TestShorelineRefinement PRIVATE Calidore gtest_main)
gtest_discover_tests(TestShorelineRefinement)

add_executable(TestSubMeshMixedBilinearForm TestSubMeshMixedBilinearForm.cpp)
target_link_libraries(TestSubMeshMixedBilinearForm PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSubMeshMixedBilinearForm)

add_executable(TestMappedBoundaryIntegrators TestMappedBoundaryIntegrators.cpp)
target_link_libraries(TestMappedBoundaryIntegrators PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMappedBoundaryIntegrators)

add_executable(TestMappedDomainIntegrators TestMappedDomainIntegrators.cpp)
target_link_libraries(TestMappedDomainIntegrators PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMappedDomainIntegrators)

add_executable(TestMappings TestMappings.cpp)
target_link_libraries(TestMappings PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMappings)

add_executable(TestTransformedDiffusionIntegrator TestTransformedDiffusionIntegrator.cpp)
target_link_libraries(TestTransformedDiffusionIntegrator PRIVATE Calidore gtest_main)
gtest_discover_tests(TestTransformedDiffusionIntegrator)

add_executable(TestMixedProblem TestMixedProblem.cpp)
target_link_libraries(TestMixedProblem PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMixedProblem)

add_executable(TestDiscreteSecondOrder TestDiscreteSecondOrder.cpp)
target_link_libraries(TestDiscreteSecondOrder PRIVATE Calidore gtest_main)
gtest_discover_tests(TestDiscreteSecondOrder)
add_executable(TestMeasurement TestMeasurement.cpp)
target_link_libraries(TestMeasurement PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMeasurement)

add_executable(TestDiscreteAdjoint TestDiscreteAdjoint.cpp)
target_link_libraries(TestDiscreteAdjoint PRIVATE Calidore gtest_main)
gtest_discover_tests(TestDiscreteAdjoint)

add_executable(TestSecondOrder TestSecondOrder.cpp)
target_link_libraries(TestSecondOrder PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSecondOrder)

add_executable(TestTangent TestTangent.cpp)
target_link_libraries(TestTangent PRIVATE Calidore gtest_main)
gtest_discover_tests(TestTangent)

add_executable(TestManufactured TestManufactured.cpp)
target_link_libraries(TestManufactured PRIVATE Calidore gtest_main)
target_include_directories(TestManufactured PRIVATE
    "${CMAKE_SOURCE_DIR}/benchmarks/elastic/manufactured")
gtest_discover_tests(TestManufactured)

add_executable(TestManufacturedFluid TestManufacturedFluid.cpp)
target_link_libraries(TestManufacturedFluid PRIVATE Calidore gtest_main)
target_include_directories(TestManufacturedFluid PRIVATE
    "${CMAKE_SOURCE_DIR}/benchmarks/elastic/manufactured")
calidore_discover_tests(TestManufacturedFluid SLOW
    ManufacturedFluid.ConvergesWithOrder32Levels
    ManufacturedFluid.ConvergesWithOrder16Levels
    ManufacturedFluid.ProjectedLevels
    ManufacturedFluid.ExactHessian)

add_executable(TestMixedProblemFluid TestMixedProblemFluid.cpp)
target_link_libraries(TestMixedProblemFluid PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMixedProblemFluid)

add_executable(TestFluidGauge TestFluidGauge.cpp)
target_link_libraries(TestFluidGauge PRIVATE Calidore gtest_main)
gtest_discover_tests(TestFluidGauge)

add_executable(TestSeaLevel TestSeaLevel.cpp)
target_link_libraries(TestSeaLevel PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSeaLevel)

add_executable(TestRotation TestRotation.cpp)
target_link_libraries(TestRotation PRIVATE Calidore gtest_main)
gtest_discover_tests(TestRotation)

add_executable(TestSeaLevelCoupling TestSeaLevelCoupling.cpp)
target_link_libraries(TestSeaLevelCoupling PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSeaLevelCoupling)

add_executable(TestSeaLevelReferential TestSeaLevelReferential.cpp)
target_link_libraries(TestSeaLevelReferential PRIVATE Calidore gtest_main)
calidore_discover_tests(TestSeaLevelReferential SLOW
    SeaLevelReferential.LevelBorderWaterMatchesMixed)

add_executable(TestGeneralisedRotation TestGeneralisedRotation.cpp)
target_link_libraries(TestGeneralisedRotation PRIVATE Calidore gtest_main)
gtest_discover_tests(TestGeneralisedRotation)

add_executable(TestSeaLevelRotation TestSeaLevelRotation.cpp)
target_link_libraries(TestSeaLevelRotation PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSeaLevelRotation)

add_executable(TestShorelineMigration TestShorelineMigration.cpp)
target_link_libraries(TestShorelineMigration PRIVATE Calidore gtest_main)
gtest_discover_tests(TestShorelineMigration)
add_executable(TestSeaLevelViscoelastic TestSeaLevelViscoelastic.cpp)
target_link_libraries(TestSeaLevelViscoelastic PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSeaLevelViscoelastic)
add_executable(TestMonolithicBorder TestMonolithicBorder.cpp)
target_link_libraries(TestMonolithicBorder PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMonolithicBorder)

add_executable(TestProfileBorder TestProfileBorder.cpp)
target_link_libraries(TestProfileBorder PRIVATE Calidore gtest_main)
gtest_discover_tests(TestProfileBorder)

add_executable(TestEquilibriumPotential TestEquilibriumPotential.cpp)
target_link_libraries(TestEquilibriumPotential PRIVATE Calidore gtest_main)
gtest_discover_tests(TestEquilibriumPotential)

add_executable(TestRadialContinuation TestRadialContinuation.cpp)
target_link_libraries(TestRadialContinuation PRIVATE Calidore gtest_main)
gtest_discover_tests(TestRadialContinuation)

add_executable(TestHarmonicContinuation TestHarmonicContinuation.cpp)
target_link_libraries(TestHarmonicContinuation PRIVATE Calidore gtest_main)
gtest_discover_tests(TestHarmonicContinuation)

add_executable(TestFixedMass TestFixedMass.cpp)
target_link_libraries(TestFixedMass PRIVATE Calidore gtest_main)
gtest_discover_tests(TestFixedMass)

add_executable(TestFixedInventory TestFixedInventory.cpp)
target_link_libraries(TestFixedInventory PRIVATE Calidore gtest_main)
gtest_discover_tests(TestFixedInventory)

add_executable(TestHydrostaticFigure TestHydrostaticFigure.cpp)
target_link_libraries(TestHydrostaticFigure PRIVATE Calidore gtest_main)
calidore_discover_tests(TestHydrostaticFigure SLOW
    HydrostaticFigure.AUniformRotatingBallIsMaclaurinsSpheroid)

add_executable(TestNonlinearProfileFluid TestNonlinearProfileFluid.cpp)
target_link_libraries(TestNonlinearProfileFluid PRIVATE Calidore gtest_main)
calidore_discover_tests(TestNonlinearProfileFluid SLOW
    ThinOcean.TheWaterIsALoadAndItsMassIsKept
    Dims/RadialBenchmark.AUniformLoadAgainstTheIndependentCalculation/*)

add_executable(TestStaticLoveNumbers TestStaticLoveNumbers.cpp)
target_link_libraries(TestStaticLoveNumbers PRIVATE Calidore gtest_main)
calidore_discover_tests(TestStaticLoveNumbers SLOW
    Orders/StaticLoveNumbers.AgainstTheRadialCalculation/1)

add_executable(TestFluidEquationOfState TestFluidEquationOfState.cpp)
target_link_libraries(TestFluidEquationOfState PRIVATE Calidore gtest_main)
gtest_discover_tests(TestFluidEquationOfState)

add_executable(TestNonlinearStratifiedFluid TestNonlinearStratifiedFluid.cpp)
target_link_libraries(TestNonlinearStratifiedFluid PRIVATE Calidore gtest_main)
calidore_discover_tests(TestNonlinearStratifiedFluid SLOW
    Cases/StratifiedRadialBenchmark.AUniformLoadAgainstTheIndependentCalculation/2
    LayeredRadialBenchmark.ConvergesUnderRefinement)

add_executable(TestNonlinearInnerCore TestNonlinearInnerCore.cpp)
target_link_libraries(TestNonlinearInnerCore PRIVATE Calidore gtest_main)
calidore_discover_tests(TestNonlinearInnerCore SLOW
    Dimensions/InnerCoreRadialBenchmark.AUniformLoadAgainstTheIndependentCalculation/*
    NonlinearInnerCore.AnAsymmetricLoadAndTheGaugeOfTheRotation)

add_executable(TestMappedProfileFluid TestMappedProfileFluid.cpp)
target_link_libraries(TestMappedProfileFluid PRIVATE Calidore gtest_main)
calidore_discover_tests(TestMappedProfileFluid SLOW
    FreeRotation.TheStateConservesTheAngularMomentum
    FreeRotation.AnOceanAndIceWithTheRateFree
    FreeRotation.TaylorTestOfTheAdjointWithAnOceanAndIce
    FreeRotation.TheTangentsDerivativeWithEverything
    FreeRotation.TheSecondDerivativeOfTheSeasRiseWithoutAShore
    FreeRotation.ResidualAndTangentByDifferences
    FreeRotation.WithAThinOceanByDifferences
    FreeRotation.WithAHistoryTheAngularMomentumIsKeptAtEveryStep
    MappedInnerCore.BothClassesAgreeWithTheShapeInTheNodes
    Dims/MappedProfileFluid.BothClassesAgreeWhenTheBodyRotates/1
    Dims/MappedProfileFluid.TheNonlinearClassAgreesWithTheShapeInTheNodes/1)

add_executable(TestRotatingProfileFluid TestRotatingProfileFluid.cpp)
target_link_libraries(TestRotatingProfileFluid PRIVATE Calidore gtest_main)
calidore_discover_tests(TestRotatingProfileFluid SLOW
    RotatingOcean.TheWaterIsALoadInTheTurningFrame
    Dims/RotatingDim.ResidualAndTangentByDifferences/1
    RotatingProfileFluid.AUniformLoadAgainstTheIndependentCalculation)

add_executable(TestFreeRotationSolid TestFreeRotationSolid.cpp)
target_link_libraries(TestFreeRotationSolid PRIVATE Calidore gtest_main)
calidore_discover_tests(TestFreeRotationSolid SLOW
    FreeRotationSolid.AgainstTheGeneralisedDoor
    FreeRotationSolid.TheUsualTheoryWithTheWaterLoad)

add_executable(TestMappedReferenceState TestMappedReferenceState.cpp)
target_link_libraries(TestMappedReferenceState PRIVATE Calidore gtest_main)
gtest_discover_tests(TestMappedReferenceState)

add_executable(TestInnerCoreState TestInnerCoreState.cpp)
target_link_libraries(TestInnerCoreState PRIVATE Calidore gtest_main)
gtest_discover_tests(TestInnerCoreState)

add_executable(TestRotatingReferenceState TestRotatingReferenceState.cpp)
target_link_libraries(TestRotatingReferenceState PRIVATE Calidore gtest_main)
gtest_discover_tests(TestRotatingReferenceState)

add_executable(TestFluidForms TestFluidForms.cpp)
target_link_libraries(TestFluidForms PRIVATE Calidore gtest_main)
gtest_discover_tests(TestFluidForms)

add_executable(TestReferentialProfileFluid TestReferentialProfileFluid.cpp)
target_link_libraries(TestReferentialProfileFluid PRIVATE Calidore gtest_main)
calidore_discover_tests(TestReferentialProfileFluid SLOW
    ReferentialProfileFluid.StratifiedAgreesWithTheLevelBorder
    ReferentialProfileFluid.ContinuationAndComputedStress
    ReferentialProfileFluid.TheWaterLoadAgreesWithTheLevelBorder
    ReferentialProfileFluid.AgreesWithTheLevelBorder)

add_executable(TestReferenceEquilibriumStress TestReferenceEquilibriumStress.cpp)
target_link_libraries(TestReferenceEquilibriumStress PRIVATE Calidore gtest_main)
gtest_discover_tests(TestReferenceEquilibriumStress)

add_executable(TestSlipInterface TestSlipInterface.cpp)
target_link_libraries(TestSlipInterface PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSlipInterface)

add_executable(TestSlipProblem TestSlipProblem.cpp)
target_link_libraries(TestSlipProblem PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSlipProblem)

add_executable(TestBackground TestBackground.cpp)
target_link_libraries(TestBackground PRIVATE Calidore gtest_main)
gtest_discover_tests(TestBackground)

add_executable(TestEquilibriumFigures TestEquilibriumFigures.cpp)
target_link_libraries(TestEquilibriumFigures PRIVATE Calidore gtest_main)
calidore_discover_tests(TestEquilibriumFigures SLOW
    EquilibriumFigures.WholeBodyDerivativeAndEulerIdentity)

add_executable(TestRiesz TestRiesz.cpp)
target_link_libraries(TestRiesz PRIVATE Calidore gtest_main)
gtest_discover_tests(TestRiesz)

add_executable(TestDescent TestDescent.cpp)
target_link_libraries(TestDescent PRIVATE Calidore gtest_main)
gtest_discover_tests(TestDescent)

add_executable(TestReferentialProblem TestReferentialProblem.cpp)
target_link_libraries(TestReferentialProblem PRIVATE Calidore gtest_main)
calidore_discover_tests(TestReferentialProblem SLOW
    ReferentialProblem.FluidCoreLevelBorder3D)

add_executable(TestGeneralisedStiffness TestGeneralisedStiffness.cpp)
target_link_libraries(TestGeneralisedStiffness PRIVATE Calidore gtest_main)
gtest_discover_tests(TestGeneralisedStiffness)

add_executable(TestSlidingInterface TestSlidingInterface.cpp)
target_link_libraries(TestSlidingInterface PRIVATE Calidore gtest_main)
gtest_discover_tests(TestSlidingInterface)

add_executable(TestMixedProblemGauged TestMixedProblemGauged.cpp)
target_link_libraries(TestMixedProblemGauged PRIVATE Calidore gtest_main)
calidore_discover_tests(TestMixedProblemGauged SLOW
    MixedProblemGauged.Degree0MatchesDahlenWithLevelBorder3DOrder2)

add_executable(TestLevelBorderSources TestLevelBorderSources.cpp)
target_link_libraries(TestLevelBorderSources PRIVATE Calidore gtest_main)
gtest_discover_tests(TestLevelBorderSources)

# The examples that check themselves, as tests: a small case each, run
# where the tests run (for ../data), on four ranks in a parallel build.
function(calidore_example_test example)
    if(NOT TARGET ${example})
        return()
    endif()
    cmake_parse_arguments(arg "SLOW;SLOW_IN_SERIAL" "" "" ${ARGN})
    if(USE_MPI)
        add_test(NAME example_${example}_np4
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
                         $<TARGET_FILE:${example}>
                 WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
        if(arg_SLOW)
            set_tests_properties(example_${example}_np4
                                 PROPERTIES LABELS "slow")
        endif()
    else()
        add_test(NAME example_${example}
                 COMMAND $<TARGET_FILE:${example}>
                 WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
        if(arg_SLOW OR arg_SLOW_IN_SERIAL)
            set_tests_properties(example_${example} PROPERTIES LABELS "slow")
        endif()
    endif()
endfunction()

calidore_example_test(rotating_reference_state SLOW_IN_SERIAL)
calidore_example_test(rotating_earth_melting_ice SLOW)
calidore_example_test(rotating_earth_sea_level_kernels SLOW)
