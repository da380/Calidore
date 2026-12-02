# 3.26 for $<BUILD_LOCAL_INTERFACE:...> (which keeps FetchContent'd
# dependencies out of the installed export set); planetmodel needs 3.24.
cmake_minimum_required(VERSION 3.26)

project(
    Calidore
    VERSION 0.0.1
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Prohibit in-source builds
if ("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_BINARY_DIR}")
  message(FATAL_ERROR "In-source builds are prohibited.")
endif ("${CMAKE_SOURCE_DIR}" STREQUAL "${CMAKE_BINARY_DIR}")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Import MFEM. The following variables can be used to help CMake find MFEM:
#  * MFEM_DIR - absolute path to the MFEM build or install prefix.
#  * mfem_DIR - absolute path to where MFEMConfig.cmake is.
message(STATUS "Looking for mfem ...")
set(MFEM_DIR "" CACHE PATH "Path to the MFEM build or install prefix.")
if (MFEM_DIR)
    find_package(mfem REQUIRED NAMES MFEM HINTS "${MFEM_DIR}"
                "${mfem_DIR}/lib/cmake/mfem" NO_DEFAULT_PATH)
else()
    find_package(mfem CONFIG REQUIRED NAMES MFEM)
endif()
message(STATUS "Found mfem config in: ${mfem_DIR} (version ${MFEM_VERSION})")

# With an mfem built for CUDA, the sources that hold device kernels are
# compiled by the CUDA compiler (src/CMakeLists.txt marks them); the rest
# of the library is host code and is compiled as always.
if(MFEM_USE_CUDA)
    if(NOT CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
    endif()
    enable_language(CUDA)
    # The CUDA compiler's newest dialect; the sources it compiles keep to it.
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()
# v4.10 is the reference version (CI); v4.9 is the oldest known to pass the
# full test suite (see README, Installation).
if(MFEM_VERSION VERSION_LESS 4.9)
    message(FATAL_ERROR "MFEM ${MFEM_VERSION} is too old: Calidore needs MFEM "
                        ">= 4.9 (v4.10 is the reference version).")
endif()



# Add MPI if needed.
option(USE_MPI "Use MPI library" OFF)
if(USE_MPI)
    enable_language(C)
    # Prefer the mpiexec that sits next to the MPI compiler wrapper (e.g. a
    # PETSc-installed MPICH), so that ctest launches with the same MPI the
    # code links against rather than whatever mpiexec is first on PATH.
    if(NOT MPIEXEC_EXECUTABLE)
        get_filename_component(_mpi_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
        if(EXISTS "${_mpi_bin_dir}/mpiexec")
            set(MPIEXEC_EXECUTABLE "${_mpi_bin_dir}/mpiexec" CACHE FILEPATH
                "MPI launcher (taken from the compiler wrapper's directory)")
        endif()
    endif()
    find_package(MPI REQUIRED)
    # (CMAKE_CXX_COMPILER is always set after project(), so it cannot be
    # defaulted from MFEM here; pass -DCMAKE_CXX_COMPILER at configure
    # time to match MFEM's compiler, as INSTALL.md describes.)
endif()


# planetmodel's C++ library (header-only): the mesh manifest and JSON
# readers, the model file (over netCDF-C) and the radial readers. netCDF-C
# is found by its CMake config or by pkg-config. A parallel build whose MPI
# prefix ships its own libnetcdf (a PETSc install does, built against
# parallel HDF5) must link that copy — the system library clashes with it
# on the rpath — so when that prefix has a netcdf.pc, the system CMake
# config is skipped and pkg-config is pointed at the prefix.
include(FetchContent)
FetchContent_Declare(planetmodel
    GIT_REPOSITORY https://github.com/da380/planetmodel.git
    GIT_TAG        v3.0.0
    SOURCE_SUBDIR  cpp)
if(USE_MPI)
    get_filename_component(_mpi_bin_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(_mpi_prefix "${_mpi_bin_dir}" DIRECTORY)
    if(EXISTS "${_mpi_prefix}/lib/pkgconfig/netcdf.pc")
        set(CMAKE_DISABLE_FIND_PACKAGE_netCDF TRUE)
        set(ENV{PKG_CONFIG_PATH}
            "${_mpi_prefix}/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}")
        message(STATUS
            "netCDF-C: taken from the MPI prefix ${_mpi_prefix}")
    endif()
endif()
# NumericConcepts (fetched transitively, through Interpolation) honours
# the deprecated unprefixed spellings BUILD_TESTS and BUILD_DOCS, so this
# project's settings would leak into it: its tests would join this suite,
# and its doc target collides with this project's. The two cache entries
# are hidden while the dependencies configure and restored afterwards.
if(DEFINED CACHE{BUILD_TESTS})
    set(_saved_build_tests "$CACHE{BUILD_TESTS}")
    unset(BUILD_TESTS CACHE)
endif()
if(DEFINED CACHE{BUILD_DOCS})
    set(_saved_build_docs "$CACHE{BUILD_DOCS}")
    unset(BUILD_DOCS CACHE)
endif()
FetchContent_MakeAvailable(planetmodel)
if(DEFINED _saved_build_tests)
    set(BUILD_TESTS "${_saved_build_tests}" CACHE BOOL "Build the test programs")
endif()
if(DEFINED _saved_build_docs)
    set(BUILD_DOCS "${_saved_build_docs}" CACHE BOOL "Build documentation")
endif()


# Set up the library
add_library(${PROJECT_NAME} STATIC)

# Add in linked libraries.
if(USE_MPI)
    target_link_libraries(${PROJECT_NAME} PUBLIC mfem MPI::MPI_CXX )
else()
    target_link_libraries(${PROJECT_NAME} PUBLIC mfem)
endif()
# $<BUILD_LOCAL_INTERFACE:...> keeps planetmodel (a FetchContent'd target,
# in no export set of its own) out of the installed Calidore export.
target_link_libraries(${PROJECT_NAME}
    PUBLIC $<BUILD_LOCAL_INTERFACE:planetmodel::planetmodel>)


# Add in the source files. 
add_subdirectory(src)

# The Python tooling — mesh generation (meshes/), the benchmark scripts
# (benchmarks/) and the earth-data tools (earth_data/) — shares one
# poetry environment, the project of the repository root (pyproject.toml
# here; `poetry install` once, see INSTALL.md). It is looked for once
# here and is the default for MESHES_PYTHON, BENCHMARKS_PYTHON and
# EARTH_DATA_PYTHON, each of which still overrides it individually.
set(CALIDORE_POETRY_PYTHON "")
find_program(POETRY_EXECUTABLE poetry)
if(POETRY_EXECUTABLE)
    execute_process(
        COMMAND "${POETRY_EXECUTABLE}" -C "${CMAKE_SOURCE_DIR}" env info -p
        OUTPUT_VARIABLE _venv OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET RESULT_VARIABLE _result)
    if(_result EQUAL 0 AND EXISTS "${_venv}/bin/python")
        set(CALIDORE_POETRY_PYTHON "${_venv}/bin/python")
        message(STATUS "Python tooling: the poetry environment ${_venv}")
    endif()
endif()

# Optionally build examples.
option(BUILD_EXAMPLES "Build the example programs" OFF)
if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Optionally build the benchmarks.
option(BUILD_BENCHMARKS "Build the benchmark programs" OFF)
if(BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# Earth-data launchers (Python; scripts stay in source, run in build).
add_subdirectory(earth_data)

# Optionally build tests
option(BUILD_TESTS "Build the test programs" OFF)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()



# The examples and tests read their meshes from <build>/data: the small
# MFEM-native meshes are copied there from data/, and the gmsh meshes are
# generated there by the Python scripts in meshes/ (see meshes/CMakeLists.txt).
if(BUILD_EXAMPLES OR BUILD_TESTS)
    set(_generate_meshes_default ON)
else()
    set(_generate_meshes_default OFF)
endif()
option(GENERATE_MESHES
       "Generate the gmsh meshes in <build>/data with planetmodel (needs Python)"
       ${_generate_meshes_default})

if(BUILD_EXAMPLES OR BUILD_TESTS)
    add_custom_target(CopyData
            COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/data
            COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/data ${CMAKE_BINARY_DIR}/data
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
            )
    add_dependencies(Calidore CopyData)
endif()
if(GENERATE_MESHES)
    add_subdirectory(meshes)
    if(TARGET CopyData)
        add_dependencies(CopyData meshes)
    endif()
endif()

# Add standard install locations. 
include(GNUInstallDirs)

target_include_directories(
    ${PROJECT_NAME}
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# Install the library (headers and library file)
install(TARGETS Calidore 
        EXPORT CalidoreTargets
        DESTINATION lib)
install(DIRECTORY include/
        DESTINATION include)


# Create the CMake package configuration file
install(EXPORT CalidoreTargets        
        FILE CalidoreTargets.cmake
        DESTINATION lib/cmake/Calidore)

include(CMakePackageConfigHelpers)        


set(INCLUDE_INSTALL_DIRS ${PROJECT_BINARY_DIR})

set(LIB_INSTALL_DIR ${PROJECT_BINARY_DIR})
configure_package_config_file(${CMAKE_CURRENT_SOURCE_DIR}/Config.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/CalidoreConfig.cmake"
  INSTALL_DESTINATION "lib/cmake/Calidore"
  NO_SET_AND_CHECK_MACRO
  NO_CHECK_REQUIRED_COMPONENTS_MACRO  
  )

write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/CalidoreConfigVersion.cmake"
  VERSION "${Calidore_VERSION_MAJOR}.${Calidore_VERSION_MINOR}"
  COMPATIBILITY AnyNewerVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/CalidoreConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/CalidoreConfigVersion.cmake
  DESTINATION lib/cmake/Calidore
  )

export(EXPORT CalidoreTargets
  FILE "${CMAKE_CURRENT_BINARY_DIR}/CalidoreTargets.cmake"
)


option(BUILD_DOCS "Build documentation" OFF)

if(BUILD_DOCS)

find_package(Doxygen)

if (DOXYGEN_FOUND)
    # The documentation is written to <build>/doc.
    set(DOXYGEN_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/doc")

    # The MathJax configuration is copied next to the HTML output.
    set(MATHJAX_CONFIG_JS_SRC "${CMAKE_SOURCE_DIR}/doc/doxygen/mathjax_config.js")
    set(MATHJAX_CONFIG_JS_DST "${DOXYGEN_OUTPUT_DIRECTORY}/mathjax_config.js")

    add_custom_command(
        OUTPUT "${MATHJAX_CONFIG_JS_DST}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${DOXYGEN_OUTPUT_DIRECTORY}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MATHJAX_CONFIG_JS_SRC}" "${MATHJAX_CONFIG_JS_DST}"
        COMMENT "Copying MathJax configuration file."
        VERBATIM
    )    

    # Doxygen PREDEFINED macros; the parallel classes are documented only
    # in an MPI build.
    set(DOXYGEN_PREDEFINED_MACROS "DOXYGEN_SHOULD_PARSE_THIS")
    set(DOXYGEN_PREDEFINED_MACROS "${DOXYGEN_PREDEFINED_MACROS} DOXYGEN_ONLY")
    
    if(USE_MPI)
        set(DOXYGEN_PREDEFINED_MACROS "${DOXYGEN_PREDEFINED_MACROS} MFEM_USE_MPI=1")
    endif()

    configure_file(
        "${CMAKE_SOURCE_DIR}/doc/doxygen/Doxyfile.in"
        "${CMAKE_BINARY_DIR}/Doxyfile"
        @ONLY
    )

    # Target `doc`, part of the default build when BUILD_DOCS is on.
    add_custom_target(
        doc
        ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "${DOXYGEN_OUTPUT_DIRECTORY}"
        COMMAND ${DOXYGEN_EXECUTABLE} Doxyfile
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        COMMENT "Generating Doxygen documentation..."
        DEPENDS "${MATHJAX_CONFIG_JS_DST}"
    )

    # Install the generated html/ itself (installing the whole output
    # directory would nest html/doc/html).
    install(DIRECTORY "${DOXYGEN_OUTPUT_DIRECTORY}/html"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}"
            COMPONENT Development
    )

else()
    message(STATUS "Doxygen not found. Documentation will not be generated.")
endif()

endif()




