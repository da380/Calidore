# The gmsh meshes the examples and tests read are generated here, into the
# build tree's data/ directory, by the Python scripts in this directory
# (planetmodel driving gmsh). Nothing is written to the source tree.
#
# A Python able to `import planetmodel.mesh3d` and `import mfem.ser` (the
# aspherical meshes are written through PyMFEM) is needed, with planetmodel
# at least PLANETMODEL_MINIMUM_VERSION and below the next major version
# (the scripts are written to the 3.x interface, and the C++ library the
# build fetches is of the same series). MESHES_PYTHON
# names one; otherwise the root poetry environment (CALIDORE_POETRY_PYTHON,
# found by the top-level CMakeLists) is tried, then the Python found by
# CMake, and failing those a virtual environment is created under the
# build directory and planetmodel[meshing,mfem] is installed into it
# with pip (once).

set(MESHES_PYTHON "" CACHE FILEPATH
    "Python interpreter with planetmodel[meshing]; found or created if empty")
set(PLANETMODEL_MINIMUM_VERSION "3.0.0")
set(PLANETMODEL_NEXT_MAJOR "4")
set(PLANETMODEL_REQUIREMENT
    "planetmodel[meshing,mfem]>=${PLANETMODEL_MINIMUM_VERSION},<${PLANETMODEL_NEXT_MAJOR}" CACHE STRING
    "pip requirement installed into the build's venv when no suitable Python is found")

function(meshes_python_works python out_var)
    string(REPLACE "." ", " _minimum "${PLANETMODEL_MINIMUM_VERSION}")
    execute_process(
        COMMAND "${python}" -c "
import re
from importlib.metadata import version
import planetmodel.mesh3d, mfem.ser
found = tuple(int(n) for n in re.findall(r'\\d+', version('planetmodel'))[:3])
raise SystemExit(0 if (${_minimum}) <= found < (${PLANETMODEL_NEXT_MAJOR},) else 1)"
        RESULT_VARIABLE result OUTPUT_QUIET ERROR_QUIET)
    if(result EQUAL 0)
        set(${out_var} TRUE PARENT_SCOPE)
    else()
        set(${out_var} FALSE PARENT_SCOPE)
    endif()
endfunction()

if(NOT MESHES_PYTHON)
    set(_python "")
    if(CALIDORE_POETRY_PYTHON)
        meshes_python_works("${CALIDORE_POETRY_PYTHON}" _works)
        if(_works)
            set(_python "${CALIDORE_POETRY_PYTHON}")
        endif()
    endif()
    if(NOT _python)
        find_package(Python3 3.12 COMPONENTS Interpreter REQUIRED)
        meshes_python_works("${Python3_EXECUTABLE}" _works)
        if(_works)
            set(_python "${Python3_EXECUTABLE}")
        endif()
    endif()
    if(NOT _python)
        set(_venv "${CMAKE_BINARY_DIR}/meshes-venv")
        set(_python "${_venv}/bin/python")
        if(NOT EXISTS "${_python}")
            message(STATUS "Creating ${_venv} and installing ${PLANETMODEL_REQUIREMENT} "
                           "(no Python with planetmodel found; set MESHES_PYTHON to use one)")
            execute_process(COMMAND "${Python3_EXECUTABLE}" -m venv "${_venv}"
                            RESULT_VARIABLE _result)
            if(NOT _result EQUAL 0)
                message(FATAL_ERROR "could not create a virtual environment at ${_venv}")
            endif()
        endif()
        meshes_python_works("${_python}" _works)
        if(NOT _works)
            execute_process(COMMAND "${_python}" -m pip install --quiet
                                    "${PLANETMODEL_REQUIREMENT}"
                            RESULT_VARIABLE _result)
            if(NOT _result EQUAL 0)
                message(FATAL_ERROR
                    "pip could not install ${PLANETMODEL_REQUIREMENT} into ${_venv}; "
                    "install it yourself and pass -DMESHES_PYTHON=<python>, "
                    "or configure with -DGENERATE_MESHES=OFF")
            endif()
        endif()
    endif()
    set(MESHES_PYTHON "${_python}" CACHE FILEPATH
        "Python interpreter with planetmodel[meshing]; found or created if empty" FORCE)
endif()

meshes_python_works("${MESHES_PYTHON}" _works)
if(NOT _works)
    message(FATAL_ERROR "${MESHES_PYTHON} cannot import planetmodel.mesh3d (version "
                        "${PLANETMODEL_MINIMUM_VERSION} or later, below ${PLANETMODEL_NEXT_MAJOR}) and mfem.ser; install "
                        "${PLANETMODEL_REQUIREMENT} for it or unset MESHES_PYTHON")
endif()
message(STATUS "Meshes: generated with ${MESHES_PYTHON}")

set(MESHES_DIR "${CMAKE_BINARY_DIR}/data")
file(MAKE_DIRECTORY "${MESHES_DIR}")

# One knob for the whole set's resolution: every script is run with
# --scale MESHES_SCALE (a factor on all element sizes, smaller is
# finer). Changing it regenerates every mesh: the value is written to a
# stamp file (only when it changes) that every mesh depends on.
set(MESHES_SCALE "1" CACHE STRING
    "factor on every generated mesh's element sizes (smaller is finer)")
set(MESHES_SCALE_STAMP "${CMAKE_CURRENT_BINARY_DIR}/meshes_scale.txt")
set(_scale_stamp_content "")
if(EXISTS "${MESHES_SCALE_STAMP}")
    file(READ "${MESHES_SCALE_STAMP}" _scale_stamp_content)
endif()
if(NOT _scale_stamp_content STREQUAL "${MESHES_SCALE}\n")
    file(WRITE "${MESHES_SCALE_STAMP}" "${MESHES_SCALE}\n")
endif()

# meshes_add(<script> <output basename>... [MFEM] [ARGS <script arguments>...]
#            [DEPENDS <extra input files>...])
# One command per script run; its outputs are <basename>.msh and .json, or
# <basename>.mesh and .json for a script that writes MFEM's own format.
# DEPENDS names data files of this directory the script reads, so the mesh
# is regenerated when they change.
function(meshes_add script)
    cmake_parse_arguments(M "MFEM" "" "ARGS;DEPENDS" ${ARGN})
    if(M_MFEM)
        set(ext ".mesh")
    else()
        set(ext ".msh")
    endif()
    string(JOIN " " names ${M_UNPARSED_ARGUMENTS})
    set(outputs)
    foreach(name IN LISTS M_UNPARSED_ARGUMENTS)
        list(APPEND outputs "${MESHES_DIR}/${name}${ext}" "${MESHES_DIR}/${name}.json")
    endforeach()
    set(extra_deps)
    foreach(dep IN LISTS M_DEPENDS)
        list(APPEND extra_deps "${CMAKE_CURRENT_SOURCE_DIR}/${dep}")
    endforeach()
    add_custom_command(
        OUTPUT ${outputs}
        COMMAND "${MESHES_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/${script}"
                ${M_ARGS} --scale "${MESHES_SCALE}" --out "${MESHES_DIR}"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${script}"
                "${CMAKE_CURRENT_SOURCE_DIR}/common.py"
                "${MESHES_SCALE_STAMP}"
                ${extra_deps}
        WORKING_DIRECTORY "${CMAKE_BINARY_DIR}"
        COMMENT "Generating ${names} with ${script}"
        VERBATIM)
    set(MESHES_OUTPUTS ${MESHES_OUTPUTS} ${outputs} PARENT_SCOPE)
endfunction()

meshes_add(homogeneous_body.py disc_2d ARGS --preset disc)
meshes_add(homogeneous_body.py ball_3d ARGS --preset ball)
meshes_add(homogeneous_body.py disc_buffer_2d ARGS --preset disc-buffer)
meshes_add(homogeneous_body.py disc_buffer_wide_2d
                               ARGS --preset disc-buffer-wide)
meshes_add(homogeneous_body.py ball_buffer_3d ARGS --preset ball-buffer)
meshes_add(homogeneous_body.py ball_buffer_coarse_3d
                               ARGS --preset ball-buffer-coarse)
meshes_add(cubed_sphere.py     ball_buffer_hex_3d MFEM)
meshes_add(offset_disc.py      offset_disc_2d)
meshes_add(faulted_box.py      faulted_box_2d faulted_box_3d ARGS --all)
meshes_add(faulted_box.py      faulted_box_2d_flat faulted_box_3d_flat
                               ARGS --all --topography flat --name flat)
meshes_add(earth_coastlines.py earth_coastlines
                               ARGS --field earth
                               DEPENDS ice7g_topography_lmax64.npz)
meshes_add(earth_coastlines.py fingerprint_ring_3d ARGS --field analytic)
meshes_add(earth_analytic_shore.py earth_fluidcore_shore_3d)
meshes_add(layered_earth.py    earth_fluidcore_2d
                               earth_innercore_2d
                               earth_fluidcore_3d
                               earth_innercore_3d
                               ARGS --all --shape none)
meshes_add(layered_earth.py    earth_fluidcore_flat_2d
                               earth_fluidcore_flat_3d
                               earth_innercore_flat_2d
                               earth_innercore_flat_3d
                               earth_fluidcore_cmbtopo_2d
                               earth_fluidcore_cmbtopo_3d
                               earth_innercore_cmbtopo_2d
                               earth_innercore_cmbtopo_3d
                               earth_fluidcore_cmbbump_2d
                               earth_fluidcore_cmbbump_3d
                               earth_innercore_cmbbump_2d
                               earth_innercore_cmbbump_3d
                               MFEM ARGS --all --shape shaped)
meshes_add(aspherical_body.py  aspherical_2d aspherical_buffer_2d
                               aspherical_3d aspherical_buffer_3d
                               aspherical_fluid_core_buffer_2d
                               spherical_fluid_core_buffer_2d
                               aspherical_fluid_core_buffer_3d
                               spherical_fluid_core_buffer_3d
                               MFEM ARGS --all)

add_custom_target(meshes ALL DEPENDS ${MESHES_OUTPUTS})
