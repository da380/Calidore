# The examples: one source per example, for both builds (a parallel
# program when MFEM has MPI, a serial one otherwise).
#
# The set is being rebuilt (README.md here); the former set is in
# parked/, which is not part of the build. An example that checks itself
# is run as a test: tests/CMakeLists.txt registers it (this directory is
# read before testing is enabled).

set(EXAMPLES
    rotating_reference_state
    rotating_earth_melting_ice
    rotating_earth_sea_level_kernels
)

foreach(ex IN LISTS EXAMPLES)
    add_executable(${ex} ${ex}.cpp)
    target_link_libraries(${ex} Calidore)
endforeach()
