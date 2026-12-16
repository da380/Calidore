# The examples: one source per example, for both builds (a parallel
# program when MFEM has MPI, a serial one otherwise).
#
# The set is being rebuilt (README.md here). Until its first programs
# land there is nothing to build; the former set is in parked/, which is
# not part of the build.

set(EXAMPLES
)

foreach(ex IN LISTS EXAMPLES)
    add_executable(${ex} ${ex}.cpp)
    target_link_libraries(${ex} Calidore)
endforeach()
