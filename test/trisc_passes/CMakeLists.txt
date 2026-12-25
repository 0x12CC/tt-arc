arc_add_example(trisc_passes_arc trisc_passes_blackhole)

if(BUILD_TESTING)
    # Runs arc++ on a source that must fail to build, and checks the error.
    function(arc_add_build_failure name source pass_regex)
        add_test(NAME ${name}
            COMMAND $<TARGET_FILE:arc_driver> ${ARGN} "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
                -o "${CMAKE_CURRENT_BINARY_DIR}/${name}")
        set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${pass_regex}")
    endfunction()

    arc_add_build_failure(trisc_passes_capture_mismatch_ifdef capture_mismatch.cpp
        "captures different variables on trisc0 and trisc1" -c)
    arc_add_build_failure(trisc_passes_capture_mismatch_if_constexpr capture_mismatch.cpp
        "captures different variables on trisc0 and trisc1" -c -DARC_TEST_IF_CONSTEXPR)
    arc_add_build_failure(trisc_passes_missing_pass missing_pass.cpp
        "compute kernel missing_pass_compute is missing from the trisc2 pass" -c)
    # No TRISC support library defines the NoC functions, so the link of a
    # TRISC image fails. The regex leaves out the symbol, an ARC internal.
    arc_add_build_failure(trisc_passes_noc_in_compute noc_in_compute.cpp
        "error: undefined symbol: .*device-trisc[0-2]\\.o")
endif()
