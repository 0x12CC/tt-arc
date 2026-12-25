add_executable(device_info main.cpp)
target_link_libraries(device_info PRIVATE arc::runtime)

if(BUILD_TESTING)
    # Discovery finds a device only on hardware, and fails without one.
    if(ARC_TEST_HARDWARE)
        add_test(NAME device_info_hardware COMMAND device_info)
    endif()
    add_test(NAME device_info_missing_simulator COMMAND device_info --simulator "")
    set_tests_properties(device_info_missing_simulator PROPERTIES PASS_REGULAR_EXPRESSION
        "Device discovery failed: Simulator discovery requires an existing simulator path")
    if(ARC_blackhole_SIMULATOR)
        add_test(NAME device_info_blackhole
            COMMAND device_info --simulator "${ARC_blackhole_SIMULATOR}")
        set_tests_properties(device_info_blackhole PROPERTIES
            PASS_REGULAR_EXPRESSION "Architecture: blackhole" TIMEOUT 30)
    endif()
endif()
