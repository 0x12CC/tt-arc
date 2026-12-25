cmake_minimum_required(VERSION 3.28)
set(CMAKE_COLOR_DIAGNOSTICS ON)
project(arc VERSION 0.1.0 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(LLVM CONFIG REQUIRED)
find_package(Clang CONFIG REQUIRED)
include(AddLLVM)
set(ARC_CLANG "${LLVM_TOOLS_BINARY_DIR}/clang")

# Device toolchain: RISC-V sysroot headers for the device half of each source
find_path(ARC_DEVICE_SYSROOT include/stdlib.h
    HINTS /usr/local/riscv32-unknown-elf /usr/riscv64-unknown-elf
          /usr/libexec/tt-metalium/runtime/sfpi/compiler/riscv-tt-elf
    DOC "RISC-V newlib/libstdc++ sysroot used only for target parsing")
if(NOT ARC_DEVICE_SYSROOT)
    message(FATAL_ERROR "Set ARC_DEVICE_SYSROOT to a RISC-V C/C++ sysroot")
endif()
file(GLOB cxx_versions LIST_DIRECTORIES true "${ARC_DEVICE_SYSROOT}/include/c++/*")
list(SORT cxx_versions COMPARE NATURAL ORDER DESCENDING)
if(NOT cxx_versions)
    message(FATAL_ERROR "No target C++ headers in ARC_DEVICE_SYSROOT/include/c++")
endif()
list(GET cxx_versions 0 default_cxx_include)
set(ARC_DEVICE_CXX_INCLUDE "${default_cxx_include}" CACHE PATH "Target C++ headers")
find_path(ARC_DEVICE_CXX_CONFIG_INCLUDE bits/c++config.h
    HINTS "${ARC_DEVICE_CXX_INCLUDE}/riscv-tt-elf"
          "${ARC_DEVICE_CXX_INCLUDE}/riscv32-unknown-elf"
          "${ARC_DEVICE_CXX_INCLUDE}/riscv64-unknown-elf"
    REQUIRED NO_DEFAULT_PATH)
set(ARC_TARGET_FLAGS --target=riscv32-unknown-elf -march=rv32im -mabi=ilp32)
set(ARC_DEVICE_FLAGS ${ARC_TARGET_FLAGS} -std=c++23 -nostdinc++
    "--sysroot=${ARC_DEVICE_SYSROOT}"
    "-isystem${ARC_DEVICE_CXX_INCLUDE}"
    "-isystem${ARC_DEVICE_CXX_CONFIG_INCLUDE}"
    "-isystem${ARC_DEVICE_SYSROOT}/include"
    "-I${PROJECT_SOURCE_DIR}/include"
    "-I${PROJECT_SOURCE_DIR}/src/compiler"
    -ffreestanding -fno-exceptions -fno-rtti -fno-threadsafe-statics
    -fno-stack-protector -fno-unwind-tables -fno-asynchronous-unwind-tables
    -O2 -Wall -Wextra -Werror)
file(GLOB_RECURSE arc_headers CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/include/arc/*.hpp")

# Device support linked into every device image
set(arc_link_support "${PROJECT_BINARY_DIR}/device-link")
set(device_src "${PROJECT_SOURCE_DIR}/src/device")
file(MAKE_DIRECTORY "${arc_link_support}")
set(arc_device_headers "${PROJECT_SOURCE_DIR}/src/compiler/blackhole_target.hpp"
    "${device_src}/blackhole_abi.hpp" "${device_src}/blackhole_device.hpp"
    "${device_src}/blackhole_tensix.hpp" ${arc_headers})
set(arc_device_support "${arc_link_support}/support.bc" "${arc_link_support}/start.o"
    "${arc_link_support}/memory.o")
add_custom_command(OUTPUT "${arc_link_support}/support.bc" "${arc_link_support}/start.o"
    COMMAND ${ARC_CLANG} ${ARC_DEVICE_FLAGS} -emit-llvm
        -c "${device_src}/blackhole.cpp" -o "${arc_link_support}/support.bc"
    COMMAND ${ARC_CLANG} ${ARC_TARGET_FLAGS} -c
        "${device_src}/start.S" -o "${arc_link_support}/start.o"
    DEPENDS "${device_src}/blackhole.cpp" "${device_src}/start.S" ${arc_device_headers}
    VERBATIM)
# Compute support, built once per TRISC. Each build does that TRISC's part of
# every compute operation.
foreach(trisc 0 1 2)
    set(output "${arc_link_support}/support-trisc${trisc}.bc")
    add_custom_command(OUTPUT "${output}"
        COMMAND ${ARC_CLANG} ${ARC_DEVICE_FLAGS} -DARC_TRISC=${trisc} -emit-llvm
            -c "${device_src}/blackhole_compute.cpp" -o "${output}"
        DEPENDS "${device_src}/blackhole_compute.cpp" ${arc_device_headers}
        VERBATIM)
    list(APPEND arc_device_support "${output}")
endforeach()
# memcpy, memmove, memset, and memcmp, which every device image links lazily.
# -fno-builtin stops Clang turning their loops into calls to themselves.
add_custom_command(OUTPUT "${arc_link_support}/memory.o"
    COMMAND ${ARC_CLANG} ${ARC_DEVICE_FLAGS} -fno-builtin -Os
        -c "${device_src}/memory.cpp" -o "${arc_link_support}/memory.o"
    DEPENDS "${device_src}/memory.cpp"
    VERBATIM)
add_custom_target(arc_link_support DEPENDS ${arc_device_support})

# Compiler plugin and arc++, whose link mode is the linker wrapper. They include
# blackhole_target.hpp and tool_support.hpp from their own directory and never
# see src/device.
add_llvm_pass_plugin(llvmARC src/compiler/plugin.cpp)
target_include_directories(llvmARC SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
target_compile_definitions(llvmARC PRIVATE ${LLVM_DEFINITIONS})
if(APPLE)
    target_link_options(llvmARC PRIVATE -undefined dynamic_lookup)
endif()

add_executable(arc_driver src/compiler/driver.cpp src/compiler/linker_wrapper.cpp
    src/compiler/tool_support.hpp)
set_target_properties(arc_driver PROPERTIES OUTPUT_NAME "arc++")
target_include_directories(arc_driver SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
target_link_libraries(arc_driver PRIVATE clangDriver clangFrontend LLVMCore LLVMBitReader
    LLVMBitWriter LLVMObject LLVMLinker LLVMPasses LLVMTransformUtils LLVMipo LLVMSupport)
target_compile_definitions(arc_driver PRIVATE
    "ARC_CLANG_EXECUTABLE=\"${ARC_CLANG}\""
    "ARC_DEFAULT_INCLUDE=\"${PROJECT_SOURCE_DIR}/include\""
    "ARC_PLUGIN_FILENAME=\"llvmARC${CMAKE_SHARED_MODULE_SUFFIX}\""
    "ARC_DEFAULT_SYSROOT=\"${ARC_DEVICE_SYSROOT}\""
    "ARC_DEFAULT_CXX_INCLUDE=\"${ARC_DEVICE_CXX_INCLUDE}\""
    "ARC_DEFAULT_CXX_CONFIG=\"${ARC_DEVICE_CXX_CONFIG_INCLUDE}\""
    "ARC_ARGUMENTS_LIBRARY=\"$<TARGET_FILE:arc_arguments>\""
    "ARC_DEVICE_SUPPORT=\"${arc_link_support}/support.bc\""
    "ARC_DEVICE_COMPUTE_SUPPORT_PREFIX=\"${arc_link_support}/support-\""
    "ARC_DEVICE_STARTUP=\"${arc_link_support}/start.o\""
    "ARC_DEVICE_MEMORY=\"${arc_link_support}/memory.o\""
    "ARC_DEVICE_SCRIPT=\"${PROJECT_SOURCE_DIR}/src/device/blackhole.ld\"")
add_dependencies(arc_driver llvmARC arc_arguments arc_link_support)

# Runtime
add_library(arc_arguments STATIC src/runtime/kernel_arguments.cpp)
add_library(arc::arguments ALIAS arc_arguments)
target_include_directories(arc_arguments PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

find_package(fmt CONFIG REQUIRED)
find_package(umd CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
add_library(arc STATIC
    include/arc/arc.hpp
    src/runtime/buffer.cpp
    src/runtime/context.cpp
    src/runtime/queue.cpp
    src/runtime/device.cpp
)
add_library(arc::runtime ALIAS arc)
# arc::arguments provides the public include directory.
target_include_directories(arc PRIVATE "${device_src}" "${PROJECT_SOURCE_DIR}/src/compiler")
target_link_libraries(arc PRIVATE umd::tt-umd nlohmann_json::nlohmann_json
    PUBLIC arc::arguments)
target_compile_definitions(arc_driver PRIVATE
    "ARC_RUNTIME_LIBRARY=\"$<TARGET_FILE:arc>\""
    "ARC_UMD_LIBRARY=\"$<TARGET_FILE:umd::tt-umd>\""
    "ARC_UMD_LIBRARY_DIR=\"$<TARGET_FILE_DIR:umd::tt-umd>\"")
add_dependencies(arc_driver arc)

# End-to-end tests
include(CTest)
# The test programs include headers from test/common.
file(GLOB arc_test_headers CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/test/common/*.hpp")
set(ARC_EXAMPLE_DEPENDS arc_driver llvmARC arc arc_arguments ${arc_headers}
    ${arc_device_support} "${device_src}/blackhole.ld" ${arc_test_headers})
if(BUILD_TESTING)
    find_file(ARC_blackhole_SIMULATOR NAMES libttsim.so
        PATHS /opt/tenstorrent/ttsim/blackhole NO_DEFAULT_PATH)
    # The feature suites use Catch2. CMake uses an installed Catch2 if
    # find_package finds one, and downloads the pinned version otherwise.
    include(FetchContent)
    FetchContent_Declare(Catch2 GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.16.1 GIT_SHALLOW TRUE EXCLUDE_FROM_ALL SYSTEM
        FIND_PACKAGE_ARGS 3.16.1)
    FetchContent_MakeAvailable(Catch2)
    if(catch2_SOURCE_DIR)
        list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
    endif()
    include(Catch)
endif()

option(ARC_TEST_HARDWARE "Run device tests on local hardware, not the simulator" OFF)

# Builds SOURCE (main.cpp by default) with arc++ into bin/<name> and sets
# ARC_PROGRAM to its path. DEPENDS lists the headers the source includes
# from outside include/arc and test/common. ARGUMENTS adds arc++ arguments
# after the source, such as include paths and libraries. DIRECTORY, a path
# from the project's root, takes the source from that directory and puts
# bin/<name> in its build directory, in place of the current ones.
function(arc_add_program name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "SOURCE;DIRECTORY" "DEPENDS;ARGUMENTS")
    if(NOT arg_SOURCE)
        set(arg_SOURCE main.cpp)
    endif()
    set(source_dir "${CMAKE_CURRENT_SOURCE_DIR}")
    set(bin "${CMAKE_CURRENT_BINARY_DIR}/bin")
    if(arg_DIRECTORY)
        set(source_dir "${PROJECT_SOURCE_DIR}/${arg_DIRECTORY}")
        set(bin "${PROJECT_BINARY_DIR}/${arg_DIRECTORY}/bin")
    endif()
    set(executable "${bin}/${name}${CMAKE_EXECUTABLE_SUFFIX}")
    add_custom_command(OUTPUT "${executable}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${bin}"
        COMMAND $<TARGET_FILE:arc_driver> -O2
            "${source_dir}/${arg_SOURCE}" ${arg_ARGUMENTS} -o "${executable}"
        DEPENDS "${source_dir}/${arg_SOURCE}" ${arg_DEPENDS} ${ARC_EXAMPLE_DEPENDS}
        VERBATIM COMMAND_EXPAND_LISTS)
    add_custom_target(${name} ALL DEPENDS "${executable}")
    set(ARC_PROGRAM "${executable}" PARENT_SCOPE)
endfunction()

# Sets <out> to the ctest properties of a device test, or to an empty list
# if this configuration does not run it. Device tests run on local hardware
# with ARC_TEST_HARDWARE, otherwise on the Blackhole simulator if CMake
# found it. Other arguments are ignored.
# Workaround for ttsim v1.11.5: SIMULATOR_TRAPS marks a test whose kernel
# fails on the device. The failed RISC executes ebreak, which ttsim does
# not implement, so on the simulator the test passes when ttsim aborts on
# it. Hardware still checks the error the test expects.
# Workaround for ttsim's speed: HARDWARE_ONLY registers the test only with
# ARC_TEST_HARDWARE, for a test that waits out the launch deadline, which is
# a minute on a simulator.
function(arc_device_test_properties out)
    cmake_parse_arguments(PARSE_ARGV 1 arg "SIMULATOR_TRAPS;HARDWARE_ONLY" "TIMEOUT" "")
    set(${out} "" PARENT_SCOPE)
    if(NOT BUILD_TESTING OR (arg_HARDWARE_ONLY AND NOT ARC_TEST_HARDWARE))
        return()
    endif()
    if(ARC_TEST_HARDWARE)
        set(properties LABELS hardware)
    elseif(ARC_blackhole_SIMULATOR)
        set(properties LABELS simulator
            ENVIRONMENT "ARC_SIMULATOR_PATH=${ARC_blackhole_SIMULATOR}")
    else()
        return()
    endif()
    if(arg_SIMULATOR_TRAPS AND NOT ARC_TEST_HARDWARE)
        list(APPEND properties
            PASS_REGULAR_EXPRESSION "UnsupportedFunctionality: rv32_ecall_ebreak")
    endif()
    # Workaround for ttsim's speed: a simulator's launch deadline is 60
    # seconds, against 10 on hardware.
    if(NOT arg_TIMEOUT AND ARC_TEST_HARDWARE)
        set(arg_TIMEOUT 60)
    elseif(NOT arg_TIMEOUT)
        set(arg_TIMEOUT 120)
    endif()
    set(${out} ${properties} TIMEOUT ${arg_TIMEOUT} RUN_SERIAL TRUE PARENT_SCOPE)
endfunction()

# Runs COMMAND as a device test. The options are arc_device_test_properties'.
function(arc_add_device_test name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "SIMULATOR_TRAPS;HARDWARE_ONLY" "TIMEOUT" "COMMAND")
    arc_device_test_properties(properties ${ARGN})
    if(properties)
        add_test(NAME ${name} COMMAND ${arg_COMMAND})
        set_tests_properties(${name} PROPERTIES ${properties})
    endif()
endfunction()

# Builds the Catch2 suite in <directory>/test_<name>.cpp into
# <directory>/bin/test_<name> and runs each TEST_CASE as a device test
# named <name>_<case>, in its own process, because a failed launch ends the
# queue's context. A case tagged [hardware_only] is a HARDWARE_ONLY test.
# DIRECTORY, a path from the project's root, defaults to test/<name>.
# DEPENDS is as for arc_add_program.
# Workaround for ttsim v1.11.5: ttsim aborts the process when a kernel
# executes ebreak, so a case tagged [simulator_traps] is a SIMULATOR_TRAPS
# test.
function(arc_add_test_suite name)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "DIRECTORY" "DEPENDS")
    if(NOT BUILD_TESTING)
        return()
    endif()
    if(NOT arg_DIRECTORY)
        set(arg_DIRECTORY test/${name})
    endif()
    set(includes
        "$<FILTER:$<TARGET_PROPERTY:Catch2::Catch2,INTERFACE_INCLUDE_DIRECTORIES>,INCLUDE,.>")
    set(libraries $<TARGET_FILE:Catch2::Catch2WithMain> $<TARGET_FILE:Catch2::Catch2>)
    arc_add_program(test_${name} SOURCE test_${name}.cpp DIRECTORY ${arg_DIRECTORY}
        DEPENDS ${arg_DEPENDS} ${libraries}
        ARGUMENTS "-isystem$<JOIN:${includes},;-isystem>" ${libraries})
    # catch_discover_tests takes the program from an executable target,
    # which arc_add_program's custom target is not. Without a build step,
    # discovery runs when ctest starts, in PRE_TEST mode.
    add_executable(${name}_cases IMPORTED)
    set_target_properties(${name}_cases PROPERTIES IMPORTED_LOCATION "${ARC_PROGRAM}")
    arc_device_test_properties(properties)
    arc_device_test_properties(trap_properties SIMULATOR_TRAPS)
    arc_device_test_properties(hardware_properties HARDWARE_ONLY)
    # Adjacent terms of a Catch2 test spec must all match.
    if(properties)
        catch_discover_tests(${name}_cases TEST_SPEC "~[simulator_traps]~[hardware_only]"
            TEST_PREFIX "${name}_" PROPERTIES ${properties}
            DISCOVERY_MODE PRE_TEST SKIP_IS_FAILURE)
        catch_discover_tests(${name}_cases TEST_SPEC "[simulator_traps]~[hardware_only]"
            TEST_PREFIX "${name}_" PROPERTIES ${trap_properties}
            DISCOVERY_MODE PRE_TEST SKIP_IS_FAILURE)
    endif()
    if(hardware_properties)
        catch_discover_tests(${name}_cases TEST_SPEC "[hardware_only]"
            TEST_PREFIX "${name}_" PROPERTIES ${hardware_properties}
            DISCOVERY_MODE PRE_TEST SKIP_IS_FAILURE)
    endif()
endfunction()

# Builds a ported example and runs it as a device test. Each example prints
# its pass or fail message and exits non-zero when its check fails. The
# test passes on a zero exit only: a pass regex would make ctest ignore the
# exit code, so a crash after the message would pass. DIRECTORY is as for
# arc_add_program.
function(arc_add_example name test_name)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "DIRECTORY" "")
    arc_add_program(${name} DIRECTORY ${arg_DIRECTORY})
    arc_add_device_test(${test_name} COMMAND "${ARC_PROGRAM}")
endfunction()

# The ports of tt-metal's programming examples: test/<port>/main.cpp
# builds into <port>_arc, which runs as <port>_blackhole. The dram port
# keeps the name of upstream's loopback example.
foreach(port IN ITEMS dram dram_cb_cpu eltwise_binary eltwise_sfpu custom_sfpi_add
        custom_sfpi_smoothstep matmul_single_core matmul_multi_core matmul_multicore_reuse
        matmul_multicore_reuse_mcast)
    set(test_name ${port}_blackhole)
    if(port STREQUAL "dram")
        set(test_name dram_loopback_blackhole)
    endif()
    arc_add_example(${port}_arc ${test_name} DIRECTORY test/${port})
endforeach()
# Every test/<suite>/test_<suite>.cpp is a Catch2 suite.
file(GLOB suites CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/test/*/test_*.cpp")
foreach(source IN LISTS suites)
    get_filename_component(suite "${source}" DIRECTORY)
    get_filename_component(suite "${suite}" NAME)
    if(suite STREQUAL "context")
        arc_add_test_suite(context
            DEPENDS "${PROJECT_SOURCE_DIR}/src/compiler/blackhole_target.hpp")
    else()
        arc_add_test_suite(${suite})
    endif()
endforeach()
add_subdirectory(test/device_info)
add_subdirectory(test/float32_image)
add_subdirectory(test/trisc_passes)
add_subdirectory(bench/costs)
add_subdirectory(models/smollm2)
