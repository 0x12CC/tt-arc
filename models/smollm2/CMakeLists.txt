arc_add_test_suite(smollm2_ops DIRECTORY models/smollm2/test
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/ops.hpp")
arc_add_program(smollm2_decode_arc SOURCE decode/main.cpp
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/decode/kernels.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/decode/grid.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/model.hpp" "${CMAKE_CURRENT_SOURCE_DIR}/ops.hpp")
