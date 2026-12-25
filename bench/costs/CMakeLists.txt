arc_add_program(costs_arc)
# The same measurements with every compute kernel in float32 DST, in an image
# of its own (see main.cpp).
arc_add_program(costs_arc_float32 ARGUMENTS -DARC_COSTS_FLOAT32)
# matmul_tiles at each math_fidelity, in an image of its own (see main.cpp).
arc_add_program(costs_arc_fidelities ARGUMENTS -DARC_COSTS_FIDELITIES)
