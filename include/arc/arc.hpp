#pragma once

#include "detail/accessor.hpp"
#include "detail/bfp8.hpp"
#include "detail/buffer.hpp"
#include "detail/circular_buffer.hpp"
#include "detail/compute.hpp"
#include "detail/context.hpp"
#include "detail/core.hpp"
#include "detail/data_format.hpp"
#include "detail/device.hpp"
#include "detail/handler.hpp"
#include "detail/noc.hpp"
#include "detail/queue.hpp"
#include "detail/semaphore.hpp"
#include "detail/sfpu.hpp"

namespace arc {
using bfloat16 = std::uint16_t;
}
