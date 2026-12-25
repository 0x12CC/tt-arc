// SmolLM2-135M decode on the whole worker grid, one launch per run
// (kernels.hpp has the schedule).
//
//   smollm2_decode_arc --model-dir model_dir [--steps n] [--layers n] [--out dir]
//                           [--reference a,b,...] [--trace-pos p]
//                           [--split-from tiles]
//       model_dir is the directory convert.py --out wrote.
//       Runs golden.json's prompt and n generated tokens (default all of
//       them) twice, each in one launch from zeroed caches:
//       - teacher-forced, feeding golden tokens, and counts the argmaxes that
//         match golden.json. This run dumps the last prompt token's step
//         (golden_step.npz's) to dir for compare.py: residual.f32,
//         final_norm.f32, logits.f32.
//       - free-running, feeding back the argmax, and reports how many tokens
//         match golden.json and, with --reference, the given token list,
//         before the first difference.
//       With n above golden.json's count, runs free-running only, up to
//       max_positions positions in all, prints the tokens, and compares them
//       with the tokens golden.json has and with --reference. --trace-pos
//       sets the step whose event times the hub records (default: the
//       last). --split-from sets the position tiles from which the heads
//       share attention with helper cores (default 2; 0: never).

#include "kernels.hpp"

#include <arc/arc.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using smollm2::bf16;
namespace decode = smollm2::decode;
using clock_type = std::chrono::steady_clock;

float to_float(bf16 value) { return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16); }

double seconds_since(clock_type::time_point start) {
  return std::chrono::duration<double>(clock_type::now() - start).count();
}

arc::buffer_config dram(std::size_t pages, std::size_t page_elements) {
  return {.element_count = pages * page_elements,
          .page_element_count = page_elements,
          .location = arc::address_space::dram,
          .layout = arc::layout::interleaved};
}

std::vector<bf16> read_file(const std::filesystem::path &path, std::size_t elements) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Cannot open " + path.string());
  }
  const auto bytes = std::filesystem::file_size(path);
  if (bytes != elements * sizeof(bf16)) {
    throw std::runtime_error(path.string() + " has " + std::to_string(bytes) +
                             " bytes; DESIGN.md gives " + std::to_string(elements * sizeof(bf16)));
  }
  std::vector<bf16> data(elements);
  file.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(bytes));
  return data;
}

void upload(arc::queue &q, const std::vector<bf16> &data, arc::buffer<bf16> &buffer) {
  q.copy(std::span<const bf16>(data), buffer).wait_and_throw();
}

decode::grid_model load_model(arc::queue &q, const std::filesystem::path &dir) {
  using namespace smollm2;
  decode::grid_model model{
      .wqkv = {q, dram(wqkv_pages, tile_elements)},
      .wo = {q, dram(wo_pages, tile_elements)},
      .wgu = {q, dram(wgu_pages, tile_elements)},
      .wd = {q, dram(wd_pages, tile_elements)},
      .lm_head = {q, dram(lm_head_pages, tile_elements)},
      .embed = {q, dram(embed_pages, hidden)},
      .rope = {q, dram(rope_pages, tile_elements)},
      .ones = {q, dram(ones_pages, tile_elements)},
      .k_cache = {q, dram(cache_pages, tile_elements)},
      .v_cache = {q, dram(cache_pages, tile_elements)},
      .logits = {q, dram(vocab_tiles, tile_elements)},
      .debug = {q, dram(decode::debug_pages, tile_elements)},
      .sequence = {q, dram(2, decode::sequence_words)},
      .timing = {q, dram(1 + decode::cores_needed, decode::timing_words)},
  };
  const auto start = clock_type::now();
  const auto load = [&](const char *name, std::size_t elements, arc::buffer<bf16> &buffer) {
    upload(q, read_file(dir / name, elements), buffer);
  };
  load("embed.bin", std::size_t{embed_pages} * hidden, model.embed);
  load("lm_head.bin", std::size_t{lm_head_pages} * tile_elements, model.lm_head);
  load("wqkv.bin", std::size_t{wqkv_pages} * tile_elements, model.wqkv);
  load("wo.bin", std::size_t{wo_pages} * tile_elements, model.wo);
  load("wgu.bin", std::size_t{wgu_pages} * tile_elements, model.wgu);
  load("wd.bin", std::size_t{wd_pages} * tile_elements, model.wd);
  load("rope.bin", std::size_t{rope_pages} * tile_elements, model.rope);
  load("ones.bin", std::size_t{ones_pages} * tile_elements, model.ones);
  std::println("Loaded {} in {:.1f} s", dir.string(), seconds_since(start));
  return model;
}

void zero_caches(arc::queue &q, decode::grid_model &model) {
  const std::vector<bf16> zeros(std::size_t{smollm2::cache_pages} * smollm2::tile_elements, 0);
  upload(q, zeros, model.k_cache);
  upload(q, zeros, model.v_cache);
}

// ---- golden.json ----

std::optional<std::vector<std::uint32_t>> json_int_array(const std::string &text,
                                                         std::string_view key) {
  const auto quoted = "\"" + std::string(key) + "\"";
  auto at = text.find(quoted);
  if (at == std::string::npos) {
    return std::nullopt;
  }
  at = text.find('[', at + quoted.size());
  const auto end = text.find(']', at);
  if (at == std::string::npos || end == std::string::npos) {
    return std::nullopt;
  }
  std::vector<std::uint32_t> values;
  std::size_t i = at + 1;
  while (i < end) {
    if (text[i] >= '0' && text[i] <= '9') {
      std::size_t used = 0;
      values.push_back(static_cast<std::uint32_t>(std::stoul(text.substr(i, end - i), &used)));
      i += used;
    } else {
      ++i;
    }
  }
  return values;
}

struct golden_tokens {
  std::vector<std::uint32_t> prompt;
  std::vector<std::uint32_t> generated;
};

golden_tokens read_golden(const std::filesystem::path &dir) {
  std::ifstream file(dir / "golden.json");
  if (!file) {
    throw std::runtime_error("Cannot open " + (dir / "golden.json").string());
  }
  const std::string text{std::istreambuf_iterator<char>(file), {}};
  const auto ids = [&](std::string_view key) {
    if (auto values = json_int_array(text, key)) {
      return *values;
    }
    throw std::runtime_error("golden.json has no integer array \"" + std::string(key) + "\"");
  };
  golden_tokens golden{.prompt = ids("prompt_ids"), .generated = ids("generated_ids")};
  if (golden.prompt.empty() || golden.prompt.size() + golden.generated.size() > 1024) {
    throw std::runtime_error("The prompt and continuation must fit in 1..1024 positions");
  }
  return golden;
}

// ---- runs ----

struct run_result {
  std::vector<std::uint32_t> argmaxes;
  double host_seconds;
  std::vector<std::uint32_t> timing;
};

arc::core_range whole_grid(arc::queue &q) {
  const auto size = q.compute_grid_size();
  if (size.x * size.y < decode::cores_needed) {
    throw std::runtime_error("The schedule needs " + std::to_string(decode::cores_needed) +
                             " worker cores");
  }
  return {{0, 0}, {size.x - 1, size.y - 1}};
}

// One launch: the prompt, then `count` predicted tokens, from zeroed caches.
// Returns the argmax of each step from the last prompt token on.
run_result run_once(arc::queue &q, decode::grid_model &model, const golden_tokens &golden,
                    std::size_t count, bool forced, std::uint32_t layers, std::uint32_t dump_pos,
                    std::uint32_t trace_pos, std::uint32_t split_from) {
  zero_caches(q, model);
  const auto prompt = static_cast<std::uint32_t>(golden.prompt.size());
  const auto steps = static_cast<std::uint32_t>(prompt + count - 1);
  std::vector<std::uint32_t> pages(2 * decode::sequence_words, 0xffffffff);
  std::ranges::copy(golden.prompt, pages.begin());
  if (forced) {
    std::copy_n(golden.generated.begin(), count - 1, pages.begin() + prompt);
  }
  q.copy(std::span<const std::uint32_t>(pages), model.sequence).wait_and_throw();
  const auto range = whole_grid(q);

  const auto start = clock_type::now();
  decode::submit_run(q, model, range,
                     {.first_token = golden.prompt[0],
                      .steps = steps,
                      .known = forced ? steps : prompt,
                      .lm_head_from = prompt - 1,
                      .layers = layers,
                      .dump_pos = dump_pos,
                      .trace_pos = trace_pos == decode::no_position ? steps - 1 : trace_pos,
                      .split_from = split_from})
      .wait_and_throw();
  const auto seconds = seconds_since(start);
  q.copy(model.sequence, std::span(pages)).wait_and_throw();
  std::vector<std::uint32_t> timing((1 + decode::cores_needed) * decode::timing_words);
  q.copy(model.timing, std::span(timing)).wait_and_throw();
  return {.argmaxes = {pages.begin() + decode::sequence_words + prompt - 1,
                       pages.begin() + decode::sequence_words + prompt - 1 +
                           static_cast<std::ptrdiff_t>(count)},
          .host_seconds = seconds,
          .timing = std::move(timing)};
}

// The device's wall clock, in ticks per microsecond: Blackhole runs AICLK at
// 1.35 GHz.
constexpr double ticks_per_us = 1350.0;

double ticks_to_ms(std::uint32_t ticks) { return ticks / ticks_per_us / 1e3; }

void report_timing(const run_result &r, std::size_t steps, std::size_t prompt, std::size_t count,
                   std::uint32_t layers) {
  const auto &t = r.timing;
  // The hub's page holds the setup time and the first timing_words - 1 step
  // ends, so a 1024-step run's clock stops one step short.
  const std::size_t last = std::min<std::size_t>(steps, decode::timing_words - 1);
  const auto timed = count - (steps - last);
  // The 32-bit clock wraps every 3.2 s, so sum the steps one at a time.
  const auto ms_between = [&](std::size_t from, std::size_t to) {
    double sum = 0;
    for (auto i = from; i < to; ++i) {
      sum += ticks_to_ms(t[i + 1] - t[i]);
    }
    return sum;
  };
  const auto device_ms = ms_between(0, last);
  std::println("  launch {:.3f} s on the host, {:.2f} ms on the device clock (setup to step {})",
               r.host_seconds, device_ms, last);
  // Prompt steps skip the LM head; the rest run it.
  const auto prompt_steps = prompt - 1;
  if (prompt_steps != 0) {
    std::println("  prompt steps (no LM head): {:.3f} ms each",
                 ms_between(0, prompt_steps) / static_cast<double>(prompt_steps));
  }
  const auto lm_ms = ms_between(prompt_steps, last);
  std::println("  steps with the LM head: {:.3f} ms each, {:.1f} generated tokens/s on the device "
               "clock, {:.1f} counting the whole launch",
               lm_ms / static_cast<double>(timed), static_cast<double>(timed) / (lm_ms / 1e3),
               static_cast<double>(count) / r.host_seconds);
  // Attention grows with the position, so a long run's mean hides its last
  // steps' cost.
  if (last >= 1008) {
    std::println("  steps at positions 992 to 1007: {:.3f} ms each", ms_between(992, 1008) / 16);
  }
  // The traced step, per core: the mean time per layer between two of its
  // trace points. Each core's clock is its own, so only differences on one
  // core mean anything.
  const auto span = [&](std::uint32_t core, decode::trace_point from, decode::trace_point to) {
    const std::uint32_t *trace = t.data() + (1 + core) * decode::timing_words;
    double sum = 0;
    for (std::uint32_t l = 0; l < layers; ++l) {
      const auto base = l * decode::trace_points;
      sum += ticks_to_ms(trace[base + to] - trace[base + from]) * 1e3;
    }
    return sum / layers;
  };
  const auto lm = [&](std::uint32_t core, decode::lm_point from, decode::lm_point to) {
    const std::uint32_t *trace =
        t.data() + (1 + core) * decode::timing_words + layers * decode::trace_points;
    return ticks_to_ms(trace[to] - trace[from]) * 1e3;
  };
  using enum decode::trace_point;
  const std::uint32_t head = decode::head_first, o = decode::down_first,
                      down = decode::down_first + 2 * smollm2::hidden_tiles - 1,
                      gate = decode::gate_first + 1, hub = decode::hub_core;
  std::println("  traced step, us per layer on one core of each role:");
  std::println("    head:  layer {:.1f} = norm sum {:.1f}, qkv+rope+kv {:.1f}, scores {:.1f}, "
               "e@V {:.1f}, attn gather {:.1f}; then wait {:.1f}",
               span(head, layer_start, down_done), span(head, layer_start, norm_sum),
               span(head, norm_sum, kv_ready), span(head, kv_ready, score_sum),
               span(head, score_sum, attn_ready), span(head, attn_ready, attn_done),
               span(head, attn_done, down_done));
  // Helper 0 of head 0, a gate core. Without helpers at this position
  // the numbers mean nothing.
  const std::uint32_t helper = decode::helper_core(0, 0);
  std::println("    helper: head sends q {:.1f} after its norm; q in {:.1f}, partials sent {:.1f} "
               "after it",
               span(head, norm_sum, q_sent), span(helper, layer_start, q_in),
               span(helper, q_in, partial_in));
  std::println("    O:     wait for attn {:.1f}, O {:.1f}, O gather {:.1f}",
               span(o, layer_start, attn_done), span(o, attn_done, o_ready),
               span(o, o_ready, o_done));
  std::println("    gate:  norm sum {:.1f}, gate/up {:.1f}, h gather {:.1f}",
               span(gate, o_done, gate_sum), span(gate, gate_sum, h_ready),
               span(gate, h_ready, h_done));
  std::println(
      "    down:  worker partial {:.1f}; owner partials in {:.1f}, add {:.1f}, x gather {:.1f}",
      span(down, h_done, partials), span(o, h_done, partials), span(o, partials, down_ready),
      span(o, down_ready, down_done));
  std::println(
      "    LM head: hub {:.1f} (norm sum {:.1f}, logits+argmax {:.1f}, reduce {:.1f}), "
      "head core {:.1f}",
      lm(hub, decode::lm_start, decode::lm_done), lm(hub, decode::lm_start, decode::lm_sum),
      lm(hub, decode::lm_sum, decode::lm_argmax), lm(hub, decode::lm_argmax, decode::lm_done),
      lm(head, decode::lm_start, decode::lm_done));
}

void print_tokens(std::string_view label, const std::vector<std::uint32_t> &tokens) {
  std::print("{}:", label);
  for (const auto id : tokens) {
    std::print(" {}", id);
  }
  std::println("");
}

std::size_t common_prefix(const std::vector<std::uint32_t> &a,
                          const std::vector<std::uint32_t> &b) {
  std::size_t n = 0;
  while (n < a.size() && n < b.size() && a[n] == b[n]) {
    ++n;
  }
  return n;
}

// Row 0 of `tiles` row-vector tiles as floats.
std::vector<float> row_vector(const std::vector<bf16> &pages, std::size_t first,
                              std::size_t tiles) {
  std::vector<float> values(tiles * 32);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto c = i % 32;
    const auto index = c < 16 ? c : 256 + c - 16;
    values[i] = to_float(pages[(first + i / 32) * smollm2::tile_elements + index]);
  }
  return values;
}

void write_floats(const std::filesystem::path &path, const std::vector<float> &values) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
}

void write_dump(arc::queue &q, decode::grid_model &model, const std::filesystem::path &out,
                std::uint32_t layers) {
  using namespace smollm2;
  std::vector<bf16> debug(std::size_t{decode::debug_pages} * tile_elements);
  std::vector<bf16> logits(std::size_t{vocab_tiles} * tile_elements);
  q.copy(model.debug, std::span(debug)).wait_and_throw();
  q.copy(model.logits, std::span(logits)).wait_and_throw();
  std::filesystem::create_directories(out);
  write_floats(out / "residual.f32", row_vector(debug, 0, std::size_t{layers} * hidden_tiles));
  write_floats(out / "final_norm.f32",
               row_vector(debug, std::size_t{smollm2::layers} * hidden_tiles, hidden_tiles));
  write_floats(out / "logits.f32", row_vector(logits, 0, vocab_tiles));
}

std::vector<std::uint32_t> parse_tokens(std::string_view list) {
  std::vector<std::uint32_t> tokens;
  while (!list.empty()) {
    const auto comma = list.find(',');
    tokens.push_back(static_cast<std::uint32_t>(std::stoul(std::string(list.substr(0, comma)))));
    list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
  }
  return tokens;
}

// Position tiles from which the heads split attention with their helpers
// (kernels.hpp split_at), or 0 for never.
constexpr std::uint32_t default_split_from = 2;

int run(int argc, char **argv) {
  const std::vector<std::string_view> args(argv + 1, argv + argc);
  std::filesystem::path dir;
  std::filesystem::path out = "grid-step-dump";
  std::optional<std::size_t> steps;
  std::uint32_t layers = smollm2::layers;
  std::uint32_t trace_pos = decode::no_position;
  std::uint32_t split_from = default_split_from;
  std::vector<std::uint32_t> reference;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const auto value = [&] {
      if (i + 1 >= args.size()) {
        throw std::invalid_argument(std::string(args[i]) + " needs a value");
      }
      return args[++i];
    };
    if (args[i] == "--model-dir") {
      dir = value();
    } else if (args[i] == "--out") {
      out = value();
    } else if (args[i] == "--steps") {
      steps = std::stoul(std::string(value()));
    } else if (args[i] == "--layers") {
      layers = static_cast<std::uint32_t>(std::stoul(std::string(value())));
      if (layers == 0 || layers > smollm2::layers) {
        throw std::invalid_argument("--layers is 1 to 30");
      }
    } else if (args[i] == "--trace-pos") {
      trace_pos = static_cast<std::uint32_t>(std::stoul(std::string(value())));
    } else if (args[i] == "--split-from") {
      split_from = static_cast<std::uint32_t>(std::stoul(std::string(value())));
    } else if (args[i] == "--reference") {
      reference = parse_tokens(value());
    } else {
      throw std::invalid_argument("Unknown option " + std::string(args[i]));
    }
  }
  if (dir.empty()) {
    throw std::invalid_argument("--model-dir is required");
  }

  arc::queue q;
  // UMD's DRAM barrier writes 0xbb into bytes 64-67 of the lowest DRAM
  // buffer ARC allocates, so this unused page takes that address first.
  const arc::buffer<bf16> guard(q, dram(1, smollm2::tile_elements));
  auto model = load_model(q, dir);
  const auto golden = read_golden(dir);
  const auto count = steps.value_or(golden.generated.size());
  const auto known = std::min(count, golden.generated.size());
  const auto prompt = golden.prompt.size();
  const auto total = prompt + count - 1;
  const std::vector<std::uint32_t> expected(
      golden.generated.begin(), golden.generated.begin() + static_cast<std::ptrdiff_t>(known));
  std::println("{} steps per launch on {} cores: {} prompt steps without the LM head, {} with it",
               total, decode::cores_needed, prompt - 1, count);

  if (count > known) {
    // Past golden.json's tokens: a long free-running run only.
    const auto free = run_once(q, model, golden, count, false, layers, decode::no_position,
                               trace_pos, split_from);
    const auto same = common_prefix(free.argmaxes, expected);
    std::println("Free-running: {} of {} tokens match golden.json before the first difference",
                 same, known);
    print_tokens("Greedy ", free.argmaxes);
    if (!reference.empty()) {
      std::println("Free-running: {} of {} tokens match --reference before the first difference",
                   common_prefix(free.argmaxes, reference), std::min(count, reference.size()));
    }
    report_timing(free, total, prompt, count, layers);
    return same == known ? EXIT_SUCCESS : EXIT_FAILURE;
  }

  const auto dump_pos = static_cast<std::uint32_t>(prompt - 1);
  const auto forced =
      run_once(q, model, golden, count, true, layers, dump_pos, trace_pos, split_from);
  std::size_t agree = 0;
  for (std::size_t i = 0; i < count; ++i) {
    agree += forced.argmaxes[i] == expected[i];
  }
  print_tokens("Golden ", expected);
  print_tokens("Forced ", forced.argmaxes);
  std::println("Teacher-forced: {} of {} argmax tokens match golden.json", agree, count);
  report_timing(forced, total, prompt, count, layers);
  write_dump(q, model, out, layers);
  std::println("Step at pos {} (token {}) dumped to {}", dump_pos, golden.prompt[dump_pos],
               out.string());

  const auto free =
      run_once(q, model, golden, count, false, layers, decode::no_position, trace_pos, split_from);
  print_tokens("Greedy ", free.argmaxes);
  std::println("Free-running: {} of {} tokens match golden.json before the first difference",
               common_prefix(free.argmaxes, expected), count);
  if (!reference.empty()) {
    std::println("Free-running: {} of {} tokens match --reference before the first difference",
                 common_prefix(free.argmaxes, reference), std::min(count, reference.size()));
  }
  report_timing(free, total, prompt, count, layers);
  return agree + 2 >= count ? EXIT_SUCCESS : EXIT_FAILURE;
}

} // namespace

int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &error) {
    std::println(stderr, "error: {}", error.what());
    return EXIT_FAILURE;
  }
}
