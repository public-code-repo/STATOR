#include <llama.h>
#include <mtmd-helper.h>
#include <mtmd.h>

#include "stator_timing.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

std::string read_file(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot read " + path);
  }
  std::ostringstream text;
  text << input.rdbuf();
  return text.str();
}

std::vector<std::string> read_lines(const std::string& path) {
  std::istringstream input(read_file(path));
  std::vector<std::string> lines;
  for (std::string line; std::getline(input, line);) {
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  return lines;
}

std::string unescape(const std::string& line) {
  std::string text;
  for (size_t i = 0; i < line.size(); ++i) {
    if (line[i] == '\\' && i + 1 < line.size() && line[i + 1] == 'n') {
      text += '\n';
      ++i;
    } else {
      text += line[i];
    }
  }
  return text;
}

std::vector<llama_token> tokenize(const llama_vocab* vocab,
                                  const std::string& text) {
  const int needed = -llama_tokenize(vocab, text.data(),
                                     static_cast<int32_t>(text.size()),
                                     nullptr, 0, false, true);
  std::vector<llama_token> tokens(static_cast<size_t>(std::max(needed, 0)));
  const int written =
      llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                     tokens.data(), static_cast<int32_t>(tokens.size()), false,
                     true);
  if (written != needed) {
    throw std::runtime_error("tokenization failed");
  }
  return tokens;
}

void decode(llama_context* context, std::vector<llama_token> tokens,
            size_t batch) {
  for (size_t done = 0; done < tokens.size(); done += batch) {
    const size_t piece = std::min(batch, tokens.size() - done);
    if (llama_decode(context,
                     llama_batch_get_one(tokens.data() + done,
                                         static_cast<int32_t>(piece))) != 0) {
      throw std::runtime_error("decode failed");
    }
  }
  llama_synchronize(context);
}

std::string one_line(const std::string& text) {
  std::string line;
  for (const char c : text) {
    if (c == '\\') {
      line += "\\\\";
    } else if (c == '\n') {
      line += "\\n";
    } else if (c == '\r') {
      line += "\\r";
    } else {
      line += c;
    }
  }
  return line;
}

struct Prefix {
  size_t rows = 0;
  double encoder_load_ms = 0.0;
  double compute_ms = 0.0;
};

mtmd_context* g_media = nullptr;
llama_pos g_past = 0;

Prefix compute_prefix(llama_context* context, llama_model* model,
                      const std::string& list, size_t batch, int part, int parts) {
  std::vector<std::string> lines = read_lines(list);
  if (lines.size() < 3) {
    throw std::runtime_error("the prefix list needs an encoder, a text, and media");
  }
  std::string text;
  {
    const std::string marker = "<__media__>";
    const std::string whole = read_file(lines[1]);
    std::vector<std::string> pieces;
    size_t from = 0;
    for (size_t at; (at = whole.find(marker, from)) != std::string::npos;) {
      size_t end = at + marker.size();
      if (end < whole.size() && whole[end] == '\n') ++end;
      pieces.push_back(whole.substr(from, end - from));
      from = end;
    }
    const size_t media = lines.size() - 2;
    if (pieces.size() != media) {
      throw std::runtime_error("markers and media differ");
    }
    const size_t first = media * static_cast<size_t>(part) / static_cast<size_t>(parts);
    const size_t last = media * static_cast<size_t>(part + 1) / static_cast<size_t>(parts);
    std::vector<std::string> chosen(lines.begin(), lines.begin() + 2);
    for (size_t i = first; i < last; ++i) {
      text += pieces[i];
      chosen.push_back(lines[i + 2]);
    }
    if (part + 1 == parts) {
      text += whole.substr(from);
    }
    lines = chosen;
  }
  Prefix prefix;
  auto mark = Clock::now();
  mtmd_context_params params = mtmd_context_params_default();
  params.use_gpu = true;
  params.print_timings = false;
  params.warmup = false;
  params.media_marker = "<__media__>";
  mtmd_context* media = g_media != nullptr ? g_media : mtmd_init_from_file(lines[0].c_str(), model, params);
  if (media == nullptr) {
    throw std::runtime_error("cannot load the encoder " + lines[0]);
  }
  prefix.encoder_load_ms = ms_since(mark);

  mark = Clock::now();
  std::vector<mtmd_bitmap*> bitmaps;
  for (size_t i = 2; i < lines.size(); ++i) {
    mtmd_helper_bitmap_wrapper wrapper = mtmd_helper_bitmap_init_from_file(
        media, lines[i].c_str(), false, mtmd_helper_init_opt_default());
    if (wrapper.bitmap == nullptr) {
      throw std::runtime_error("cannot read " + lines[i]);
    }
    bitmaps.push_back(wrapper.bitmap);
  }
  mtmd_input_text input{};
  input.text = text.c_str();
  input.text_len = text.size();
  input.add_special = part == 0;
  input.parse_special = true;
  std::vector<const mtmd_bitmap*> views(bitmaps.begin(), bitmaps.end());
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  const int32_t code =
      mtmd_tokenize(media, chunks, &input, views.data(), views.size());
  if (code != 0) {
    throw std::runtime_error("mtmd_tokenize returned " + std::to_string(code));
  }
  if (mtmd_helper_eval_chunks(media, context, chunks, g_past, 0,
                              static_cast<int32_t>(batch), true, &g_past) != 0) {
    throw std::runtime_error("cannot compute the prefix");
  }
  llama_synchronize(context);
  prefix.rows = mtmd_helper_get_n_tokens(chunks);
  prefix.compute_ms = ms_since(mark);
  mtmd_input_chunks_free(chunks);
  for (mtmd_bitmap* bitmap : bitmaps) {
    mtmd_bitmap_free(bitmap);
  }
  if (part + 1 == parts) {
    mtmd_free(media);
    g_media = nullptr;
  } else {
    g_media = media;
  }
  return prefix;
}

std::vector<std::string> child_environment(
    const std::vector<std::pair<std::string, std::string>>& changes) {
  std::vector<std::string> result;
  for (char** entry = environ; *entry != nullptr; ++entry) {
    const std::string line = *entry;
    const std::string name = line.substr(0, line.find('='));
    const bool replaced =
        std::any_of(changes.begin(), changes.end(),
                    [&name](const auto& change) { return change.first == name; });
    if (!replaced && name != "STATOR_KV_VMM_EXPORT") {
      result.push_back(line);
    }
  }
  for (const auto& [name, value] : changes) {
    result.push_back(name + "=" + value);
  }
  return result;
}

pid_t start_process(const std::vector<std::string>& arguments,
                    const std::vector<std::string>& environment,
                    const std::string& output) {
  std::vector<char*> argv;
  for (const auto& argument : arguments) {
    argv.push_back(const_cast<char*>(argument.c_str()));
  }
  argv.push_back(nullptr);
  std::vector<char*> envp;
  for (const auto& entry : environment) {
    envp.push_back(const_cast<char*>(entry.c_str()));
  }
  envp.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, output.c_str(),
                                   O_WRONLY | O_CREAT | O_TRUNC, 0644);
  const std::string errors = output + ".err";
  posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, errors.c_str(),
                                   O_WRONLY | O_CREAT | O_TRUNC, 0644);
  pid_t pid = -1;
  const int status = posix_spawn(&pid, arguments[0].c_str(), &actions, nullptr,
                                 argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  if (status != 0) {
    throw std::runtime_error("cannot start " + arguments[0]);
  }
  return pid;
}

int run(int argc, char** argv) {
  const auto process_start = Clock::now();
  const std::string role = argc > 1 ? argv[1] : "";
  const bool parent = role == "parent";
  const bool child = role == "child";
  if (!((parent && argc == 11) || (child && argc == 8))) {
    std::fprintf(stderr,
                 "usage: media_hand_over parent MODEL CTX PREFIX_LIST STATE N_GEN "
                 "GO_FILE OUT_DIR TASKS N\n"
                 "       media_hand_over child  MODEL CTX STATE TASKS INDEX N_GEN\n"
                 "       media_hand_over alone  MODEL CTX PREFIX_LIST TASKS INDEX "
                 "N_GEN\n");
    return 2;
  }
  stator_measure::Recorder trace;
  const std::string model_path = argv[2];
  const std::string context_text = argv[3];
  const std::string list_path = child ? "" : argv[4];
  const std::string state_path = child ? argv[4] : parent ? argv[5] : "";
  const std::string tasks_path = parent ? argv[9] : argv[5];
  const int count = parent ? std::atoi(argv[10]) : 0;
  const int index = parent ? -1 : std::atoi(argv[6]);
  const int n_gen = std::atoi(parent ? argv[6] : argv[7]);
  const size_t batch = 2048;
  trace.reserve(256 + static_cast<size_t>(std::max(n_gen, 0)));
  const std::vector<std::string> tasks = read_lines(tasks_path);
  if (tasks.size() < 2) {
    throw std::runtime_error("a task file needs two lines");
  }
  const std::string task = unescape(
      parent ? tasks.back()
             : tasks[static_cast<size_t>(index) % (tasks.size() - 1)]);

  mtmd_helper_log_set(
      [](ggml_log_level level, const char* text, void*) {
        if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
      },
      nullptr);
  llama_backend_init();
  auto mark = Clock::now();
  trace.event("model_start");
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 99;
  llama_model* model =
      llama_model_load_from_file(model_path.c_str(), model_params);
  if (model == nullptr) {
    throw std::runtime_error("cannot load " + model_path);
  }
  trace.event("model_end");
  const double model_ms = ms_since(mark);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int vocabulary = llama_vocab_n_tokens(vocab);

  mark = Clock::now();
  trace.event("context_start");
  llama_context_params context_params = llama_context_default_params();
  context_params.n_ctx =
      static_cast<uint32_t>(std::strtoul(context_text.c_str(), nullptr, 10));
  context_params.n_batch = static_cast<uint32_t>(batch);
  context_params.no_perf = true;
  llama_context* context = llama_init_from_model(model, context_params);
  if (context == nullptr) {
    throw std::runtime_error("cannot create the context");
  }
  trace.event("context_end");
  trace.checkpoint();
  const double context_ms = ms_since(mark);

  Prefix prefix;
  double state_ms = 0.0;
  std::vector<pid_t> children;
  if (child) {
    mark = Clock::now();
    trace.event("attach_start");
    std::vector<llama_token> tokens(context_params.n_ctx);
    if (!llama_state_load_file(context, state_path.c_str(), tokens.data(),
                               tokens.size(), &prefix.rows)) {
      throw std::runtime_error("cannot load the state " + state_path);
    }
    trace.event("attach_end", static_cast<int64_t>(prefix.rows));
    state_ms = ms_since(mark);
  }
  if (parent) {
    const char* host = std::getenv("STATOR_KV_HOST");
    const char* copy = std::getenv("STATOR_KV_PUBLISH_COPY");
    const bool copies = copy != nullptr && (copy[0] == '1' || copy[0] == '2');
    const bool whole = copies && copy[0] == '1';
    size_t rows = 0;
    for (int part = 0; part < count; ++part) {
      prefix = compute_prefix(context, model, list_path, batch, part, count);
      rows += prefix.rows;
      const std::vector<llama_token> tokens(rows, 0);
      const std::string path = state_path + "." + std::to_string(part);
      mark = Clock::now();
      trace.event("publish_start", part);
      if (!llama_state_save_file(context, path.c_str(), tokens.data(), tokens.size())) {
        throw std::runtime_error("cannot save the state " + path);
      }
      trace.event("publish_end", part);
      state_ms = ms_since(mark);
      std::printf("PUBLISHED prefix_tokens=%zu prefix_ms=%.1f encoder_load_ms=%.1f "
                  "publish_ms=%.2f fork=%d\n", rows, prefix.compute_ms,
                  prefix.encoder_load_ms, state_ms, part);
      std::fflush(stdout);
      for (;;) {
        struct stat go {};
        if (stat(argv[7], &go) == 0) {
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      std::vector<std::pair<std::string, std::string>> changes;
      if (host != nullptr) {
        changes.emplace_back("STATOR_KV_PREFIX", std::to_string(rows));
        if (whole && part > 0) {
          changes.emplace_back("STATOR_KV_HOST", std::string(host) + ".f" + std::to_string(part + 1));
        }
      }
      children.push_back(start_process(
          {argv[0], "child", model_path, context_text, path, tasks_path,
           std::to_string(part), std::to_string(n_gen)},
          child_environment(changes), std::string(argv[8]) + "/child." + std::to_string(part)));
      trace.event("child_spawn", children.back(), part);
    }
    prefix.rows = rows;
  }
  mark = Clock::now();
  trace.event("input_decode_start");
  const std::vector<llama_token> task_tokens = tokenize(vocab, task);
  decode(context, task_tokens, batch);
  trace.event("input_decode_end");
  const double suffix_ms = ms_since(mark);

  mark = Clock::now();
  std::string text;
  double first_token_ms = 0.0;
  trace.begin_generation();
  for (int step = 0; step < n_gen; ++step) {
    const float* logits = llama_get_logits_ith(context, -1);
    llama_token token = static_cast<llama_token>(
        std::max_element(logits, logits + vocabulary) - logits);
    if (step == 0) {
      first_token_ms = ms_since(process_start);
    }
    trace.token(token);
    char piece[256];
    const int length =
        llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
    if (length > 0) {
      text.append(piece, static_cast<size_t>(length));
    }
    if (llama_decode(context, llama_batch_get_one(&token, 1)) != 0) {
      throw std::runtime_error("decode failed");
    }
  }
  llama_synchronize(context);
  trace.end_generation(n_gen);
  trace.checkpoint();
  const double generation_ms = ms_since(mark);

  for (size_t i = 0; i < children.size(); ++i) {
    int status = 0;
    waitpid(children[i], &status, 0);
    std::printf("CHILD index=%zu exit=%d\n", i,
                WIFEXITED(status) ? WEXITSTATUS(status) : 128);
  }
  std::printf(
      "RESULT role=%s prefix_tokens=%zu suffix_tokens=%zu model_ms=%.1f "
      "context_ms=%.1f encoder_load_ms=%.1f prefix_ms=%.1f state_ms=%.2f "
      "suffix_ms=%.1f first_token_ms=%.1f generation_ms=%.1f generated=%d "
      "generation_tps=%.3f\n",
      role.c_str(), prefix.rows, task_tokens.size(), model_ms, context_ms,
      prefix.encoder_load_ms, prefix.compute_ms, state_ms, suffix_ms,
      first_token_ms, generation_ms, n_gen,
      generation_ms > 0.0 ? n_gen * 1000.0 / generation_ms : 0.0);
  std::printf("TEXT %s\n", one_line(text).c_str());
  std::fflush(stdout);
  trace.finish();

  llama_free(context);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}

}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "media_hand_over: %s\n", error.what());
    return 1;
  }
}
