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

  if (argc != 6 || std::strncmp(argv[4], "text:", 5) != 0 || std::strncmp(argv[5], "save:", 5) != 0) {
    std::fprintf(stderr, "usage: media_publisher MODEL CTX N_GEN text:PREFIX_LIST save:STATE\n");
    return 2;
  }
  mtmd_helper_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
  llama_backend_init();
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 99;
  llama_model* model = llama_model_load_from_file(argv[1], model_params);
  if (model == nullptr) throw std::runtime_error("cannot load the model");
  llama_context_params context_params = llama_context_default_params();
  context_params.n_ctx = static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10));
  context_params.n_batch = 2048;
  context_params.no_perf = true;
  llama_context* context = llama_init_from_model(model, context_params);
  if (context == nullptr) throw std::runtime_error("cannot create the context");
  const Prefix prefix = compute_prefix(context, model, argv[4] + 5, 2048, 0, 1);
  const std::vector<llama_token> tokens(prefix.rows, 0);
  const auto mark = Clock::now();
  if (!llama_state_save_file(context, argv[5] + 5, tokens.data(), tokens.size())) throw std::runtime_error("cannot save the state");
  std::printf("PUBLISHED tokens=%zu publish_ms=%.2f\n", tokens.size(), ms_since(mark));
  llama_free(context);
  llama_model_free(model);
  llama_backend_free();
  (void) one_line; (void) unescape; (void) tokenize; (void) child_environment; (void) start_process; (void) static_cast<void (*)(llama_context*, std::vector<llama_token>, size_t)>(decode);
  return 0;
}

}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "media_publisher: %s\n", error.what());
    return 1;
  }
}
