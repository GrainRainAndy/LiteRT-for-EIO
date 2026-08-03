// Copyright 2026 The EIO authors.
//
// Licensed under the Apache License, Version 2.0.

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <signal.h>
#include <unistd.h>

#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/cc/options/litert_cpu_options.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/cc/options/litert_runtime_options.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

using Clock = std::chrono::steady_clock;

enum class Backend {
  kCpu,
  kLiteRtGpu,
  kLiteRtNpu,
};

struct BenchOptions {
  std::string model_path;
  std::string prefill_signature = "prefill_256";
  std::string decode_signature = "decode";
  Backend backend = Backend::kLiteRtGpu;
  std::string backend_name = "litert_gpu";

  int num_threads = 4;
  LiteRtCpuKernelMode cpu_kernel_mode = kLiteRtCpuKernelModeXnnpack;
  int n_prompt = 256;
  int n_gen = 256;
  double prefill_duration_secs = 20.0;
  int decode_warmup_rounds = 1;
  int decode_measure_rounds = 3;

  bool add_bos = true;
  int bos_token = 1;
  int n_vocab = -1;
  int seed = 1234;

  bool require_full_delegation = false;
  bool use_profiler = false;
  bool allow_fp16 = true;
  bool enable_weight_sharing = false;
  std::string gpu_backend = "opencl";
  std::vector<std::string> gpu_external_tensor_patterns;
  std::vector<std::string> gpu_buffer_storage_patterns;
  bool gpu_unsupported_op_preflight = true;
  std::vector<std::string> gpu_unsupported_ops = {"EMBEDDING_LOOKUP",
                                                  "GATHER_ND"};

  bool allow_partial = false;
  std::vector<std::string> npu_unsupported_ops = {"EMBEDDING_LOOKUP",
                                                   "GATHER_ND"};
  int timeout_secs = 0;

  std::string dispatch_library_path;
  std::string compiler_plugin_library_path;
  std::string compiler_cache_path;
  std::string qnn_backend = "htp";

  std::string csv_path;
  bool show_help = false;
};

struct DelegateInfo {
  std::string status = "fallback_cpu";
  std::string message;
  int execution_plan_nodes = 0;
  int delegated_kernel_nodes = 0;
  int preflight_unsupported_op_count = 0;
};

struct Metrics {
  int prefill_runs = 0;
  double prefill_elapsed_s = 0.0;
  double prefill_avg_ms = 0.0;
  double prefill_tps = 0.0;
  int decode_warmup_rounds = 0;
  int decode_rounds = 0;
  double decode_elapsed_s = 0.0;
  double decode_avg_ms = 0.0;
  double decode_avg_token_ms = 0.0;
  double decode_tps = 0.0;
  double init_rss_mb = 0.0;
  double final_rss_mb = 0.0;
  double peak_rss_mb = 0.0;
};

struct SignatureBuffers {
  size_t index = 0;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::map<std::string, size_t> input_index;
  std::map<std::string, size_t> output_index;
  std::vector<litert::TensorBuffer> inputs;
  std::vector<litert::TensorBuffer> outputs;
};

struct BenchContext {
  SignatureBuffers prefill;
  SignatureBuffers decode;
  std::vector<std::string> kv_names;
};

bool StartsWith(const std::string& s, const std::string& prefix) {
  return s.rfind(prefix, 0) == 0;
}

bool ParseInt(const std::string& s, int* out) {
  try {
    *out = std::stoi(s);
    return true;
  } catch (...) {
    return false;
  }
}

bool ParseDouble(const std::string& s, double* out) {
  try {
    *out = std::stod(s);
    return true;
  } catch (...) {
    return false;
  }
}

bool ParseBool01(const std::string& s, bool* out) {
  if (s == "0" || s == "false" || s == "False") {
    *out = false;
    return true;
  }
  if (s == "1" || s == "true" || s == "True") {
    *out = true;
    return true;
  }
  return false;
}

bool ParseCpuKernelMode(const std::string& value, LiteRtCpuKernelMode* out) {
  if (value == "xnnpack") {
    *out = kLiteRtCpuKernelModeXnnpack;
    return true;
  }
  if (value == "builtin") {
    *out = kLiteRtCpuKernelModeBuiltin;
    return true;
  }
  if (value == "reference") {
    *out = kLiteRtCpuKernelModeReference;
    return true;
  }
  return false;
}

bool ParseBackend(const std::string& value, BenchOptions* opts) {
  if (value == "cpu_xnnpack" || value == "litert_cpu") {
    opts->backend = Backend::kCpu;
  } else if (value == "litert_gpu" || value == "litert_gpu_partial") {
    opts->backend = Backend::kLiteRtGpu;
  } else if (value == "litert_npu" || value == "litert_npu_partial") {
    opts->backend = Backend::kLiteRtNpu;
  } else {
    return false;
  }
  opts->backend_name = value;
  return true;
}

bool SplitFlag(const std::string& arg, std::string* name, std::string* value) {
  if (!StartsWith(arg, "--")) return false;
  const size_t eq = arg.find('=');
  if (eq == std::string::npos) {
    *name = arg;
    value->clear();
  } else {
    *name = arg.substr(0, eq);
    *value = arg.substr(eq + 1);
  }
  return true;
}

std::vector<std::string> Split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, sep)) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

std::string Trim(std::string value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front()))) {
    value.erase(value.begin());
  }
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back()))) {
    value.pop_back();
  }
  return value;
}

std::string NormalizeOpName(std::string value) {
  value = Trim(std::move(value));
  for (char& c : value) {
    if (c == '-' || c == ' ') {
      c = '_';
    } else {
      c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
  }
  return value;
}

std::vector<std::string> SplitOpList(std::string value) {
  std::replace(value.begin(), value.end(), ',', ';');
  std::vector<std::string> out;
  for (std::string item : Split(value, ';')) {
    item = NormalizeOpName(std::move(item));
    if (item == "NONE" || item == "DISABLE" || item == "DISABLED") {
      return {};
    }
    if (!item.empty()) out.push_back(std::move(item));
  }
  return out;
}

bool ContainsOp(const std::vector<std::string>& ops, const std::string& name) {
  return std::find(ops.begin(), ops.end(), name) != ops.end();
}

std::string JoinOpCounts(const std::map<std::string, int>& counts) {
  std::ostringstream oss;
  bool first = true;
  for (const auto& [name, count] : counts) {
    if (!first) oss << "; ";
    first = false;
    oss << name << "=" << count;
  }
  return oss.str();
}

// --- Crash / timeout protection for partial delegation ---
// When --allow_partial=1, LiteRT may crash (e.g. bad_any_cast in GPU
// partial delegation).  These handlers write a RESULT line to stdout so the
// Python orchestrator can parse the status and move on.

void CrashHandler(int sig) {
  const char msg[] = "RESULT delegate_status=crash_partial_delegation\n";
  // write() is async-signal-safe; std::cout is not.
  (void)write(STDOUT_FILENO, msg, sizeof(msg) - 1);
  _Exit(2);
}

void TimeoutHandler(int sig) {
  const char msg[] = "RESULT delegate_status=timeout\n";
  (void)write(STDOUT_FILENO, msg, sizeof(msg) - 1);
  _Exit(2);
}

void InstallSignalHandlers(const BenchOptions& opts) {
  signal(SIGABRT, CrashHandler);
  signal(SIGSEGV, CrashHandler);
  if (opts.timeout_secs > 0) {
    alarm(opts.timeout_secs);
    signal(SIGALRM, TimeoutHandler);
  }
}

void PrintUsage(const char* argv0) {
  std::cout
      << "Usage: " << argv0 << " [options]\n\n"
      << "Options:\n"
      << "  --model <path> | --graph <path>        LiteRT/TFLite model path\n"
      << "  --backend <litert_gpu|litert_gpu_partial|litert_npu|litert_npu_partial|litert_cpu>\n"
      << "  --num_threads <int>                    CPU fallback threads (default: 4)\n"
      << "  --cpu_kernel_mode <xnnpack|builtin|reference>  CPU fallback kernel mode (default: xnnpack)\n"
      << "  --prefill_duration_secs <float>        Measured prefill duration (default: 20)\n"
      << "  --decode_warmup_rounds <int>           Untimed decode rounds (default: 1)\n"
      << "  --decode_measure_rounds <int>          Timed decode rounds (default: 3)\n"
      << "  --n_prompt <int>                       Prompt token count (default: 256)\n"
      << "  --n_gen <int>                          Decode tokens per round (default: 256)\n"
      << "  --prefill_signature <name>             Prefill signature (default: prefill_256)\n"
      << "  --decode_signature <name>              Decode signature (default: decode)\n"
      << "  --require_full_delegation <0|1>        Fail if CPU fallback remains\n"
      << "  --use_profiler <0|1>                   Enable LiteRT runtime profiler\n"
      << "  --allow_fp16 <0|1>                     GPU FP16 permission (default: 1)\n"
      << "  --enable_weight_sharing <0|1>          GPU/QNN weight sharing option\n"
      << "  --gpu_backend <opencl|opengl|webgpu>   LiteRT GPU backend (default: opencl)\n"
      << "  --gpu_external_tensor_patterns <a;b>   LiteRT GPU external tensor prefixes\n"
      << "  --gpu_buffer_storage_patterns <a;b>    LiteRT GPU buffer storage prefixes\n"
      << "  --gpu_unsupported_op_preflight <0|1>   Preflight known fatal LiteRT GPU ops\n"
      << "  --gpu_unsupported_ops <a;b|a,b>        Op names blocked by GPU preflight\n"
      << "  --allow_partial <0|1>                  Skip preflight, allow partial delegation\n"
      << "  --npu_unsupported_ops <a;b|a,b>        Op names blocked by NPU preflight\n"
      << "  --timeout_secs <int>                   Abort after N seconds (0=off, default: 0)\n"
      << "  --dispatch_library_path <dir>          NPU dispatch library directory\n"
      << "  --compiler_plugin_library_path <dir>   NPU compiler plugin directory\n"
      << "  --compiler_cache_path <dir>            NPU compiler cache directory\n"
      << "  --qnn_backend <htp|gpu|dsp>            Qualcomm backend for NPU path\n"
      << "  --add_bos <0|1>                        Use BOS as first token (default: 1)\n"
      << "  --bos_token <int>                      BOS token id (default: 1)\n"
      << "  --n_vocab <int>                        Vocab size override (default: infer)\n"
      << "  --seed <int>                           RNG seed (default: 1234)\n"
      << "  --csv <path>                           Save one summary row to CSV\n"
      << "  --help                                 Show this message\n";
}

bool ParseArgs(int argc, char** argv, BenchOptions* opts) {
  for (int i = 1; i < argc; ++i) {
    std::string name;
    std::string inline_value;
    if (!SplitFlag(argv[i], &name, &inline_value)) {
      std::cerr << "Unknown argument: " << argv[i] << "\n";
      return false;
    }

    auto require_value = [&](const std::string& flag, std::string* out) -> bool {
      if (!inline_value.empty()) {
        *out = inline_value;
        return true;
      }
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        return false;
      }
      *out = argv[++i];
      return true;
    };

    std::string value;
    if (name == "--help") {
      PrintUsage(argv[0]);
      opts->show_help = true;
      return true;
    } else if (name == "--model" || name == "--graph") {
      if (!require_value(name, &opts->model_path)) return false;
    } else if (name == "--backend") {
      if (!require_value(name, &value) || !ParseBackend(value, opts)) {
        std::cerr << "Invalid backend: " << value << "\n";
        return false;
      }
    } else if (name == "--cpu_kernel_mode") {
      if (!require_value(name, &value) ||
          !ParseCpuKernelMode(value, &opts->cpu_kernel_mode)) {
        std::cerr << "Invalid cpu_kernel_mode: " << value << "\n";
        return false;
      }
    } else if (name == "--num_threads") {
      if (!require_value(name, &value) || !ParseInt(value, &opts->num_threads)) return false;
    } else if (name == "--prefill_duration_secs") {
      if (!require_value(name, &value) || !ParseDouble(value, &opts->prefill_duration_secs)) return false;
    } else if (name == "--decode_warmup_rounds") {
      if (!require_value(name, &value) || !ParseInt(value, &opts->decode_warmup_rounds)) return false;
    } else if (name == "--decode_measure_rounds") {
      if (!require_value(name, &value) || !ParseInt(value, &opts->decode_measure_rounds)) return false;
    } else if (name == "--prefill_signature") {
      if (!require_value(name, &opts->prefill_signature)) return false;
    } else if (name == "--decode_signature") {
      if (!require_value(name, &opts->decode_signature)) return false;
    } else if (name == "--n_prompt") {
      if (!require_value(name, &value) || !ParseInt(value, &opts->n_prompt)) return false;
    } else if (name == "--n_gen") {
      if (!require_value(name, &value) || !ParseInt(value, &opts->n_gen)) return false;
    } else if (name == "--bos_token") {
      if (!require_value(name, &value) || !ParseInt(value, &opts->bos_token)) return false;
    } else if (name == "--add_bos") {
      if (!require_value(name, &value) || !ParseBool01(value, &opts->add_bos)) return false;
    } else if (name == "--n_vocab") {
      if (!require_value(name, &value) || !ParseInt(value, &opts->n_vocab)) return false;
    } else if (name == "--seed") {
      if (!require_value(name, &value) || !ParseInt(value, &opts->seed)) return false;
    } else if (name == "--require_full_delegation") {
      if (!require_value(name, &value) || !ParseBool01(value, &opts->require_full_delegation)) return false;
    } else if (name == "--use_profiler") {
      if (!require_value(name, &value) || !ParseBool01(value, &opts->use_profiler)) return false;
    } else if (name == "--allow_fp16") {
      if (!require_value(name, &value) || !ParseBool01(value, &opts->allow_fp16)) return false;
    } else if (name == "--enable_weight_sharing") {
      if (!require_value(name, &value) || !ParseBool01(value, &opts->enable_weight_sharing)) return false;
    } else if (name == "--gpu_backend") {
      if (!require_value(name, &opts->gpu_backend)) return false;
    } else if (name == "--gpu_external_tensor_patterns") {
      if (!require_value(name, &value)) return false;
      opts->gpu_external_tensor_patterns = Split(value, ';');
    } else if (name == "--gpu_buffer_storage_patterns") {
      if (!require_value(name, &value)) return false;
      opts->gpu_buffer_storage_patterns = Split(value, ';');
    } else if (name == "--gpu_unsupported_op_preflight") {
      if (!require_value(name, &value) ||
          !ParseBool01(value, &opts->gpu_unsupported_op_preflight)) {
        return false;
      }
    } else if (name == "--gpu_unsupported_ops") {
      if (!require_value(name, &value)) return false;
      opts->gpu_unsupported_ops = SplitOpList(value);
    } else if (name == "--allow_partial") {
      if (!require_value(name, &value) || !ParseBool01(value, &opts->allow_partial)) return false;
    } else if (name == "--npu_unsupported_ops") {
      if (!require_value(name, &value)) return false;
      opts->npu_unsupported_ops = SplitOpList(value);
    } else if (name == "--timeout_secs") {
      if (!require_value(name, &value) || !ParseInt(value, &opts->timeout_secs)) return false;
    } else if (name == "--dispatch_library_path") {
      if (!require_value(name, &opts->dispatch_library_path)) return false;
    } else if (name == "--compiler_plugin_library_path") {
      if (!require_value(name, &opts->compiler_plugin_library_path)) return false;
    } else if (name == "--compiler_cache_path") {
      if (!require_value(name, &opts->compiler_cache_path)) return false;
    } else if (name == "--qnn_backend") {
      if (!require_value(name, &opts->qnn_backend)) return false;
    } else if (name == "--csv") {
      if (!require_value(name, &opts->csv_path)) return false;
    } else {
      std::cerr << "Unknown argument: " << name << "\n";
      return false;
    }
  }

  if (opts->model_path.empty()) {
    std::cerr << "--model is required.\n";
    return false;
  }
  if (opts->num_threads <= 0 || opts->n_prompt <= 0 || opts->n_gen <= 0 ||
      opts->prefill_duration_secs <= 0.0 || opts->decode_warmup_rounds < 0 ||
      opts->decode_measure_rounds <= 0) {
    std::cerr << "Invalid numeric arguments.\n";
    return false;
  }
  if (opts->backend == Backend::kLiteRtNpu &&
      (opts->dispatch_library_path.empty() ||
       opts->compiler_plugin_library_path.empty() ||
       opts->compiler_cache_path.empty())) {
    std::cerr << "litert_npu requires --dispatch_library_path, "
              << "--compiler_plugin_library_path, and --compiler_cache_path.\n";
    return false;
  }
  return true;
}

std::string ErrorToString(const litert::Error& error) {
  std::stringstream ss;
  ss << error;
  return ss.str();
}

double ReadStatusKb(const std::string& key) {
  std::ifstream in("/proc/self/status");
  if (!in.is_open()) return 0.0;
  std::string line;
  while (std::getline(in, line)) {
    if (!StartsWith(line, key + ":")) continue;
    std::stringstream ss(line.substr(key.size() + 1));
    double kb = 0.0;
    ss >> kb;
    return kb;
  }
  return 0.0;
}

double CurrentRssMb() { return ReadStatusKb("VmRSS") / 1024.0; }

double PeakRssMb() { return ReadStatusKb("VmHWM") / 1024.0; }

litert::HwAcceleratorSet RequestedAccelerators(const BenchOptions& opts) {
  litert::HwAcceleratorSet acc(litert::HwAccelerators::kNone);
  if (opts.backend == Backend::kLiteRtGpu) {
    acc |= litert::HwAccelerators::kGpu;
  } else if (opts.backend == Backend::kLiteRtNpu) {
    acc |= litert::HwAccelerators::kNpu;
  }
  if (opts.backend == Backend::kCpu || !opts.require_full_delegation) {
    acc |= litert::HwAccelerators::kCpu;
  }
  return acc;
}

litert::Expected<litert::Environment> CreateEnvironment(const BenchOptions& opts) {
  const int64_t requested = RequestedAccelerators(opts).value;
  std::vector<litert::EnvironmentOptions::Option> env_options;
  if (opts.backend == Backend::kLiteRtNpu) {
    env_options.push_back({litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
                           opts.dispatch_library_path.c_str()});
    env_options.push_back({litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
                           opts.compiler_plugin_library_path.c_str()});
    env_options.push_back({litert::EnvironmentOptions::Tag::kCompilerCacheDir,
                           opts.compiler_cache_path.c_str()});
  }
  env_options.push_back({litert::EnvironmentOptions::Tag::kAutoRegisterAccelerators,
                         requested});
  return litert::Environment::Create(
      litert::EnvironmentOptions(absl::MakeConstSpan(env_options)));
}

litert::Expected<litert::Options> CreateOptions(const BenchOptions& opts) {
  LITERT_ASSIGN_OR_RETURN(auto options, litert::Options::Create());
  const litert::HwAcceleratorSet acc = RequestedAccelerators(opts);

  if (acc & litert::HwAccelerators::kCpu) {
    LITERT_ASSIGN_OR_RETURN(auto& cpu_options, options.GetCpuOptions());
    cpu_options.SetNumThreads(opts.num_threads);
    LITERT_RETURN_IF_ERROR(cpu_options.SetKernelMode(opts.cpu_kernel_mode));
  }

  if (opts.backend == Backend::kLiteRtGpu) {
    LITERT_ASSIGN_OR_RETURN(auto& gpu_options, options.GetGpuOptions());
    gpu_options.EnableBenchmarkMode(true);
    if (opts.gpu_backend == "webgpu") {
      LITERT_RETURN_IF_ERROR(
          gpu_options.SetBackend(litert::GpuOptions::Backend::kWebGpu));
    } else if (opts.gpu_backend == "opengl" || opts.gpu_backend == "gl") {
      LITERT_RETURN_IF_ERROR(
          gpu_options.SetBackend(litert::GpuOptions::Backend::kOpenGl));
    } else {
      LITERT_RETURN_IF_ERROR(
          gpu_options.SetBackend(litert::GpuOptions::Backend::kOpenCl));
    }
    if (!opts.allow_fp16) {
      LITERT_RETURN_IF_ERROR(
          gpu_options.SetPrecision(litert::GpuOptions::Precision::kFp32));
    }
    if (opts.enable_weight_sharing) {
      gpu_options.EnableConstantTensorSharing(true);
    }
    for (const std::string& pattern : opts.gpu_external_tensor_patterns) {
      gpu_options.AddExternalTensorPattern(pattern.c_str());
    }
    for (const std::string& pattern : opts.gpu_buffer_storage_patterns) {
      gpu_options.AddBufferStorageTensorPattern(pattern.c_str());
    }
  }

  if (opts.backend == Backend::kLiteRtNpu) {
    LITERT_ASSIGN_OR_RETURN(auto& qnn_options, options.GetQualcommOptions());
    qnn_options.SetLogLevel(
        litert::qualcomm::QualcommOptions::LogLevel::kInfo);
    qnn_options.SetHtpPerformanceMode(
        litert::qualcomm::QualcommOptions::HtpPerformanceMode::kBurst);
    qnn_options.SetUseFoldReLU(false);
    qnn_options.SetUseConvHMX(true);
    qnn_options.SetOptimizationLevel(
        litert::qualcomm::QualcommOptions::OptimizationLevel::
            kOptimizeForInferenceO3);
    qnn_options.SetEnableWeightSharing(opts.enable_weight_sharing);
    if (opts.qnn_backend == "gpu") {
      qnn_options.SetBackend(litert::qualcomm::QualcommOptions::Backend::kGpu);
    } else if (opts.qnn_backend == "dsp") {
      qnn_options.SetBackend(litert::qualcomm::QualcommOptions::Backend::kDsp);
    } else {
      qnn_options.SetBackend(litert::qualcomm::QualcommOptions::Backend::kHtp);
    }
  }

  if (opts.use_profiler) {
    LITERT_ASSIGN_OR_RETURN(auto& runtime_options, options.GetRuntimeOptions());
    runtime_options.SetEnableProfiling(true);
  }

  LITERT_RETURN_IF_ERROR(options.SetHardwareAccelerators(acc));
  return options;
}

size_t NumElements(const litert::RankedTensorType& type) {
  auto n = type.Layout().NumElements();
  if (!n) return 0;
  return *n;
}

bool WriteIntValues(litert::TensorBuffer* buffer,
                    const std::vector<int32_t>& values,
                    bool pad_with_last,
                    const std::string& name) {
  auto type_or = buffer->TensorType();
  if (!type_or) {
    std::cerr << "Failed to read tensor type for " << name << ": "
              << ErrorToString(type_or.Error()) << "\n";
    return false;
  }
  const size_t n = NumElements(*type_or);
  if (n == 0) {
    std::cerr << "Invalid zero-sized tensor: " << name << "\n";
    return false;
  }

  const int32_t pad = values.empty() ? 0 : values.back();
  if (type_or->ElementType() == litert::ElementType::Int32) {
    std::vector<int32_t> data(n);
    for (size_t i = 0; i < n; ++i) {
      data[i] = i < values.size() ? values[i] : (pad_with_last ? pad : 0);
    }
    auto status = buffer->Write<int32_t>(absl::MakeConstSpan(data));
    if (!status) {
      std::cerr << "Failed to write int32 tensor " << name << ": "
                << ErrorToString(status.Error()) << "\n";
      return false;
    }
    return true;
  }

  if (type_or->ElementType() == litert::ElementType::Int64) {
    std::vector<int64_t> data(n);
    for (size_t i = 0; i < n; ++i) {
      data[i] = i < values.size() ? values[i] : (pad_with_last ? pad : 0);
    }
    auto status = buffer->Write<int64_t>(absl::MakeConstSpan(data));
    if (!status) {
      std::cerr << "Failed to write int64 tensor " << name << ": "
                << ErrorToString(status.Error()) << "\n";
      return false;
    }
    return true;
  }

  std::cerr << "Unsupported integer tensor type for " << name << "\n";
  return false;
}

bool CopyBuffer(litert::TensorBuffer* dst, litert::TensorBuffer* src,
                const std::string& name) {
  auto dst_size = dst->PackedSize();
  auto src_size = src->PackedSize();
  if (!dst_size || !src_size) {
    std::cerr << "Failed to read packed size while copying " << name << "\n";
    return false;
  }
  if (*dst_size != *src_size) {
    std::cerr << "Tensor size mismatch for " << name << ": src=" << *src_size
              << ", dst=" << *dst_size << "\n";
    return false;
  }

  auto src_lock = litert::TensorBufferScopedLock::Create<const uint8_t>(
      *src, litert::TensorBuffer::LockMode::kRead);
  if (!src_lock) {
    std::cerr << "Failed to lock source " << name << ": "
              << ErrorToString(src_lock.Error()) << "\n";
    return false;
  }
  auto dst_lock = litert::TensorBufferScopedLock::Create<uint8_t>(
      *dst, litert::TensorBuffer::LockMode::kWrite);
  if (!dst_lock) {
    std::cerr << "Failed to lock destination " << name << ": "
              << ErrorToString(dst_lock.Error()) << "\n";
    return false;
  }

  std::memcpy(dst_lock->second, src_lock->second, *src_size);
  return true;
}

bool ClearBuffer(litert::TensorBuffer* buffer, const std::string& name) {
  auto status = buffer->Clear();
  if (!status) {
    std::cerr << "Failed to clear " << name << ": "
              << ErrorToString(status.Error()) << "\n";
    return false;
  }
  return true;
}

bool HasInput(const SignatureBuffers& sig, const std::string& name) {
  return sig.input_index.find(name) != sig.input_index.end();
}

bool HasOutput(const SignatureBuffers& sig, const std::string& name) {
  return sig.output_index.find(name) != sig.output_index.end();
}

litert::TensorBuffer* Input(SignatureBuffers* sig, const std::string& name) {
  return &sig->inputs.at(sig->input_index.at(name));
}

litert::TensorBuffer* Output(SignatureBuffers* sig, const std::string& name) {
  return &sig->outputs.at(sig->output_index.at(name));
}

bool BuildSignatureBuffers(litert::CompiledModel* model,
                           const std::string& signature_name,
                           SignatureBuffers* buffers) {
  auto sig_index = model->GetSignatureIndex(signature_name);
  if (!sig_index) {
    std::cerr << "Missing signature '" << signature_name << "': "
              << ErrorToString(sig_index.Error()) << "\n";
    return false;
  }
  buffers->index = *sig_index;

  auto input_names = model->GetSignatureInputNames(*sig_index);
  auto output_names = model->GetSignatureOutputNames(*sig_index);
  if (!input_names || !output_names) {
    std::cerr << "Failed to read signature IO names for " << signature_name
              << "\n";
    return false;
  }
  for (absl::string_view name : *input_names) {
    buffers->input_names.emplace_back(name);
  }
  for (absl::string_view name : *output_names) {
    buffers->output_names.emplace_back(name);
  }
  for (size_t i = 0; i < buffers->input_names.size(); ++i) {
    buffers->input_index[buffers->input_names[i]] = i;
  }
  for (size_t i = 0; i < buffers->output_names.size(); ++i) {
    buffers->output_index[buffers->output_names[i]] = i;
  }

  auto inputs = model->CreateInputBuffers(*sig_index);
  auto outputs = model->CreateOutputBuffers(*sig_index);
  if (!inputs || !outputs) {
    std::cerr << "Failed to create tensor buffers for " << signature_name
              << "\n";
    return false;
  }
  buffers->inputs = std::move(*inputs);
  buffers->outputs = std::move(*outputs);

  if (!HasInput(*buffers, "tokens") || !HasInput(*buffers, "input_pos")) {
    std::cerr << "Signature " << signature_name
              << " must contain input tensors 'tokens' and 'input_pos'.\n";
    return false;
  }
  return true;
}

bool InitContext(litert::CompiledModel* model, const BenchOptions& opts,
                 BenchContext* ctx) {
  if (!BuildSignatureBuffers(model, opts.prefill_signature, &ctx->prefill) ||
      !BuildSignatureBuffers(model, opts.decode_signature, &ctx->decode)) {
    return false;
  }

  for (const std::string& name : ctx->prefill.input_names) {
    if (StartsWith(name, "kv_cache_k_") || StartsWith(name, "kv_cache_v_")) {
      ctx->kv_names.push_back(name);
    }
  }
  std::sort(ctx->kv_names.begin(), ctx->kv_names.end());
  if (ctx->kv_names.empty()) {
    std::cerr << "No KV cache tensors found.\n";
    return false;
  }
  for (const std::string& name : ctx->kv_names) {
    if (!HasInput(ctx->decode, name) || !HasOutput(ctx->decode, name) ||
        !HasOutput(ctx->prefill, name)) {
      std::cerr << "Missing KV cache tensor in signature IO: " << name << "\n";
      return false;
    }
  }
  return true;
}

std::vector<int32_t> BuildPromptTokens(int n_prompt, bool add_bos,
                                       int bos_token, std::mt19937* rng,
                                       std::uniform_int_distribution<int32_t>* d) {
  std::vector<int32_t> out(n_prompt);
  if (n_prompt <= 0) return out;
  out[0] = add_bos ? bos_token : (*d)(*rng);
  for (int i = 1; i < n_prompt; ++i) {
    out[i] = (*d)(*rng);
  }
  return out;
}

int InferPromptLength(BenchContext* ctx) {
  auto type_or = Input(&ctx->prefill, "tokens")->TensorType();
  if (!type_or) return -1;
  return static_cast<int>(NumElements(*type_or));
}

bool IsKvName(const std::string& name) {
  return StartsWith(name, "kv_cache_k_") || StartsWith(name, "kv_cache_v_");
}

int InferVocabSize(litert::CompiledModel* model, const BenchOptions& opts,
                   const BenchContext& ctx) {
  if (opts.n_vocab > 0) return opts.n_vocab;
  std::string logits_name;
  if (HasOutput(ctx.decode, "logits")) {
    logits_name = "logits";
  } else {
    for (const std::string& name : ctx.decode.output_names) {
      if (!IsKvName(name)) {
        logits_name = name;
        break;
      }
    }
  }
  if (logits_name.empty()) return -1;

  auto type_or = model->GetOutputTensorType(ctx.decode.index, logits_name);
  if (!type_or) return -1;
  const auto dims = type_or->Layout().Dimensions();
  if (dims.empty()) return -1;
  return dims[dims.size() - 1];
}

bool ResetKv(BenchContext* ctx) {
  for (const std::string& name : ctx->kv_names) {
    if (!ClearBuffer(Input(&ctx->prefill, name), "prefill/" + name) ||
        !ClearBuffer(Input(&ctx->decode, name), "decode/" + name)) {
      return false;
    }
  }
  return true;
}

bool RunPrefill(litert::CompiledModel* model, BenchContext* ctx,
                const BenchOptions& opts, std::mt19937* rng,
                std::uniform_int_distribution<int32_t>* token_dist,
                bool copy_kv_to_decode, double* invoke_seconds) {
  const std::vector<int32_t> prompt_tokens =
      BuildPromptTokens(opts.n_prompt, opts.add_bos, opts.bos_token, rng,
                        token_dist);
  std::vector<int32_t> prefill_pos(static_cast<size_t>(opts.n_prompt));
  for (int i = 0; i < opts.n_prompt; ++i) {
    prefill_pos[i] = i;
  }

  if (!WriteIntValues(Input(&ctx->prefill, "tokens"), prompt_tokens,
                      true, "prefill/tokens") ||
      !WriteIntValues(Input(&ctx->prefill, "input_pos"), prefill_pos,
                      true, "prefill/input_pos")) {
    return false;
  }

  const auto start = Clock::now();
  auto status = model->Run(ctx->prefill.index, ctx->prefill.inputs,
                           ctx->prefill.outputs);
  const auto end = Clock::now();
  if (!status) {
    std::cerr << "Prefill invoke failed: " << ErrorToString(status.Error())
              << "\n";
    return false;
  }
  *invoke_seconds = std::chrono::duration<double>(end - start).count();

  if (copy_kv_to_decode) {
    for (const std::string& name : ctx->kv_names) {
      if (!CopyBuffer(Input(&ctx->decode, name), Output(&ctx->prefill, name),
                      "prefill->decode/" + name)) {
        return false;
      }
    }
  }
  return true;
}

bool RunDecodeRound(litert::CompiledModel* model, BenchContext* ctx,
                    const BenchOptions& opts, std::mt19937* rng,
                    std::uniform_int_distribution<int32_t>* token_dist,
                    double* elapsed_s) {
  int32_t decode_token = opts.add_bos ? opts.bos_token : (*token_dist)(*rng);

  const auto start = Clock::now();
  for (int step = 0; step < opts.n_gen; ++step) {
    if (!WriteIntValues(Input(&ctx->decode, "tokens"), {decode_token},
                        true, "decode/tokens")) {
      return false;
    }
    const int32_t abs_pos = opts.n_prompt + step;
    if (!WriteIntValues(Input(&ctx->decode, "input_pos"), {abs_pos},
                        true, "decode/input_pos")) {
      return false;
    }

    auto status = model->Run(ctx->decode.index, ctx->decode.inputs,
                             ctx->decode.outputs);
    if (!status) {
      std::cerr << "Decode invoke failed at step " << step << ": "
                << ErrorToString(status.Error()) << "\n";
      return false;
    }

    for (const std::string& name : ctx->kv_names) {
      if (!CopyBuffer(Input(&ctx->decode, name), Output(&ctx->decode, name),
                      "decode-loop/" + name)) {
        return false;
      }
    }
    decode_token = (*token_dist)(*rng);
  }
  const auto end = Clock::now();
  *elapsed_s = std::chrono::duration<double>(end - start).count();
  return true;
}

bool RunPrefillBenchmark(litert::CompiledModel* model, BenchContext* ctx,
                         const BenchOptions& opts, std::mt19937* rng,
                         std::uniform_int_distribution<int32_t>* token_dist,
                         Metrics* metrics) {
  while (metrics->prefill_elapsed_s < opts.prefill_duration_secs) {
    if (!ResetKv(ctx)) return false;
    double invoke_s = 0.0;
    if (!RunPrefill(model, ctx, opts, rng, token_dist, false, &invoke_s)) {
      return false;
    }
    metrics->prefill_elapsed_s += invoke_s;
    metrics->prefill_runs++;
    std::cout << "[PREFILL] run=" << metrics->prefill_runs
              << " invoke_ms=" << invoke_s * 1000.0
              << " elapsed_s=" << metrics->prefill_elapsed_s << "\n";
  }

  metrics->prefill_avg_ms =
      (metrics->prefill_elapsed_s * 1000.0) / metrics->prefill_runs;
  metrics->prefill_tps =
      (static_cast<double>(opts.n_prompt) * metrics->prefill_runs) /
      metrics->prefill_elapsed_s;
  return true;
}

bool RunDecodeBenchmark(litert::CompiledModel* model, BenchContext* ctx,
                        const BenchOptions& opts, std::mt19937* rng,
                        std::uniform_int_distribution<int32_t>* token_dist,
                        Metrics* metrics) {
  const int total_rounds =
      opts.decode_warmup_rounds + opts.decode_measure_rounds;
  metrics->decode_warmup_rounds = opts.decode_warmup_rounds;

  for (int round = 0; round < total_rounds; ++round) {
    if (!ResetKv(ctx)) return false;
    double prefill_s = 0.0;
    if (!RunPrefill(model, ctx, opts, rng, token_dist, true, &prefill_s)) {
      return false;
    }

    double decode_s = 0.0;
    if (!RunDecodeRound(model, ctx, opts, rng, token_dist, &decode_s)) {
      return false;
    }

    const bool measured = round >= opts.decode_warmup_rounds;
    std::cout << (measured ? "[DECODE_MEASURED]" : "[DECODE_WARMUP ]")
              << " round=" << round
              << " decode_ms=" << decode_s * 1000.0
              << " decode_tps=" << static_cast<double>(opts.n_gen) / decode_s
              << "\n";
    if (measured) {
      metrics->decode_elapsed_s += decode_s;
      metrics->decode_rounds++;
    }
  }

  metrics->decode_avg_ms =
      (metrics->decode_elapsed_s * 1000.0) / metrics->decode_rounds;
  metrics->decode_avg_token_ms =
      (metrics->decode_elapsed_s * 1000.0) /
      (static_cast<double>(opts.n_gen) * metrics->decode_rounds);
  metrics->decode_tps =
      (static_cast<double>(opts.n_gen) * metrics->decode_rounds) /
      metrics->decode_elapsed_s;
  return true;
}

std::string CsvEscape(const std::string& value) {
  if (value.find_first_of(",\"\n") == std::string::npos) return value;
  std::string out = "\"";
  for (char c : value) {
    if (c == '"') out += "\"\"";
    else out += c;
  }
  out += '"';
  return out;
}

bool WriteSummaryCsv(const std::string& path, const BenchOptions& opts,
                     const DelegateInfo& delegate_info,
                     const Metrics& metrics) {
  std::ofstream out(path, std::ios::out | std::ios::trunc);
  if (!out.is_open()) return false;

  out << "model,backend,delegate_status,delegate_message,num_threads,"
      << "n_prompt,n_gen,prefill_duration_secs,prefill_runs,"
      << "prefill_elapsed_s,prefill_avg_ms,prefill_tps,"
      << "decode_warmup_rounds,decode_rounds,decode_elapsed_s,"
      << "decode_avg_ms,decode_avg_token_ms,decode_tps,init_rss_mb,"
      << "final_rss_mb,peak_rss_mb,execution_plan_nodes,"
      << "delegated_kernel_nodes,preflight_unsupported_op_count\n";

  out << std::fixed << std::setprecision(6)
      << CsvEscape(opts.model_path) << ","
      << opts.backend_name << ","
      << delegate_info.status << ","
      << CsvEscape(delegate_info.message) << ","
      << opts.num_threads << ","
      << opts.n_prompt << ","
      << opts.n_gen << ","
      << opts.prefill_duration_secs << ","
      << metrics.prefill_runs << ","
      << metrics.prefill_elapsed_s << ","
      << metrics.prefill_avg_ms << ","
      << metrics.prefill_tps << ","
      << metrics.decode_warmup_rounds << ","
      << metrics.decode_rounds << ","
      << metrics.decode_elapsed_s << ","
      << metrics.decode_avg_ms << ","
      << metrics.decode_avg_token_ms << ","
      << metrics.decode_tps << ","
      << metrics.init_rss_mb << ","
      << metrics.final_rss_mb << ","
      << metrics.peak_rss_mb << ","
      << delegate_info.execution_plan_nodes << ","
      << delegate_info.delegated_kernel_nodes << ","
      << delegate_info.preflight_unsupported_op_count << "\n";
  return true;
}

bool GpuUnsupportedOpPreflight(const BenchOptions& opts, DelegateInfo* info) {
  if (opts.backend != Backend::kLiteRtGpu ||
      !opts.gpu_unsupported_op_preflight || opts.gpu_unsupported_ops.empty()) {
    return false;
  }

  std::ifstream in(opts.model_path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    std::cerr << "GPU op preflight skipped; failed to open model: "
              << opts.model_path << "\n";
    return false;
  }
  const std::streamsize size = in.tellg();
  if (size <= 0) {
    std::cerr << "GPU op preflight skipped; empty model file: "
              << opts.model_path << "\n";
    return false;
  }
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> data(static_cast<size_t>(size));
  if (!in.read(reinterpret_cast<char*>(data.data()), size)) {
    std::cerr << "GPU op preflight skipped; failed to read model: "
              << opts.model_path << "\n";
    return false;
  }

  flatbuffers::Verifier verifier(data.data(), data.size());
  if (!tflite::VerifyModelBuffer(verifier)) {
    std::cerr << "GPU op preflight skipped; model is not a valid TFLite "
              << "flatbuffer according to schema verifier.\n";
    return false;
  }

  const tflite::Model* model = tflite::GetModel(data.data());
  if (model == nullptr || model->operator_codes() == nullptr ||
      model->subgraphs() == nullptr) {
    std::cerr << "GPU op preflight skipped; model has no operator metadata.\n";
    return false;
  }

  std::map<std::string, int> unsupported_counts;
  int total_ops = 0;
  for (const tflite::SubGraph* subgraph : *model->subgraphs()) {
    if (subgraph == nullptr || subgraph->operators() == nullptr) continue;
    for (const tflite::Operator* op : *subgraph->operators()) {
      if (op == nullptr) continue;
      ++total_ops;
      const uint32_t opcode_index = op->opcode_index();
      if (opcode_index >= model->operator_codes()->size()) continue;
      const tflite::OperatorCode* opcode =
          model->operator_codes()->Get(opcode_index);
      if (opcode == nullptr) continue;

      std::string op_name;
      if (opcode->builtin_code() == tflite::BuiltinOperator_CUSTOM) {
        op_name = opcode->custom_code() ? opcode->custom_code()->str() : "CUSTOM";
      } else {
        op_name = tflite::EnumNameBuiltinOperator(opcode->builtin_code());
      }
      op_name = NormalizeOpName(std::move(op_name));
      if (ContainsOp(opts.gpu_unsupported_ops, op_name)) {
        unsupported_counts[op_name]++;
      }
    }
  }

  if (unsupported_counts.empty()) return false;

  info->status = "unsupported";
  info->execution_plan_nodes = total_ops;
  int unsupported_total = 0;
  for (const auto& [name, count] : unsupported_counts) {
    unsupported_total += count;
  }
  info->preflight_unsupported_op_count = unsupported_total;
  info->message =
      "LiteRT GPU preflight blocked accelerator creation because the model "
      "contains ops currently observed to be unsupported by the LiteRT OpenCL "
      "accelerator for these LLM artifacts: " + JoinOpCounts(unsupported_counts);
  return true;
}

bool NpuUnsupportedOpPreflight(const BenchOptions& opts, DelegateInfo* info) {
  if (opts.backend != Backend::kLiteRtNpu || opts.npu_unsupported_ops.empty()) {
    return false;
  }

  std::ifstream in(opts.model_path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    std::cerr << "NPU op preflight skipped; failed to open model: "
              << opts.model_path << "\n";
    return false;
  }
  const std::streamsize size = in.tellg();
  if (size <= 0) {
    std::cerr << "NPU op preflight skipped; empty model file: "
              << opts.model_path << "\n";
    return false;
  }
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> data(static_cast<size_t>(size));
  if (!in.read(reinterpret_cast<char*>(data.data()), size)) {
    std::cerr << "NPU op preflight skipped; failed to read model: "
              << opts.model_path << "\n";
    return false;
  }

  flatbuffers::Verifier verifier(data.data(), data.size());
  if (!tflite::VerifyModelBuffer(verifier)) {
    std::cerr << "NPU op preflight skipped; model is not a valid TFLite "
              << "flatbuffer according to schema verifier.\n";
    return false;
  }

  const tflite::Model* model = tflite::GetModel(data.data());
  if (model == nullptr || model->operator_codes() == nullptr ||
      model->subgraphs() == nullptr) {
    std::cerr << "NPU op preflight skipped; model has no operator metadata.\n";
    return false;
  }

  std::map<std::string, int> unsupported_counts;
  int total_ops = 0;
  for (const tflite::SubGraph* subgraph : *model->subgraphs()) {
    if (subgraph == nullptr || subgraph->operators() == nullptr) continue;
    for (const tflite::Operator* op : *subgraph->operators()) {
      if (op == nullptr) continue;
      ++total_ops;
      const uint32_t opcode_index = op->opcode_index();
      if (opcode_index >= model->operator_codes()->size()) continue;
      const tflite::OperatorCode* opcode =
          model->operator_codes()->Get(opcode_index);
      if (opcode == nullptr) continue;

      std::string op_name;
      if (opcode->builtin_code() == tflite::BuiltinOperator_CUSTOM) {
        op_name = opcode->custom_code() ? opcode->custom_code()->str() : "CUSTOM";
      } else {
        op_name = tflite::EnumNameBuiltinOperator(opcode->builtin_code());
      }
      op_name = NormalizeOpName(std::move(op_name));
      if (ContainsOp(opts.npu_unsupported_ops, op_name)) {
        unsupported_counts[op_name]++;
      }
    }
  }

  if (unsupported_counts.empty()) return false;

  info->status = "unsupported";
  info->execution_plan_nodes = total_ops;
  int unsupported_total = 0;
  for (const auto& [name, count] : unsupported_counts) {
    unsupported_total += count;
  }
  info->preflight_unsupported_op_count = unsupported_total;
  info->message =
      "LiteRT NPU preflight blocked accelerator creation because the model "
      "contains ops currently observed to be unsupported by the QNN HTP "
      "backend for these LLM artifacts: " + JoinOpCounts(unsupported_counts);
  return true;
}

void PrintResultLines(const BenchOptions& opts, const DelegateInfo& delegate_info,
                      const Metrics& metrics) {
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "RESULT model=" << opts.model_path << "\n";
  std::cout << "RESULT backend=" << opts.backend_name << "\n";
  std::cout << "RESULT delegate_status=" << delegate_info.status << "\n";
  if (!delegate_info.message.empty()) {
    std::cout << "RESULT delegate_message=" << delegate_info.message << "\n";
  }
  std::cout << "RESULT execution_plan_nodes="
            << delegate_info.execution_plan_nodes << "\n";
  std::cout << "RESULT delegated_kernel_nodes="
            << delegate_info.delegated_kernel_nodes << "\n";
  std::cout << "RESULT preflight_unsupported_op_count="
            << delegate_info.preflight_unsupported_op_count << "\n";
  std::cout << "RESULT num_threads=" << opts.num_threads << "\n";
  std::cout << "RESULT n_prompt=" << opts.n_prompt << "\n";
  std::cout << "RESULT n_gen=" << opts.n_gen << "\n";
  std::cout << "RESULT prefill_runs=" << metrics.prefill_runs << "\n";
  std::cout << "RESULT prefill_elapsed_s=" << metrics.prefill_elapsed_s << "\n";
  std::cout << "RESULT prefill_avg_ms=" << metrics.prefill_avg_ms << "\n";
  std::cout << "RESULT prefill_tps=" << metrics.prefill_tps << "\n";
  std::cout << "RESULT decode_warmup_rounds="
            << metrics.decode_warmup_rounds << "\n";
  std::cout << "RESULT decode_rounds=" << metrics.decode_rounds << "\n";
  std::cout << "RESULT decode_elapsed_s=" << metrics.decode_elapsed_s << "\n";
  std::cout << "RESULT decode_avg_ms=" << metrics.decode_avg_ms << "\n";
  std::cout << "RESULT decode_avg_token_ms="
            << metrics.decode_avg_token_ms << "\n";
  std::cout << "RESULT decode_tps=" << metrics.decode_tps << "\n";
  std::cout << "RESULT init_rss_mb=" << metrics.init_rss_mb << "\n";
  std::cout << "RESULT final_rss_mb=" << metrics.final_rss_mb << "\n";
  std::cout << "RESULT peak_rss_mb=" << metrics.peak_rss_mb << "\n";
}

DelegateInfo BuildDelegateInfo(litert::CompiledModel* model,
                               const BenchOptions& opts,
                               const DelegateInfo& preflight_info) {
  DelegateInfo info;
  // Carry over preflight counts if available.
  info.execution_plan_nodes = preflight_info.execution_plan_nodes;
  info.preflight_unsupported_op_count = preflight_info.preflight_unsupported_op_count;

  if (opts.backend == Backend::kCpu) {
    info.status = "fallback_cpu";
    return info;
  }

  auto fully = model->IsFullyAccelerated();
  if (!fully) {
    info.status = "partial_delegate";
    info.message = "CompiledModel created; IsFullyAccelerated failed: " +
                   ErrorToString(fully.Error());
    return info;
  }
  if (*fully) {
    info.status = "full_delegate";
  } else {
    info.status = "partial_delegate";
    info.message =
        "CompiledModel created with CPU fallback allowed; check LiteRT logs for "
        "per-op fallback details.";
  }
  return info;
}

}  // namespace

int main(int argc, char** argv) {
  BenchOptions opts;
  if (!ParseArgs(argc, argv, &opts)) {
    std::cerr << "\nUse --help to show full options.\n";
    return 1;
  }
  if (opts.show_help) return 0;

  // Install crash/timeout protection before any LiteRT operations.
  InstallSignalHandlers(opts);

  DelegateInfo preflight_info;
  bool gpu_preflight_blocked = GpuUnsupportedOpPreflight(opts, &preflight_info);
  bool npu_preflight_blocked = NpuUnsupportedOpPreflight(opts, &preflight_info);

  if (gpu_preflight_blocked || npu_preflight_blocked) {
    if (!opts.allow_partial) {
      // Default behavior: preflight blocks execution.
      Metrics empty_metrics;
      PrintResultLines(opts, preflight_info, empty_metrics);
      if (!opts.csv_path.empty() &&
          !WriteSummaryCsv(opts.csv_path, opts, preflight_info, empty_metrics)) {
        std::cerr << "Failed to write CSV: " << opts.csv_path << "\n";
        return 1;
      }
      std::cerr << preflight_info.message << "\n";
      return 2;
    }
    // allow_partial=1: warn but proceed anyway.
    std::cerr << "WARNING: Preflight found unsupported ops, but --allow_partial=1.\n"
              << "Proceeding; process may crash due to LiteRT partial delegation bug.\n"
              << preflight_info.message << "\n";
  }

  auto env_or = CreateEnvironment(opts);
  if (!env_or) {
    std::cerr << "Failed to create LiteRT environment: "
              << ErrorToString(env_or.Error()) << "\n";
    return 1;
  }
  auto options_or = CreateOptions(opts);
  if (!options_or) {
    std::cerr << "Failed to create LiteRT options: "
              << ErrorToString(options_or.Error()) << "\n";
    return 1;
  }

  litert::Environment env = std::move(*env_or);
  litert::Options options = std::move(*options_or);
  auto compiled_or = litert::CompiledModel::Create(env, opts.model_path, options);
  if (!compiled_or) {
    DelegateInfo failed;
    failed.status = "failed";
    failed.message = ErrorToString(compiled_or.Error());
    Metrics empty_metrics;
    PrintResultLines(opts, failed, empty_metrics);
    if (!opts.csv_path.empty() &&
        !WriteSummaryCsv(opts.csv_path, opts, failed, empty_metrics)) {
      std::cerr << "Failed to write CSV: " << opts.csv_path << "\n";
      return 1;
    }
    std::cerr << "Failed to create CompiledModel: " << failed.message << "\n";
    return 1;
  }
  litert::CompiledModel compiled_model = std::move(*compiled_or);
  DelegateInfo delegate_info = BuildDelegateInfo(&compiled_model, opts, preflight_info);
  if (opts.require_full_delegation && delegate_info.status != "full_delegate") {
    Metrics empty_metrics;
    PrintResultLines(opts, delegate_info, empty_metrics);
    if (!opts.csv_path.empty() &&
        !WriteSummaryCsv(opts.csv_path, opts, delegate_info, empty_metrics)) {
      std::cerr << "Failed to write CSV: " << opts.csv_path << "\n";
      return 1;
    }
    std::cerr << "Full delegation required but not achieved.\n";
    return 2;
  }

  BenchContext ctx;
  if (!InitContext(&compiled_model, opts, &ctx)) {
    return 1;
  }

  const int prompt_tensor_len = InferPromptLength(&ctx);
  if (prompt_tensor_len <= 0) {
    std::cerr << "Invalid prefill token length from model.\n";
    return 1;
  }
  if (opts.n_prompt != prompt_tensor_len) {
    std::cerr << "Warning: n_prompt=" << opts.n_prompt
              << " but model prefill token length=" << prompt_tensor_len
              << ". Using model length.\n";
    opts.n_prompt = prompt_tensor_len;
  }

  opts.n_vocab = InferVocabSize(&compiled_model, opts, ctx);
  if (opts.n_vocab <= 0) {
    std::cerr << "Failed to infer n_vocab from decode logits. Use --n_vocab.\n";
    return 1;
  }

  std::mt19937 rng(opts.seed);
  std::uniform_int_distribution<int32_t> token_dist(0, opts.n_vocab - 1);

  std::cout << "Model: " << opts.model_path << "\n";
  std::cout << "Backend: " << opts.backend_name << "\n";
  std::cout << "Delegate status: " << delegate_info.status << "\n";
  if (!delegate_info.message.empty()) {
    std::cout << "Delegate message: " << delegate_info.message << "\n";
  }
  std::cout << "Signatures: prefill='" << opts.prefill_signature
            << "', decode='" << opts.decode_signature << "'\n";
  std::cout << "Prompt tokens: " << opts.n_prompt << ", decode tokens: "
            << opts.n_gen << "\n";
  std::cout << "Prefill measured duration: " << opts.prefill_duration_secs
            << " s\n";
  std::cout << "Decode warmup rounds: " << opts.decode_warmup_rounds
            << ", measured rounds: " << opts.decode_measure_rounds << "\n";
  std::cout << "Vocab size: " << opts.n_vocab << ", add_bos="
            << (opts.add_bos ? 1 : 0) << ", bos_token=" << opts.bos_token
            << "\n";

  Metrics metrics;
  metrics.init_rss_mb = CurrentRssMb();

  if (!RunPrefillBenchmark(&compiled_model, &ctx, opts, &rng, &token_dist,
                           &metrics)) {
    return 1;
  }
  if (!RunDecodeBenchmark(&compiled_model, &ctx, opts, &rng, &token_dist,
                          &metrics)) {
    return 1;
  }

  metrics.final_rss_mb = CurrentRssMb();
  metrics.peak_rss_mb = PeakRssMb();

  std::cout << "\n========== Summary ==========\n";
  std::cout << std::fixed << std::setprecision(6)
            << "Prefill TPS: " << metrics.prefill_tps
            << " avg_ms=" << metrics.prefill_avg_ms
            << " runs=" << metrics.prefill_runs << "\n"
            << "Decode TPS: " << metrics.decode_tps
            << " avg_round_ms=" << metrics.decode_avg_ms
            << " avg_token_ms=" << metrics.decode_avg_token_ms
            << " rounds=" << metrics.decode_rounds << "\n"
            << "RSS MB: init=" << metrics.init_rss_mb
            << " final=" << metrics.final_rss_mb
            << " peak=" << metrics.peak_rss_mb << "\n";

  PrintResultLines(opts, delegate_info, metrics);

  if (!opts.csv_path.empty()) {
    if (!WriteSummaryCsv(opts.csv_path, opts, delegate_info, metrics)) {
      std::cerr << "Failed to write CSV: " << opts.csv_path << "\n";
      return 1;
    }
    std::cout << "CSV written to: " << opts.csv_path << "\n";
  }

  return 0;
}
