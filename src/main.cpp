#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "backend.h"
#include "batch.h"
#include "chat.h"
#include "context.h"
#include "debug.h"
#include "forward.h"
#include "gguf_loader.h"
#include "gguf_tokenizer.h"
#include "loader.h"
#include "model.h"
#include "prompt_builder.h"
#include "request_context.h"
#include "sampler.h"
#include "tensor.h"
#include "terminal.h"
#include "tokenizer.h"

static void DumpLogits(const Tensor& logits, const std::string& dump_path, int step) {
    const std::string path = (std::filesystem::path(dump_path) /
                              ("logits_step" + std::to_string(step) + ".bin")).string();
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("failed to open logits dump file: " + path);
    }
    out.write(reinterpret_cast<const char*>(logits.data.data()),
              static_cast<std::streamsize>(logits.data.size() * sizeof(float)));
    if (!out.good()) {
        throw std::runtime_error("failed to write logits to: " + path);
    }
}

static bool ParseIntArg(const char* text, int& value) {
    char* end = nullptr;
    int64_t parsed = std::strtoll(text, &end, 10);
    if (end == text || *end != '\0') {
        return false;
    }
    if (parsed < 0 || parsed > 1000000) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}
// 创造dump目录
static void EnsureDumpDirectory(const std::string& path) {
    std::error_code error;
    std::filesystem::create_directories(path, error);
    if (error) {
        throw std::runtime_error("failed to create logits dump directory: " + path + ": " + error.message());
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::runtime_error("logits dump path is not a directory: " + path);
    }
}

static bool IsGgufFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return false;
    }
    char magic[4];
    return f.read(magic, 4) && std::memcmp(magic, "GGUF", 4) == 0;
}

static std::vector<std::filesystem::path> FindGgufInDirectory(const std::string& path) {
    std::vector<std::filesystem::path> candidates;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(path, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ".gguf" && IsGgufFile(entry.path().string())) {
            candidates.push_back(entry.path());
        }
    }

    std::sort(candidates.begin(), candidates.end());
    return candidates;
}

static bool ParseFloatArg(const char* text, float& value) {
    char* end = nullptr;
    errno = 0;
    double parsed = std::strtod(text, &end);
    if (end == text || *end != '\0') {
        return false;
    }
    if (errno == ERANGE || !std::isfinite(parsed) || parsed < 0.0 ||
        parsed > 10000.0) {
        return false;
    }
    value = static_cast<float>(parsed);
    return true;
}

static bool ParseUintArg(const char* text, unsigned int& value) {
    if (text[0] == '-' || text[0] == '\0') {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    uint64_t parsed = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0') {
        return false;
    }
    if (errno == ERANGE || parsed > std::numeric_limits<unsigned int>::max()) {
        return false;
    }
    value = static_cast<unsigned int>(parsed);
    return true;
}

static bool ParseBackendArg(const char* text, BackendConfig& config) {
    BackendKind kind;
    if (!ParseBackendKind(text, kind)) {
        return false;
    }
    config.kind = kind;
    return true;
}

static bool ParseDeviceArg(const char* text, BackendConfig& config) {
    int device_id = 0;
    if (!ParseIntArg(text, device_id) || device_id < 0) {
        return false;
    }
    config.device_id = device_id;
    config.device_id_set = true;
    return true;
}

static std::string ResolvModelDescriptorTokenizerPath(const std::string& config_path) {
    try {
        ModelDescriptor model_descriptor = ParseDescriptor(config_path);
        if (model_descriptor.tokenizer.type != TokenizerType::JsonVocab  || model_descriptor.tokenizer.path.empty()) {
            return "";
        }
        std::filesystem::path tokenizer_path(model_descriptor.tokenizer.path);
        if (tokenizer_path.is_relative()) {
            std::filesystem::path config_file(config_path);
            tokenizer_path = config_file.parent_path() / tokenizer_path;
        }
        return tokenizer_path.string();
    } catch (const std::exception&) {
        return "";
    }
}

static std::unique_ptr<ITokenizer> CreateTokenizerFromVocabHint(const std::string& vocab_path) {
    std::filesystem::path vocab(vocab_path);
    std::filesystem::path dir = vocab.parent_path();
    std::filesystem::path merges = dir / "merges.txt";
    std::filesystem::path special = dir / "special_tokens.json";
    if (std::filesystem::exists(merges)) {
        return CreateBpeTokenizer(vocab.string(), merges.string(), special.string());
    }
    return CreateTokenizer(vocab.string());
}

// --quant 的运行时权重量化模式；Native 表示沿用模型文件自带精度。
enum class QuantMode {
    Native,
    Q8_0,
    Q4_0,
};

static const char* QuantModeToString(QuantMode mode) {
    switch (mode) {
        case QuantMode::Native: return "model-native";
        case QuantMode::Q8_0: return "q8_0";
        case QuantMode::Q4_0: return "q4_0";
    }
    return "unknown";
}

// 量化尚未接入静态库，先保留接口：真正调用时明确报未完成。
static void QuantizeModelToQ80(Model& model) {
    (void)model;
    throw std::runtime_error("QuantizeModelToQ80 尚未实现");
}

static void QuantizeModelToQ40(Model& model) {
    (void)model;
    throw std::runtime_error("QuantizeModelToQ40 尚未实现");
}

static void ApplyQuantOverride(Model& model, QuantMode quant_type) {
    switch (quant_type) {
        case QuantMode::Native:
            return;
        case QuantMode::Q8_0:
            QuantizeModelToQ80(model);
            return;
        case QuantMode::Q4_0:
            QuantizeModelToQ40(model);
            return;
        default:
            throw std::runtime_error(std::string("unsupported quant type: ")
                                     + QuantModeToString(quant_type));
    }
}

struct LoadedModel {
    Model model;
    std::unique_ptr<ITokenizer> tokenizer;
    std::string chat_template;
};
static LoadedModel LoadModelAndTokenizer(
    const std::string& path,
    const std::string& explicit_config_path = "",
    const std::string& explicit_tokenizer_path = "") {
    LoadedModel result;

    std::string model_path = path;
    std::string config_path;
    std::string tokenizer_path;
    bool is_gguf = false;
    const bool is_directory = std::filesystem::is_directory(path);
    if (is_directory) {
        std::filesystem::path bin_path = std::filesystem::path(path) / "model.bin";
        std::filesystem::path json_path = std::filesystem::path(path) / "model.json";
        auto candidates = FindGgufInDirectory(path);
        std::string gguf_path = candidates.empty() ? "" : candidates.front().string();
        // 是否是gguf格式
        if ((!std::filesystem::exists(bin_path) || !std::filesystem::exists(json_path)) && !gguf_path.empty()) {
            model_path = gguf_path;
            is_gguf = true;
        }
    } else {
        is_gguf = IsGgufFile(path);
    }
    
    if (is_gguf){
        result.model = LoadGgufModel(model_path);
        if (!result.model.loaded) {
            return result;
        }
        // 加载分词器
        if (!explicit_tokenizer_path.empty()) {
            result.tokenizer = CreateTokenizerFromVocabHint(explicit_tokenizer_path);
        } else {
            result.tokenizer = CreateGgufTokenizer(model_path);
        }

        // gguf分词器失效, 回退
        if (!result.tokenizer) {
            std::filesystem::path gguf_dir = std::filesystem::path(model_path).parent_path();
            std::string vocab_path = (gguf_dir / "vocab.json").string();
            std::string merges_path = (gguf_dir / "merges.txt").string();
            std::string special_path = (gguf_dir / "special_tokens.json").string();
            if (std::filesystem::exists(vocab_path) && std::filesystem::exists(merges_path)) {
                result.tokenizer = CreateBpeTokenizer(vocab_path, merges_path, special_path);
            }
        }
        // 加载模板
        result.chat_template = LoadChatTemplateFromGguf(model_path);
    } else {
        if (is_directory) {
            model_path = (std::filesystem::path(path) / "model.bin").string();
            config_path = (std::filesystem::path(path) / "model.json").string();
        } else {
            model_path = path;
            if (!explicit_config_path.empty()) {
                config_path = explicit_config_path;
            } else {
                config_path = (std::filesystem::path(path).parent_path() / "model.json").string();
            }
        }
        result.model = LoadModel(config_path, model_path);
        if (!result.model.loaded) {
            return result;
        }
        if (!explicit_tokenizer_path.empty()) {
            tokenizer_path = explicit_tokenizer_path;
        }
        if (tokenizer_path.empty()) {
            std::filesystem::path dir = std::filesystem::path(model_path).parent_path();
            std::filesystem::path auto_vocab = dir / "vocab.json";
            if (std::filesystem::exists(auto_vocab)) {
                tokenizer_path = auto_vocab.string();
            }
        }
        if (tokenizer_path.empty()) {
            tokenizer_path = ResolvModelDescriptorTokenizerPath(config_path);
        }
        result.tokenizer = CreateTokenizer(tokenizer_path);
    }

    if (!result.tokenizer) {
        result.model.load_error = "加载分词器失败";
        result.model.loaded = false;
    }
    return result;
    
}
static bool ParseQuantArg(const char* text, QuantMode& mode) {
    if (std::strcmp(text, "q8_0") == 0) {
        mode = QuantMode::Q8_0;
        return true;
    }
    if (std::strcmp(text, "q4_0") == 0) {
        mode = QuantMode::Q4_0;
        return true;
    }
    return false;
}

static size_t CommonPrefixLength(const std::vector<int>& a, const std::vector<int>& b) {
    size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

static void PrintGenerateUsage(const char* prog) {
    std::cout
        << "Usage: " << prog << " generate [options]\n"
        << "Options:\n"
        << "  --model <path|dir>   Path to model weights binary or model "
           "directory (default: models/tiny/model.bin)\n"
        << "  --config <path>      Path to model config JSON (default: "
           "models/tiny/model.json)\n"
        << "  -p, --prompt <str>   Input prompt text (default: \"hello\")\n"
        << "  -n, --n-predict <n>  Number of tokens to generate (default: "
           "16)\n"
        << "  --temperature <T>    Sampling temperature (default: 0.0 = "
           "greedy)\n"
        << "  --top-k <k>          Top-k sampling (default: 0 = disabled)\n"
        << "  --seed <S>           Random seed for reproducible sampling "
           "(default: 0 = random)\n"
        << "  --tokenizer <path>   Path to vocab.json tokenizer file\n"
        << "  --backend cpu        Execution backend (default: cpu; cuda is "
           "not implemented)\n"
        << "  -h, --help           Show this help\n";
}

static bool CheckBackendOrPrint(const BackendConfig& config) {
    try {
        CheckBackend(config);
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Backend setup failed: " << e.what() << "\n";
        return false;
    }
}

static void PrintBackendInfo(const BackendConfig& config) {
    // 期望后端
    std::cout << "backend: " << BackendKindName(config.kind) << "\n";
    if (config.kind == BackendKind::Cuda) {
        std::cout << "cuda: " << CudaDeviceSummary(config.device_id) << "\n";
    }
    // 执行后端
    std::cout << BackendExecutionNote(config) << "\n";
}

// 线程数只做配置保存；并行执行尚未接入，算子仍按单线程 CPU 路径运行。
static int g_thread_count = 0;

static void SetThreadCount(int n) {
    g_thread_count = n > 0 ? n : 0;
}

static int GetThreadCount() {
    if (g_thread_count > 0) {
        return g_thread_count;
    }
    const unsigned int hardware = std::thread::hardware_concurrency();
    return hardware > 0 ? static_cast<int>(hardware) : 4;
}

// CUDA 权重上传尚未接入：CPU 路径直接通过，CUDA 路径抛未实现异常。
static bool PrepareCudaWeightsOrPrint(Model& model, const BackendConfig& config) {
    (void)model;
    if (config.kind != BackendKind::Cuda) {
        return true;
    }
    throw std::logic_error(
        "UploadModelWeightsToCuda：CUDA 后端尚未实现，当前构建仅支持 CPU。");
}

// CUDA 执行摘要同样未接入，保留接口：调用即抛未实现异常。
static void PrintCudaExecutionSummary(const Model& model) {
    (void)model;
    throw std::logic_error(
        "PrintCudaExecutionSummary：CUDA 后端尚未实现，当前构建仅支持 CPU。");
}

static void PrintCudaRuntimeSummary(const Model& model) {
    (void)model;
    throw std::logic_error(
        "PrintCudaRuntimeSummary：CUDA 后端尚未实现，当前构建仅支持 CPU。");
}

// 先按发生顺序输出各阶段事件，再输出本次请求的汇总；两者共用同一个 trace_id。
static void PrintRequestTrace(const RequestContext& request, std::ostream& out = std::cout) {
    for (const std::string& line : request.FormatRequestTraceEvents()) {
        out << line << "\n";
    }
    out << request.FormatRequestTraceSummary() << "\n";
}

static void DumpGeneratedTokens(const std::vector<int>& generated, const std::string& dump_logits_dir) {
    const std::string path =
        (std::filesystem::path(dump_logits_dir) / "generation_tokens.txt").string();
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("failed to open generation token dump file: " + path);
    }
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i > 0) {
            out << " ";
        }
        out << generated[i];
    }
    out << "\n";
    if (!out.good()) {
        throw std::runtime_error("failed to write generation tokens to: " + path);
    }
}

static int RunGenerate(int argc, char** argv) {
    std::string model_path = "models/tiny/model.bin";
    std::string config_path = "models/tiny/model.json";
    bool config_path_set = false;
    std::string prompt = "hello";
    int n_predict = 16;
    float temperature = 0.0f;
    int top_k = 0;
    unsigned int seed = 0;
    std::string dump_logits_dir;
    std::string tokenizer_path;
    QuantMode quant_mode = QuantMode::Native;
    int n_threads = 0;
    BackendConfig backend_config;

    // 解析参数
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_path = argv[++i];
            config_path_set = true;
        } else if ((std::strcmp(argv[i], "-p") == 0 || std::strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if ((std::strcmp(argv[i], "-n") == 0 || std::strcmp(argv[i], "--n-predict") == 0) && i + 1 < argc) {
            if (!ParseIntArg(argv[++i], n_predict)) {
                std::cerr << "Invalid --n-predict value. Expected a non-negative integer.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            if (!ParseFloatArg(argv[++i], temperature)) {
                std::cerr << "Invalid --temperature value. Expected a non-negative float.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            if (!ParseIntArg(argv[++i], top_k)) {
                std::cerr << "Invalid --top-k value. Expected a non-negative integer.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (!ParseUintArg(argv[++i], seed)) {
                std::cerr << "Invalid --seed value. Expected a non-negative integer.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) {
            dump_logits_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (std::strcmp(argv[i], "--quant") == 0 && i + 1 < argc) {
            if (!ParseQuantArg(argv[++i], quant_mode)) {
                std::cerr << "Invalid --quant value. Supported values: q8_0, q4_0.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            if (!ParseIntArg(argv[++i], n_threads) || n_threads < 0) {
                std::cerr << "Invalid --threads value.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            if (!ParseBackendArg(argv[++i], backend_config)) {
                std::cerr << "Invalid --backend value. Supported values: cpu, cuda.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            if (!ParseDeviceArg(argv[++i], backend_config)) {
                std::cerr << "Invalid --device value. Expected a non-negative integer.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            PrintGenerateUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown or incomplete argument: " << argv[i] << "\n";
            PrintGenerateUsage(argv[0]);
            return 1;
        }
    }
    // 检查后端类型
    if (!CheckBackendOrPrint(backend_config)) {
        return 1;
    } 

    std::cout << "mini-llama.cpp\n";
    std::cout << "==============\n\n";
    PrintBackendInfo(backend_config);


    // 创建目录
    if (!dump_logits_dir.empty()) {
        try {
            EnsureDumpDirectory(dump_logits_dir);
        } catch (const std::exception& e) {
            std::cerr << "Logits dump setup failed: " << e.what() << "\n";
            return 1;
        }
    }
    // 根据配置文件地址设置模型路径
    if (config_path_set && model_path == "models/tiny/model.bin") {
        model_path = std::filesystem::path(config_path).parent_path().string() + "/model.bin";
    }

    RequestContext request(RequestMode::Generate, backend_config.kind, model_path);

    auto stage_start = SteadyClock::now();
    LoadedModel lm = LoadModelAndTokenizer(model_path, config_path_set ? config_path : "", tokenizer_path);
    request.ModelLoad(stage_start, model_path);

    if (!lm.model.loaded) {
        request.SetError("Failed to load model: " + lm.model.load_error);
        request.Finish();
        PrintRequestTrace(request, std::cerr);
        std::cerr << request.error() << "\n";
        return 1;
    }
    if (!lm.tokenizer) {
        request.SetError("Failed to load tokenizer.");
        request.Finish();
        PrintRequestTrace(request, std::cerr);
        std::cerr << request.error() << "\n";
        return 1;
    }
    if (lm.model.config.vocab_size < lm.tokenizer->vocab_size()) {
        request.SetError("Model vocab_size must be at least " + std::to_string(lm.tokenizer->vocab_size()) +
                         " for the tokenizer.");
        request.Finish();
        PrintRequestTrace(request, std::cerr);
        std::cerr << request.error() << "\n";
        return 1;
    }


    // 加载量化
    Model& model = lm.model;
    try {
        stage_start = SteadyClock::now();
        ApplyQuantOverride(model, quant_mode);
        request.Quantize(stage_start, QuantModeToString(quant_mode));
    } catch (const std::exception& e) {
        request.SetError("Quantization failed: " + std::string(e.what()));
        request.Finish();
        PrintRequestTrace(request, std::cerr);
        std::cerr << request.error() << "\n";
        return 1;
    }
    // 加载后端
    try {
        if (!PrepareCudaWeightsOrPrint(model, backend_config)) {
            request.SetError("CUDA weight preparation failed");
            request.Finish();
            PrintRequestTrace(request, std::cerr);
            std::cerr << request.error() << "\n";
            return 1;
        }
    } catch (const std::exception& e) {
        request.SetError("CUDA weight preparation failed: " + std::string(e.what()));
        request.Finish();
        PrintRequestTrace(request, std::cerr);
        std::cerr << request.error() << "\n";
        return 1;
    }
    // prompt加载
    std::unique_ptr<ITokenizer>& tokenizer = lm.tokenizer;
    stage_start = SteadyClock::now();
    std::vector<int> tokens = tokenizer->Encode(prompt);
    request.Tokenize(stage_start, tokens.size(), "prompt");

    std::cout << "prompt: " << prompt << "\n";
    std::cout << "tokens: [";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) {
            std::cout << ", ";
        }
        std::cout << tokens[i];
    }
    std::cout << "]\n";
    // 线程数
    SetThreadCount(n_threads);
    std::cout << "sampling: temperature=" << temperature << ", top_k=" << top_k << ", seed=" << seed << "\n";
    std::cout << "quant: " << QuantModeToString(quant_mode) << "\n";
    std::cout << "threads: " << GetThreadCount() << "\n\n";
    if (backend_config.kind == BackendKind::Cuda) {
        PrintCudaExecutionSummary(model);
        std::cout << "\n";
    }
    // 提示词太长
    if (tokens.size() > static_cast<size_t>(model.config.max_seq_len)) {
        request.SetError("Prompt is too long for max_seq_len=" + std::to_string(model.config.max_seq_len) + ".");
        request.Finish();
        PrintRequestTrace(request, std::cerr);
        std::cerr << request.error() << "\n";
        return 1;
    }
    // 提示词加输出太长
    if (tokens.size() + static_cast<size_t>(n_predict) > static_cast<size_t>(model.config.max_seq_len)) {
        request.SetError("Requested tokens exceed context window.");
        request.Finish();
        PrintRequestTrace(request, std::cerr);
        std::cerr << request.error() << "\n";
        return 1;
    }
    // 上下文
    Context ctx(model, backend_config.kind);
    // 采样器
    SamplingParams sampling_params(temperature, top_k, seed);
    Sampler sampler(sampling_params);

    const size_t prompt_len = tokens.size();
    int step = 0;
    try {
        Tensor logits;
        std::cout << "prefill..." << std::endl;
        stage_start = SteadyClock::now();
        // 填充prefill
        if (!dump_logits_dir.empty()) {
            for (int i = 0; i < tokens.size(); ++i) {
                Batch prefill_step(tokens[i], static_cast<int>(i));
                logits = ForwardBatch(ctx, model, prefill_step);
                ++ctx.prefill_len;
                DumpLogits(logits, dump_logits_dir, step);
                ++step;
            }
        } else {
            Batch prefill(tokens, 0);
            logits = ForwardBatch(ctx, model, prefill);
            ctx.prefill_len += static_cast<int>(tokens.size());
        }
        request.Prefill(stage_start, prompt_len,
                        dump_logits_dir.empty() ? "batch" : "step_dump");
        

        // 根据预期长度进行decode
        if (n_predict > 0) {
            stage_start = SteadyClock::now();
            int next_token = sampler.Sample(logits, sampling_params); 
            request.Sample(stage_start);
            tokens.push_back(next_token);

            std::cout << "decode loop..." << std::endl;
            for (int i = 1; i < n_predict; ++i) {
                const size_t pos = tokens.size() - 1;
                Batch decode_batch(tokens.back(), pos);
                stage_start = SteadyClock::now();
                logits = ForwardBatch(ctx, model, decode_batch);
                request.Decode(stage_start, pos);
                ++ctx.decode_len;
                ++request.decode_tokens_;
                if (!dump_logits_dir.empty()) {
                    DumpLogits(logits, dump_logits_dir, step);
                    ++step;
                }

                // 采样生成,插入队尾
                stage_start = SteadyClock::now();
                int next_token = sampler.Sample(logits, sampling_params);
                request.Sample(stage_start);
                tokens.push_back(next_token);
                if (next_token == tokenizer->eos_id()) {
                    break;
                }
            }
        } else {
            std::cout << "decode loop skipped.\n";
        }
    } catch (const std::exception& e) {
        request.SetError("Prefill failed: " + std::string(e.what()));
        request.Finish();
        PrintRequestTrace(request, std::cerr);
        std::cerr << request.error() << "\n";
        return 1;
    }
  
    std::vector<int> generated(tokens.begin() + prompt_len, tokens.end()); // decode阶段的
    // 磁盘写入
    if (!dump_logits_dir.empty()) {
        try {
            DumpGeneratedTokens(generated, dump_logits_dir);
        } catch (const std::exception& e) {
            request.SetError("Logits dump failed: " + std::string(e.what()));
            request.Finish();
            PrintRequestTrace(request, std::cerr);
            std::cerr << request.error() << "\n";
            return 1;
        }
    }

    // 计算采样时间, 结束请求
    request.generated_tokens_ = static_cast<int>(generated.size());
    request.RecordEvent(TraceEventType::sample, request.sample_ms_, request.generated_tokens_, "generated_tokens");
    request.Finish();

    std::cout << "\ngenerated tokens: [";
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i > 0) {
            std::cout << ", ";
        }
        std::cout << generated[i];
    }
    std::cout << "]\n";

    std::string generated_text = tokenizer->Decode(generated);
    std::cout << "generated text: \"" << generated_text << "\"\n\n";
    if (backend_config.kind == BackendKind::Cuda) {
        std::cout << "\n";
        PrintCudaRuntimeSummary(model);
    }
    PrintRequestTrace(request);

    return 0;
}

static void PrintRunUsage(const char* prog) {
  std::cout
      << "Usage: " << prog << " run <model-path|dir> [options]\n"
      << "Options:\n"
      << "  --temperature <T>  Sampling temperature (default: 0.0 = greedy)\n"
      << "  --top-k <k>        Top-k sampling (default: 0 = disabled)\n"
      << "  --seed <S>         Random seed (default: 0 = random)\n"
      << "  -n, --n-predict <n> Maximum response tokens per turn (default: "
         "64)\n"
      << "  --tokenizer <path> Path to vocab.json tokenizer file\n"
      << "  --backend cpu|cuda Execution backend (default: cpu; cuda requires "
         "-DMINI_LLAMA_CUDA=ON)\n"
      << "  --device <n>       CUDA device id for --backend cuda (default: 0)\n"
      << "  -h, --help         Show this help\n";
}


static int RunChat(int argc, char** argv){
    if (argc >= 3 && (std::strcmp(argv[2], "-h") == 0 || std::strcmp(argv[2], "--help") == 0)) {
        PrintRunUsage(argv[0]);
        return 0;
    }

    if (argc < 3) {
        std::cerr << "Missing model directory.\n";
        PrintRunUsage(argv[0]);
        return 1;
    }

    std::string model_dir = argv[2];
    float temperature = 0.0f;
    int top_k = 0;
    unsigned int seed = 0;
    int max_response_tokens = 64;
    std::string tokenizer_path;
    BackendConfig backend_config;


    // 参数解析
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            if (!ParseFloatArg(argv[++i], temperature)) {
                std::cerr << "Invalid --temperature value. Expected a non-negative float.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            if (!ParseIntArg(argv[++i], top_k)) {
                std::cerr << "Invalid --top-k value. Expected a non-negative integer.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            if (!ParseUintArg(argv[++i], seed)) {
                std::cerr << "Invalid --seed value. Expected a non-negative integer.\n";
                return 1;
            }
        } else if ((std::strcmp(argv[i], "-n") == 0 || std::strcmp(argv[i], "--n-predict") == 0) && i + 1 < argc) {
            if (!ParseIntArg(argv[++i], max_response_tokens) || max_response_tokens <= 0) {
                std::cerr << "Invalid --n-predict value. Expected a positive integer.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (std::strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            if (!ParseBackendArg(argv[++i], backend_config)) {
                std::cerr << "Invalid --backend value. Supported values: cpu, cuda.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            if (!ParseDeviceArg(argv[++i], backend_config)) {
                std::cerr << "Invalid --device value. Expected a non-negative integer.\n";
                return 1;
            }
        } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            PrintRunUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << argv[i] << "\n";
            PrintRunUsage(argv[0]);
            return 1;
        }
    }

    if (!CheckBackendOrPrint(backend_config)) {
        return 1;
    }
    // 加载模型
    LoadedModel lm = LoadModelAndTokenizer(model_dir, "", tokenizer_path);
    if (!lm.model.loaded) {
        std::cerr << "Failed to load model: " << lm.model.load_error << "\n";
        return 1;
    }
    if (!lm.tokenizer) {
        std::cerr << "Failed to load tokenizer.\n";
        return 1;
    }
    if (lm.model.config.vocab_size < lm.tokenizer->vocab_size()) {
        std::cerr << "Model vocab_size must be at least " << lm.tokenizer->vocab_size() << " for the tokenizer.\n";
        return 1;
    }

    Model& model = lm.model;
    if (!PrepareCudaWeightsOrPrint(model, backend_config)) {
        return 1;
    }
    std::unique_ptr<ITokenizer>& tokenizer = lm.tokenizer;

    PromptBuilder builder;
    if (!lm.chat_template.empty()) {
        builder.SetChatTemplate(lm.chat_template);
    }

    ChatSession session;
    session.sampling_params = SamplingParams(temperature, top_k, seed);
    // 系统提示词
    if (lm.chat_template.empty()) {
        session.AddMessage(ChatRole::system, "You are a helpful assistant.");
    }
    TerminalPrintMessage("mini-llama.cpp chat");
    TerminalPrintMessage("backend: " + BackendKindName(backend_config.kind));

    if (backend_config.kind == BackendKind::Cuda){
        // 未实现
    }

    TerminalPrintMessage(BackendExecutionNote(backend_config));
    TerminalPrintMessage("Type /help for commands, /exit to quit.\n");

    if (lm.chat_template.empty() && model.config.max_seq_len <= 256) {
        TerminalPrintMessage(
            "Tiny teaching model: random weights, small context window, smoke-test "
            "output.");
        TerminalPrintMessage("Real chat demo: ./build/mini-llama run models/chat -n 8\n");
    }

    Context ctx(model);
    // 主循环
    while (true) {
        TerminalPrintUserPrompt();
        std::string input = TerminalReadLine();
        if (input.empty() && std::cin.eof()) {
            break;
        }

        // 处理聊天命令
        if (input == "/help") {
            TerminalPrintHelp();
            continue;
        }
        if (input == "/exit") {
            break;
        }
        if (input == "/clear") {
            session.Clear();
            ctx = Context(model);
            if (lm.chat_template.empty()) {
                session.AddMessage(ChatRole::system, "You are a helpful assistant.");
            }
            TerminalPrintMessage("Chat history cleared.\n");
            continue;
        }
        if (input == "/stats") {
            TerminalPrintStats(session);
            continue;
        }
        if (input == "/params") {
            TerminalPrintParams(session.sampling_params);
            continue;
        }
        if (!input.empty() && input[0] == '/') {
            TerminalPrintMessage("Unknown command: " + input + "\n");
            continue;
        }
        if (input.empty()) {
            continue;
        }

        RequestContext request(RequestMode::Run, backend_config.kind, model_dir);

        std::vector<ChatMessage> candidate_messages = session.messages;
        candidate_messages.push_back({ChatRole::user, input});

        auto stage_start = SteadyClock::now();
        std::string prompt_text = builder.Build(candidate_messages);
        request.BuildPrompt(stage_start, prompt_text);

        stage_start = SteadyClock::now();
        std::vector<int> tokens = tokenizer->Encode(prompt_text);

        request.Tokenize(stage_start, tokens.size(), "prompt");

        if (tokens.size() >= static_cast<size_t>(model.config.max_seq_len)) {
            request.SetError("prompt uses " + std::to_string(tokens.size()) + " tokens, context window is " +
                             std::to_string(model.config.max_seq_len) + ". Use /clear or a shorter prompt.");
            request.Finish();
            PrintRequestTrace(request);
            TerminalPrintMessage("Error: " + request.error() + "\n");
            continue;
        }

        // 如果容量大于每轮容量, 则输出每轮的轮数
        int max_response = model.config.max_seq_len - static_cast<int>(tokens.size());
        if (max_response > max_response_tokens) {
            max_response = max_response_tokens;
        }

        session.messages = candidate_messages;
        Sampler sampler(session.sampling_params);
        Tensor logits;

        const auto start = SteadyClock::now();

        size_t cached_prefix_len = session.LongestCachedPrefix(tokens);
        size_t context_prefix_len = CommonPrefixLength(ctx.token_history, tokens);
        size_t prefix_len = std::min(cached_prefix_len, context_prefix_len);


        // 没太理解
        if (prefix_len >= tokens.size()) {
            ctx = Context(model);
            prefix_len = 0;
        } else if (prefix_len == 0) {
            ctx = Context(model);
        } else if (prefix_len < ctx.token_history.size()) {
            ctx.token_history.resize(prefix_len);
            ctx.pos = static_cast<int>(prefix_len - 1);
        }
        // 构建新的token序列
        std::vector<int> new_prompt_tokens(tokens.begin() + static_cast<std::ptrdiff_t>(prefix_len), tokens.end());
        session.SetTokenHistory(tokens);

        // 仅预填充 KV 缓存中缺少的上下文后缀。
        {
            Batch prefill(new_prompt_tokens, static_cast<int>(prefix_len));
            stage_start = SteadyClock::now();
            logits = ForwardBatch(ctx, model, prefill);
            request.Prefill(stage_start, new_prompt_tokens.size(), "radix_hit=" + std::to_string(cached_prefix_len) +
              ", prefix_reuse=" + std::to_string(prefix_len));
            ctx.prefill_len += static_cast<int>(new_prompt_tokens.size());
        }

        std::vector<int> generated_ids;
        std::string streamed_reply;
        int generated_count = 0;

        TerminalPrintAssistantPrefix();

        try {
            for (int i = 0; i < max_response; ++i) {
                stage_start = SteadyClock::now();
                int next_token = sampler.Sample(logits, session.sampling_params);
                request.Sample(stage_start);
                tokens.push_back(next_token);
                session.AppendToken(next_token);
                ++generated_count;
                // 输出
                if (next_token != tokenizer->eos_id()) {
                    generated_ids.push_back(next_token);
                    std::string current_reply = tokenizer->Decode(generated_ids);
                    if (current_reply.size() > streamed_reply.size()) {
                        TerminalPrintTokenText(current_reply.substr(streamed_reply.size()));
                        TerminalFlush();
                        streamed_reply = current_reply;
                    }
                }

                Batch decode_batch = Batch(next_token, static_cast<int>(tokens.size() - 1));
                stage_start = SteadyClock::now();
                logits = ForwardBatch(ctx, model, decode_batch);
                request.Decode(stage_start, tokens.size() - 1);
                ++ctx.decode_len;
                ++request.decode_tokens_;
                if (next_token == tokenizer->eos_id()) {
                    break;
                }
            }
        } catch (const std::exception& e) {
            TerminalNewLine();
            request.SetError("Inference error: " + std::string(e.what()));
            request.Finish();
            PrintRequestTrace(request);
            TerminalPrintMessage(request.error() + "\n");
            continue;
        }
        // Decode and output
        std::string assistant_reply = tokenizer->Decode(generated_ids);
        if (assistant_reply.size() > streamed_reply.size()) {
            TerminalPrintTokenText(assistant_reply.substr(streamed_reply.size()));
        }
        TerminalNewLine();
        TerminalNewLine();

        const double elapsed_ms = ElapsedMS(start);

        session.AddMessage(ChatRole::assistant, assistant_reply);
        session.RecordTurn(static_cast<int>(new_prompt_tokens.size()), generated_count, elapsed_ms);
        request.generated_tokens_ = generated_count;
        request.RecordEvent(TraceEventType::sample, request.sample_ms_, request.generated_tokens_,
                            "generated_tokens");
        session.RecordPrefix(session.token_history);
        request.Finish();
        PrintRequestTrace(request);
    }

    TerminalPrintMessage("Goodbye.\n");
    return 0;
}

static void PrintBenchUsage(const char* prog) {
    std::cout << "Usage: " << prog << " bench <model-path|dir> [options]\n"
              << "  -p, --prompt <text>   Input prompt (default: hello)\n"
              << "  -n, --n-predict <n>   Maximum tokens to generate (default: 64)\n"
              << "  --seed <n>            Sampler seed (default: 0)\n"
              << "  --tokenizer <path>    Path to the tokenizer vocab.json\n"
              << "  --backend cpu         Execution backend (default: cpu)\n"
              << "  --verbose             Print tensor, logits, and KV cache diagnostics\n"
              << "  -h, --help            Show this help\n";
}

static int RunBench(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Missing model path.\n";
        PrintBenchUsage(argv[0]);
        return 1;
    }

    const std::string model_path = argv[2];
    if (model_path == "-h" || model_path == "--help") {
        PrintBenchUsage(argv[0]);
        return 0;
    }

    std::string prompt = "hello";
    int n_predict = 64;
    unsigned int seed = 0;
    std::string tokenizer_path;
    BackendConfig backend_config;
    bool verbose = false;

    for (int i = 3; i < argc; ++i) {
        const std::string option = argv[i];
        if ((option == "-p" || option == "--prompt") && i + 1 < argc) {
            prompt = argv[++i];
        } else if ((option == "-n" || option == "--n-predict") && i + 1 < argc) {
            if (!ParseIntArg(argv[++i], n_predict)) {
                std::cerr << "Invalid --n-predict value. Expected a non-negative integer.\n";
                return 1;
            }
        } else if (option == "--seed" && i + 1 < argc) {
            if (!ParseUintArg(argv[++i], seed)) {
                std::cerr << "Invalid --seed value. Expected an unsigned integer.\n";
                return 1;
            }
        } else if (option == "--tokenizer" && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (option == "--backend" && i + 1 < argc) {
            if (!ParseBackendArg(argv[++i], backend_config)) {
                std::cerr << "Invalid --backend value. Expected cpu.\n";
                return 1;
            }
        } else if (option == "--verbose") {
            verbose = true;
        } else if (option == "-h" || option == "--help") {
            PrintBenchUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown or incomplete argument: " << option << '\n';
            PrintBenchUsage(argv[0]);
            return 1;
        }
    }

    if (!CheckBackendOrPrint(backend_config)) {
        return 1;
    }

    try {
        const LoadedModel loaded = LoadModelAndTokenizer(model_path, "", tokenizer_path);
        if (!loaded.model.loaded) {
            std::cerr << "Failed to load model: " << loaded.model.load_error << '\n';
            return 1;
        }
        const auto vocab_size = static_cast<std::size_t>(loaded.tokenizer->vocab_size());
        if (loaded.model.config.vocab_size < vocab_size) {
            std::cerr << "Model vocab_size must be at least " << vocab_size << " for the tokenizer.\n";
            return 1;
        }
        const auto tokens = loaded.tokenizer->Encode(prompt);
        if (tokens.empty()) {
            std::cerr << "Prompt produced no tokens.\n";
            return 1;
        }
        if (tokens.size() > loaded.model.config.max_seq_len) {
            std::cerr << "Prompt too long.\n";
            return 1;
        }

        std::cout << "Benchmark: " << model_path << '\n';
        PrintBackendInfo(backend_config);
        std::cout << "  prompt: \"" << prompt << "\" (" << tokens.size() << " tokens)\n";
        const BenchmarkResult result = RunBenchmark(loaded.model, tokens, n_predict, seed, verbose);

        std::ostringstream output;
        output << "Results:\n"
               << "  prompt tokens:     " << result.n_prompt_tokens << '\n'
               << "  generated tokens:  " << result.n_generated_tokens << '\n'
               << "  Decode tokens:     " << result.n_decode_tokens << '\n'
               << std::fixed << std::setprecision(2)
               << "  prefill time:      " << result.prefill_ms << " ms\n"
               << "  Decode time:       " << result.decode_ms << " ms\n"
               << "  total time:        " << result.prefill_ms + result.decode_ms << " ms\n"
               << "  tokens/s (total):  " << result.tokens_per_sec() << '\n'
               << "  tokens/s (Decode): " << result.decode_tokens_per_sec() << '\n';
        std::cout << output.str();
    } catch (const std::exception& e) {
        std::cerr << "Benchmark failed: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

#ifndef MINI_LLAMA_NO_MAIN
static void PrintCliUsage(const char* prog) {
    std::cout << "Usage: " << prog << " <generate|run|bench> [options]\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        PrintCliUsage(argv[0]);
        return 1;
    }
    std::string command = argv[1];
    if (command == "generate") {
        return RunGenerate(argc, argv);
    } else if (command == "run") {
        return RunChat(argc, argv);
    } else if (command == "bench") {
        return RunBench(argc, argv);
    } else if (command == "-h" || command == "--help") {
        PrintCliUsage(argv[0]);
        return 0;
    }
    std::cerr << "Unknown command: " << command << '\n';
    PrintCliUsage(argv[0]);
    return 1;
}
#endif
