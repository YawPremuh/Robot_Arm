#pragma once
// Shared fixed-size vision model interface, used by both native executables.
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int64_t kSize = 432;
constexpr std::array<int64_t, 4> kShape{1, 3, kSize, kSize};
constexpr size_t kElements = 3 * kSize * kSize;
constexpr std::array<const char*, 1> kInputs{"image"};
constexpr std::array<const char*, 4> kOutputs{"boxes", "labels", "scores", "masks"};

static_assert(sizeof(float) == 4, "Model requires float32.");
static_assert(sizeof(int64_t) == 8, "Model requires int64 labels.");

inline void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

inline void check_model(Ort::Session& session) {
    require(session.GetInputCount() == 1 && session.GetOutputCount() == 4, "Unexpected model I/O count.");
    Ort::AllocatorWithDefaultOptions allocator;
    const auto input_name = session.GetInputNameAllocated(0, allocator);
    require(std::string(input_name.get()) == kInputs[0], "Unexpected input name.");
    const auto input_type = session.GetInputTypeInfo(0);
    const auto input = input_type.GetTensorTypeAndShapeInfo();
    require(input.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "Expected float32 input.");
    require(input.GetShape() == std::vector<int64_t>(kShape.begin(), kShape.end()), "Unexpected model input shape.");
    // Request outputs by name during Run, independent of graph output order.
    std::vector<std::string> names;
    for (size_t i = 0; i < session.GetOutputCount(); ++i)
        names.emplace_back(session.GetOutputNameAllocated(i, allocator).get());
    for (const char* name : kOutputs)
        require(std::find(names.begin(), names.end(), name) != names.end(), "Missing output: " + std::string(name));
}

inline std::vector<Ort::Value> infer(Ort::Session& session, const Ort::MemoryInfo& memory,
                              std::vector<float>& pixels) {
    auto input = Ort::Value::CreateTensor<float>(memory, pixels.data(), pixels.size(),
                                                 kShape.data(), kShape.size());
    return session.Run(Ort::RunOptions{nullptr}, kInputs.data(), &input, 1,
                       kOutputs.data(), kOutputs.size());
}

inline void check_output(const Ort::Value& value, ONNXTensorElementDataType dtype,
                  const std::vector<int64_t>& shape) {
    require(value.IsTensor(), "Expected tensor output.");
    auto info = value.GetTensorTypeAndShapeInfo();
    require(info.GetElementType() == dtype && info.GetShape() == shape, "Unexpected output dtype/shape.");
}

