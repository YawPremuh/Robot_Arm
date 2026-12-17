// Standalone Mask R-CNN ONNX inference. No camera or robot motion.
// Accepts preprocessed, contiguous RGB float32 tensors for exact parity tests.
#include "detector.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

std::vector<float> load_tensor(const fs::path& file) {
    require(fs::file_size(file) == kElements * sizeof(float), "Bad input byte count: " + file.string());
    std::vector<float> data(kElements);
    std::ifstream in(file, std::ios::binary);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    require(static_cast<bool>(in), "Could not read " + file.string());
    require(std::all_of(data.begin(), data.end(), [](float x) {
        return std::isfinite(x) && x >= 0.f && x <= 1.f;
    }), "Expected finite RGB pixels in [0, 1].");
    return data;
}

template<typename T>
void write_tensor(const Ort::Value& value, const fs::path& file) {
    auto count = value.GetTensorTypeAndShapeInfo().GetElementCount();
    const T* data = value.GetTensorData<T>();
    std::ofstream out(file, std::ios::binary);
    require(static_cast<bool>(out), "Could not open " + file.string());
    if (count) out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
    require(static_cast<bool>(out), "Could not write " + file.string());
}

void save_predictions(const std::vector<Ort::Value>& values, const fs::path& dir) {
    require(values.size() == 4, "Unexpected output count.");
    const auto labels_shape = values[1].GetTensorTypeAndShapeInfo().GetShape();
    require(labels_shape.size() == 1 && labels_shape[0] >= 0, "Invalid labels shape.");
    const int64_t n = labels_shape[0];
    check_output(values[0], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {n, 4});
    check_output(values[1], ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {n});
    check_output(values[2], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {n});
    check_output(values[3], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {n, 1, kSize, kSize});
    fs::create_directories(dir);
    write_tensor<float>(values[0], dir / "boxes.f32");
    write_tensor<int64_t>(values[1], dir / "labels.i64");
    write_tensor<float>(values[2], dir / "scores.f32");
    write_tensor<float>(values[3], dir / "masks.f32");
    std::ofstream count(dir / "count.txt");
    count << n << '\n';
    require(static_cast<bool>(count), "Could not write detection count.");
}

double percentile(std::vector<double> values, double fraction) {
    require(!values.empty(), "No latency samples.");
    std::sort(values.begin(), values.end());
    const double pos = fraction * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(pos);
    const size_t hi = std::min(lo + 1, values.size() - 1);
    return values[lo] + (values[hi] - values[lo]) * (pos - lo);
}

int main(int argc, char** argv) {
    try {
        if (argc != 6) {
            std::cerr << "Usage: lab_infer MODEL.onnx INPUT_DIR OUTPUT_DIR THREADS REPEATS\n";
            return 2;
        }
        const fs::path model(argv[1]), input_dir(argv[2]), output_dir(argv[3]);
        const int threads = std::stoi(argv[4]), repeats = std::stoi(argv[5]);
        require(threads > 0 && repeats > 0, "Threads and repeats must be positive.");
        require(!fs::exists(output_dir), "Choose a new output directory.");
        fs::create_directories(output_dir);
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(input_dir))
            if (entry.is_regular_file() && entry.path().extension() == ".f32") files.push_back(entry.path());
        std::sort(files.begin(), files.end());
        require(!files.empty(), "No input tensors.");
        std::vector<std::vector<float>> images;
        for (const auto& file : files) images.push_back(load_tensor(file));

        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "lab_vision");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::Session session(env, model.c_str(), options);
        check_model(session);
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        // Check and persist each image prediction outside the timed region.
        for (size_t i = 0; i < images.size(); ++i) {
            auto result = infer(session, memory, images[i]);
            save_predictions(result, output_dir / files[i].stem());
        }
        for (size_t i = 0; i < 5; ++i) {
            auto result = infer(session, memory, images[i % images.size()]);
        }
        std::vector<double> durations;
        for (int repeat = 0; repeat < repeats; ++repeat) {
            for (auto& image : images) {
                const auto start = std::chrono::steady_clock::now();
                auto result = infer(session, memory, image);
                const auto end = std::chrono::steady_clock::now();
                durations.push_back(std::chrono::duration<double, std::milli>(end - start).count());
            }
            std::cout << "Completed native latency pass " << repeat + 1 << "/" << repeats << '\n';
        }
        const double mean = std::accumulate(durations.begin(), durations.end(), 0.0) / durations.size();
        std::ofstream report(output_dir / "benchmark.json");
        report << std::setprecision(12)
               << "{\n  \"count\": " << durations.size()
               << ",\n  \"threads\": " << threads
               << ",\n  \"mean_ms\": " << mean
               << ",\n  \"p50_ms\": " << percentile(durations, .5)
               << ",\n  \"p95_ms\": " << percentile(durations, .95)
               << ",\n  \"throughput_images_per_second\": " << 1000.0 / mean
               << "\n}\n";
        require(static_cast<bool>(report), "Could not write benchmark report.");
        std::cout << "Native inference complete. ONNX Runtime "
                  << OrtGetApiBase()->GetVersionString() << ", " << images.size()
                  << " images, mean " << mean << " ms.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
