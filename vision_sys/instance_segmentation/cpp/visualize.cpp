// Native still-image instance segmentation with OpenCV and ONNX Runtime.
// The decoded image is stretched to match Roboflow training preprocessing;
// predicted masks and boxes are mapped back to the original image geometry.
// Does not use depth or issue any robot commands.
#include "vision.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {
        if (argc < 4 || argc > 6) {
            std::cerr << "Usage: lab_view MODEL.onnx INPUT_IMAGE OUTPUT_IMAGE [SCORE_THRESHOLD=0.70] [THREADS=4]\n";
            return 2;
        }
        const fs::path model(argv[1]), input(argv[2]), output(argv[3]);
        const float threshold = argc > 4 ? std::stof(argv[4]) : .70f;
        const int threads = argc > 5 ? std::stoi(argv[5]) : 4;
        require(std::isfinite(threshold) && threshold >= 0.f && threshold <= 1.f && threads > 0,
                "Invalid score threshold or thread count.");
        require(!fs::exists(output), "Output already exists; choose a new file.");
        cv::Mat image = cv::imread(input.string(), cv::IMREAD_COLOR);
        require(!image.empty(), "Could not decode image.");
        auto pixels = preprocess(image);
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "lab_view");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::Session session(env, model.c_str(), options);
        check_model(session);
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        // This single call is not a warmed performance benchmark.
        const auto start = std::chrono::steady_clock::now();
        auto result = infer(session, memory, pixels);
        const auto end = std::chrono::steady_clock::now();
        int shown = render(image, result, threshold, .5f);
        if (output.has_parent_path()) fs::create_directories(output.parent_path());
        require(cv::imwrite(output.string(), image), "Could not save rendered image.");
        std::cout << "Displayed " << shown << " instances. One-call inference: "
                  << std::chrono::duration<double, std::milli>(end-start).count()
                  << " ms. Output: " << output << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
