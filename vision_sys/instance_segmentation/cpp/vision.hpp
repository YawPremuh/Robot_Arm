#pragma once
// Shared native image preprocessing and instance mask visualization.
#include "detector.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

// Fixed taxonomy from model_int8_backbone_fc.metadata.json. This is NOT
// a generic COCO class list. Change only together with the model metadata.
inline const std::array<const char*, 7> kClasses{
    "background", "Powder Jar", "Reactor Funnel", "Scale",
    "Scoop", "Test Tube", "Weigh Boat"};
inline const std::array<cv::Scalar, 7> kColors{
    cv::Scalar(0, 0, 0), cv::Scalar(60, 180, 255), cv::Scalar(255, 160, 100),
    cv::Scalar(90, 215, 90), cv::Scalar(220, 100, 210), cv::Scalar(100, 200, 255),
    cv::Scalar(255, 210, 80)};

inline std::vector<float> preprocess(const cv::Mat& bgr) {
    require(!bgr.empty() && bgr.type() == CV_8UC3, "Expected a decoded 8-bit BGR image.");
    cv::Mat resized, rgb;
    cv::resize(bgr, resized, cv::Size(kSize, kSize), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    std::vector<float> input(kElements);
    constexpr size_t plane = kSize * kSize;
    for (int y = 0; y < kSize; ++y) {
        const auto* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < kSize; ++x)
            for (int c = 0; c < 3; ++c)
                input[static_cast<size_t>(c)*plane + static_cast<size_t>(y)*kSize + x]
                    = static_cast<float>(row[x][c]) / 255.0f;
    }
    return input;
}

inline int render(cv::Mat& original, const std::vector<Ort::Value>& values,
           float score_threshold, float mask_threshold, bool log_detections = true) {
    auto label_shape = values[1].GetTensorTypeAndShapeInfo().GetShape();
    require(label_shape.size() == 1 && label_shape[0] >= 0, "Invalid label tensor shape.");
    const int64_t n = label_shape[0];
    check_output(values[0], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {n, 4});
    check_output(values[1], ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {n});
    check_output(values[2], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {n});
    check_output(values[3], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {n, 1, kSize, kSize});
    if (n == 0) return 0;
    const auto* boxes = values[0].GetTensorData<float>();
    const auto* labels = values[1].GetTensorData<int64_t>();
    const auto* scores = values[2].GetTensorData<float>();
    const auto* masks = values[3].GetTensorData<float>();
    const float sx = static_cast<float>(original.cols) / kSize;
    const float sy = static_cast<float>(original.rows) / kSize;

    struct Visible { int64_t label; float score; cv::Rect rect; };
    std::vector<Visible> visible;
    // Overlay masks in a separate pass before drawing labels/boxes.
    for (int64_t i = 0; i < n; ++i) {
        require(std::isfinite(scores[i]) && scores[i] >= 0.f && scores[i] <= 1.f,
                "Invalid score.");
        require(labels[i] > 0 && labels[i] < static_cast<int64_t>(kClasses.size()),
                "Model class ID does not match the lab taxonomy.");
        if (scores[i] < score_threshold) continue;
        const float* b = boxes + 4*i;
        require(std::all_of(b, b+4, [](float v){ return std::isfinite(v); }), "Nonfinite box.");
        int x1 = static_cast<int>(std::floor(std::clamp(b[0]*sx, 0.f, static_cast<float>(original.cols))));
        int y1 = static_cast<int>(std::floor(std::clamp(b[1]*sy, 0.f, static_cast<float>(original.rows))));
        int x2 = static_cast<int>(std::ceil(std::clamp(b[2]*sx, 0.f, static_cast<float>(original.cols))));
        int y2 = static_cast<int>(std::ceil(std::clamp(b[3]*sy, 0.f, static_cast<float>(original.rows))));
        if (x2 <= x1 || y2 <= y1) continue;
        const auto* probs = masks + i*kSize*kSize;
        require(std::all_of(probs, probs+kSize*kSize, [](float v){ return std::isfinite(v); }),
                "Nonfinite mask probability.");
        cv::Mat probability(kSize, kSize, CV_32FC1, const_cast<float*>(probs));
        cv::Mat restored, binary;
        cv::resize(probability, restored, original.size(), 0, 0, cv::INTER_LINEAR);
        cv::compare(restored, mask_threshold, binary, cv::CMP_GT);
        if (cv::countNonZero(binary) == 0) continue;
        cv::Mat color(original.size(), original.type(), kColors[labels[i]]), blended;
        cv::addWeighted(original, 0.55, color, 0.45, 0.0, blended);
        blended.copyTo(original, binary);
        visible.push_back({labels[i], scores[i], cv::Rect(x1,y1,x2-x1,y2-y1)});
        if (log_detections) std::cout << kClasses[labels[i]] << " score=" << std::fixed << std::setprecision(3)
                  << scores[i] << " box_px=[" << x1 << ',' << y1 << ',' << x2 << ',' << y2 << "]\n";
    }
    for (const auto& v : visible) {
        const auto color = kColors[v.label];
        cv::rectangle(original, v.rect, color, 2);
        std::ostringstream label;
        label << kClasses[v.label] << ' ' << std::fixed << std::setprecision(2) << v.score;
        int baseline = 0;
        const auto size = cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX, .5, 1, &baseline);
        const int x = std::clamp(v.rect.x, 0, std::max(0, original.cols-size.width-6));
        const int y = std::min(original.rows-1, std::max(size.height+5, v.rect.y-5));
        cv::rectangle(original, cv::Point(x, std::max(0, y-size.height-5)),
                      cv::Point(std::min(original.cols-1, x+size.width+6),
                                std::min(original.rows-1, y+baseline+2)), color, cv::FILLED);
        cv::putText(original, label.str(), cv::Point(x+3,y), cv::FONT_HERSHEY_SIMPLEX,
                    .5, cv::Scalar(0,0,0), 1, cv::LINE_AA);
    }
    return static_cast<int>(visible.size());
}

