// Motion-disabled live RGB segmentation. Camera input uses a one-frame
// mailbox to avoid accumulating an application-level queue of old frames.
// Recorded videos are processed sequentially, with no frame dropping.
#include "vision.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <mutex>
#include <memory>
#include <utility>
#include <thread>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Frame {
    cv::Mat pixels;
    uint64_t sequence = 0;
    Clock::time_point received;
};

class LatestCamera {
public:
    explicit LatestCamera(int index) : worker_([this, index] { capture(index); }) {}
    LatestCamera(const LatestCamera&) = delete;
    LatestCamera& operator=(const LatestCamera&) = delete;
    ~LatestCamera() {
        stopping_ = true;
        ready_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    Frame next(uint64_t previous) {
        std::unique_lock<std::mutex> lock(mutex_);
        bool signaled = ready_.wait_for(lock, std::chrono::seconds(5), [&] {
            return latest_.sequence > previous || failure_ || finished_;
        });
        require(signaled, "Camera timed out waiting for a new frame.");
        if (failure_) std::rethrow_exception(failure_);
        require(!finished_, "Camera stopped delivering frames.");
        return latest_; // cv::Mat holds its own reference to the captured frame.
    }

private:
    void capture(int index) {
        try {
            cv::VideoCapture camera(index);
            require(camera.isOpened(), "Could not open camera; check index and camera permissions.");
            camera.set(cv::CAP_PROP_FRAME_WIDTH, 640);
            camera.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
            uint64_t seq = 0;
            while (!stopping_) {
                cv::Mat pixels;
                require(camera.read(pixels) && !pixels.empty(), "Camera frame read failed.");
                Frame result{pixels.clone(), ++seq, Clock::now()};
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    latest_ = std::move(result); // Replace, never enqueue.
                }
                ready_.notify_one();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            failure_ = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            finished_ = true;
        }
        ready_.notify_all();
    }

    std::atomic<bool> stopping_{false};
    std::mutex mutex_;
    std::condition_variable ready_;
    Frame latest_;
    std::exception_ptr failure_;
    bool finished_ = false;
    std::thread worker_;
};

struct Options {
    fs::path model, video, output;
    int camera = -1, threads = 4, max_frames = 0;
    float score = .7f;
    bool display = true;
};

Options parse(int argc, char** argv) {
    require(argc >= 4, "Usage: lab_live MODEL.onnx (--camera INDEX | --video FILE) "
                        "[--score 0.70] [--threads 4] [--max-frames N] "
                        "[--no-display] [--output-video FILE.avi]");
    Options options;
    options.model = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string flag = argv[i];
        auto value = [&]() {
            require(i+1 < argc, "Missing value for " + flag);
            return std::string(argv[++i]);
        };
        if (flag == "--camera") options.camera = std::stoi(value());
        else if (flag == "--video") options.video = value();
        else if (flag == "--score") options.score = std::stof(value());
        else if (flag == "--threads") options.threads = std::stoi(value());
        else if (flag == "--max-frames") options.max_frames = std::stoi(value());
        else if (flag == "--no-display") options.display = false;
        else if (flag == "--output-video") options.output = value();
        else throw std::runtime_error("Unknown option: " + flag);
    }
    require((options.camera >= 0) != !options.video.empty(), "Choose exactly one camera or video file.");
    require(std::isfinite(options.score) && options.score >= 0 && options.score <= 1
            && options.threads > 0 && options.max_frames >= 0, "Invalid runtime options.");
    require(options.camera < 0 || options.output.empty(),
            "Camera recording is disabled; only recorded-video input may create an output video.");
    require(options.display || !options.output.empty() || options.max_frames > 0,
            "Headless mode requires a bounded frame count or an explicit output video.");
    if (!options.output.empty()) {
        require(options.output.extension() == ".avi", "Use an .avi output (MJPEG).");
        require(!fs::exists(options.output), "Output already exists; choose a new path.");
    }
    return options;
}

double millis(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end-start).count();
}

std::string one_decimal(double x) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(1) << x;
    return out.str();
}

int main(int argc, char** argv) {
    try {
        const auto opts = parse(argc, argv);
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "lab_live");
        Ort::SessionOptions settings;
        settings.SetIntraOpNumThreads(opts.threads);
        settings.SetInterOpNumThreads(1);
        settings.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        settings.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        Ort::Session session(env, opts.model.c_str(), settings);
        check_model(session);
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::unique_ptr<LatestCamera> camera;
        cv::VideoCapture video;
        cv::VideoWriter writer;
        double video_fps = 15.0;
        if (opts.camera >= 0) camera = std::make_unique<LatestCamera>(opts.camera);
        else {
            require(fs::is_regular_file(opts.video), "Recorded-video path is not a local file.");
            video.open(opts.video.string());
            require(video.isOpened(), "Could not open recorded video.");
            double fps = video.get(cv::CAP_PROP_FPS);
            if (std::isfinite(fps) && fps > 0) video_fps = fps;
        }
        if (opts.display) cv::namedWindow("Lab vision - motion disabled", cv::WINDOW_NORMAL);
        uint64_t last = 0, dropped = 0, processed = 0;
        double inference_total = 0.0, pipeline_total = 0.0;
        auto loop_start = Clock::now();

        while (opts.max_frames == 0 || processed < static_cast<uint64_t>(opts.max_frames)) {
            Frame frame;
            if (camera) {
                frame = camera->next(last);
                if (last != 0) dropped += frame.sequence-last-1;
                last = frame.sequence;
            } else {
                if (!video.read(frame.pixels) || frame.pixels.empty()) break;
                frame.sequence = ++last;
                frame.received = Clock::now();
            }
            const auto begin = Clock::now();
            // Own the rendered copy: do not mutate the camera mailbox.
            cv::Mat output = frame.pixels.clone();
            auto pixels = preprocess(frame.pixels);
            const auto begin_infer = Clock::now();
            auto predictions = infer(session, memory, pixels);
            const auto end_infer = Clock::now();
            int count = render(output, predictions, opts.score, .5f, false);
            const auto end_render = Clock::now();
            ++processed;
            inference_total += millis(begin_infer, end_infer);
            pipeline_total += millis(begin, end_render);
            const double fps = processed * 1000.0 / std::max(1.0, millis(loop_start, end_render));
            const std::string perf = "Objects: " + std::to_string(count) + " | " +
                one_decimal(millis(begin_infer, end_infer)) + " ms | " + one_decimal(fps) + " FPS";
            // Keep the status bar outside the source image so it never
            // obscures a detection or alters source-image pixel positions.
            cv::Mat preview;
            cv::copyMakeBorder(output, preview, 0, 28, 0, 0,
                               cv::BORDER_CONSTANT, cv::Scalar(20,20,20));
            cv::putText(preview, perf, cv::Point(6,output.rows+19), cv::FONT_HERSHEY_SIMPLEX,
                        .5, cv::Scalar(255,255,255), 1, cv::LINE_AA);
            if (camera) {
                const auto age = millis(frame.received, end_render);
                std::cout << "Frame " << frame.sequence << ": " << count << " detections, "
                          << one_decimal(age) << " ms since userspace receipt; skipped "
                          << dropped << " camera frames cumulatively.\n";
            }
            if (!opts.output.empty()) {
                if (!writer.isOpened()) {
                    if (opts.output.has_parent_path()) fs::create_directories(opts.output.parent_path());
                    writer.open(opts.output.string(), cv::VideoWriter::fourcc('M','J','P','G'),
                                video_fps, preview.size(), true);
                    require(writer.isOpened(), "Could not open MJPEG output video.");
                }
                writer.write(preview);
            }
            if (opts.display) {
                cv::imshow("Lab vision - motion disabled", preview);
                const int key = cv::waitKey(1) & 0xFF;
                if (key == 'q' || key == 27) break;
            }
        }
        if (opts.display) cv::destroyAllWindows();
        require(processed > 0, "No frames processed.");
        std::cout << "Processed " << processed << " frames; skipped " << dropped
                  << " camera frames; average inference " << one_decimal(inference_total/processed)
                  << " ms; average preprocessing + inference + render " << one_decimal(pipeline_total/processed)
                  << " ms. No robot commands issued.\n";
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "ERROR: " << exception.what() << '\n';
        return 1;
    }
}
