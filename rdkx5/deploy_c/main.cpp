#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#if HAVE_OPENCV
#include <opencv2/opencv.hpp>
#endif

#if RDK_DNN_AVAILABLE
#include "dnn/hb_dnn.h"
#endif

namespace fs = std::filesystem;

struct Args {
  std::string model_path;
  std::string input_path;
  std::string out_path{"artifacts/deploy_test/c/result.jpg"};
  int img_w{640};
  int img_h{352};
};

static void PrintUsage() {
  std::cout << "Usage: rdkx5_seg_infer --model <model.bin> --input <image> [--out <output>] [--img_w 640 --img_h 352]\n";
}

static bool ParseArgs(int argc, char** argv, Args& args) {
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--model" && i + 1 < argc) {
      args.model_path = argv[++i];
    } else if (k == "--input" && i + 1 < argc) {
      args.input_path = argv[++i];
    } else if (k == "--out" && i + 1 < argc) {
      args.out_path = argv[++i];
    } else if (k == "--img_w" && i + 1 < argc) {
      args.img_w = std::stoi(argv[++i]);
    } else if (k == "--img_h" && i + 1 < argc) {
      args.img_h = std::stoi(argv[++i]);
    } else if (k == "--help" || k == "-h") {
      PrintUsage();
      return false;
    } else {
      std::cerr << "[WARN] Unknown arg: " << k << "\n";
    }
  }

  if (args.input_path.empty()) {
    std::cerr << "[ERROR] --input is required\n";
    return false;
  }
  return true;
}

static int CopyFile(const std::string& src, const std::string& dst) {
  try {
    fs::create_directories(fs::path(dst).parent_path());
    fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[ERROR] copy failed: " << e.what() << "\n";
    return 1;
  }
}

int main(int argc, char** argv) {
  Args args;
  if (!ParseArgs(argc, argv, args)) {
    return 2;
  }

  std::cout << "[INFO] Preprocess contract: resize to 640x352, no letterbox, BGR input expected\n";

  if (!fs::exists(args.input_path)) {
    std::cerr << "[ERROR] input does not exist: " << args.input_path << "\n";
    return 2;
  }

#if HAVE_OPENCV
  cv::Mat img = cv::imread(args.input_path, cv::IMREAD_COLOR);
  if (img.empty()) {
    std::cerr << "[ERROR] failed to decode image via OpenCV: " << args.input_path << "\n";
    return 2;
  }

  cv::Mat resized;
  cv::resize(img, resized, cv::Size(args.img_w, args.img_h), 0.0, 0.0, cv::INTER_LINEAR);
#endif

#if RDK_DNN_AVAILABLE
  if (args.model_path.empty()) {
    std::cerr << "[ERROR] --model is required when RDK DNN runtime is available\n";
    return 2;
  }
  if (!fs::exists(args.model_path)) {
    std::cerr << "[ERROR] model does not exist: " << args.model_path << "\n";
    return 2;
  }

  hbPackedDNNHandle_t packed_dnn_handle = nullptr;
  const char* model_file_name = args.model_path.c_str();
  int ret = hbDNNInitializeFromFiles(&packed_dnn_handle, &model_file_name, 1);
  if (ret != 0) {
    std::cerr << "[ERROR] hbDNNInitializeFromFiles failed with code " << ret << "\n";
    return 1;
  }
  std::cout << "[INFO] Loaded compiled model: " << args.model_path << "\n";
  hbDNNRelease(packed_dnn_handle);
  std::cout << "[INFO] Released compiled model handle\n";

#if HAVE_OPENCV
  cv::putText(resized, "RDK DNN loaded (stub inference path)", cv::Point(10, 25),
              cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
  fs::create_directories(fs::path(args.out_path).parent_path());
  if (!cv::imwrite(args.out_path, resized)) {
    std::cerr << "[ERROR] failed to write output image: " << args.out_path << "\n";
    return 1;
  }
  std::cout << "[INFO] Wrote output: " << args.out_path << "\n";
#else
  std::string raw_out = fs::path(args.out_path).replace_extension(".txt").string();
  std::ofstream ofs(raw_out);
  ofs << "RDK DNN loaded; OpenCV unavailable so no rendered image.\n";
  ofs.close();
  std::cout << "[INFO] Wrote output note: " << raw_out << "\n";
#endif

#else
  std::cout << "[WARN] RDK DNN runtime not found. Running mock-mode output only.\n";
#if HAVE_OPENCV
  cv::putText(resized, "MOCK MODE: RDK runtime not found", cv::Point(10, 25),
              cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 165, 255), 2, cv::LINE_AA);
  fs::create_directories(fs::path(args.out_path).parent_path());
  if (!cv::imwrite(args.out_path, resized)) {
    std::cerr << "[ERROR] failed to write output image: " << args.out_path << "\n";
    return 1;
  }
  std::cout << "[INFO] Wrote mock output image: " << args.out_path << "\n";
#else
  std::cout << "[WARN] OpenCV unavailable. Copying input to output path.\n";
  int copy_ret = CopyFile(args.input_path, args.out_path);
  if (copy_ret != 0) return copy_ret;
  std::cout << "[INFO] Wrote mock output file copy: " << args.out_path << "\n";
#endif
#endif

  return 0;
}
