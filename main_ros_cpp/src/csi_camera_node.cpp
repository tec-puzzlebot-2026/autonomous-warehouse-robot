// csi_camera_node.cpp - Pi Camera v2 (IMX219) on the Jetson Nano: capture, colour correction,
// rectification and (on demand) JPEG, in one C++ node. Replaces camera_node.py +
// image_processing_node.py on the robot (same topics, same calibration).
//
// Capture: nvarguscamerasrc -> nvvidconv (hardware scale/flip to BGRx) -> appsink; the
// CPU never converts colour formats. Each frame is then corrected + rectified in one
// integer pass (RectTables), split over `threads` threads.
//
// Publishes (namespace "camera" in vision.launch.py):
//   image_rect             sensor_msgs/Image bgr8, colour-corrected + rectified (the one
//                          every detector uses)            - only while subscribed
//   image_raw              sensor_msgs/Image bgr8, untouched - only while subscribed
//                          (calibration tools)
//   image_rect/compressed  sensor_msgs/CompressedImage jpeg - only while subscribed, at
//                          most compressed_rate_hz (Foxglove over Wi-Fi: ~25 kB instead
//                          of 900 kB per frame)
//   camera_info            sensor_msgs/CameraInfo, every frame (same stamp)
//
// Parameters: tables_file (written by rect_tables.py at launch), sensor_id,
// capture_width/height, width/height, framerate, flip_method, argus_extra, pipeline
// (full override; must end in "appsink name=sink" with format=BGRx), frame_id, threads,
// jpeg_quality, compressed_rate_hz.
//
// Calibration (set_camera_info service) still uses the Python camera_node:
//   ros2 launch main_ros vision.launch.py camera_impl:=python
//
// Author: Raymundo Gomez

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "main_ros_cpp/rect_tables.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/compressed_image.hpp"
#include "sensor_msgs/msg/image.hpp"

#ifdef HAVE_TURBOJPEG
#include <turbojpeg.h>
#endif

namespace main_ros_cpp
{

class CsiCameraNode : public rclcpp::Node
{
public:
  CsiCameraNode()
  : Node("camera_node")
  {
    const auto tables_file = declare_parameter<std::string>("tables_file", "");
    const int sensor_id = declare_parameter<int>("sensor_id", 0);
    const int cap_w = declare_parameter<int>("capture_width", 1640);
    const int cap_h = declare_parameter<int>("capture_height", 1232);
    width_ = declare_parameter<int>("width", 640);
    height_ = declare_parameter<int>("height", 480);
    const int fps = declare_parameter<int>("framerate", 15);
    const int flip = declare_parameter<int>("flip_method", 0);
    const auto argus_extra = declare_parameter<std::string>("argus_extra", "");
    auto pipeline = declare_parameter<std::string>("pipeline", "");
    frame_id_ = declare_parameter<std::string>("frame_id", "camera_optical_frame");
    threads_ = std::max(1, static_cast<int>(declare_parameter<int>("threads", 2)));
    jpeg_quality_ = declare_parameter<int>("jpeg_quality", 60);
    const double jpeg_hz = declare_parameter<double>("compressed_rate_hz", 5.0);
    jpeg_period_ = jpeg_hz > 0 ? 1.0 / jpeg_hz : 0.0;

    std::string err;
    if (tables_file.empty() || !tables_.load(tables_file, err)) {
      throw std::runtime_error("rectification tables: " +
              (tables_file.empty() ? std::string("set tables_file") : err));
    }
    if (tables_.width() != width_ || tables_.height() != height_) {
      throw std::runtime_error("tables are for " + std::to_string(tables_.width()) + "x" +
              std::to_string(tables_.height()) + ", camera set to " +
              std::to_string(width_) + "x" + std::to_string(height_));
    }
    fill_camera_info();

    if (pipeline.empty()) {
      pipeline = "nvarguscamerasrc sensor-id=" + std::to_string(sensor_id) + " " + argus_extra +
        " ! video/x-raw(memory:NVMM), width=" + std::to_string(cap_w) +
        ", height=" + std::to_string(cap_h) + ", framerate=" + std::to_string(fps) +
        "/1, format=NV12 ! nvvidconv flip-method=" + std::to_string(flip) +
        " ! video/x-raw, width=" + std::to_string(width_) + ", height=" +
        std::to_string(height_) + ", format=BGRx ! appsink name=sink drop=true "
        "max-buffers=1 sync=false";
    }
    open_pipeline(pipeline);

    // Reliable publishers match both reliable and best-effort subscribers.
    auto qos = rclcpp::QoS(rclcpp::KeepLast(2)).reliable();
    pub_rect_ = create_publisher<sensor_msgs::msg::Image>("image_rect", qos);
    pub_raw_ = create_publisher<sensor_msgs::msg::Image>("image_raw", qos);
    pub_info_ = create_publisher<sensor_msgs::msg::CameraInfo>("camera_info", qos);
    pub_jpeg_ = create_publisher<sensor_msgs::msg::CompressedImage>(
      "image_rect/compressed", rclcpp::QoS(rclcpp::KeepLast(1)).best_effort());
#ifdef HAVE_TURBOJPEG
    tj_ = tjInitCompress();
#else
    RCLCPP_WARN(get_logger(), "built without libturbojpeg: no image_rect/compressed "
      "(sudo apt install libturbojpeg0-dev, then rebuild main_ros_cpp)");
#endif
    RCLCPP_INFO(get_logger(), "%dx%d @ %d fps, colour gains %s, %d threads | %s",
      width_, height_, fps, tables_.has_gains() ? "on" : "off", threads_, pipeline.c_str());
    running_ = true;
    worker_ = std::thread(&CsiCameraNode::capture_loop, this);
  }

  ~CsiCameraNode() override
  {
    running_ = false;
    if (worker_.joinable()) {
      worker_.join();
    }
    if (pipeline_) {
      close_pipeline();
    }
#ifdef HAVE_TURBOJPEG
    if (tj_) {
      tjDestroy(tj_);
    }
#endif
  }

private:
  void open_pipeline(const std::string & desc)
  {
    gst_init(nullptr, nullptr);
    GError * gerr = nullptr;
    pipeline_ = gst_parse_launch(desc.c_str(), &gerr);
    if (!pipeline_ || gerr) {
      std::string msg = gerr ? gerr->message : "unknown error";
      if (gerr) {
        g_error_free(gerr);
      }
      throw std::runtime_error("GStreamer pipeline: " + msg);
    }
    sink_ = gst_bin_get_by_name(GST_BIN(pipeline_), "sink");
    if (!sink_) {
      throw std::runtime_error("the pipeline needs an 'appsink name=sink'");
    }
    if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
      throw std::runtime_error("camera did not start. Checks: gst-launch-1.0 nvarguscamerasrc "
              "! fakesink; if nvargus hangs: sudo systemctl restart nvargus-daemon");
    }
  }

  // Argus must see end-of-stream before the pipeline stops: going straight to NULL can
  // block, and can leave nvargus-daemon stuck (next start: no frames until
  // `sudo systemctl restart nvargus-daemon`).
  void close_pipeline()
  {
    gst_element_send_event(pipeline_, gst_event_new_eos());
    GstBus * bus = gst_element_get_bus(pipeline_);
    GstMessage * msg = gst_bus_timed_pop_filtered(
      bus, 2 * GST_SECOND, static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
    if (!msg) {
      RCLCPP_WARN(get_logger(), "camera did not confirm end-of-stream within 2 s; stopping anyway");
    } else {
      gst_message_unref(msg);
    }
    gst_object_unref(bus);
    gst_element_set_state(pipeline_, GST_STATE_NULL);
    gst_object_unref(sink_);
    gst_object_unref(pipeline_);
    pipeline_ = nullptr;
    sink_ = nullptr;
  }

  void fill_camera_info()
  {
    const auto & c = tables_.info();
    info_.width = c.width;
    info_.height = c.height;
    info_.distortion_model = c.distortion_model;
    info_.d = c.d;
    std::copy(c.k.begin(), c.k.end(), info_.k.begin());
    std::copy(c.r.begin(), c.r.end(), info_.r.begin());
    std::copy(c.p.begin(), c.p.end(), info_.p.begin());
  }

  // Run fn(row0, row1) over the frame's rows on threads_ threads.
  template<typename F>
  void parallel_rows(F fn)
  {
    if (threads_ == 1) {
      fn(0, height_);
      return;
    }
    std::vector<std::thread> pool;
    const int step = (height_ + threads_ - 1) / threads_;
    for (int t = 1; t < threads_; ++t) {
      const int r0 = t * step, r1 = std::min(height_, r0 + step);
      if (r0 < r1) {
        pool.emplace_back(fn, r0, r1);
      }
    }
    fn(0, std::min(step, height_));
    for (auto & th : pool) {
      th.join();
    }
  }

  std::unique_ptr<sensor_msgs::msg::Image> new_image(const std_msgs::msg::Header & h)
  {
    auto m = std::make_unique<sensor_msgs::msg::Image>();
    m->header = h;
    m->width = width_;
    m->height = height_;
    m->encoding = "bgr8";
    m->is_bigendian = 0;
    m->step = width_ * 3;
    m->data.resize(static_cast<size_t>(width_) * height_ * 3);
    return m;
  }

  void capture_loop()
  {
    int failures = 0;
    while (running_ && rclcpp::ok()) {
      GstSample * sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink_), GST_SECOND / 2);
      if (!sample) {
        if (++failures % 10 == 1) {
          RCLCPP_WARN(get_logger(), "no frame from the camera (%d)", failures);
        }
        continue;
      }
      failures = 0;
      GstVideoInfo vi;
      GstBuffer * buf = gst_sample_get_buffer(sample);
      GstMapInfo map;
      if (!gst_video_info_from_caps(&vi, gst_sample_get_caps(sample)) ||
        GST_VIDEO_INFO_WIDTH(&vi) != width_ || GST_VIDEO_INFO_HEIGHT(&vi) != height_ ||
        GST_VIDEO_INFO_FORMAT(&vi) != GST_VIDEO_FORMAT_BGRx ||
        !gst_buffer_map(buf, &map, GST_MAP_READ))
      {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000,
          "unexpected frame: need %dx%d BGRx", width_, height_);
        gst_sample_unref(sample);
        continue;
      }
      handle_frame(map.data, GST_VIDEO_INFO_PLANE_STRIDE(&vi, 0));
      gst_buffer_unmap(buf, &map);
      gst_sample_unref(sample);
    }
  }

  void handle_frame(const uint8_t * src, int stride)
  {
    std_msgs::msg::Header header;
    header.stamp = now();
    header.frame_id = frame_id_;

    const bool want_rect = pub_rect_->get_subscription_count() > 0;
    const double t = header.stamp.sec + 1e-9 * header.stamp.nanosec;
    const bool want_jpeg = jpeg_ready() && pub_jpeg_->get_subscription_count() > 0 &&
      (jpeg_period_ <= 0 || t - last_jpeg_ >= jpeg_period_);
    if (want_rect || want_jpeg) {
      if (!tables_.prepared_for(stride, 4)) {
        tables_.prepare(stride, 4);
      }
      auto rect = new_image(header);
      uint8_t * dst = rect->data.data();
      parallel_rows([&](int r0, int r1) {tables_.apply(src, dst, r0, r1);});
      if (want_jpeg) {
        last_jpeg_ = t;
        publish_jpeg(*rect);
      }
      if (want_rect) {
        pub_rect_->publish(std::move(rect));
      }
    }
    if (pub_raw_->get_subscription_count() > 0) {
      auto raw = new_image(header);
      uint8_t * dst = raw->data.data();
      parallel_rows([&](int r0, int r1) {bgrx_to_bgr(src, stride, width_, dst, r0, r1);});
      pub_raw_->publish(std::move(raw));
    }
    info_.header = header;               // identical stamp -> exact-time sync works
    pub_info_->publish(info_);
  }

  bool jpeg_ready() const
  {
#ifdef HAVE_TURBOJPEG
    return tj_ != nullptr;
#else
    return false;
#endif
  }

  void publish_jpeg(const sensor_msgs::msg::Image & img)
  {
#ifdef HAVE_TURBOJPEG
    unsigned char * jpeg = nullptr;
    unsigned long size = 0;  // NOLINT(runtime/int): turbojpeg's type
    if (tjCompress2(tj_, img.data.data(), width_, width_ * 3, height_, TJPF_BGR, &jpeg, &size,
      TJSAMP_420, jpeg_quality_, TJFLAG_FASTDCT) == 0)
    {
      auto m = std::make_unique<sensor_msgs::msg::CompressedImage>();
      m->header = img.header;
      m->format = "jpeg";
      m->data.assign(jpeg, jpeg + size);
      pub_jpeg_->publish(std::move(m));
    } else {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "JPEG: %s", tjGetErrorStr2(tj_));
    }
    tjFree(jpeg);
#else
    (void)img;
#endif
  }

  RectTables tables_;
  sensor_msgs::msg::CameraInfo info_;
  int width_ = 640, height_ = 480, threads_ = 2, jpeg_quality_ = 60;
  double jpeg_period_ = 0.2, last_jpeg_ = 0.0;
  std::string frame_id_;
  GstElement * pipeline_ = nullptr;
  GstElement * sink_ = nullptr;
  std::atomic<bool> running_{false};
  std::thread worker_;
#ifdef HAVE_TURBOJPEG
  tjhandle tj_ = nullptr;
#endif
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_rect_, pub_raw_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr pub_info_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr pub_jpeg_;
};

}  // namespace main_ros_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int code = 0;
  try {
    rclcpp::spin(std::make_shared<main_ros_cpp::CsiCameraNode>());
  } catch (const std::exception & e) {
    RCLCPP_FATAL(rclcpp::get_logger("camera_node"), "%s", e.what());
    code = 1;
  }
  rclcpp::shutdown();
  return code;
}
