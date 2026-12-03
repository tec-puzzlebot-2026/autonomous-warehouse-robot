// rect_tables.hpp - colour correction + rectification of a camera frame in ONE pass.
//
// The tables are prepared once in Python at launch (main_ros/vision/camera/rect_tables.py,
// from the same calibration files the Python pipeline used) and written to a small binary
// file; here each output pixel becomes 4 source taps with fixed-point bilinear weights and
// one per-channel gain, so a frame costs integer multiply-adds only (no floats, no OpenCV).
//
// Author: Raymundo Gomez
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace main_ros_cpp
{

struct CameraInfoData
{
  uint32_t width = 0, height = 0;
  std::string distortion_model;
  std::vector<double> d, k, r, p;
};

class RectTables
{
public:
  // Reads the file written by rect_tables.py. Returns false with err set on failure.
  bool load(const std::string & path, std::string & err);

  // (Re)builds the per-pixel taps for a source buffer layout (bytes per row, bytes per
  // pixel: 4 for BGRx, 3 for BGR). Called again only if the layout changes.
  void prepare(int src_stride, int src_bpp);

  // src: the camera frame (width x height, layout given to prepare); dst: width*height*3
  // BGR. Rows [row0, row1) only, so several threads can split a frame.
  void apply(const uint8_t * src, uint8_t * dst, int row0, int row1) const;

  int width() const {return w_;}
  int height() const {return h_;}
  bool has_gains() const {return has_gains_;}
  bool prepared_for(int stride, int bpp) const {return stride == stride_ && bpp == bpp_;}
  const CameraInfoData & info() const {return info_;}

private:
  struct Tap
  {
    int32_t offset;   // byte offset of the top-left source pixel, -1 = outside (black)
    uint16_t w[4];    // bilinear weights, sum 16384 (top-left, top-right, bottom-left, bottom-right)
  };

  int w_ = 0, h_ = 0, stride_ = 0, bpp_ = 0;
  bool has_gains_ = false;
  std::vector<float> map_x_, map_y_;   // source coordinates of every output pixel
  std::vector<uint16_t> gains_;        // Q8 (256 = 1.0), 3 per output pixel, BGR
  std::vector<Tap> taps_;
  CameraInfoData info_;
};

// BGRx (4 bytes per pixel, any stride) -> packed BGR, rows [row0, row1).
void bgrx_to_bgr(const uint8_t * src, int src_stride, int width, uint8_t * dst, int row0,
                 int row1);

}  // namespace main_ros_cpp
