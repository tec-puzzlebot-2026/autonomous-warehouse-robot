// rect_tables.cpp - see rect_tables.hpp.
// Author: Raymundo Gomez
#include "main_ros_cpp/rect_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace main_ros_cpp
{

namespace
{
template<typename T>
bool read_pod(std::ifstream & f, T & v)
{
  return static_cast<bool>(f.read(reinterpret_cast<char *>(&v), sizeof(T)));
}

template<typename T>
bool read_vec(std::ifstream & f, std::vector<T> & v, size_t n)
{
  v.resize(n);
  return n == 0 || static_cast<bool>(f.read(reinterpret_cast<char *>(v.data()), n * sizeof(T)));
}
}  // namespace

// File layout (little endian), written by rect_tables.py:
//   char[4] "MRCT", u32 version (1), u32 width, u32 height, u32 has_gains
//   camera_info: u32 width, u32 height, char[32] distortion model, u32 n_d,
//                f64 d[n_d], f64 k[9], f64 r[9], f64 p[12]
//   f32 map_x[h*w], f32 map_y[h*w]          (source pixel of each output pixel)
//   f32 gains[h*w*3]  (only if has_gains)    (BGR gain at each OUTPUT pixel)
bool RectTables::load(const std::string & path, std::string & err)
{
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  char magic[4];
  uint32_t version = 0, w = 0, h = 0, gains = 0;
  if (!f.read(magic, 4) || std::memcmp(magic, "MRCT", 4) != 0) {
    err = path + " is not a rect_tables file";
    return false;
  }
  if (!read_pod(f, version) || version != 1 || !read_pod(f, w) || !read_pod(f, h) ||
    !read_pod(f, gains) || w == 0 || h == 0 || w > 8192 || h > 8192)
  {
    err = path + ": bad header";
    return false;
  }
  char model[32];
  uint32_t n_d = 0;
  if (!read_pod(f, info_.width) || !read_pod(f, info_.height) || !f.read(model, 32) ||
    !read_pod(f, n_d) || n_d > 16 || !read_vec(f, info_.d, n_d) || !read_vec(f, info_.k, 9) ||
    !read_vec(f, info_.r, 9) || !read_vec(f, info_.p, 12))
  {
    err = path + ": bad camera_info block";
    return false;
  }
  info_.distortion_model.assign(model, strnlen(model, 32));
  const size_t n = static_cast<size_t>(w) * h;
  if (!read_vec(f, map_x_, n) || !read_vec(f, map_y_, n)) {
    err = path + ": truncated maps";
    return false;
  }
  has_gains_ = gains != 0;
  gains_.clear();
  if (has_gains_) {
    std::vector<float> g;
    if (!read_vec(f, g, n * 3)) {
      err = path + ": truncated gains";
      return false;
    }
    gains_.resize(n * 3);
    for (size_t i = 0; i < g.size(); ++i) {
      gains_[i] = static_cast<uint16_t>(std::lround(std::min(std::max(g[i], 0.0f), 255.0f) * 256.0f));
    }
  }
  w_ = static_cast<int>(w);
  h_ = static_cast<int>(h);
  stride_ = bpp_ = 0;
  taps_.clear();
  return true;
}

void RectTables::prepare(int src_stride, int src_bpp)
{
  stride_ = src_stride;
  bpp_ = src_bpp;
  const size_t n = static_cast<size_t>(w_) * h_;
  taps_.resize(n);
  for (size_t i = 0; i < n; ++i) {
    Tap & t = taps_[i];
    const float mx = map_x_[i], my = map_y_[i];
    if (!(mx >= 0.0f && my >= 0.0f && mx <= w_ - 1 && my <= h_ - 1)) {   // also NaN
      t.offset = -1;
      t.w[0] = t.w[1] = t.w[2] = t.w[3] = 0;
      continue;
    }
    int x0 = static_cast<int>(mx), y0 = static_cast<int>(my);
    float fx = mx - x0, fy = my - y0;
    if (x0 >= w_ - 1) {x0 = w_ - 2; fx = 1.0f;}       // keep all 4 taps inside the image
    if (y0 >= h_ - 1) {y0 = h_ - 2; fy = 1.0f;}
    const int ix = static_cast<int>(std::lround(fx * 128.0f));
    const int iy = static_cast<int>(std::lround(fy * 128.0f));
    t.offset = y0 * stride_ + x0 * bpp_;
    t.w[0] = static_cast<uint16_t>((128 - ix) * (128 - iy));
    t.w[1] = static_cast<uint16_t>(ix * (128 - iy));
    t.w[2] = static_cast<uint16_t>((128 - ix) * iy);
    t.w[3] = static_cast<uint16_t>(ix * iy);
  }
}

void RectTables::apply(const uint8_t * src, uint8_t * dst, int row0, int row1) const
{
  const int dx = bpp_, dy = stride_;
  for (int y = row0; y < row1; ++y) {
    const size_t i0 = static_cast<size_t>(y) * w_;
    uint8_t * out = dst + i0 * 3;
    for (int x = 0; x < w_; ++x, out += 3) {
      const Tap & t = taps_[i0 + x];
      if (t.offset < 0) {
        out[0] = out[1] = out[2] = 0;
        continue;
      }
      const uint8_t * p = src + t.offset;
      const uint16_t * g = has_gains_ ? &gains_[(i0 + x) * 3] : nullptr;
      for (int c = 0; c < 3; ++c) {
        const uint32_t acc = t.w[0] * p[c] + t.w[1] * p[dx + c] + t.w[2] * p[dy + c] +
          t.w[3] * p[dy + dx + c];                                     // scale 2^14
        uint64_t v = g ? (static_cast<uint64_t>(acc) * g[c] + (1u << 21)) >> 22 :
          (acc + (1u << 13)) >> 14;
        out[c] = static_cast<uint8_t>(v > 255 ? 255 : v);
      }
    }
  }
}

void bgrx_to_bgr(const uint8_t * src, int src_stride, int width, uint8_t * dst, int row0,
                 int row1)
{
  for (int y = row0; y < row1; ++y) {
    const uint8_t * s = src + static_cast<size_t>(y) * src_stride;
    uint8_t * d = dst + static_cast<size_t>(y) * width * 3;
    for (int x = 0; x < width; ++x, s += 4, d += 3) {
      d[0] = s[0];
      d[1] = s[1];
      d[2] = s[2];
    }
  }
}

}  // namespace main_ros_cpp
