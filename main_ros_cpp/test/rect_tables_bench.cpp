// rect_tables_bench - offline check and timing of RectTables (no ROS):
//   rect_tables_bench <tables.bin> <in.bgr raw W*H*3> <out.bgr> [repeats]
// The input is fed as BGRx with a padded stride, like the camera's GStreamer buffers.
// Author: Raymundo Gomez
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

#include "main_ros_cpp/rect_tables.hpp"

int main(int argc, char ** argv)
{
  if (argc < 4) {
    std::cerr << "usage: rect_tables_bench tables.bin in.bgr out.bgr [repeats]\n";
    return 2;
  }
  main_ros_cpp::RectTables t;
  std::string err;
  if (!t.load(argv[1], err)) {
    std::cerr << err << "\n";
    return 1;
  }
  const int w = t.width(), h = t.height(), stride = w * 4 + 64;
  std::vector<uint8_t> bgr(static_cast<size_t>(w) * h * 3), bgrx(static_cast<size_t>(stride) * h, 7);
  std::ifstream(argv[2], std::ios::binary).read(reinterpret_cast<char *>(bgr.data()), bgr.size());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      for (int c = 0; c < 3; ++c) {
        bgrx[y * stride + x * 4 + c] = bgr[(y * w + x) * 3 + c];
      }
    }
  }
  t.prepare(stride, 4);
  std::vector<uint8_t> out(static_cast<size_t>(w) * h * 3);
  const int reps = argc > 4 ? std::atoi(argv[4]) : 1;
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) {
    t.apply(bgrx.data(), out.data(), 0, h);
  }
  auto t1 = std::chrono::steady_clock::now();
  std::printf("%dx%d gains=%d: %.2f ms/frame\n", w, h, t.has_gains(),
    std::chrono::duration<double, std::milli>(t1 - t0).count() / reps);
  std::ofstream(argv[3], std::ios::binary).write(reinterpret_cast<char *>(out.data()), out.size());
  return 0;
}
