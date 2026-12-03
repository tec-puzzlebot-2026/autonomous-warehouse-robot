cmake_minimum_required(VERSION 3.8)
project(main_ros_cpp)

# The robot's C++ nodes (Jetson Nano). Only the real robot needs them: without the
# GStreamer development files (the Spark's container) the camera node is skipped and the
# package still builds.

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
add_compile_options(-Wall -Wextra -O3)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GST IMPORTED_TARGET gstreamer-1.0 gstreamer-app-1.0 gstreamer-video-1.0)
find_path(TURBOJPEG_INCLUDE_DIR turbojpeg.h)
find_library(TURBOJPEG_LIBRARY turbojpeg)

add_library(rect_tables STATIC src/rect_tables.cpp)
target_include_directories(rect_tables PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
set_target_properties(rect_tables PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(GST_FOUND)
  add_executable(csi_camera src/csi_camera_node.cpp)
  target_link_libraries(csi_camera rect_tables PkgConfig::GST Threads::Threads)
  ament_target_dependencies(csi_camera rclcpp sensor_msgs)
  if(TURBOJPEG_INCLUDE_DIR AND TURBOJPEG_LIBRARY)
    target_compile_definitions(csi_camera PRIVATE HAVE_TURBOJPEG=1)
    target_include_directories(csi_camera PRIVATE ${TURBOJPEG_INCLUDE_DIR})
    target_link_libraries(csi_camera ${TURBOJPEG_LIBRARY})
  else()
    message(WARNING "libturbojpeg not found: csi_camera without image_rect/compressed "
      "(sudo apt install libturbojpeg0-dev)")
  endif()
  install(TARGETS csi_camera DESTINATION lib/${PROJECT_NAME})
else()
  message(WARNING "GStreamer development files not found: csi_camera is NOT built "
    "(Jetson: sudo apt install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev)")
endif()

# Offline check / timing of the colour + rectification pass (no ROS, no camera)
add_executable(rect_tables_bench test/rect_tables_bench.cpp)
target_link_libraries(rect_tables_bench rect_tables)
install(TARGETS rect_tables_bench DESTINATION lib/${PROJECT_NAME})

ament_package()
