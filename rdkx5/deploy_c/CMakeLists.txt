cmake_minimum_required(VERSION 3.14)

project(rdkx5_yolo26_seg_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CheckIncludeFileCXX)

find_package(OpenCV QUIET)
if(OpenCV_FOUND)
  message(STATUS "OpenCV found: ${OpenCV_VERSION}")
else()
  message(WARNING "OpenCV not found. Building without image decode/resize.")
endif()

check_include_file_cxx("dnn/hb_dnn.h" HAVE_HB_DNN_HEADER)
find_library(HB_DNN_LIB dnn PATHS /usr/lib /usr/lib64 /usr/lib/aarch64-linux-gnu)

if(HAVE_HB_DNN_HEADER AND HB_DNN_LIB)
  message(STATUS "RDK DNN runtime detected: ${HB_DNN_LIB}")
  set(RDK_DNN_AVAILABLE 1)
else()
  message(WARNING "RDK DNN runtime not detected. Building mock-mode binary.")
  set(RDK_DNN_AVAILABLE 0)
endif()

add_executable(rdkx5_seg_infer main.cpp)
target_compile_definitions(rdkx5_seg_infer PRIVATE RDK_DNN_AVAILABLE=${RDK_DNN_AVAILABLE})

if(OpenCV_FOUND)
  target_compile_definitions(rdkx5_seg_infer PRIVATE HAVE_OPENCV=1)
  target_include_directories(rdkx5_seg_infer PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(rdkx5_seg_infer PRIVATE ${OpenCV_LIBS})
else()
  target_compile_definitions(rdkx5_seg_infer PRIVATE HAVE_OPENCV=0)
endif()

if(RDK_DNN_AVAILABLE)
  target_link_libraries(rdkx5_seg_infer PRIVATE ${HB_DNN_LIB} pthread rt dl)
endif()
