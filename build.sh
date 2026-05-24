#!/bin/bash
# Build helper for computer_vision C++ projects
# Usage: ./build.sh <source_file.cpp> [output_name]

SRC_FILE="${1}"
OUTPUT_NAME="${2:-my_program}"

if [ -z "$SRC_FILE" ]; then
    echo "Usage: ./build.sh <source_file.cpp> [output_name]"
    exit 1
fi

# Get the directory of the source file
SRC_DIR=$(dirname "$SRC_FILE")

# OpenCV paths
OPENCV_INSTALL_DIR="/Users/admin/Desktop/computer_vision/opencv_install"
OPENCV_INCLUDE="-I${OPENCV_INSTALL_DIR}/include/opencv4"
OPENCV_LIBS="-L${OPENCV_INSTALL_DIR}/lib -Wl,-rpath,${OPENCV_INSTALL_DIR}/lib -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_highgui -lopencv_videoio -lopencv_calib3d -lopencv_features2d -lopencv_objdetect -lopencv_dnn -lopencv_video -lopencv_ml -lopencv_stitching -lopencv_photo -lopencv_gapi"

# Collect all .cpp files in the source directory (including subdirectories)
SRC_FILES=$(find "${SRC_DIR}" -name '*.cpp' | tr '\n' ' ')

# Compile all source files together
/usr/bin/clang++ -std=c++17 -g ${SRC_FILES} -o "${SRC_DIR}/${OUTPUT_NAME}" ${OPENCV_INCLUDE} ${OPENCV_LIBS}

if [ $? -eq 0 ]; then
    echo "Build successful! Output: ${SRC_DIR}/${OUTPUT_NAME}"
else
    echo "Build failed."
    exit 1
fi