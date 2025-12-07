cmake_minimum_required(VERSION 3.10)
project(Shape_Identification) # Replace with your project name

# Set the path to your OpenCV build/install directory.
# This is the directory that contains the OpenCVConfig.cmake file.
# For example, if OpenCV is on your desktop, the path might look like:
# /Users/lucasstone/Desktop/opencv-4.12.0/build
set(OpenCV_DIR "/Users/lucasstone/Desktop/opencv-4.12.0/build")

# 1. Find the OpenCV package
find_package(OpenCV REQUIRED)

# 2. Add the executable for your source file
add_executable(Shape_Identification main.cpp) # Replace main.cpp with your source file name

# 3. Link the OpenCV libraries to your executable
target_link_libraries(Shape_Identification ${OpenCV_LIBS})