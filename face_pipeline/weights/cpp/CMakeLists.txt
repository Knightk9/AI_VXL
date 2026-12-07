cmake_minimum_required(VERSION 3.16)
project(face_recognition_module_project LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio highgui calib3d)
find_package(Threads REQUIRED)

# Allow -DONNXRUNTIME_ROOT=/path/to/onnxruntime on Jetson Orin Nano or custom builds
set(ONNXRUNTIME_ROOT "" CACHE PATH "Optional root directory of ONNX Runtime install (include/ and lib/)")

if(ONNXRUNTIME_ROOT AND EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
    set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
elseif(EXISTS "/usr/include/onnxruntime/onnxruntime_cxx_api.h")
    set(ONNXRUNTIME_INCLUDE_DIR "/usr/include/onnxruntime")
elseif(EXISTS "/usr/local/include/onnxruntime/core/session/onnxruntime_cxx_api.h")
    set(ONNXRUNTIME_INCLUDE_DIR "/usr/local/include/onnxruntime/core/session")
elseif(EXISTS "/usr/local/include/onnxruntime_cxx_api.h")
    set(ONNXRUNTIME_INCLUDE_DIR "/usr/local/include")
else()
    set(ONNXRUNTIME_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include")
endif()

find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime libonnxruntime.so.1.21.0 libonnxruntime.so.1.21
    HINTS
        "${ONNXRUNTIME_ROOT}/lib"
        /usr/lib/aarch64-linux-gnu
        /usr/lib/x86_64-linux-gnu
        /usr/local/lib
        /usr/lib
)

if(NOT ONNXRUNTIME_LIB)
    file(GLOB ORT_CANDIDATES
        "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so*"
        "/usr/lib/aarch64-linux-gnu/libonnxruntime.so*"
        "/usr/lib/x86_64-linux-gnu/libonnxruntime.so*"
        "/usr/local/lib/libonnxruntime.so*"
    )
    list(SORT ORT_CANDIDATES)
    list(REVERSE ORT_CANDIDATES)
    if(ORT_CANDIDATES)
        list(GET ORT_CANDIDATES 0 ONNXRUNTIME_LIB)
    endif()
endif()

if(NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "Could not locate libonnxruntime shared library. Set -DONNXRUNTIME_ROOT=...")
endif()

message(STATUS "Target processor: ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime library: ${ONNXRUNTIME_LIB}")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64|arm64")
    set(FR_ARCH_FLAGS -O3 -mcpu=native -DNDEBUG)
else()
    set(FR_ARCH_FLAGS -O3 -march=native -DNDEBUG)
endif()

add_library(face_recognition_module STATIC
    src/ort_utils.cpp
    src/aligner.cpp
    src/detector.cpp
    src/recognizer.cpp
    src/antispoof.cpp
    src/tracker.cpp
    src/user_db.cpp
    src/face_recognition_module.cpp
)

target_include_directories(face_recognition_module PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(face_recognition_module PUBLIC
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
    Threads::Threads
)

target_compile_options(face_recognition_module PRIVATE
    -Wall
    -Wextra
    $<$<CONFIG:Release>:${FR_ARCH_FLAGS}>
)

add_executable(face_pipeline apps/main.cpp)
target_link_libraries(face_pipeline PRIVATE face_recognition_module)
target_compile_options(face_pipeline PRIVATE
    -Wall
    -Wextra
    $<$<CONFIG:Release>:${FR_ARCH_FLAGS}>
)

add_executable(test_module tests/test_module.cpp)
target_link_libraries(test_module PRIVATE face_recognition_module)
target_compile_options(test_module PRIVATE
    -Wall
    -Wextra
    $<$<CONFIG:Release>:${FR_ARCH_FLAGS}>
)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
    include(CheckIPOSupported)
    check_ipo_supported(RESULT ipo_supported OUTPUT ipo_error)
    if(ipo_supported)
        set_property(TARGET face_recognition_module face_pipeline test_module
                     PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    endif()
endif()
