#!/bin/sh
# Build the parts of OpenCV that flannKnnMex needs as static libraries, on macOS and Linux.
# They become a part of the MEX file: users need no OpenCV, and it cannot be mixed up with
# the OpenCV inside MATLAB. Needs git, CMake and a C++ compiler.
#
#   sh buildOpenCv.sh <folder>
#
# Then, in MATLAB: buildtool mex(OpenCV="<folder>")
set -e

if [ -z "$1" ]; then
    echo "Usage: sh buildOpenCv.sh <folder for the finished libraries>" >&2
    exit 1
fi

version=4.12.0 # the version of opencv_world4120.dll on Windows
mkdir -p "$1"
target=$(cd "$1" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$version" \
    https://github.com/opencv/opencv.git "$work/source"

# No optional parts: they would add more libraries, and the search does not use them
cmake -S "$work/source" -B "$work/build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$target" -DCMAKE_INSTALL_LIBDIR=lib \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DBUILD_LIST=core,imgproc,flann,features2d -DBUILD_ZLIB=ON \
    -DWITH_JPEG=OFF -DWITH_OPENJPEG=OFF -DWITH_PNG=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_OPENEXR=OFF \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_DOCS=OFF \
    -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF \
    -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_OPENCL=OFF -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF \
    -DWITH_CAROTENE=OFF -DWITH_KLEIDICV=OFF -DWITH_OPENMP=OFF -DWITH_TBB=OFF \
    -DWITH_PROTOBUF=OFF -DWITH_ADE=OFF
cmake --build "$work/build" --parallel "$(getconf _NPROCESSORS_ONLN)"
cmake --install "$work/build"
echo "OpenCV $version is in $target"
