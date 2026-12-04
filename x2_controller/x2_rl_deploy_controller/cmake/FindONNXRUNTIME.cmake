# Find ONNX Runtime and provide the imported target onnxruntime::onnxruntime.
#
# The upstream ONNX Runtime release archive does not always ship a usable CMake
# package config. Some environments carry a hand-written config whose imported
# target points at a library path that does not exist (a common case is a lib64
# reference on a lib install). This module therefore locates the header and the
# shared library directly and never trusts a package config.
#
# Roots, in order:
#   -Donnxruntime_DIR=<prefix>/lib/cmake/onnxruntime   (CMake cache variable)
#   $ENV{ONNXRUNTIME_ROOT}
#   $ENV{ONNXRUNTIME_DIR}
#   /opt/onnxruntime-*                                 (this project's images)
#   /usr/local, /usr
#
# On success the target onnxruntime::onnxruntime exists and ONNXRUNTIME_FOUND is
# set. On failure the configure step stops and lists the roots it tried.

include(FindPackageHandleStandardArgs)

if(TARGET onnxruntime::onnxruntime)
  set(ONNXRUNTIME_FOUND TRUE)
  return()
endif()

set(_onnxruntime_roots "")

if(onnxruntime_DIR)
  get_filename_component(_ort_cfg_root "${onnxruntime_DIR}/../../.." ABSOLUTE)
  list(APPEND _onnxruntime_roots "${_ort_cfg_root}")
endif()
if(DEFINED ENV{ONNXRUNTIME_ROOT})
  list(APPEND _onnxruntime_roots "$ENV{ONNXRUNTIME_ROOT}")
endif()
if(DEFINED ENV{ONNXRUNTIME_DIR})
  list(APPEND _onnxruntime_roots "$ENV{ONNXRUNTIME_DIR}")
endif()
file(GLOB _ort_globbed "/opt/onnxruntime-*")
list(APPEND _onnxruntime_roots ${_ort_globbed} /usr/local /usr)
list(REMOVE_DUPLICATES _onnxruntime_roots)

find_path(ONNXRUNTIME_INCLUDE_DIR
  NAMES onnxruntime_cxx_api.h
  HINTS ${_onnxruntime_roots}
  PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session
  NO_DEFAULT_PATH)
find_library(ONNXRUNTIME_LIBRARY
  NAMES onnxruntime
  HINTS ${_onnxruntime_roots}
  PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu
  NO_DEFAULT_PATH)

find_package_handle_standard_args(ONNXRUNTIME
  REQUIRED_VARS ONNXRUNTIME_LIBRARY ONNXRUNTIME_INCLUDE_DIR)

if(NOT ONNXRUNTIME_FOUND)
  string(REPLACE ";" " " _onnxruntime_roots_text "${_onnxruntime_roots}")
  message(FATAL_ERROR
    "ONNX Runtime not found. Set ONNXRUNTIME_ROOT to an install prefix "
    "(or pass -Donnxruntime_DIR=<prefix>/lib/cmake/onnxruntime). "
    "Tried: ${_onnxruntime_roots_text}")
endif()

add_library(onnxruntime::onnxruntime UNKNOWN IMPORTED)
set_target_properties(onnxruntime::onnxruntime PROPERTIES
  IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY}"
  INTERFACE_INCLUDE_DIRECTORIES "${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "onnxruntime: ${ONNXRUNTIME_LIBRARY}")
message(STATUS "onnxruntime headers: ${ONNXRUNTIME_INCLUDE_DIR}")

mark_as_advanced(ONNXRUNTIME_INCLUDE_DIR ONNXRUNTIME_LIBRARY)
