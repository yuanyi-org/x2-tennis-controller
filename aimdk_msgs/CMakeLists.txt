cmake_minimum_required(VERSION 3.8)
project(aimdk_msgs)

# Vendored subset of the vendor aimdk_msgs interface package.
#
# Only the interface files the X2 controller compiles against are shipped here.
# The message definitions are byte-identical copies of the vendor sources, so the
# generated ROSIDL type hashes match the robot's own aimdk_msgs package and DDS
# endpoints match. See SOURCE.md.
#
# Deliberate differences from the vendor CMakeLists:
#   - no prebuilt-package branch: this package always generates from source
#   - no post-install prebuilt refresh
#   - no tools/distribute_proto.sh dispatch
#
# Keep every .msg/.srv file under interface/robot/<area>/{msg,srv}/. The relative
# path form is what the vendor package passes to rosidl_generate_interfaces.

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/interface)
  file(GLOB_RECURSE _INTERFACE_SRC_FILES
       "${CMAKE_CURRENT_SOURCE_DIR}/interface/*.msg"
       "${CMAKE_CURRENT_SOURCE_DIR}/interface/*.srv")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_INTERFACE_SRC_FILES})
else()
  message(FATAL_ERROR "aimdk_msgs: no interface/ directory found")
endif()

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(action_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(builtin_interfaces REQUIRED)

# Paths are relative to the package root, in the same form the vendor package uses.
file(GLOB_RECURSE SRV_FILES_ABS "interface/*.srv")
get_filename_component(SRV_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/interface" ABSOLUTE)
set(SRV_FILES_REL "")
foreach(ABS_PATH ${SRV_FILES_ABS})
  file(RELATIVE_PATH REL_PATH "${SRV_BASE_DIR}" "${ABS_PATH}")
  list(APPEND SRV_FILES_REL "interface/${REL_PATH}")
endforeach()

file(GLOB_RECURSE MSG_FILES_ABS "interface/*.msg")
get_filename_component(MSG_BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/interface" ABSOLUTE)
set(MSG_FILES_REL "")
foreach(ABS_PATH ${MSG_FILES_ABS})
  file(RELATIVE_PATH REL_PATH "${MSG_BASE_DIR}" "${ABS_PATH}")
  list(APPEND MSG_FILES_REL "interface/${REL_PATH}")
endforeach()

message(STATUS "aimdk_msgs SRV: ${SRV_FILES_REL}")
message(STATUS "aimdk_msgs MSG: ${MSG_FILES_REL}")

rosidl_generate_interfaces(
  ${PROJECT_NAME}
  ${SRV_FILES_REL}
  ${MSG_FILES_REL}
  DEPENDENCIES
  std_msgs
  geometry_msgs
  sensor_msgs
  nav_msgs
  builtin_interfaces)

ament_package()
