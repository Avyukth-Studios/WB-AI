cmake_minimum_required(VERSION 3.20)
project(exampleai LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
Python3_add_library(exampleai MODULE WITH_SOABI cpp/exampleai.cpp)
target_include_directories(exampleai PRIVATE ${Python3_INCLUDE_DIRS})

if(MSVC)
  target_compile_options(exampleai PRIVATE /O2 /W4)
else()
  target_compile_options(exampleai PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

install(TARGETS exampleai LIBRARY DESTINATION . RUNTIME DESTINATION .)
