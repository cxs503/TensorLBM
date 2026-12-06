cmake_minimum_required(VERSION 3.16)
project(tensorlbm_palabos_reference LANGUAGES CXX)

if(NOT EXISTS "${PLB_ROOT}/src/palabos2D.h")
    message(FATAL_ERROR "PLB_ROOT must point to a Palabos source checkout")
endif()

# Build the upstream serial library without configuring its example projects.
file(GLOB_RECURSE palabos_sources CONFIGURE_DEPENDS
    "${PLB_ROOT}/src/*.cpp"
    "${PLB_ROOT}/externalLibraries/tinyxml/*.cpp"
)
add_library(palabos STATIC ${palabos_sources})
target_compile_features(palabos PRIVATE cxx_std_20)
target_compile_definitions(palabos PRIVATE PLB_USE_POSIX)
target_include_directories(palabos PRIVATE
    "${PLB_ROOT}/src"
    "${PLB_ROOT}/externalLibraries"
    "${PLB_ROOT}/externalLibraries/Eigen3"
)
