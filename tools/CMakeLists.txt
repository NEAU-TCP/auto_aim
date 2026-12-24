cmake_minimum_required(VERSION 3.16)

add_library(tools OBJECT 
    exiter.cpp
    extended_kalman_filter.cpp
    ransac_sine_fitter.cpp
    img_tools.cpp
    math_tools.cpp
    plotter.cpp
    trajectory.cpp
    recorder.cpp
    iekf/iesekf.cpp
    uv/uv_observer.cpp
    uvl/uvl_observer.cpp
    logger.cpp
    pid.cpp
    crc.cpp
)
