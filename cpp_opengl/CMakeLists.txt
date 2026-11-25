cmake_minimum_required(VERSION 3.20)

if(DEFINED ENV{VCPKG_ROOT} AND NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake" CACHE STRING "")
elseif(EXISTS "D:/OpenGL C++/vcpkg/scripts/buildsystems/vcpkg.cmake" AND NOT DEFINED CMAKE_TOOLCHAIN_FILE)
    set(CMAKE_TOOLCHAIN_FILE "D:/OpenGL C++/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "")
endif()

project(PriorityPinnedBounceTreeGL LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenGL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)

include(FetchContent)

FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.8
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(imgui)

add_library(imgui_gl STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)
target_include_directories(imgui_gl PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_link_libraries(imgui_gl PUBLIC glfw glad::glad OpenGL::GL)

add_executable(bounce_tree_gl
    src/main.cpp
    src/core/GeometryCache.cpp
    src/core/BVH.cpp
    src/gi/BounceTreeSolver.cpp
    src/gi/ComparisonSolvers.cpp
    src/render/GLRenderer.cpp
)

target_include_directories(bounce_tree_gl PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(bounce_tree_gl PRIVATE
    OpenGL::GL
    glfw
    glad::glad
    glm::glm
    imgui_gl
)

if(MSVC)
    target_compile_options(bounce_tree_gl PRIVATE /O2 /W3 /MP /EHsc)
else()
    target_compile_options(bounce_tree_gl PRIVATE -O3 -Wall -Wextra)
endif()
