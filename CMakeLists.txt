
cmake_minimum_required(VERSION 3.22)

project(vulkan-starter-app LANGUAGES C CXX)

include(FetchContent)

add_executable(${PROJECT_NAME}
    source/main.cpp
    source/graphics_internal.cpp
    source/application.cpp
    source/gpu_upload.cpp
)

option(CGI_LAB2_LIGHTING_ONLY "Show the original cube with lighting and a solid material" OFF)
option(CGI_LOCAL_LIGHTS "Enable additional point lights and spotlights" OFF)
option(CGI_LAB3_EXTRAS "Enable multiple textures and triplanar sampling" OFF)
option(CGI_LAB4_SHADOWS "Enable the floor and dynamic-rendering shadow pass" ON)
if(CGI_LAB2_LIGHTING_ONLY)
    set(LAB2_LIGHTING_ONLY 1)
    set(LAB3_EXTRAS 0)
    set(CGI_LAB4_SHADOWS OFF)
    set(SCENE_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders/lighting")
elseif(CGI_LAB3_EXTRAS)
    set(LAB2_LIGHTING_ONLY 0)
    set(LAB3_EXTRAS 1)
    set(SCENE_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders/expanded")
else()
    set(LAB2_LIGHTING_ONLY 0)
    set(LAB3_EXTRAS 0)
    set(SCENE_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders/base")
endif()
if(CGI_LAB4_SHADOWS)
    set(LAB4_SHADOWS 1)
    set(SCENE_SHADER_DIR "${SCENE_SHADER_DIR}/shadows")
    target_sources(${PROJECT_NAME} PRIVATE source/shadow_map.cpp)
else()
    set(LAB4_SHADOWS 0)
endif()
if(CGI_LOCAL_LIGHTS)
    set(LOCAL_LIGHTS 1)
    set(SCENE_SHADER_DIR "${SCENE_SHADER_DIR}/local-lights")
else()
    set(LOCAL_LIGHTS 0)
endif()
target_compile_definitions(${PROJECT_NAME} PRIVATE
    CGI_LAB2_LIGHTING_ONLY=${LAB2_LIGHTING_ONLY}
    CGI_LOCAL_LIGHTS=${LOCAL_LIGHTS}
    CGI_LAB3_EXTRAS=${LAB3_EXTRAS}
    CGI_LAB4_SHADOWS=${LAB4_SHADOWS}
)

set_target_properties(${PROJECT_NAME} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
)

if(APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_options(${PROJECT_NAME} PRIVATE
        -Wall
        -Wextra
        -Wno-missing-field-initializers
    )
elseif(WIN32)
    if(MSVC)
        target_compile_options(${PROJECT_NAME} PRIVATE
            /W4
            /wd4201
        )
        target_link_options(${PROJECT_NAME} PRIVATE
            /SUBSYSTEM:WINDOWS
            /ENTRY:mainCRTStartup
        )
    else()
        target_compile_options(${PROJECT_NAME} PRIVATE
            -Wall
            -Wextra
            -Wno-missing-field-initializers
        )
        target_link_options(${PROJECT_NAME} PRIVATE -mwindows)
    endif()

    target_compile_definitions(${PROJECT_NAME} PRIVATE _USE_MATH_DEFINES)
else()
    message(FATAL_ERROR "Platform ${CMAKE_SYSTEM_NAME} is not supported")
endif()

FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.5.1
)

FetchContent_Declare(
    vk-bootstrap
    GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
    GIT_TAG v1.4.321
)

FetchContent_Declare(
    VulkanMemoryAllocator
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG v3.4.0
)

FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.92.9
)

find_package(Vulkan REQUIRED)
if(NOT CGI_LAB2_LIGHTING_ONLY)
    find_package(PNG 1.6 REQUIRED)
    target_link_libraries(${PROJECT_NAME} PRIVATE PNG::PNG)
endif()

set(GLFW_LIBRARY_TYPE STATIC)
set(GLFW_BUILD_EXAMPLES OFF)
set(GLFW_BUILD_TESTS OFF)
set(GLFW_BUILD_DOCS OFF)

FetchContent_MakeAvailable(
    glfw
    vk-bootstrap
    VulkanMemoryAllocator
    imgui
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    glfw
    Vulkan::Vulkan
    vk-bootstrap::vk-bootstrap
    GPUOpen::VulkanMemoryAllocator
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)

target_sources(${PROJECT_NAME} PRIVATE
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
)

find_program(
    GLSLC_EXECUTABLE
    NAMES glslc
    HINTS "$ENV{VULKAN_SDK}/bin" "${Vulkan_INCLUDE_DIR}/../bin"
)

if(GLSLC_EXECUTABLE)
    set(_SHADER_BINARIES)

    macro(compile_shader SHADER_FILE)
        set(SHADER_SOURCE
            "${CMAKE_SOURCE_DIR}/shaders/${SHADER_FILE}"
        )
        set(SHADER_BINARY "${SHADER_FILE}.spv")
        set(SHADER_BINARY_PATH
            "${SCENE_SHADER_DIR}/${SHADER_BINARY}"
        )

        add_custom_command(
            OUTPUT "${SHADER_BINARY_PATH}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory
                    "${SCENE_SHADER_DIR}"
            COMMAND "${GLSLC_EXECUTABLE}"
                    "-DCGI_LAB2_LIGHTING_ONLY=${LAB2_LIGHTING_ONLY}"
                    "-DCGI_LOCAL_LIGHTS=${LOCAL_LIGHTS}"
                    "-DCGI_LAB3_EXTRAS=${LAB3_EXTRAS}"
                    "-DCGI_LAB4_SHADOWS=${LAB4_SHADOWS}"
                    "${SHADER_SOURCE}"
                    -o "${SHADER_BINARY_PATH}"
            DEPENDS "${SHADER_SOURCE}" "${CMAKE_SOURCE_DIR}/shaders/lighting_uniforms.glsl"
            COMMENT "Compiling ${SHADER_FILE} shader"
            VERBATIM
        )

        list(APPEND _SHADER_BINARIES "${SHADER_BINARY_PATH}")
    endmacro()

    compile_shader(cube.vert)
    compile_shader(cube.frag)
    if(CGI_LAB4_SHADOWS)
        compile_shader(shadow.vert)
    endif()

    if(_SHADER_BINARIES)
        add_custom_target(shaders DEPENDS ${_SHADER_BINARIES})
        add_dependencies(${PROJECT_NAME} shaders)
    endif()
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        CUBE_SHADER_DIR="${SCENE_SHADER_DIR}"
    )
else()
    message(FATAL_ERROR "glslc is required to compile the cube shaders")
endif()
