# The Iluvatar BI-V150 plugin (libflagos-provider-iluvatar.{so,dylib}), a standalone shared library
# loaded via dlopen by providers/iluvatar/core/flagos-iluvatar-loader.cpp.
# On CoreX hosts it links libcuda.so and libcublas.so from FLAGOS_ILUVATAR_COREX_DIR (no libcudart.so).
# On non-CoreX hosts it builds the unmodified flagos-iluvatar-plugin.cpp against the test-only
# mock CoreX Driver API under tests/mock_corex/ (0 devices unless FLAGOS_ILUVATAR_HOST_TEST_DEVICE=ON).

set(FLAGOS_ILUVATAR_COREX_DIR "/usr/local/corex" CACHE PATH "Iluvatar CoreX SDK directory (with include/cuda.h and lib64/libcuda.so)")
option(FLAGOS_ILUVATAR_HOST_TEST_DEVICE "FlagOS Iluvatar: expose a PROT_NONE mock BI-V150 driver on non-CoreX hosts (tests only)" OFF)

find_library(FLAGOS_ILUVATAR_CUDA_LIB NAMES cuda PATHS "${FLAGOS_ILUVATAR_COREX_DIR}/lib64" "${FLAGOS_ILUVATAR_COREX_DIR}/lib" NO_DEFAULT_PATH)
find_library(FLAGOS_ILUVATAR_CUBLAS_LIB NAMES cublas PATHS "${FLAGOS_ILUVATAR_COREX_DIR}/lib64" "${FLAGOS_ILUVATAR_COREX_DIR}/lib" NO_DEFAULT_PATH)

set(FLAGOS_ILUVATAR_PLUGIN_SOURCES
    "${FLAGOS_ILUVATAR_DIR}/plugin/flagos-iluvatar-plugin.cpp")

if (FLAGOS_ILUVATAR_CUDA_LIB AND FLAGOS_ILUVATAR_CUBLAS_LIB AND
    EXISTS "${FLAGOS_ILUVATAR_COREX_DIR}/include/cuda.h" AND
    EXISTS "${FLAGOS_ILUVATAR_COREX_DIR}/include/cublas_v2.h")
    set(FLAGOS_ILUVATAR_USE_COREX ON)
else()
    set(FLAGOS_ILUVATAR_USE_COREX OFF)
    list(APPEND FLAGOS_ILUVATAR_PLUGIN_SOURCES
        "${FLAGOS_ILUVATAR_DIR}/tests/mock_corex/mock_corex_driver.cpp")
endif()

add_library(flagos-provider-iluvatar SHARED ${FLAGOS_ILUVATAR_PLUGIN_SOURCES})

if (FLAGOS_ILUVATAR_USE_COREX)
    target_include_directories(flagos-provider-iluvatar PRIVATE "${FLAGOS_ILUVATAR_COREX_DIR}/include")
    target_link_libraries(flagos-provider-iluvatar PRIVATE "${FLAGOS_ILUVATAR_CUDA_LIB}" "${FLAGOS_ILUVATAR_CUBLAS_LIB}")
    message(STATUS "FlagOS: enabling Iluvatar BI-V150 provider plugin linked against CoreX (${FLAGOS_ILUVATAR_CUDA_LIB}, ${FLAGOS_ILUVATAR_CUBLAS_LIB})")
else()
    target_include_directories(flagos-provider-iluvatar PRIVATE "${FLAGOS_ILUVATAR_DIR}/tests/mock_corex")
    if (FLAGOS_ILUVATAR_HOST_TEST_DEVICE)
        target_compile_definitions(flagos-provider-iluvatar PRIVATE FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT=1)
        message(STATUS "FlagOS: enabling Iluvatar provider plugin with below-plugin PROT_NONE mock CoreX driver (host test device)")
    else()
        target_compile_definitions(flagos-provider-iluvatar PRIVATE FLAGOS_ILUVATAR_MOCK_DEVICE_COUNT=0)
        message(STATUS "FlagOS: enabling Iluvatar provider plugin without CoreX SDK (0 devices)")
    endif()
endif()

if (APPLE)
    set(FLAGOS_ILUVATAR_PLUGIN_INSTALL_RPATH "@loader_path")
else()
    set(FLAGOS_ILUVATAR_PLUGIN_INSTALL_RPATH "$ORIGIN")
endif()

set_target_properties(flagos-provider-iluvatar PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
    INSTALL_RPATH "${FLAGOS_ILUVATAR_PLUGIN_INSTALL_RPATH}"
    INSTALL_RPATH_USE_LINK_PATH ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

# nothing links the plugin, and --target llama-bench / test-backend-ops must still build it
add_dependencies(ggml-flagos flagos-provider-iluvatar)

if (GGML_BACKEND_DL)
    if (GGML_BACKEND_DIR)
        install(TARGETS flagos-provider-iluvatar LIBRARY DESTINATION ${GGML_BACKEND_DIR})
    else()
        install(TARGETS flagos-provider-iluvatar LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
else()
    install(TARGETS flagos-provider-iluvatar LIBRARY)
endif()
