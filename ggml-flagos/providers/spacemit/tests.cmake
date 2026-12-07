# Loader negative matrix: six fake plugins, each a complete table with one fault,
# built as small shared modules that flagos-check-spacemit dlopens through the loader. Their C11 build with
# -Wall -Wextra -Werror is also the C check of core/flagos-spacemit-plugin.h.
# Included from ggml-flagos/CMakeLists.txt inside the flagos-check-spacemit block.

set(FLAGOS_SPACEMIT_TEST_PLUGIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/spacemit-test-plugins")

if (APPLE)
    set(FLAGOS_SPACEMIT_TEST_PLUGIN_SUFFIX ".dylib")
else()
    set(FLAGOS_SPACEMIT_TEST_PLUGIN_SUFFIX ".so")
endif()

foreach (name bad-version short-struct null-member missing-kernel no-device no-entry)
    add_library(flagos-spacemit-test-plugin-${name} MODULE EXCLUDE_FROM_ALL
                "${CMAKE_CURRENT_LIST_DIR}/tests/plugins/${name}.c")
    set_target_properties(flagos-spacemit-test-plugin-${name} PROPERTIES
        PREFIX ""
        OUTPUT_NAME "${name}"
        SUFFIX "${FLAGOS_SPACEMIT_TEST_PLUGIN_SUFFIX}"
        LIBRARY_OUTPUT_DIRECTORY "${FLAGOS_SPACEMIT_TEST_PLUGIN_DIR}")
    target_include_directories(flagos-spacemit-test-plugin-${name} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core")
    target_compile_options(flagos-spacemit-test-plugin-${name} PRIVATE -std=c11 -Wall -Wextra -Werror)
    # On macOS, AppleClang ASan's __mod_term_func does not unpoison global redzones when dyld unloads and
    # remaps sequential dlopen/dlclose fake modules at the same VA. Keep ASan on the loader and real plugins.
    if (APPLE AND GGML_SANITIZE_ADDRESS)
        target_compile_options(flagos-spacemit-test-plugin-${name} PRIVATE -fno-sanitize=address)
    endif()
    add_dependencies(flagos-check-spacemit flagos-spacemit-test-plugin-${name})
endforeach()

# Host mock AOT kernel module (exports the 6 spine-triton In-Launch C ABI symbols for host tests).
add_library(flagos-spacemit-test-plugin-mock-aot-kernels MODULE EXCLUDE_FROM_ALL
            "${CMAKE_CURRENT_LIST_DIR}/tests/plugins/mock-aot-kernels.c")
set_target_properties(flagos-spacemit-test-plugin-mock-aot-kernels PROPERTIES
    PREFIX ""
    OUTPUT_NAME "mock-aot-kernels"
    SUFFIX "${FLAGOS_SPACEMIT_TEST_PLUGIN_SUFFIX}"
    LIBRARY_OUTPUT_DIRECTORY "${FLAGOS_SPACEMIT_TEST_PLUGIN_DIR}")
target_compile_options(flagos-spacemit-test-plugin-mock-aot-kernels PRIVATE -std=c11 -Wall -Wextra -Werror)
if (UNIX AND NOT APPLE)
    target_link_libraries(flagos-spacemit-test-plugin-mock-aot-kernels PRIVATE m)
endif()
if (APPLE AND GGML_SANITIZE_ADDRESS)
    target_compile_options(flagos-spacemit-test-plugin-mock-aot-kernels PRIVATE -fno-sanitize=address)
endif()
add_dependencies(flagos-check-spacemit flagos-spacemit-test-plugin-mock-aot-kernels)

target_compile_definitions(flagos-check-spacemit PRIVATE
    FLAGOS_SPACEMIT_TEST_PLUGIN_DIR="${FLAGOS_SPACEMIT_TEST_PLUGIN_DIR}"
    FLAGOS_SPACEMIT_TEST_PLUGIN_SUFFIX="${FLAGOS_SPACEMIT_TEST_PLUGIN_SUFFIX}")

# check_spacemit.cpp intentionally exercises deprecated ggml_gated_delta_net(..., K) for K > 1 snapshot slots.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/tests/check_spacemit.cpp" PROPERTIES
        COMPILE_OPTIONS "-Wno-deprecated-declarations")
endif()
