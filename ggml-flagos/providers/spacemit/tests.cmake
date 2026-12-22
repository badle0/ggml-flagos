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

target_compile_definitions(flagos-check-spacemit PRIVATE
    FLAGOS_SPACEMIT_TEST_PLUGIN_DIR="${FLAGOS_SPACEMIT_TEST_PLUGIN_DIR}"
    FLAGOS_SPACEMIT_TEST_PLUGIN_SUFFIX="${FLAGOS_SPACEMIT_TEST_PLUGIN_SUFFIX}")

# check_spacemit.cpp intentionally exercises deprecated ggml_gated_delta_net(..., K) for K > 1 snapshot slots.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/tests/check_spacemit.cpp" PROPERTIES
        COMPILE_OPTIONS "-Wno-deprecated-declarations")
endif()

# Unit tests for SpacemiT executor collective termination (threaded/serial host executor).
add_executable(flagos-check-spacemit-exec-host EXCLUDE_FROM_ALL
    "${CMAKE_CURRENT_LIST_DIR}/tests/check_spacemit_exec.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/plugin/flagos-spacemit-exec.cpp")
target_include_directories(flagos-check-spacemit-exec-host PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/plugin"
    "${GGML_SRC_DIR}")
target_link_libraries(flagos-check-spacemit-exec-host PRIVATE ggml-base Threads::Threads)
list(APPEND FLAGOS_CHECK_TARGETS flagos-check-spacemit-exec-host)
add_test(NAME flagos-check-spacemit-exec-host COMMAND flagos-check-spacemit-exec-host)
set_tests_properties(flagos-check-spacemit-exec-host PROPERTIES LABELS "flagos" TIMEOUT 30)

# Unit tests for SpacemiT spert executor collective termination and TCM refresh using a test-only mock spert.hpp.
add_executable(flagos-check-spacemit-exec-spert EXCLUDE_FROM_ALL
    "${CMAKE_CURRENT_LIST_DIR}/tests/check_spacemit_exec.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/plugin/flagos-spacemit-exec.cpp")
target_include_directories(flagos-check-spacemit-exec-spert PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/tests/mock_spert"
    "${CMAKE_CURRENT_LIST_DIR}/plugin"
    "${GGML_SRC_DIR}")
target_compile_definitions(flagos-check-spacemit-exec-spert PRIVATE
    GGML_FLAGOS_SPACEMIT_SPERT
    FLAGOS_SPACEMIT_TEST_MOCK_SPERT)
target_link_libraries(flagos-check-spacemit-exec-spert PRIVATE ggml-base Threads::Threads)
list(APPEND FLAGOS_CHECK_TARGETS flagos-check-spacemit-exec-spert)
add_test(NAME flagos-check-spacemit-exec-spert COMMAND flagos-check-spacemit-exec-spert)
set_tests_properties(flagos-check-spacemit-exec-spert PROPERTIES LABELS "flagos" TIMEOUT 30)
