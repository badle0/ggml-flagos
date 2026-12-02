# Loader negative matrix: five C11 fake plugins (each built with -std=c11 -Wall -Wextra -Wpedantic -Werror,
# also verifying C11 purity of core/flagos-iluvatar-plugin.h), plus a host mock AOT bundle in the build tree
# when FLAGOS_ILUVATAR_HOST_TEST_DEVICE=ON so default deck-layout manifest discovery works on Mac CI.

set(FLAGOS_ILUVATAR_TEST_PLUGIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/iluvatar-test-plugins")

if (APPLE)
    set(FLAGOS_ILUVATAR_TEST_PLUGIN_SUFFIX ".dylib")
else()
    set(FLAGOS_ILUVATAR_TEST_PLUGIN_SUFFIX ".so")
endif()

foreach (name bad-version short-struct null-member no-device no-entry)
    add_library(flagos-iluvatar-test-plugin-${name} MODULE EXCLUDE_FROM_ALL
                "${CMAKE_CURRENT_LIST_DIR}/tests/plugins/${name}.c")
    set_target_properties(flagos-iluvatar-test-plugin-${name} PROPERTIES
        PREFIX ""
        OUTPUT_NAME "${name}"
        SUFFIX "${FLAGOS_ILUVATAR_TEST_PLUGIN_SUFFIX}"
        LIBRARY_OUTPUT_DIRECTORY "${FLAGOS_ILUVATAR_TEST_PLUGIN_DIR}")
    target_include_directories(flagos-iluvatar-test-plugin-${name} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/core")
    target_compile_options(flagos-iluvatar-test-plugin-${name} PRIVATE -std=c11 -Wall -Wextra -Wpedantic -Wno-unused-function -Werror)
    add_dependencies(flagos-check-iluvatar flagos-iluvatar-test-plugin-${name})
endforeach()

target_compile_definitions(flagos-check-iluvatar PRIVATE
    FLAGOS_ILUVATAR_TEST_PLUGIN_DIR="${FLAGOS_ILUVATAR_TEST_PLUGIN_DIR}"
    FLAGOS_ILUVATAR_TEST_PLUGIN_SUFFIX="${FLAGOS_ILUVATAR_TEST_PLUGIN_SUFFIX}")

# In host test mode (no CoreX SDK), place a valid placeholder AOT bundle in the deck sibling layout
# (<bin>/share/ggml/flagos/iluvatar/ivcore11/manifest.json + cubin) so both flagos-check-iluvatar
# and stock llama-bench / test-backend-ops discover it automatically without setting GGML_FLAGOS_KERNEL_DIR.
if (NOT FLAGOS_ILUVATAR_USE_COREX AND FLAGOS_ILUVATAR_HOST_TEST_DEVICE)
    set(FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/share/ggml/flagos/iluvatar/ivcore11")
    file(MAKE_DIRECTORY "${FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR}")
    set(FLAGOS_ILUVATAR_MOCK_CUBIN "${FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR}/add_f32_contig_bs256.cubin")
    file(WRITE "${FLAGOS_ILUVATAR_MOCK_CUBIN}" "FLAGOS-ILUVATAR-MOCK-CUBIN-IVCORE11\n")
    file(SHA256 "${FLAGOS_ILUVATAR_MOCK_CUBIN}" FLAGOS_ILUVATAR_MOCK_SHA256)
    file(WRITE "${FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR}/manifest.json"
"{
  \"schema_version\": 1,
  \"target\": {
    \"backend\": \"corex\",
    \"arch\": \"ivcore11\",
    \"cc_major\": 7,
    \"cc_minor\": 1,
    \"warp_size\": 64
  },
  \"compiler\": {
    \"name\": \"flagtree\",
    \"version\": \"host-mock\"
  },
  \"kernels\": [
    {
      \"id\": \"add_f32_contig_bs256\",
      \"op\": \"ADD\",
      \"artifact\": \"add_f32_contig_bs256.cubin\",
      \"format\": \"cubin\",
      \"sha256\": \"${FLAGOS_ILUVATAR_MOCK_SHA256}\",
      \"symbol\": \"flagos_add_f32_kernel\",
      \"contract\": {
        \"dtype_dst\": \"f32\",
        \"dtype_src\": [\"f32\", \"f32\"],
        \"contiguous\": true,
        \"same_shape\": true,
        \"max_ne\": 2147483647
      },
      \"launch\": {
        \"block_x\": 256,
        \"block_y\": 1,
        \"block_z\": 1,
        \"num_warps\": 4,
        \"num_ctas\": 1,
        \"block_elems\": 256,
        \"shared_mem_bytes\": 0,
        \"global_scratch_bytes\": 0,
        \"global_scratch_align\": 1,
        \"profile_scratch_bytes\": 0,
        \"profile_scratch_align\": 1
      },
      \"args\": [
        { \"role\": \"src0\",            \"kind\": \"ptr\", \"bytes\": 8 },
        { \"role\": \"src1\",            \"kind\": \"ptr\", \"bytes\": 8 },
        { \"role\": \"dst\",             \"kind\": \"ptr\", \"bytes\": 8 },
        { \"role\": \"nelements\",       \"kind\": \"i32\", \"bytes\": 4 },
        { \"role\": \"global_scratch\",  \"kind\": \"ptr\", \"bytes\": 8 },
        { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }
      ]
    }
  ]
}
")
endif()
