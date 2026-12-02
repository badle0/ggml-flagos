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
# (<bin>/share/ggml/flagos/iluvatar/ivcore11/manifest.json + cubins) so both flagos-check-iluvatar
# and stock llama-bench / test-backend-ops discover it automatically without setting GGML_FLAGOS_KERNEL_DIR.
if (NOT FLAGOS_ILUVATAR_USE_COREX AND FLAGOS_ILUVATAR_HOST_TEST_DEVICE)
    set(FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/share/ggml/flagos/iluvatar/ivcore11")
    file(MAKE_DIRECTORY "${FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR}")

    set(_mock_entries "")
    macro(flagos_iluvatar_add_mock_kernel KID OP SYM GRID_MODE BLOCK_ELEMS CONTRACT_JSON ARGS_JSON)
        set(_cubin "${FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR}/${KID}.cubin")
        file(WRITE "${_cubin}" "FLAGOS-ILUVATAR-MOCK-CUBIN-IVCORE11:${KID}\n")
        file(SHA256 "${_cubin}" _sha)
        if (NOT _mock_entries STREQUAL "")
            string(APPEND _mock_entries ",\n")
        endif()
        string(APPEND _mock_entries
"    {
      \"id\": \"${KID}\",
      \"op\": \"${OP}\",
      \"artifact\": \"${KID}.cubin\",
      \"format\": \"cubin\",
      \"sha256\": \"${_sha}\",
      \"symbol\": \"${SYM}\",
      \"contract\": { ${CONTRACT_JSON} },
      \"launch\": {
        \"grid_mode\": \"${GRID_MODE}\",
        \"block_x\": 256, \"block_y\": 1, \"block_z\": 1,
        \"num_warps\": 4, \"num_ctas\": 1, \"block_elems\": ${BLOCK_ELEMS},
        \"shared_mem_bytes\": 0,
        \"global_scratch_bytes\": 0, \"global_scratch_align\": 1,
        \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1
      },
      \"args\": [ ${ARGS_JSON} ]
    }")
    endmacro()

    set(_args_binary_contig
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_binary_bcast
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_rms_norm
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_swiglu_split
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_swiglu_single
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"op_param_i32_1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_scale
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"op_param_f32_1\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_fill
        "{ \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_cpy
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")

    flagos_iluvatar_add_mock_kernel("add_f32_contig_bs256" "ADD" "flagos_add_f32_kernel" "flat_1d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647, \"variant\": \"contig\""
        "${_args_binary_contig}")
    flagos_iluvatar_add_mock_kernel("add_f32_bcast_bs256" "ADD" "flagos_add_f32_bcast_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"bcast\""
        "${_args_binary_bcast}")
    flagos_iluvatar_add_mock_kernel("mul_f32_contig_bs256" "MUL" "flagos_mul_f32_kernel" "flat_1d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647, \"variant\": \"contig\""
        "${_args_binary_contig}")
    flagos_iluvatar_add_mock_kernel("mul_f32_bcast_bs256" "MUL" "flagos_mul_f32_bcast_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"bcast\""
        "${_args_binary_bcast}")
    flagos_iluvatar_add_mock_kernel("rms_norm_f32_row" "RMS_NORM" "flagos_rms_norm_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647"
        "${_args_rms_norm}")
    flagos_iluvatar_add_mock_kernel("swiglu_f32_split_bs256" "GLU" "flagos_swiglu_f32_split_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"glu_op\": \"SWIGLU\", \"variant\": \"split\""
        "${_args_swiglu_split}")
    flagos_iluvatar_add_mock_kernel("swiglu_f32_single_bs256" "GLU" "flagos_swiglu_f32_single_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"glu_op\": \"SWIGLU\", \"variant\": \"single\""
        "${_args_swiglu_single}")
    flagos_iluvatar_add_mock_kernel("scale_f32_row_bs256" "SCALE" "flagos_scale_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"require_zero_bias\": false"
        "${_args_scale}")
    flagos_iluvatar_add_mock_kernel("fill_f32_row_bs256" "FILL" "flagos_fill_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647"
        "${_args_fill}")
    flagos_iluvatar_add_mock_kernel("cpy_f32_to_f32_bs256" "CPY" "flagos_cpy_f32_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_cpy}")
    flagos_iluvatar_add_mock_kernel("cpy_f16_to_f16_bs256" "CPY" "flagos_cpy_f16_to_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_cpy}")
    flagos_iluvatar_add_mock_kernel("cpy_f32_to_f16_bs256" "CPY" "flagos_cpy_f32_to_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_cpy}")
    flagos_iluvatar_add_mock_kernel("cpy_f16_to_f32_bs256" "CPY" "flagos_cpy_f16_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_cpy}")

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
${_mock_entries}
  ]
}
")
endif()
