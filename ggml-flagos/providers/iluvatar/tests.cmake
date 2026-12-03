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

    # Stage 2b mock entries: GET_ROWS, SET_ROWS, ROPE, SOFT_MAX
    set(_args_get_rows_elem
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_get_rows_q
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_nb1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_nb2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_nb3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_set_rows
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_rope
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"has_src2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"rope_n_dims\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"rope_mode\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"rope_sec0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"rope_sec1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"rope_sec2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"rope_sec3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"rope_freq_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"rope_ext_factor\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"rope_mscale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"rope_corr_dim0\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"rope_inv_corr_span\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"rope_log_freq_base\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_soft_max
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"has_src1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"has_src2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"op_param_f32_1\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"softmax_n_head_log2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"softmax_m0_exp\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"softmax_m1_exp\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")

    flagos_iluvatar_add_mock_kernel("get_rows_f32_bs256" "GET_ROWS" "flagos_get_rows_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_get_rows_elem}")
    flagos_iluvatar_add_mock_kernel("get_rows_f16_bs256" "GET_ROWS" "flagos_get_rows_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f16\", \"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_get_rows_elem}")
    flagos_iluvatar_add_mock_kernel("get_rows_bf16_bs256" "GET_ROWS" "flagos_get_rows_bf16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"bf16\", \"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_get_rows_elem}")
    flagos_iluvatar_add_mock_kernel("get_rows_q8_0_bs256" "GET_ROWS" "flagos_get_rows_q8_0_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q8_0\", \"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_get_rows_q}")
    flagos_iluvatar_add_mock_kernel("get_rows_q4_0_bs256" "GET_ROWS" "flagos_get_rows_q4_0_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_0\", \"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_get_rows_q}")
    flagos_iluvatar_add_mock_kernel("get_rows_q4_1_bs256" "GET_ROWS" "flagos_get_rows_q4_1_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_1\", \"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_get_rows_q}")
    flagos_iluvatar_add_mock_kernel("get_rows_q4_k_bs256" "GET_ROWS" "flagos_get_rows_q4_k_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_k\", \"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_get_rows_q}")
    flagos_iluvatar_add_mock_kernel("get_rows_q5_k_bs256" "GET_ROWS" "flagos_get_rows_q5_k_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q5_k\", \"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_get_rows_q}")
    flagos_iluvatar_add_mock_kernel("get_rows_q6_k_bs256" "GET_ROWS" "flagos_get_rows_q6_k_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q6_k\", \"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_get_rows_q}")

    foreach (_sdt f32 f16)
        foreach (_ddt f32 f16)
            foreach (_idt i64 i32)
                flagos_iluvatar_add_mock_kernel("set_rows_${_sdt}_to_${_ddt}_${_idt}_bs256" "SET_ROWS"
                    "flagos_set_rows_${_sdt}_to_${_ddt}_${_idt}_kernel" "rows_2d" 256
                    "\"dtype_dst\": \"${_ddt}\", \"dtype_src\": [\"${_sdt}\", \"${_idt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
                    "${_args_set_rows}")
            endforeach()
        endforeach()
    endforeach()

    flagos_iluvatar_add_mock_kernel("rope_f32_row_bs256" "ROPE" "flagos_rope_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"i32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647"
        "${_args_rope}")
    flagos_iluvatar_add_mock_kernel("rope_f16_row_bs256" "ROPE" "flagos_rope_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"f16\", \"i32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647"
        "${_args_rope}")

    flagos_iluvatar_add_mock_kernel("soft_max_f32_mask_f32_row" "SOFT_MAX" "flagos_soft_max_f32_mask_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647"
        "${_args_soft_max}")
    flagos_iluvatar_add_mock_kernel("soft_max_f32_mask_f16_row" "SOFT_MAX" "flagos_soft_max_f32_mask_f16_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f16\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647"
        "${_args_soft_max}")

    # Stage 2c mock entries: MUL_MAT weight dequant/cast tiles & fused decode GEMV
    set(_args_deq_elem
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_deq_q
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_nb1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_gemv_elem
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_gemv_q
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_nb1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")

    flagos_iluvatar_add_mock_kernel("dequant_f16_to_f32_bs256" "MUL_MAT" "flagos_dequant_f16_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_elem}")
    flagos_iluvatar_add_mock_kernel("dequant_bf16_to_f32_bs256" "MUL_MAT" "flagos_dequant_bf16_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"bf16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_elem}")
    flagos_iluvatar_add_mock_kernel("dequant_q8_0_to_f16_bs256" "MUL_MAT" "flagos_dequant_q8_0_to_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"q8_0\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q8_0_to_f32_bs256" "MUL_MAT" "flagos_dequant_q8_0_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q8_0\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q4_0_to_f16_bs256" "MUL_MAT" "flagos_dequant_q4_0_to_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"q4_0\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q4_0_to_f32_bs256" "MUL_MAT" "flagos_dequant_q4_0_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_0\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q4_1_to_f16_bs256" "MUL_MAT" "flagos_dequant_q4_1_to_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"q4_1\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q4_1_to_f32_bs256" "MUL_MAT" "flagos_dequant_q4_1_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_1\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q4_k_to_f16_bs256" "MUL_MAT" "flagos_dequant_q4_k_to_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"q4_k\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q4_k_to_f32_bs256" "MUL_MAT" "flagos_dequant_q4_k_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_k\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q5_k_to_f16_bs256" "MUL_MAT" "flagos_dequant_q5_k_to_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"q5_k\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q5_k_to_f32_bs256" "MUL_MAT" "flagos_dequant_q5_k_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q5_k\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q6_k_to_f16_bs256" "MUL_MAT" "flagos_dequant_q6_k_to_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"q6_k\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("dequant_q6_k_to_f32_bs256" "MUL_MAT" "flagos_dequant_q6_k_to_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q6_k\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_deq_q}")
    flagos_iluvatar_add_mock_kernel("gemv_f16_f32_row" "MUL_MAT" "flagos_gemv_f16_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f16\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_gemv_elem}")
    flagos_iluvatar_add_mock_kernel("gemv_bf16_f32_row" "MUL_MAT" "flagos_gemv_bf16_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"bf16\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_gemv_elem}")
    flagos_iluvatar_add_mock_kernel("gemv_q8_0_f32_row" "MUL_MAT" "flagos_gemv_q8_0_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q8_0\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_gemv_q}")
    flagos_iluvatar_add_mock_kernel("gemv_q4_0_f32_row" "MUL_MAT" "flagos_gemv_q4_0_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_0\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_gemv_q}")
    flagos_iluvatar_add_mock_kernel("gemv_q4_1_f32_row" "MUL_MAT" "flagos_gemv_q4_1_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_1\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_gemv_q}")
    flagos_iluvatar_add_mock_kernel("gemv_q4_k_f32_row" "MUL_MAT" "flagos_gemv_q4_k_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_k\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_gemv_q}")
    flagos_iluvatar_add_mock_kernel("gemv_q5_k_f32_row" "MUL_MAT" "flagos_gemv_q5_k_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q5_k\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_gemv_q}")
    flagos_iluvatar_add_mock_kernel("gemv_q6_k_f32_row" "MUL_MAT" "flagos_gemv_q6_k_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q6_k\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_gemv_q}")

    # Stage 2d mock entries: FLASH_ATTN_EXT (head_dim=64, 128)
    set(_args_flash_attn
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src4\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_n_kv\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_rk2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_rk3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_rv2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_rv3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_mask_ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_mask_ne3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"has_src3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"has_src4\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_eff_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"fa_max_bias\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"fa_logit_softcap\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"fa_n_head_log2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_m0_exp\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"fa_m1_exp\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")

    flagos_iluvatar_add_mock_kernel("flash_attn_f32_f16_d64" "FLASH_ATTN_EXT" "flagos_flash_attn_ext_d64_kernel" "flash_attn_3d" 32
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f16\", \"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": 64"
        "${_args_flash_attn}")
    flagos_iluvatar_add_mock_kernel("flash_attn_f32_f16_d128" "FLASH_ATTN_EXT" "flagos_flash_attn_ext_d128_kernel" "flash_attn_3d" 32
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f16\", \"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": 128"
        "${_args_flash_attn}")
    flagos_iluvatar_add_mock_kernel("flash_attn_f32_f16_d256" "FLASH_ATTN_EXT" "flagos_flash_attn_ext_d256_kernel" "flash_attn_3d" 16
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f16\", \"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": 256"
        "${_args_flash_attn}")

    # Stage 3b mock entries: UNARY (SILU, SIGMOID, SOFTPLUS) & CONCAT (F32, F16)
    set(_args_unary
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_concat
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_ne3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"op_param_i32_0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")

    flagos_iluvatar_add_mock_kernel("unary_silu_f32_bs256" "UNARY" "flagos_unary_silu_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"unary_op\": \"SILU\""
        "${_args_unary}")
    flagos_iluvatar_add_mock_kernel("unary_sigmoid_f32_bs256" "UNARY" "flagos_unary_sigmoid_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"unary_op\": \"SIGMOID\""
        "${_args_unary}")
    flagos_iluvatar_add_mock_kernel("unary_softplus_f32_bs256" "UNARY" "flagos_unary_softplus_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"unary_op\": \"SOFTPLUS\""
        "${_args_unary}")
    flagos_iluvatar_add_mock_kernel("concat_f32_bs256" "CONCAT" "flagos_concat_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_concat}")
    flagos_iluvatar_add_mock_kernel("concat_f16_bs256" "CONCAT" "flagos_concat_f16_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"f16\", \"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_concat}")

    # Stage 3c mock entries: SSM_CONV & GATED_DELTA_NET (incl. rs_replay)
    set(_args_ssm_conv
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_gdn
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src4\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src5\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src6\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src7\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src8\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src9\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2_ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src2_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src2_ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src2_ne3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_rq3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_rk3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src4_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src4_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src4_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src5_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src6_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src6_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src6_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src7_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src7_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src7_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src8_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src8_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src8_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"has_src6\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_kda\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_k_snaps\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_n_pend\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_keep\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")

    flagos_iluvatar_add_mock_kernel("ssm_conv_f32_bs256" "SSM_CONV" "flagos_ssm_conv_f32_kernel" "rows_2d" 256
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_ssm_conv}")
    flagos_iluvatar_add_mock_kernel("l2_norm_f32_row" "L2_NORM" "flagos_l2_norm_f32_kernel" "rows_1d" 1024
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647"
        "${_args_rms_norm}")
    flagos_iluvatar_add_mock_kernel("gated_delta_net_f32_s128" "GATED_DELTA_NET" "flagos_gated_delta_net_f32_kernel" "gdn_3d" 16
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\", \"f32\", \"f32\", \"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
        "${_args_gdn}")

    # Stage 3d mock entries: Wave64 multi-row GEMV (ROWS_PER_CTA=4) & 2-pass Split-KV FlashDecoding
    set(_args_gemv_mr4_elem
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_gemv_mr4_q
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_nb1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_fa_splitkv
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ws_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_ne3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_n_kv\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_n_splits\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_rk2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_rk3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_rv2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_rv3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_mask_ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_mask_ne3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"has_src3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_eff_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"fa_max_bias\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"fa_logit_softcap\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"fa_n_head_log2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_m0_exp\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"fa_m1_exp\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")
    set(_args_fa_combine
        "{ \"role\": \"ws_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src4\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_ne1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_ne2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_ne3\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"fa_n_splits\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"has_src4\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")

    foreach (_gdt f16 bf16)
        flagos_iluvatar_add_mock_kernel("gemv_${_gdt}_f32_mr4" "MUL_MAT" "flagos_gemv_${_gdt}_f32_mr4_kernel" "rows_1d" 256
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_gdt}\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"gemv_${_gdt}_f32_mr4\""
            "${_args_gemv_mr4_elem}")
    endforeach()
    foreach (_gdt q8_0 q4_0 q4_1 q4_k q5_k q6_k)
        flagos_iluvatar_add_mock_kernel("gemv_${_gdt}_f32_mr4" "MUL_MAT" "flagos_gemv_${_gdt}_f32_mr4_kernel" "rows_1d" 256
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_gdt}\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"gemv_${_gdt}_f32_mr4\""
            "${_args_gemv_mr4_q}")
    endforeach()
    foreach (_hd 64 128 256)
        flagos_iluvatar_add_mock_kernel("flash_attn_splitkv_d${_hd}" "FLASH_ATTN_EXT" "flagos_flash_attn_splitkv_d${_hd}_kernel" "flash_attn_3d" 16
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f16\", \"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"variant\": \"splitkv\""
            "${_args_fa_splitkv}")
        flagos_iluvatar_add_mock_kernel("flash_attn_combine_d${_hd}" "FLASH_ATTN_EXT" "flagos_flash_attn_combine_d${_hd}_kernel" "flash_attn_3d" 16
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f16\", \"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"variant\": \"combine\""
            "${_args_fa_combine}")
    endforeach()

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
