# Loader negative matrix: five C11 fake plugins (each built with -std=c11 -Wall -Wextra -Wpedantic -Werror,
# also verifying C11 purity of core/flagos-iluvatar-plugin.h), plus a host mock FlagGems (_iluvatar) AOT
# manifest v2 bundle in the build tree when FLAGOS_ILUVATAR_HOST_TEST_DEVICE=ON so default deck-layout
# discovery works on macOS/Linux CI.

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

# In host test mode (no CoreX SDK), place a valid schema_version=2 FlagGems (_iluvatar) mock AOT bundle
# in the deck sibling layout (<bin>/share/ggml/flagos/iluvatar/ivcore11/manifest.json + cubins) so both
# flagos-check-iluvatar and test-backend-ops discover it automatically.
if (NOT FLAGOS_ILUVATAR_USE_COREX AND FLAGOS_ILUVATAR_HOST_TEST_DEVICE)
    set(FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/share/ggml/flagos/iluvatar/ivcore11")
    file(MAKE_DIRECTORY "${FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR}")

    set(_mock_entries "")
    macro(flagos_iluvatar_add_mock_kernel KID OP SYM KSRC GRID_MODE BLOCK_ELEMS TILE_M TILE_N TILE_K CONTRACT_JSON TUNE_JSON ARGS_JSON)
        set(_cubin "${FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR}/${KID}.cubin")
        file(WRITE "${_cubin}" "FLAGOS-ILUVATAR-MOCK-FLAGGEMS-CUBIN-IVCORE11:${KID}\n")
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
      \"kernel_source\": \"${KSRC}\",
      \"contract\": { ${CONTRACT_JSON} },
      \"tune\": { ${TUNE_JSON} },
      \"launch\": {
        \"grid_mode\": \"${GRID_MODE}\",
        \"block_x\": 256, \"block_y\": 1, \"block_z\": 1,
        \"num_warps\": 4, \"num_ctas\": 1,
        \"block_elems\": ${BLOCK_ELEMS},
        \"tile_m\": ${TILE_M}, \"tile_n\": ${TILE_N}, \"tile_k\": ${TILE_K},
        \"shared_mem_bytes\": 0,
        \"global_scratch_bytes\": 0, \"global_scratch_align\": 1,
        \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1
      },
      \"args\": [ ${ARGS_JSON} ]
    }")
    endmacro()

    set(_scratch_args
        "{ \"role\": \"global_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"profile_scratch\", \"kind\": \"ptr\", \"bytes\": 8 }")

    # FlagGems _iluvatar pointwise_dynamic 1D-tile ABI fragments
    set(_args_pw_add_r1
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"const_f32_1\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_pw_add_r4
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"const_f32_1\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_pw_addcmul_r4
        "{ \"role\": \"zero_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"const_f32_1\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_pw_scale_r4
        "{ \"role\": \"op_param_f32_1\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_pw_fill_r4
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_pw_unary1_r4
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_pw_softplus_r4
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"const_f32_1\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"const_f32_20\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_pw_bin_r4
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")

    # 1. ADD (f32/f16/bf16 rank1, rowbcast & rank4)
    set(_args_rowbcast
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"nelements\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    foreach (_dt f32 f16 bf16)
        flagos_iluvatar_add_mock_kernel("add_${_dt}_rank1" "ADD" "add_func_kernel_rank_1_${_dt}"
            "flag_gems.ops.add::add_func" "tiles_1d" 512 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647, \"variant\": \"rank1\""
            "\"group\": \"add_${_dt}_rank1\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 10000, \"is_default\": true"
            "${_args_pw_add_r1}")
        flagos_iluvatar_add_mock_kernel("add_${_dt}_rowbcast" "ADD" "add_rowbcast_1d_kernel_${_dt}"
            "experimental.contig_elemwise::add_rowbcast_1d_kernel" "flat_1d" 1024 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"rowbcast\""
            "\"group\": \"add_${_dt}_rowbcast\", \"config_id\": \"bs1024_w8\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
            "${_args_rowbcast}")
        flagos_iluvatar_add_mock_kernel("add_${_dt}_rank4" "ADD" "add_func_kernel_rank_4_${_dt}"
            "flag_gems.ops.add::add_func" "tiles_1d" 512 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"rank4\""
            "\"group\": \"add_${_dt}_rank4\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 12000, \"is_default\": true"
            "${_args_pw_add_r4}")
    endforeach()

    # 2. MUL (contig mul_kernel + rowbcast mul_rowbcast_1d_kernel + rank4 _addcmul_kernel)
    set(_args_mul_contig
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_dt f32 f16 bf16)
        flagos_iluvatar_add_mock_kernel("mul_${_dt}_contig" "MUL" "mul_kernel_${_dt}"
            "flag_gems.ops.mul::mul_kernel" "flat_1d" 1024 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647, \"variant\": \"contig\""
            "\"group\": \"mul_${_dt}_contig\", \"config_id\": \"bs1024_w4_s3\", \"num_stages\": 3, \"bench_ns\": 9000, \"is_default\": true"
            "${_args_mul_contig}")
        flagos_iluvatar_add_mock_kernel("mul_${_dt}_rowbcast" "MUL" "mul_rowbcast_1d_kernel_${_dt}"
            "experimental.contig_elemwise::mul_rowbcast_1d_kernel" "flat_1d" 1024 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"rowbcast\""
            "\"group\": \"mul_${_dt}_rowbcast\", \"config_id\": \"bs1024_w8\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
            "${_args_rowbcast}")
        flagos_iluvatar_add_mock_kernel("mul_${_dt}_rank4" "MUL" "_addcmul_kernel_rank_4_${_dt}"
            "flag_gems.ops.addcmul::_addcmul_kernel" "tiles_1d" 512 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"rank4\""
            "\"group\": \"mul_${_dt}_rank4\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 13000, \"is_default\": true"
            "${_args_pw_addcmul_r4}")
    endforeach()

    # 3. SCALE (contig mul_scalar_kernel + rank4 add_func_scalar_tensor)
    set(_args_mul_scalar
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_dt f32 f16 bf16)
        flagos_iluvatar_add_mock_kernel("scale_${_dt}_contig" "SCALE" "mul_scalar_kernel_${_dt}"
            "flag_gems.ops.mul::mul_scalar_kernel" "flat_1d" 1024 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\"], \"contiguous\": true, \"same_shape\": true, \"require_zero_bias\": true, \"max_ne\": 2147483647, \"variant\": \"contig\""
            "\"group\": \"scale_${_dt}_contig\", \"config_id\": \"bs1024_w4\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
            "${_args_mul_scalar}")
        flagos_iluvatar_add_mock_kernel("scale_${_dt}_rank4" "SCALE" "add_func_scalar_tensor_kernel_rank_4_${_dt}"
            "flag_gems.ops.add::add_func_scalar_tensor" "tiles_1d" 512 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\"], \"contiguous\": false, \"same_shape\": true, \"require_zero_bias\": false, \"max_ne\": 2147483647, \"variant\": \"rank4\""
            "\"group\": \"scale_${_dt}_rank4\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 11000, \"is_default\": true"
            "${_args_pw_scale_r4}")
    endforeach()

    # 4. FILL (f32, f16, i32)
    set(_args_pw_fill_i32_r4
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"op_param_i32_0\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    foreach (_dt f32 f16)
        flagos_iluvatar_add_mock_kernel("fill_${_dt}_rank4" "FILL" "fill_scalar_func_kernel_rank_4_${_dt}"
            "flag_gems.ops.fill::fill_scalar_func" "tiles_1d" 512 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"variant\": \"rank4\""
            "\"group\": \"fill_${_dt}_rank4\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 7000, \"is_default\": true"
            "${_args_pw_fill_r4}")
    endforeach()
    flagos_iluvatar_add_mock_kernel("fill_i32_rank4" "FILL" "fill_scalar_func_kernel_rank_4_i32"
        "flag_gems.ops.fill::fill_scalar_func" "tiles_1d" 512 1 1 1
        "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"variant\": \"rank4\""
        "\"group\": \"fill_i32_rank4\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 7000, \"is_default\": true"
        "${_args_pw_fill_i32_r4}")

    # 5. CPY / CONT / DUP (f32/f16/bf16 cross-dtype flat_1d + i32 flat_1d + rank4)
    set(_args_flat_copy
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    foreach (_sdt f32 f16 bf16)
        foreach (_ddt f32 f16 bf16)
            flagos_iluvatar_add_mock_kernel("cpy_${_sdt}_to_${_ddt}_flat" "CPY" "cpy_flat_1d_kernel_${_sdt}_to_${_ddt}"
                "experimental.contig_elemwise::cpy_flat_1d_kernel" "flat_1d" 1024 1 1 1
                "\"dtype_dst\": \"${_ddt}\", \"dtype_src\": [\"${_sdt}\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"flat\""
                "\"group\": \"cpy_${_sdt}_to_${_ddt}_flat\", \"config_id\": \"bs1024_w8\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
                "${_args_flat_copy}")
            flagos_iluvatar_add_mock_kernel("cpy_${_sdt}_to_${_ddt}_rank4" "CPY" "_copy_kernel_rank_4_${_sdt}_to_${_ddt}"
                "flag_gems.ops.copy::_copy_kernel" "tiles_1d" 512 1 1 1
                "\"dtype_dst\": \"${_ddt}\", \"dtype_src\": [\"${_sdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"rank4\""
                "\"group\": \"cpy_${_sdt}_to_${_ddt}_rank4\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 9000, \"is_default\": true"
                "${_args_pw_unary1_r4}")
        endforeach()
    endforeach()
    flagos_iluvatar_add_mock_kernel("cpy_i32_to_i32_flat" "CPY" "cpy_flat_1d_kernel_i32_to_i32"
        "experimental.contig_elemwise::cpy_flat_1d_kernel" "flat_1d" 1024 1 1 1
        "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"flat\""
        "\"group\": \"cpy_i32_to_i32_flat\", \"config_id\": \"bs1024_w8\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
        "${_args_flat_copy}")
    flagos_iluvatar_add_mock_kernel("cpy_i32_to_i32_rank4" "CPY" "_copy_kernel_rank_4_i32_to_i32"
        "flag_gems.ops.copy::_copy_kernel" "tiles_1d" 512 1 1 1
        "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"rank4\""
        "\"group\": \"cpy_i32_to_i32_rank4\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 9000, \"is_default\": true"
        "${_args_pw_unary1_r4}")

    # 6. UNARY
    foreach (_uop SILU SIGMOID GELU GELU_ERF RELU)
        string(TOLOWER "${_uop}" _ulow)
        flagos_iluvatar_add_mock_kernel("unary_${_ulow}_f32_rank4" "UNARY" "unary_${_ulow}_kernel_rank_4_f32"
            "flag_gems.ops.${_ulow}::${_ulow}_forward" "tiles_1d" 512 1 1 1
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"unary_op\": \"${_uop}\", \"variant\": \"rank4\""
            "\"group\": \"unary_${_ulow}_f32\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
            "${_args_pw_unary1_r4}")
    endforeach()
    flagos_iluvatar_add_mock_kernel("unary_softplus_f32_rank4" "UNARY" "softplus_forward_kernel_rank_4_f32"
        "flag_gems.ops.softplus::softplus_forward" "tiles_1d" 512 1 1 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"unary_op\": \"SOFTPLUS\", \"variant\": \"rank4\""
        "\"group\": \"unary_softplus_f32\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
        "${_args_pw_softplus_r4}")

    # 7. RMS_NORM & NORM
    set(_args_rms
        "{ \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"inv_rms_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_norm
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ln_mean_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ln_rstd_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"nrows\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, ${_scratch_args}")
    flagos_iluvatar_add_mock_kernel("rms_norm_f32_bs8192" "RMS_NORM" "_fused_rms_norm_kernel_no_weight"
        "flag_gems.ops._fused_rms_norm::_fused_rms_norm_kernel_no_weight" "rows_1d" 8192 1 8192 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"shape_bucket\": { \"min_k\": 1, \"max_k\": 8192 }"
        "\"group\": \"rms_norm_f32\", \"config_id\": \"bs8192_w4\", \"num_stages\": 1, \"bench_ns\": 12000, \"is_default\": true"
        "${_args_rms}")
    flagos_iluvatar_add_mock_kernel("norm_f32_bs8192" "NORM" "layer_norm_persistent_kernel"
        "flag_gems.ops.layernorm::layer_norm_persistent_kernel" "rows_1d" 8192 1 8192 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647, \"shape_bucket\": { \"min_k\": 1, \"max_k\": 8192 }"
        "\"group\": \"norm_f32\", \"config_id\": \"tn8192_w4\", \"num_stages\": 1, \"bench_ns\": 14000, \"is_default\": true"
        "${_args_norm}")

    # 8. GLU (SWIGLU)
    set(_args_swiglu_split_flat
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_swiglu_single
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"nrows\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    flagos_iluvatar_add_mock_kernel("swiglu_f32_split_flat" "GLU" "swiglu_split_flat_1d_kernel_f32"
        "experimental.contig_elemwise::swiglu_split_flat_1d_kernel" "flat_1d" 1024 1 1 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647, \"glu_op\": \"SWIGLU\", \"variant\": \"split_flat\""
        "\"group\": \"swiglu_f32_split_flat\", \"config_id\": \"bs1024_w8\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
        "${_args_swiglu_split_flat}")
    flagos_iluvatar_add_mock_kernel("swiglu_f32_split_rank4" "GLU" "silu_and_mul_kernel_rank_4_f32"
        "flag_gems.fused.silu_and_mul::silu_and_mul_kernel" "tiles_1d" 512 1 1 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"glu_op\": \"SWIGLU\", \"variant\": \"split\""
        "\"group\": \"swiglu_f32_split\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 9000, \"is_default\": true"
        "${_args_pw_bin_r4}")
    flagos_iluvatar_add_mock_kernel("swiglu_f32_single" "GLU" "swiglu_kernel"
        "flag_gems.fused.swiglu::swiglu_kernel" "swiglu_2d" 128 16 128 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"glu_op\": \"SWIGLU\", \"variant\": \"single\""
        "\"group\": \"swiglu_f32_single\", \"config_id\": \"bm16_bh128_w4\", \"num_stages\": 1, \"bench_ns\": 9500, \"is_default\": true"
        "${_args_swiglu_single}")

    # 9. SOFT_MAX
    set(_args_softmax
        "{ \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"nrows\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    flagos_iluvatar_add_mock_kernel("soft_max_f32_inner" "SOFT_MAX" "softmax_kernel_inner"
        "flag_gems.ops.softmax::softmax_kernel_inner" "rows_1d" 1024 1 1024 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647"
        "\"group\": \"soft_max_f32\", \"config_id\": \"tn1024_w4\", \"num_stages\": 1, \"bench_ns\": 11000, \"is_default\": true"
        "${_args_softmax}")

    # 10. MUL_MAT: linear_kernel (including a 2-config multi-config tune.group for cuEvent autotuner CI test!), mv_kernel, bmm_kernel
    set(_args_linear
        "{ \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_m\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    # Multi-config pair for f32 even_k linear_kernel: default is _slow (500us mock), candidate 2 is _fast (50us mock)
    flagos_iluvatar_add_mock_kernel("linear_f32_out_f32_evenk__bm64_slow" "MUL_MAT" "linear_kernel_f32_out_f32_slow"
        "flag_gems.runtime.backend._iluvatar.ops.linear::linear_kernel" "linear_2d" 64 64 64 32
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"even_k\": 1, \"variant\": \"linear\", \"shape_bucket\": { \"min_m\": 2 }"
        "\"group\": \"linear_f32_out_f32_evenk\", \"config_id\": \"bm64_bn64_bk32_w4_s2\", \"num_stages\": 2, \"bench_ns\": 25000, \"is_default\": true"
        "${_args_linear}")
    flagos_iluvatar_add_mock_kernel("linear_f32_out_f32_evenk__bm128_fast" "MUL_MAT" "linear_kernel_f32_out_f32_fast"
        "flag_gems.runtime.backend._iluvatar.ops.linear::linear_kernel" "linear_2d" 128 128 64 32
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"even_k\": 1, \"variant\": \"linear\", \"shape_bucket\": { \"min_m\": 2 }"
        "\"group\": \"linear_f32_out_f32_evenk\", \"config_id\": \"bm128_bn64_bk32_w4_s2\", \"num_stages\": 2, \"bench_ns\": 30000, \"is_default\": false"
        "${_args_linear}")

    flagos_iluvatar_add_mock_kernel("linear_f32_out_f32_genk" "MUL_MAT" "linear_kernel_f32_out_f32"
        "flag_gems.runtime.backend._iluvatar.ops.linear::linear_kernel" "linear_2d" 64 64 64 32
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"even_k\": 0, \"variant\": \"linear\", \"shape_bucket\": { \"min_m\": 2 }"
        "\"group\": \"linear_f32_genk\", \"config_id\": \"bm64_bn64_bk32_w4_s2\", \"num_stages\": 2, \"bench_ns\": 22000, \"is_default\": true"
        "${_args_linear}")
    foreach (_dt f16 bf16)
        flagos_iluvatar_add_mock_kernel("linear_${_dt}_out_f32_evenk" "MUL_MAT" "linear_kernel_${_dt}_out_f32"
            "flag_gems.runtime.backend._iluvatar.ops.linear::linear_kernel" "linear_2d" 64 64 64 32
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"even_k\": 1, \"variant\": \"linear\", \"shape_bucket\": { \"min_m\": 2 }"
            "\"group\": \"linear_${_dt}_evenk\", \"config_id\": \"bm64_bn64_bk32_w4_s2\", \"num_stages\": 2, \"bench_ns\": 18000, \"is_default\": true"
            "${_args_linear}")
        flagos_iluvatar_add_mock_kernel("linear_${_dt}_out_${_dt}_genk" "MUL_MAT" "linear_kernel_${_dt}_out_${_dt}"
            "flag_gems.runtime.backend._iluvatar.ops.linear::linear_kernel" "linear_2d" 64 64 64 32
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"even_k\": 0, \"variant\": \"linear\", \"shape_bucket\": { \"min_m\": 2 }"
            "\"group\": \"linear_${_dt}_genk\", \"config_id\": \"bm64_bn64_bk32_w4_s2\", \"num_stages\": 2, \"bench_ns\": 20000, \"is_default\": true"
            "${_args_linear}")
    endforeach()

    set(_args_mv
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_n\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"mm_k\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    set(_args_bmm
        "{ \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_m\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_dt f32 f16 bf16)
        flagos_iluvatar_add_mock_kernel("mv_${_dt}_f32" "MUL_MAT" "mv_kernel_${_dt}_f32"
            "flag_gems.ops.mv::mv_kernel" "mv_1d" 64 1 4 64
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_dt}\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"mv\""
            "\"group\": \"mv_${_dt}\", \"config_id\": \"bn4_bm64_w4_s3\", \"num_stages\": 3, \"bench_ns\": 15000, \"is_default\": true"
            "${_args_mv}")
        flagos_iluvatar_add_mock_kernel("bmm_${_dt}_out_f32" "MUL_MAT" "bmm_kernel_${_dt}_out_f32"
            "flag_gems.ops.bmm::bmm_kernel" "bmm_3d" 64 64 64 32
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"bmm\""
            "\"group\": \"bmm_${_dt}\", \"config_id\": \"tm64_tn64_tk32_w4_s2\", \"num_stages\": 2, \"bench_ns\": 20000, \"is_default\": true"
            "${_args_bmm}")
    endforeach()

    # 10b. MUL_MAT Phase 2.2: Q4_0 dense FP16-VALU decode (wna16_dense_fp16), Q4_0->F16 prefill dequant,
    #      and F16/BF16 weight-sharing small-M decode (mv_ws)
    set(_args_w4a16_dense_fp16_full
        "{ \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_m\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_sn\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    set(_args_w4a16_dense_fp16_m1_drop
        "{ \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_sn\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_bm 1 2 4)
        if (_bm EQUAL 1)
            set(_min_m 1)
            set(_max_m 1)
            set(_sym_k1024 "w4a16_dense_fp16_valu_kernel_m1_bn8")
            set(_args_k1024 "${_args_w4a16_dense_fp16_m1_drop}")
            set(_sym_gen "w4a16_dense_fp16_valu_kernel_m1_bn8_full")
            set(_args_gen "${_args_w4a16_dense_fp16_full}")
        elseif (_bm EQUAL 2)
            set(_min_m 2)
            set(_max_m 2)
            set(_sym_k1024 "w4a16_dense_fp16_valu_kernel_m2_bn8")
            set(_args_k1024 "${_args_w4a16_dense_fp16_full}")
            set(_sym_gen "w4a16_dense_fp16_valu_kernel_m2_bn8")
            set(_args_gen "${_args_w4a16_dense_fp16_full}")
        else()
            set(_min_m 3)
            set(_max_m 4)
            set(_sym_k1024 "w4a16_dense_fp16_valu_kernel_m4_bn8")
            set(_args_k1024 "${_args_w4a16_dense_fp16_full}")
            set(_sym_gen "w4a16_dense_fp16_valu_kernel_m4_bn8")
            set(_args_gen "${_args_w4a16_dense_fp16_full}")
        endif()
        flagos_iluvatar_add_mock_kernel("w4a16_dense_fp16_q4_0_m${_bm}_k1024" "MUL_MAT" "${_sym_k1024}"
            "experimental.mentor_w4a16_words::w4a16_dense_fp16_valu_kernel" "mv_1d" 8 ${_bm} 8 1024
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_0\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"wna16_dense_fp16\", \"quant_bits\": 4, \"group_size\": 32, \"even_k\": 1, \"shape_bucket\": { \"min_m\": ${_min_m}, \"max_m\": ${_max_m} }"
            "\"group\": \"w4a16_dense_fp16_q4_0_m${_bm}_k1024\", \"config_id\": \"bn8_w128_nw4_ef1\", \"num_stages\": 1, \"bench_ns\": 6000, \"is_default\": true"
            "${_args_k1024}")
        flagos_iluvatar_add_mock_kernel("w4a16_dense_fp16_q4_0_m${_bm}_gen" "MUL_MAT" "${_sym_gen}"
            "experimental.mentor_w4a16_words::w4a16_dense_fp16_valu_kernel" "mv_1d" 8 ${_bm} 8 32
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_0\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"wna16_dense_fp16\", \"quant_bits\": 4, \"group_size\": 32, \"even_k\": 0, \"shape_bucket\": { \"min_m\": ${_min_m}, \"max_m\": ${_max_m} }"
            "\"group\": \"w4a16_dense_fp16_q4_0_m${_bm}_gen\", \"config_id\": \"bn8_w128_nw4_ef1\", \"num_stages\": 1, \"bench_ns\": 7000, \"is_default\": true"
            "${_args_gen}")
    endforeach()

    set(_args_dequant_q4_0_f16
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_sn\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    flagos_iluvatar_add_mock_kernel("dequant_q4_0_f16_evenk" "MUL_MAT" "dequant_q4_0_to_f16_kernel_bn16_bk128"
        "experimental.q4_0_dequant_f16::dequant_q4_0_to_f16_kernel" "dequant_q4_2d" 128 1 16 128
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"q4_0\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"dequant_q4_0_f16\", \"quant_bits\": 4, \"group_size\": 32, \"even_k\": 1"
        "\"group\": \"dequant_q4_0_f16_evenk\", \"config_id\": \"bn16_bk128_w4_s2_ev1\", \"num_stages\": 2, \"bench_ns\": 5000, \"is_default\": true"
        "${_args_dequant_q4_0_f16}")
    flagos_iluvatar_add_mock_kernel("dequant_q4_0_f16_genk" "MUL_MAT" "dequant_q4_0_to_f16_kernel_bn16_bk64"
        "experimental.q4_0_dequant_f16::dequant_q4_0_to_f16_kernel" "dequant_q4_2d" 64 1 16 64
        "\"dtype_dst\": \"f16\", \"dtype_src\": [\"q4_0\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"dequant_q4_0_f16\", \"quant_bits\": 4, \"group_size\": 32, \"even_k\": 0"
        "\"group\": \"dequant_q4_0_f16_genk\", \"config_id\": \"bn16_bk64_w4_s2_ev1\", \"num_stages\": 2, \"bench_ns\": 6000, \"is_default\": true"
        "${_args_dequant_q4_0_f16}")

    set(_args_mv_ws_full
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_m\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    set(_args_mv_ws_m2_dropm
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    set(_args_mv_ws_m1_drop
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_dt f16 bf16)
        flagos_iluvatar_add_mock_kernel("mv_ws_${_dt}_f32_m1_evenk" "MUL_MAT" "mv_ws_valu_kernel_${_dt}_m1_bn2"
            "experimental.f16_mv_small_m::mv_ws_valu_kernel" "mv_1d" 256 1 2 256
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_dt}\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"mv_ws\", \"even_k\": 1, \"shape_bucket\": { \"min_m\": 1, \"max_m\": 1 }"
            "\"group\": \"mv_ws_${_dt}_f32_m1_evenk\", \"config_id\": \"bn2_bk256_w4_s2\", \"num_stages\": 2, \"bench_ns\": 8000, \"is_default\": true"
            "${_args_mv_ws_m1_drop}")
        flagos_iluvatar_add_mock_kernel("mv_ws_${_dt}_f32_m1_genk" "MUL_MAT" "mv_ws_valu_kernel_${_dt}_m1_bn2_full"
            "experimental.f16_mv_small_m::mv_ws_valu_kernel" "mv_1d" 256 1 2 256
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_dt}\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"mv_ws\", \"even_k\": 0, \"shape_bucket\": { \"min_m\": 1, \"max_m\": 1 }"
            "\"group\": \"mv_ws_${_dt}_f32_m1_genk\", \"config_id\": \"bn2_bk256_w4_s2\", \"num_stages\": 2, \"bench_ns\": 9000, \"is_default\": true"
            "${_args_mv_ws_full}")
        flagos_iluvatar_add_mock_kernel("mv_ws_${_dt}_f32_m2_evenk" "MUL_MAT" "mv_ws_valu_kernel_${_dt}_m2_bn16"
            "experimental.f16_mv_small_m::mv_ws_valu_kernel" "mv_1d" 256 2 16 256
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_dt}\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"mv_ws\", \"even_k\": 1, \"shape_bucket\": { \"min_m\": 2, \"max_m\": 2 }"
            "\"group\": \"mv_ws_${_dt}_f32_m2_evenk\", \"config_id\": \"bn16_bk256_w8_s2\", \"num_stages\": 2, \"bench_ns\": 8500, \"is_default\": true"
            "${_args_mv_ws_full}")
        flagos_iluvatar_add_mock_kernel("mv_ws_${_dt}_f32_m2_genk" "MUL_MAT" "mv_ws_valu_kernel_${_dt}_m2_bn16_dropm"
            "experimental.f16_mv_small_m::mv_ws_valu_kernel" "mv_1d" 256 2 16 256
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_dt}\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"mv_ws\", \"even_k\": 0, \"shape_bucket\": { \"min_m\": 2, \"max_m\": 2 }"
            "\"group\": \"mv_ws_${_dt}_f32_m2_genk\", \"config_id\": \"bn16_bk256_w8_s2\", \"num_stages\": 2, \"bench_ns\": 9500, \"is_default\": true"
            "${_args_mv_ws_m2_dropm}")
    endforeach()

    # 11. GET_ROWS & SET_ROWS
    set(_args_get_rows
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"idx_len\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"idx_inner\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    set(_args_set_rows
        "{ \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"idx_dim_size\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"idx_len\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"idx_inner\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_dt f32 f16 bf16)
        foreach (_idt i32 i64)
            flagos_iluvatar_add_mock_kernel("get_rows_${_dt}_${_idt}" "GET_ROWS" "index_2d_kernel_${_dt}_${_idt}"
                "flag_gems.ops.index::generate_index_kernel(2,1,1)" "index_2d" 256 4 256 1
                "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_idt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647"
                "\"group\": \"get_rows_${_dt}_${_idt}\", \"config_id\": \"b0_4_b1_256_w4\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
                "${_args_get_rows}")
            flagos_iluvatar_add_mock_kernel("set_rows_${_dt}_${_idt}" "SET_ROWS" "_index_copy_row_kernel_${_dt}_${_idt}"
                "flag_gems.runtime.backend._iluvatar.ops.index_copy_::_index_copy_row_kernel" "index_copy_3d" 256 1 256 1
                "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_idt}\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647"
                "\"group\": \"set_rows_${_dt}_${_idt}\", \"config_id\": \"bt256_r1_w4\", \"num_stages\": 1, \"bench_ns\": 7000, \"is_default\": true"
                "${_args_set_rows}")
        endforeach()
    endforeach()

    # 12. CONCAT
    set(_args_cat_copy
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"cat_L\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_out_base\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_out_row_stride\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    set(_args_cat_gen
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"cat_out_base\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_out_row_stride\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_L\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_outer\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_s4\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_s5\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_s6\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_s7\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_k0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_k1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_k2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_k3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_k4\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_k5\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_k6\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"cat_k7\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_dt f32 f16 bf16)
        flagos_iluvatar_add_mock_kernel("concat_${_dt}_copy" "CONCAT" "_cat_copy_kernel_${_dt}"
            "flag_gems.runtime.backend._iluvatar.ops.concatenate::_cat_copy_kernel" "cat_copy_1d" 512 1 1 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"copy\""
            "\"group\": \"concat_${_dt}_copy\", \"config_id\": \"b512_w4\", \"num_stages\": 1, \"bench_ns\": 6000, \"is_default\": true"
            "${_args_cat_copy}")
        flagos_iluvatar_add_mock_kernel("concat_${_dt}_general" "CONCAT" "_cat_general_kernel_${_dt}"
            "flag_gems.runtime.backend._iluvatar.ops.concatenate::_cat_general_kernel" "cat_general_1d" 128 4 128 1
            "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"general\""
            "\"group\": \"concat_${_dt}_general\", \"config_id\": \"br4_bq128_w4\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
            "${_args_cat_gen}")
    endforeach()

    # 13. ROPE (NORMAL & NEOX)
    set(_args_rope
        "{ \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"rope_cos_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"rope_sin_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"const_i64_0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"rope_pos_stride_s\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"rope_cos_stride_s\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"rope_sin_stride_s\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"rope_seq_len\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    foreach (_dt f32 f16)
        foreach (_hd 32 64 128 256)
            foreach (_nh 1 2 4 8 16)
                foreach (_inter 0 1)
                    if (_inter EQUAL 1)
                        set(_mtag "normal")
                    else()
                        set(_mtag "neox")
                    endif()
                    flagos_iluvatar_add_mock_kernel("rope_${_dt}_${_mtag}_d${_hd}_h${_nh}" "ROPE"
                        "apply_rotary_pos_emb_${_dt}_${_mtag}_d${_hd}_h${_nh}"
                        "flag_gems.fused.rotary_embedding::apply_rotary_pos_emb_kernel" "rope_1d" ${_hd} 1 ${_hd} 1
                        "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"i32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"n_heads\": ${_nh}, \"rotary_interleaved\": ${_inter}"
                        "\"group\": \"rope_${_dt}_${_mtag}_d${_hd}_h${_nh}\", \"config_id\": \"w4\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
                        "${_args_rope}")
                endforeach()
            endforeach()
        endforeach()
    endforeach()

    # 14. FLASH_ATTN_EXT (_attn_fwd_prefill, _attn_decode_splitk, _attn_decode_reduce)
    set(_args_attn_prefill
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_sm_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"attn_m_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_z\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_heads\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_heads\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_attn_decode
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_sm_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"attn_partial_out_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_l_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_m_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_op_sb\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_op_sh\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_op_ss\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_op_sd\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_z\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_heads\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_heads\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_attn_reduce
        "{ \"role\": \"attn_partial_out_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_l_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_m_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_m_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_op_sb\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_op_sh\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_op_ss\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_op_sd\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_q_heads\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")

    foreach (_kdt f16 bf16 f32)
        foreach (_hd 64 128 256)
            foreach (_gh 1 2 4)
                flagos_iluvatar_add_mock_kernel("attn_prefill_${_kdt}_d${_hd}_g${_gh}_nomask" "FLASH_ATTN_EXT"
                    "_attn_fwd_prefill_${_kdt}_d${_hd}_g${_gh}_nomask"
                    "flag_gems.runtime.backend._iluvatar.ops.attention::_attn_fwd_prefill" "attn_prefill_2d" 32 32 64 1
                    "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_kdt}\", \"${_kdt}\", \"${_kdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"has_mask\": 0, \"variant\": \"prefill\""
                    "\"group\": \"attn_prefill_${_kdt}_d${_hd}_g${_gh}_nomask\", \"config_id\": \"bm32_bn64_w2_s1\", \"num_stages\": 1, \"bench_ns\": 20000, \"is_default\": true"
                    "${_args_attn_prefill}")
                foreach (_mdt f16 f32)
                    flagos_iluvatar_add_mock_kernel("attn_prefill_${_kdt}_d${_hd}_g${_gh}_m${_mdt}" "FLASH_ATTN_EXT"
                        "_attn_fwd_prefill_${_kdt}_d${_hd}_g${_gh}_m${_mdt}"
                        "flag_gems.runtime.backend._iluvatar.ops.attention::_attn_fwd_prefill" "attn_prefill_2d" 32 32 64 1
                        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_kdt}\", \"${_kdt}\", \"${_kdt}\", \"${_mdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"has_mask\": 1, \"variant\": \"prefill\""
                        "\"group\": \"attn_prefill_${_kdt}_d${_hd}_g${_gh}_m${_mdt}\", \"config_id\": \"bm32_bn64_w2_s1\", \"num_stages\": 1, \"bench_ns\": 22000, \"is_default\": true"
                        "${_args_attn_prefill}")
                endforeach()
            endforeach()
        endforeach()
    endforeach()

    foreach (_hd 64 128 256)
        foreach (_sk 1 4 8)
            foreach (_kdt f16 bf16)
                foreach (_gh 1 2 4)
                    flagos_iluvatar_add_mock_kernel("attn_decode_splitk_${_kdt}_d${_hd}_g${_gh}_sk${_sk}" "FLASH_ATTN_EXT"
                        "_attn_decode_splitk_${_kdt}_d${_hd}_g${_gh}_sk${_sk}"
                        "flag_gems.runtime.backend._iluvatar.ops.attention::_attn_decode_splitk" "attn_decode_2d" 64 1 64 1
                        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"${_kdt}\", \"${_kdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"split_k\": ${_sk}, \"has_mask\": 0, \"variant\": \"decode_splitk\""
                        "\"group\": \"attn_decode_${_kdt}_d${_hd}_g${_gh}_sk${_sk}\", \"config_id\": \"bkv64_w4_s2\", \"num_stages\": 2, \"bench_ns\": 15000, \"is_default\": true"
                        "${_args_attn_decode}")
                endforeach()
            endforeach()
            flagos_iluvatar_add_mock_kernel("attn_decode_reduce_d${_hd}_sk${_sk}" "FLASH_ATTN_EXT"
                "_attn_decode_reduce_d${_hd}_sk${_sk}"
                "flag_gems.runtime.backend._iluvatar.ops.attention::_attn_decode_reduce" "attn_reduce_1d" ${_hd} 1 ${_hd} 1
                "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"split_k\": ${_sk}, \"variant\": \"decode_reduce\""
                "\"group\": \"attn_reduce_d${_hd}_sk${_sk}\", \"config_id\": \"w4_s1\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
                "${_args_attn_reduce}")
        endforeach()
    endforeach()

    # 14b. FLASH_ATTN_EXT masked Split-KV decode (Q_CTX = 1..8, masked & unmasked)
    set(_args_attn_masked_decode
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_sm_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"attn_partial_out_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_l_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_m_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_z\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_heads\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_attn_masked_reduce
        "{ \"role\": \"attn_partial_out_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_l_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_m_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_z\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_heads\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")

    foreach (_kdt f16 bf16 f32)
        foreach (_hd 64 128 256)
            if ((_kdt STREQUAL "bf16" OR _kdt STREQUAL "f32") AND _hd EQUAL 256)
                continue()
            endif()
            if (_hd EQUAL 256)
                set(_bkv 32)
            else()
                set(_bkv 64)
            endif()
            foreach (_gh 1 2 4 8)
                if (_kdt STREQUAL "f32" AND _gh EQUAL 8)
                    continue()
                endif()
                foreach (_sk 1 4 8 16 32)
                    flagos_iluvatar_add_mock_kernel("attn_masked_decode_splitk_${_kdt}_nomask_d${_hd}_g${_gh}_sk${_sk}" "FLASH_ATTN_EXT"
                        "masked_attn_decode_splitk_${_kdt}_nomask_d${_hd}_g${_gh}_sk${_sk}"
                        "experimental.masked_attn_decode_splitk::masked_attn_decode_splitk_kernel" "attn_masked_decode_2d" ${_bkv} 1 ${_bkv} 1
                        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"${_kdt}\", \"${_kdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"split_k\": ${_sk}, \"has_mask\": 0, \"variant\": \"masked_decode_splitk\""
                        "\"group\": \"attn_masked_decode_${_kdt}_nomask_d${_hd}_g${_gh}_sk${_sk}\", \"config_id\": \"bkv${_bkv}_w4_s1\", \"num_stages\": 1, \"bench_ns\": 12000, \"is_default\": true"
                        "${_args_attn_masked_decode}")
                    foreach (_mdt f16 f32)
                        flagos_iluvatar_add_mock_kernel("attn_masked_decode_splitk_${_kdt}_m${_mdt}_d${_hd}_g${_gh}_sk${_sk}" "FLASH_ATTN_EXT"
                            "masked_attn_decode_splitk_${_kdt}_m${_mdt}_d${_hd}_g${_gh}_sk${_sk}"
                            "experimental.masked_attn_decode_splitk::masked_attn_decode_splitk_kernel" "attn_masked_decode_2d" ${_bkv} 1 ${_bkv} 1
                            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"${_kdt}\", \"${_kdt}\", \"${_mdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"split_k\": ${_sk}, \"has_mask\": 1, \"variant\": \"masked_decode_splitk\""
                            "\"group\": \"attn_masked_decode_${_kdt}_m${_mdt}_d${_hd}_g${_gh}_sk${_sk}\", \"config_id\": \"bkv${_bkv}_w4_s1\", \"num_stages\": 1, \"bench_ns\": 13000, \"is_default\": true"
                            "${_args_attn_masked_decode}")
                    endforeach()
                endforeach()
            endforeach()
        endforeach()
    endforeach()

    # 14c. FLASH_ATTN_EXT GQA-grouped masked Split-KV decode (Q_CTX = 1..8, GROUP_HEAD in {2,4,8}, F16/BF16 KV)
    set(_args_attn_masked_decode_gqa
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_sm_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"attn_partial_out_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_l_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_m_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_z\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_heads\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")

    foreach (_kdt f16 bf16)
        foreach (_hd 64 128 256)
            if (_kdt STREQUAL "bf16" AND _hd EQUAL 256)
                continue()
            endif()
            if (_kdt STREQUAL "f16" AND NOT _hd EQUAL 256)
                set(_gqa_sks 1 4 8 16 32 64 128)
            else()
                set(_gqa_sks 1 8 16 32 64)
            endif()
            foreach (_gh 2 4 8)
                foreach (_sk ${_gqa_sks})
                    flagos_iluvatar_add_mock_kernel("attn_masked_decode_gqa_splitk_${_kdt}_nomask_d${_hd}_g${_gh}_sk${_sk}" "FLASH_ATTN_EXT"
                        "masked_attn_decode_gqa_splitk_${_kdt}_nomask_d${_hd}_g${_gh}_sk${_sk}"
                        "experimental.masked_attn_decode_splitk::masked_attn_decode_gqa_splitk_kernel" "attn_masked_decode_gqa_2d" 32 1 32 1
                        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"${_kdt}\", \"${_kdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"split_k\": ${_sk}, \"has_mask\": 0, \"variant\": \"masked_decode_gqa_splitk\""
                        "\"group\": \"attn_masked_decode_gqa_${_kdt}_nomask_d${_hd}_g${_gh}_sk${_sk}\", \"config_id\": \"bkv32_w2_s1\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
                        "${_args_attn_masked_decode_gqa}")
                    if (_kdt STREQUAL "f16")
                        set(_gqa_mdts f16 f32)
                    else()
                        set(_gqa_mdts f16)
                    endif()
                    foreach (_mdt ${_gqa_mdts})
                        flagos_iluvatar_add_mock_kernel("attn_masked_decode_gqa_splitk_${_kdt}_m${_mdt}_d${_hd}_g${_gh}_sk${_sk}" "FLASH_ATTN_EXT"
                            "masked_attn_decode_gqa_splitk_${_kdt}_m${_mdt}_d${_hd}_g${_gh}_sk${_sk}"
                            "experimental.masked_attn_decode_splitk::masked_attn_decode_gqa_splitk_kernel" "attn_masked_decode_gqa_2d" 32 1 32 1
                            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"${_kdt}\", \"${_kdt}\", \"${_mdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"split_k\": ${_sk}, \"has_mask\": 1, \"variant\": \"masked_decode_gqa_splitk\""
                            "\"group\": \"attn_masked_decode_gqa_${_kdt}_m${_mdt}_d${_hd}_g${_gh}_sk${_sk}\", \"config_id\": \"bkv32_w2_s1\", \"num_stages\": 1, \"bench_ns\": 9000, \"is_default\": true"
                            "${_args_attn_masked_decode_gqa}")
                    endforeach()
                endforeach()
            endforeach()
        endforeach()
    endforeach()

    foreach (_hd 64 128 256)
        foreach (_sk 1 4 8 16 32 64 128)
            flagos_iluvatar_add_mock_kernel("attn_masked_decode_reduce_d${_hd}_sk${_sk}" "FLASH_ATTN_EXT"
                "masked_attn_decode_reduce_d${_hd}_sk${_sk}"
                "experimental.masked_attn_decode_splitk::masked_attn_decode_reduce_kernel" "attn_masked_reduce_1d" ${_hd} 1 ${_hd} 1
                "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"split_k\": ${_sk}, \"variant\": \"masked_decode_reduce\""
                "\"group\": \"attn_masked_reduce_d${_hd}_sk${_sk}\", \"config_id\": \"w4_s1\", \"num_stages\": 1, \"bench_ns\": 3000, \"is_default\": true"
                "${_args_attn_masked_reduce}")
        endforeach()
    endforeach()

    # 14d. FLASH_ATTN_EXT NaN-safe tile-skipping prefill FlashAttention (zero workspace copies)
    set(_args_attn_masked_prefill
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_sm_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"attn_z\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_heads\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")

    foreach (_kdt f16 bf16 f32)
        foreach (_hd 64 128 256)
            if ((_kdt STREQUAL "bf16" OR _kdt STREQUAL "f32") AND _hd EQUAL 256)
                continue()
            endif()
            foreach (_gh 1 2 4 8)
                if (_kdt STREQUAL "f32" AND _gh EQUAL 8)
                    continue()
                endif()
                flagos_iluvatar_add_mock_kernel("attn_masked_prefill_${_kdt}_nomask_d${_hd}_g${_gh}" "FLASH_ATTN_EXT"
                    "masked_attn_prefill_${_kdt}_nomask_d${_hd}_g${_gh}"
                    "experimental.masked_attn_decode_splitk::masked_attn_prefill_kernel" "attn_fwd_2d" 64 64 64 1
                    "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"${_kdt}\", \"${_kdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"has_mask\": 0, \"variant\": \"masked_prefill\""
                    "\"group\": \"attn_masked_prefill_${_kdt}_nomask_d${_hd}_g${_gh}\", \"config_id\": \"bm64_bn64_w4_s1\", \"num_stages\": 1, \"bench_ns\": 10000, \"is_default\": true"
                    "${_args_attn_masked_prefill}")
                if (_kdt STREQUAL "bf16")
                    set(_mp_mdts f16)
                else()
                    set(_mp_mdts f16 f32)
                endif()
                foreach (_mdt ${_mp_mdts})
                    flagos_iluvatar_add_mock_kernel("attn_masked_prefill_${_kdt}_m${_mdt}_d${_hd}_g${_gh}" "FLASH_ATTN_EXT"
                        "masked_attn_prefill_${_kdt}_m${_mdt}_d${_hd}_g${_gh}"
                        "experimental.masked_attn_decode_splitk::masked_attn_prefill_kernel" "attn_fwd_2d" 64 64 64 1
                        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"${_kdt}\", \"${_kdt}\", \"${_mdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"has_mask\": 1, \"variant\": \"masked_prefill\""
                        "\"group\": \"attn_masked_prefill_${_kdt}_m${_mdt}_d${_hd}_g${_gh}\", \"config_id\": \"bm64_bn64_w4_s1\", \"num_stages\": 1, \"bench_ns\": 11000, \"is_default\": true"
                        "${_args_attn_masked_prefill}")
                endforeach()
            endforeach()
        endforeach()
    endforeach()

    # 14e. FLASH_ATTN_EXT Scheduled dirKT + CoreX SME Prefill FlashAttention v2 (classify + schedule + prefill_v2)
    set(_args_attn_mask_classify_v2
        "{ \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_tile_type\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3_s1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_n_kv_blocks\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    foreach (_mdt f16 f32)
        flagos_iluvatar_add_mock_kernel("attn_mask_classify_v2_m${_mdt}" "FLASH_ATTN_EXT"
            "attn_mask_classify_v2_m${_mdt}"
            "experimental.masked_attn_decode_splitk::mask_tile_classify_v2_kernel" "attn_mask_classify_2d" 128 128 128 1
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_mdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"has_mask\": 1, \"variant\": \"mask_classify_v2\""
            "\"group\": \"attn_mask_classify_v2_m${_mdt}\", \"config_id\": \"bm128_bn128_w4_s1\", \"num_stages\": 1, \"bench_ns\": 2000, \"is_default\": true"
            "${_args_attn_mask_classify_v2}")
    endforeach()

    set(_args_attn_mask_schedule_v2
        "{ \"role\": \"attn_tile_type\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_zero_range\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_idx\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_n_kv_blocks\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    flagos_iluvatar_add_mock_kernel("attn_mask_schedule_v2" "FLASH_ATTN_EXT"
        "attn_mask_schedule_v2"
        "experimental.masked_attn_decode_splitk::mask_build_schedule_v2_kernel" "attn_mask_schedule_1d" 128 128 128 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"mask_schedule_v2\""
        "\"group\": \"attn_mask_schedule_v2\", \"config_id\": \"bm128_bn128_w1_s1\", \"num_stages\": 1, \"bench_ns\": 1000, \"is_default\": true"
        "${_args_attn_mask_schedule_v2}")

    set(_args_attn_masked_prefill_v2
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_sm_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"attn_zero_range\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_idx\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_s2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_s1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src2_s2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src2_s1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src3_s1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"dst_s1\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"dst_s2\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_q_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_kv_ctx\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"attn_n_kv_blocks\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    foreach (_kdt f16 bf16)
        foreach (_mdt f16 f32)
            foreach (_hd 64 128)
                foreach (_gh 1 2 4 8)
                    flagos_iluvatar_add_mock_kernel("attn_masked_prefill_v2_${_kdt}_m${_mdt}_d${_hd}_g${_gh}" "FLASH_ATTN_EXT"
                        "attn_masked_prefill_v2_${_kdt}_m${_mdt}_d${_hd}_g${_gh}"
                        "experimental.masked_attn_decode_splitk::masked_attn_prefill_v2_kernel" "attn_prefill_2d" 128 128 128 1
                        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"${_kdt}\", \"${_kdt}\", \"${_mdt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"group_head\": ${_gh}, \"has_mask\": 1, \"variant\": \"masked_prefill_v2\""
                        "\"group\": \"attn_masked_prefill_v2_${_kdt}_m${_mdt}_d${_hd}_g${_gh}\", \"config_id\": \"bm128_bn128_w8_s1\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
                        "${_args_attn_masked_prefill_v2}")
                endforeach()
            endforeach()
        endforeach()
    endforeach()

    # 15. Phase 1: DIV, CLAMP, SUM_ROWS, ARGSORT
    flagos_iluvatar_add_mock_kernel("div_f32_rank4" "DIV" "true_div_func_kernel_rank_4_f32"
        "flag_gems.runtime.backend._iluvatar.ops.div::true_div_func" "tiles_1d" 512 1 1 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"rank4\""
        "\"group\": \"div_f32_rank4\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 9000, \"is_default\": true"
        "${_args_pw_bin_r4}")

    set(_args_pw_clamp_r4
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"op_param_f32_0\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"op_param_f32_1\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    flagos_iluvatar_add_mock_kernel("clamp_f32_rank4" "CLAMP" "clamp_func_kernel_rank_4_f32"
        "flag_gems.ops.clamp::clamp_func" "tiles_1d" 512 1 1 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": true, \"max_ne\": 2147483647, \"variant\": \"rank4\""
        "\"group\": \"clamp_f32_rank4\", \"config_id\": \"t512_w4\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
        "${_args_pw_clamp_r4}")

    flagos_iluvatar_add_mock_kernel("sum_rows_f32_one_tile" "SUM_ROWS" "sum_dim_kernel_inner"
        "flag_gems.ops.sum::sum_dim_kernel_inner" "rows_1d" 64 1 64 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"one_tile\", \"shape_bucket\": { \"min_k\": 1, \"max_k\": 64 }"
        "\"group\": \"sum_rows_f32_one_tile\", \"config_id\": \"tn64_w4\", \"num_stages\": 1, \"bench_ns\": 6000, \"is_default\": true"
        "${_args_softmax}")
    flagos_iluvatar_add_mock_kernel("sum_rows_f32_multi_tile" "SUM_ROWS" "sum_dim_kernel_inner"
        "flag_gems.ops.sum::sum_dim_kernel_inner" "rows_1d" 1024 1 1024 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"multi_tile\""
        "\"group\": \"sum_rows_f32_multi_tile\", \"config_id\": \"tn1024_w4\", \"num_stages\": 1, \"bench_ns\": 9000, \"is_default\": true"
        "${_args_softmax}")

    set(_args_argsort
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ws_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_bs 16 64 128 256)
        foreach (_desc 0 1)
            if (_desc EQUAL 1)
                set(_dtag "desc")
            else()
                set(_dtag "asc")
            endif()
            flagos_iluvatar_add_mock_kernel("argsort_f32_${_dtag}_bs${_bs}" "ARGSORT" "sort_kernel_f32_${_dtag}"
                "flag_gems.ops.sort::sort_kernel (trial: runtime N)" "rows_1d" ${_bs} 1 ${_bs} 1
                "\"dtype_dst\": \"i32\", \"dtype_src\": [\"f32\"], \"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647, \"descending\": ${_desc}"
                "\"group\": \"argsort_f32_${_dtag}_bs${_bs}\", \"config_id\": \"bs${_bs}_w4\", \"num_stages\": 1, \"bench_ns\": 7000, \"is_default\": true"
                "${_args_argsort}")
        endforeach()
    endforeach()

    # 16. Phase 1: MUL_MAT_ID (MoE align + WNA16 Q4_0/Q8_0 + Dense F16/BF16/F32)
    set(_args_align_sing
        "{ \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_sorted_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_expert_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_num_padded_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_num_valid_tokens\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_align_s1
        "{ \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_tokens_cnts_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_num_experts\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"moe_num_valid_tokens\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"moe_sorted_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_expert_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_numel_sorted\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"moe_numel_experts\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_align_s2
        "{ \"role\": \"moe_tokens_cnts_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_num_experts\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_align_s3
        "{ \"role\": \"moe_num_padded_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_tokens_cnts_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_cumsum_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_num_experts\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    set(_args_align_s4
        "{ \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_sorted_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_expert_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_tokens_cnts_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_cumsum_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_num_experts\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"moe_num_valid_tokens\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")

    foreach (_bm 16 32 64)
        flagos_iluvatar_add_mock_kernel("moe_align_singleton_bm${_bm}" "MUL_MAT_ID" "_moe_align_block_size_singleton_bm${_bm}"
            "flaggems_vllm.ops.moe_align_block_size::_moe_align_block_size_singleton_kernel (trial: runtime num_routes)" "moe_align_routes_1d" ${_bm} ${_bm} 1 1
            "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"align_singleton\""
            "\"group\": \"moe_align_singleton_bm${_bm}\", \"config_id\": \"bm${_bm}_w2\", \"num_stages\": 1, \"bench_ns\": 3000, \"is_default\": true"
            "${_args_align_sing}")
    endforeach()

    flagos_iluvatar_add_mock_kernel("moe_align_stage1_tpt32" "MUL_MAT_ID" "moe_align_block_size_stage1_tpt32"
        "flaggems_vllm.ops.moe_align_block_size::moe_align_block_size_stage1 (trial: runtime dims)" "moe_align_experts_1d" 32 64 32 1
        "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"align_stage1\""
        "\"group\": \"moe_align_stage1_tpt32\", \"config_id\": \"tpt32_w4\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
        "${_args_align_s1}")
    flagos_iluvatar_add_mock_kernel("moe_align_stage1_tpt128" "MUL_MAT_ID" "moe_align_block_size_stage1_tpt128"
        "flaggems_vllm.ops.moe_align_block_size::moe_align_block_size_stage1 (trial: runtime dims)" "moe_align_experts_1d" 128 256 64 1
        "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"align_stage1\""
        "\"group\": \"moe_align_stage1_tpt128\", \"config_id\": \"tpt128_w4\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
        "${_args_align_s1}")
    flagos_iluvatar_add_mock_kernel("moe_align_stage1_tpt512" "MUL_MAT_ID" "moe_align_block_size_stage1_tpt512"
        "flaggems_vllm.ops.moe_align_block_size::moe_align_block_size_stage1 (trial: runtime dims)" "moe_align_experts_1d" 512 1024 256 1
        "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"align_stage1\""
        "\"group\": \"moe_align_stage1_tpt512\", \"config_id\": \"tpt512_w4\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
        "${_args_align_s1}")
    flagos_iluvatar_add_mock_kernel("moe_align_stage1_tpt2048" "MUL_MAT_ID" "moe_align_block_size_stage1_tpt2048"
        "flaggems_vllm.ops.moe_align_block_size::moe_align_block_size_stage1 (trial: runtime dims)" "moe_align_experts_1d" 2048 4096 1024 1
        "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"align_stage1\""
        "\"group\": \"moe_align_stage1_tpt2048\", \"config_id\": \"tpt2048_w4\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
        "${_args_align_s1}")

    flagos_iluvatar_add_mock_kernel("moe_align_stage2" "MUL_MAT_ID" "moe_align_block_size_stage2"
        "flaggems_vllm.ops.moe_align_block_size::moe_align_block_size_stage2 (trial: runtime num_experts)" "moe_align_experts_1d" 1 1 1 1
        "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"align_stage2\""
        "\"group\": \"moe_align_stage2\", \"config_id\": \"w2\", \"num_stages\": 1, \"bench_ns\": 3000, \"is_default\": true"
        "${_args_align_s2}")

    foreach (_np2 16 64 128 256)
        foreach (_bm 16 32 64)
            flagos_iluvatar_add_mock_kernel("moe_align_stage3_np${_np2}_bm${_bm}" "MUL_MAT_ID" "moe_align_block_size_stage3_bm${_bm}"
                "flaggems_vllm.ops.moe_align_block_size::moe_align_block_size_stage3 (trial: runtime num_experts)" "single_cta_1d" ${_np2} ${_bm} 1 1
                "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"align_stage3\""
                "\"group\": \"moe_align_stage3_np${_np2}_bm${_bm}\", \"config_id\": \"np${_np2}_bm${_bm}_w4\", \"num_stages\": 1, \"bench_ns\": 3000, \"is_default\": true"
                "${_args_align_s3}")
        endforeach()
    endforeach()

    foreach (_tpt 32 128 512 2048)
        foreach (_bm 16 32 64)
            flagos_iluvatar_add_mock_kernel("moe_align_stage4_tpt${_tpt}_bm${_bm}" "MUL_MAT_ID" "moe_align_block_size_stage4_tpt${_tpt}_bm${_bm}"
                "flaggems_vllm.ops.moe_align_block_size::moe_align_block_size_stage4 (trial: runtime num_experts)" "moe_align_experts_1d" ${_tpt} ${_bm} 1 1
                "\"dtype_dst\": \"i32\", \"dtype_src\": [\"i32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"align_stage4\""
                "\"group\": \"moe_align_stage4_tpt${_tpt}_bm${_bm}\", \"config_id\": \"tpt${_tpt}_bm${_bm}_w4\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true"
                "${_args_align_s4}")
        endforeach()
    endforeach()

    set(_args_moe_wna16
        "{ \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_sorted_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_expert_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_num_padded_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"moe_em\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"moe_num_valid_tokens\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_se\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_sk\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_sn\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_qdt q4_0 q8_0)
        if (_qdt STREQUAL "q4_0")
            set(_qtag "q4")
            set(_qbits 4)
        else()
            set(_qtag "q8")
            set(_qbits 8)
        endif()
        foreach (_tk 1 2 4 6 8 10)
            flagos_iluvatar_add_mock_kernel("moe_wna16_${_qdt}_tk${_tk}" "MUL_MAT_ID" "fused_moe_kernel_gptq_awq_${_qtag}_tk${_tk}_bm16"
                "flag_gems.fused.fused_moe::fused_moe_kernel_gptq_awq (trial: runtime N,K)" "moe_gemm_1d" 16 16 64 32
                "\"dtype_dst\": \"f16\", \"dtype_src\": [\"${_qdt}\", \"f16\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"wna16\", \"top_k\": ${_tk}, \"quant_bits\": ${_qbits}, \"group_size\": 32"
                "\"group\": \"moe_wna16_${_qdt}_tk${_tk}\", \"config_id\": \"bm16_bn64_bk32_w4_s2\", \"num_stages\": 2, \"bench_ns\": 14000, \"is_default\": true"
                "${_args_moe_wna16}")
        endforeach()
    endforeach()

    set(_args_moe_wna16_words
        "{ \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_expert_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_se\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_sn\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_tk 1 2 4 6 8 10)
        flagos_iluvatar_add_mock_kernel("moe_wna16_words_q4_0_tk${_tk}_k512" "MUL_MAT_ID" "w4a16_words_kernel_tk${_tk}_bn8"
            "experimental.mentor_w4a16_words::w4a16_words_kernel" "moe_words_2d" 8 1 8 512
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_0\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"wna16_words\", \"top_k\": ${_tk}, \"quant_bits\": 4, \"group_size\": 32, \"even_k\": 1, \"shape_bucket\": { \"min_m\": 1, \"max_m\": 2147483647 }"
            "\"group\": \"moe_wna16_words_q4_0_tk${_tk}_k512\", \"config_id\": \"bn8_w64_nw4\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
            "${_args_moe_wna16_words}")
        flagos_iluvatar_add_mock_kernel("moe_wna16_words_q4_0_tk${_tk}_gen" "MUL_MAT_ID" "w4a16_words_kernel_tk${_tk}_bn8"
            "experimental.mentor_w4a16_words::w4a16_words_kernel" "moe_words_2d" 8 1 8 32
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_0\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"wna16_words\", \"top_k\": ${_tk}, \"quant_bits\": 4, \"group_size\": 32, \"even_k\": 0, \"shape_bucket\": { \"min_m\": 1, \"max_m\": 2147483647 }"
            "\"group\": \"moe_wna16_words_q4_0_tk${_tk}_gen\", \"config_id\": \"bn8_w32_nw4\", \"num_stages\": 1, \"bench_ns\": 9000, \"is_default\": true"
            "${_args_moe_wna16_words}")
    endforeach()

    set(_args_moe_dense
        "{ \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_sorted_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_expert_ids_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_num_padded_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"mm_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mm_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"moe_em\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"moe_num_valid_tokens\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_dt f16 bf16 f32)
        foreach (_tk 1 2 4 8)
            flagos_iluvatar_add_mock_kernel("moe_dense_${_dt}_tk${_tk}" "MUL_MAT_ID" "fused_moe_kernel_${_dt}_tk${_tk}_bm16"
                "flag_gems.fused.fused_moe::fused_moe_kernel" "moe_gemm_1d" 16 16 64 32
                "\"dtype_dst\": \"f32\", \"dtype_src\": [\"${_dt}\", \"${_dt}\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"dense\", \"top_k\": ${_tk}"
                "\"group\": \"moe_dense_${_dt}_tk${_tk}\", \"config_id\": \"bm16_bn64_bk32_w4_s2\", \"num_stages\": 2, \"bench_ns\": 16000, \"is_default\": true"
                "${_args_moe_dense}")
        endforeach()
    endforeach()

    # 17. Phase 2: GATED_DELTA_NET, SSM_CONV, M-RoPE / IMRoPE, L2_NORM
    set(_args_gdn
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src2\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"gdn_beta_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"gdn_state_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"gdn_final_state_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"gdn_scale\", \"kind\": \"f32\", \"bytes\": 4 }, { \"role\": \"gdn_t\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_h\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_hv\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_k\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"gdn_v\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src2_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src3_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"gdn_bs3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"gdn_bs2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"gdn_bs1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"gdn_ss3\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"gdn_ss2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"gdn_ss1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"gdn_ss0\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_bk 64 128 256)
        flagos_iluvatar_add_mock_kernel("gdn_recurrent_f32_bk${_bk}" "GATED_DELTA_NET" "_recurrent_gdn_kernel_bv16"
            "flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule::_recurrent_gdn_kernel (trial: runtime dims/strides)" "gdn_recurrent_1d" ${_bk} 1 16 ${_bk}
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": ${_bk}, \"variant\": \"recurrent\""
            "\"group\": \"gdn_recurrent_f32_bk${_bk}\", \"config_id\": \"bk${_bk}_bv16_w1\", \"num_stages\": 1, \"bench_ns\": 12000, \"is_default\": true"
            "${_args_gdn}")
    endforeach()

    set(_args_ssm_conv
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"conv_n\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"conv_in_w\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"conv_c\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"conv_out_w\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"src0_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src0_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s1\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"src1_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s2\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s0\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"dst_s1\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    foreach (_cw 2 3 4)
        flagos_iluvatar_add_mock_kernel("ssm_conv_f32_w${_cw}" "SSM_CONV" "conv_depthwise2d_forward_kernel_w${_cw}"
            "flag_gems.runtime.backend._iluvatar.ops.conv_depthwise2d::conv_depthwise2d_forward_kernel (trial: runtime dims/strides)" "ssm_conv_2d" 64 16 64 ${_cw}
            "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], \"contiguous\": false, \"same_shape\": false, \"max_ne\": 2147483647, \"conv_width\": ${_cw}, \"variant\": \"depthwise2d\""
            "\"group\": \"ssm_conv_f32_w${_cw}\", \"config_id\": \"bm16_oc64_w4\", \"num_stages\": 1, \"bench_ns\": 8000, \"is_default\": true"
            "${_args_ssm_conv}")
    endforeach()

    set(_args_mrope
        "{ \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"rope_cos_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"rope_seq_len\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mrope_n_heads\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mrope_head_size\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mrope_st\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mrope_sh\", \"kind\": \"i32\", \"bytes\": 4 }, { \"role\": \"mrope_sw\", \"kind\": \"i32\", \"bytes\": 4 }, ${_scratch_args}")
    foreach (_dt f32 f16)
        foreach (_hd 32 64 128 256)
            foreach (_iv 0 1)
                if (_iv EQUAL 1)
                    set(_itag "imrope")
                else()
                    set(_itag "mrope")
                endif()
                flagos_iluvatar_add_mock_kernel("rope_${_itag}_${_dt}_d${_hd}" "ROPE" "_mrope_key_tail_kernel_${_dt}_d${_hd}_${_itag}"
                    "flag_gems.fused.mrope::_mrope_key_tail_kernel (trial: runtime dims/sections)" "mrope_2d" ${_hd} 1 ${_hd} 1
                    "\"dtype_dst\": \"${_dt}\", \"dtype_src\": [\"${_dt}\", \"i32\"], \"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647, \"head_dim\": ${_hd}, \"mrope_interleaved\": ${_iv}, \"variant\": \"mrope\""
                    "\"group\": \"rope_${_itag}_${_dt}_d${_hd}\", \"config_id\": \"w4\", \"num_stages\": 1, \"bench_ns\": 7000, \"is_default\": true"
                    "${_args_mrope}")
            endforeach()
        endforeach()
    endforeach()

    set(_args_l2_norm
        "{ \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"ws_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"nrows\", \"kind\": \"i64\", \"bytes\": 8 }, { \"role\": \"ne0\", \"kind\": \"i64\", \"bytes\": 8 }, ${_scratch_args}")
    flagos_iluvatar_add_mock_kernel("l2_norm_f32_norm" "L2_NORM" "l2_norm_kernel"
        "flag_gems.ops.vector_norm::l2_norm_kernel" "l2_norm_1d" 128 4 128 1
        "\"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": true, \"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"norm\""
        "\"group\": \"l2_norm_f32_norm\", \"config_id\": \"bm4_bn128_w4\", \"num_stages\": 1, \"bench_ns\": 6000, \"is_default\": true"
        "${_args_l2_norm}")

    file(WRITE "${FLAGOS_ILUVATAR_MOCK_BUNDLE_DIR}/manifest.json"
"{
  \"schema_version\": 2,
  \"target\": { \"backend\": \"corex\", \"arch\": \"ivcore11\", \"cc_major\": 7, \"cc_minor\": 1, \"warp_size\": 64 },
  \"compiler\": { \"name\": \"flagtree-triton\", \"version\": \"host-mock\", \"api\": \"triton.compile\" },
  \"flaggems\": { \"backend\": \"_iluvatar\", \"commit\": \"27dc16d-host-mock\", \"ext_commit\": \"5cb76c6-host-mock\", \"runtime_dim_shim\": \"ast_strip_non_tile_constexpr_v1_trial\", \"autotune_mode\": \"multi-config\" },
  \"kernels\": [
${_mock_entries}
  ]
}
")
endif()
