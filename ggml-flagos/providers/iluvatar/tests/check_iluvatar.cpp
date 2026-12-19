// Standalone checks for the FlagOS Iluvatar BI-V150 provider:
// - SHA-256 test vectors
// - C11 plugin loader negative matrix (5 malformed fake C11 plugins + missing file)
// - Manifest v1 positive & negative validation + GGML_FLAGOS_KERNEL_DIR path resolution
// - Live provider checks (--expect-device / --expect-none): identity/profile/caps,
//   buffer_clear, nonzero-offset views, D2D copy, synchronize, 5-case ggml_backend_sched
//   acceptance/rejection/split suite, GGML_FLAGOS_DISABLE_OPS, and host-only GGML_FLAGOS_STATS.

#include "ggml-flagos.h"
#include "flagos-registry.h"
#include "core/flagos-core-diagnostics.h"
#include "core/flagos-core-plan.h"
#include "providers/iluvatar/core/flagos-iluvatar-api.h"
#include "providers/iluvatar/core/flagos-iluvatar-loader.h"
#include "providers/iluvatar/core/flagos-iluvatar-manifest.h"
#include "providers/iluvatar/core/flagos-iluvatar-weights.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

void write_file_str(const std::string & path, const std::string & content) {
    std::ofstream ofs(path, std::ios::binary);
    CHECK(ofs.good());
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    CHECK(ofs.good());
}

void mkdir_p(const std::string & path) {
    size_t pos = 0;
    while ((pos = path.find('/', pos + 1)) != std::string::npos) {
        ::mkdir(path.substr(0, pos).c_str(), 0700);
    }
    ::mkdir(path.c_str(), 0700);
}

std::string make_manifest_json(int schema_version, const std::string & arch, int warp_size,
                               const std::string & artifact, const std::string & sha256) {
    return std::string("{\n") +
           "  \"schema_version\": " + std::to_string(schema_version) + ",\n" +
           "  \"target\": { \"backend\": \"corex\", \"arch\": \"" + arch +
           "\", \"cc_major\": 7, \"cc_minor\": 1, \"warp_size\": " + std::to_string(warp_size) + " },\n" +
           "  \"compiler\": { \"name\": \"flagtree-triton\", \"version\": \"3.6\", \"api\": \"triton.compile\" },\n" +
           "  \"flaggems\": { \"backend\": \"_iluvatar\", \"commit\": \"86abef55\", \"autotune_mode\": \"offline\" },\n" +
           "  \"kernels\": [\n" +
           "    {\n" +
           "      \"id\": \"add_f32_rank1\",\n" +
           "      \"op\": \"ADD\",\n" +
           "      \"artifact\": \"" + artifact + "\",\n" +
           "      \"format\": \"cubin\",\n" +
           "      \"sha256\": \"" + sha256 + "\",\n" +
           "      \"symbol\": \"add_func_kernel_rank_1_f32\",\n" +
           "      \"kernel_source\": \"flag_gems.ops.add::add_func\",\n" +
           "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f32\"], "
           "\"contiguous\": true, \"same_shape\": true, \"max_ne\": 2147483647, \"variant\": \"rank1\", "
           "\"shape_bucket\": { \"min_ne\": 1, \"max_ne\": 65536 } },\n" +
           "      \"tune\": { \"group\": \"add_f32_rank1\", \"config_id\": \"t512_w4\", \"num_stages\": 1, "
           "\"bench_ns\": 10000, \"is_default\": true },\n" +
           "      \"launch\": { \"grid_mode\": \"tiles_1d\", \"block_x\": 256, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 4, "
           "\"num_ctas\": 1, \"block_elems\": 512, \"tile_m\": 1, \"tile_n\": 1, \"tile_k\": 1, \"shared_mem_bytes\": 0, "
           "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, "
           "\"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n" +
           "      \"args\": [\n" +
           "        { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 },\n" +
           "        { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 },\n" +
           "        { \"role\": \"const_f32_1\", \"kind\": \"f32\", \"bytes\": 4 },\n" +
           "        { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 },\n" +
           "        { \"role\": \"nelements\", \"kind\": \"i64\", \"bytes\": 8 },\n" +
           "        { \"role\": \"tiles_per_cta\", \"kind\": \"i32\", \"bytes\": 4 }\n" +
           "      ]\n" +
           "    }\n" +
           "  ]\n" +
           "}\n";
}

void test_sha256_vectors() {
    CHECK(iluvatar_sha256_hex(nullptr, 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const uint8_t abc[3] = { 'a', 'b', 'c' };
    CHECK(iluvatar_sha256_hex(abc, 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
}

void test_loader_negative_matrix() {
    const std::string dir    = FLAGOS_ILUVATAR_TEST_PLUGIN_DIR;
    const std::string suffix = FLAGOS_ILUVATAR_TEST_PLUGIN_SUFFIX;
    iluvatar_plugin * plugin = nullptr;
    std::string       detail;

    CHECK(iluvatar_plugin_load("/nonexistent/flagos-iluvatar-missing.so", &plugin, &detail) ==
          iluvatar_load_result::not_found);
    CHECK(plugin == nullptr && !detail.empty());

    CHECK(iluvatar_plugin_load((dir + "/no-entry" + suffix).c_str(), &plugin, &detail) ==
          iluvatar_load_result::no_entry);
    CHECK(plugin == nullptr && !detail.empty());

    CHECK(iluvatar_plugin_load((dir + "/bad-version" + suffix).c_str(), &plugin, &detail) ==
          iluvatar_load_result::bad_version);
    CHECK(plugin == nullptr && detail.find("api_version") != std::string::npos);

    CHECK(iluvatar_plugin_load((dir + "/short-struct" + suffix).c_str(), &plugin, &detail) ==
          iluvatar_load_result::short_struct);
    CHECK(plugin == nullptr && detail.find("struct_size") != std::string::npos);

    CHECK(iluvatar_plugin_load((dir + "/null-member" + suffix).c_str(), &plugin, &detail) ==
          iluvatar_load_result::null_member);
    CHECK(plugin == nullptr && detail.find("launch_batch") != std::string::npos);

    CHECK(iluvatar_plugin_load((dir + "/no-device" + suffix).c_str(), &plugin, &detail) ==
          iluvatar_load_result::no_device);
    CHECK(plugin == nullptr && !detail.empty());
}

void test_manifest_validation_and_resolution() {
    const std::string root   = "/tmp/flagos-iluvatar-manifest-test-" + std::to_string(::getpid());
    const std::string nested = root + "/iluvatar/ivcore11";
    mkdir_p(nested);

    const std::string cubin_payload = "\x7f" "ELF-test-cubin-payload";
    const std::string cubin_path    = nested + "/add_f32_contig_bs256.cubin";
    write_file_str(cubin_path, cubin_payload);
    const std::string good_sha = iluvatar_sha256_hex(reinterpret_cast<const uint8_t *>(cubin_payload.data()),
                                                     cubin_payload.size());

    const std::string mpath = nested + "/manifest.json";
    write_file_str(mpath, make_manifest_json(2, "ivcore11", 64, "add_f32_contig_bs256.cubin", good_sha));

    // Positive load (schema_version 2 + FlagGems metadata + shape_bucket + tune)
    iluvatar_manifest m;
    std::string       detail;
    CHECK(iluvatar_manifest_load(mpath, "ivcore11", 64, &m, &detail));
    CHECK(m.schema_version == 2 && m.target_arch == "ivcore11" && m.target_warp_size == 64);
    CHECK(m.compiler_api == "triton.compile" && m.flaggems_backend == "_iluvatar" && m.flaggems_commit == "86abef55");
    CHECK(m.kernels.size() == 1);
    CHECK(m.kernels[0].id == "add_f32_rank1" && m.kernels[0].args.size() == 6);
    CHECK(m.kernels[0].kernel_source == "flag_gems.ops.add::add_func");
    CHECK(m.kernels[0].contract.shape_bucket.min_ne == 1 && m.kernels[0].contract.shape_bucket.max_ne == 65536);
    CHECK(m.kernels[0].tune.group == "add_f32_rank1" && m.kernels[0].tune.bench_ns == 10000 && m.kernels[0].tune.is_default);
    CHECK(m.kernels[0].artifact_bytes.size() == cubin_payload.size());

    // Env resolution: nested root under GGML_FLAGOS_KERNEL_DIR
    const char * saved_env = std::getenv("GGML_FLAGOS_KERNEL_DIR");
    std::string  saved_val = saved_env != nullptr ? std::string(saved_env) : std::string();
    const bool   had_env   = saved_env != nullptr;

    setenv("GGML_FLAGOS_KERNEL_DIR", root.c_str(), 1);
    CHECK(iluvatar_resolve_manifest_path("/unused/libflagos-provider-iluvatar.so", "ivcore11") == mpath);
    setenv("GGML_FLAGOS_KERNEL_DIR", nested.c_str(), 1);
    CHECK(iluvatar_resolve_manifest_path("/unused/libflagos-provider-iluvatar.so", "ivcore11") == mpath);

    if (had_env) {
        setenv("GGML_FLAGOS_KERNEL_DIR", saved_val.c_str(), 1);
    } else {
        unsetenv("GGML_FLAGOS_KERNEL_DIR");
    }

    // Negative manifest checks (including rejecting legacy schema_version 1 bundles)
    const std::string bad_path = nested + "/bad.json";

    write_file_str(bad_path, make_manifest_json(1, "ivcore11", 64, "add_f32_contig_bs256.cubin", good_sha));
    CHECK(!iluvatar_manifest_load(bad_path, "ivcore11", 64, &m, &detail));
    CHECK(detail.find("expected 2") != std::string::npos);

    write_file_str(bad_path, make_manifest_json(2, "ivcore10", 64, "add_f32_contig_bs256.cubin", good_sha));
    CHECK(!iluvatar_manifest_load(bad_path, "ivcore11", 64, &m, &detail));

    write_file_str(bad_path, make_manifest_json(2, "ivcore11", 32, "add_f32_contig_bs256.cubin", good_sha));
    CHECK(!iluvatar_manifest_load(bad_path, "ivcore11", 64, &m, &detail));

    write_file_str(bad_path, make_manifest_json(2, "ivcore11", 64, "add_f32_contig_bs256.cubin",
                                                "0000000000000000000000000000000000000000000000000000000000000000"));
    CHECK(!iluvatar_manifest_load(bad_path, "ivcore11", 64, &m, &detail));
    CHECK(detail.find("sha256") != std::string::npos);

    write_file_str(bad_path, make_manifest_json(2, "ivcore11", 64, "../escape.cubin", good_sha));
    CHECK(!iluvatar_manifest_load(bad_path, "ivcore11", 64, &m, &detail));

    write_file_str(bad_path, make_manifest_json(2, "ivcore11", 64, "missing.cubin", good_sha));
    CHECK(!iluvatar_manifest_load(bad_path, "ivcore11", 64, &m, &detail));

    std::remove(bad_path.c_str());
    std::remove(mpath.c_str());
    std::remove(cubin_path.c_str());
    ::rmdir(nested.c_str());
    ::rmdir((root + "/iluvatar").c_str());
    ::rmdir(root.c_str());
}

void test_manifest_phase1_phase2_and_weight_repack() {
    // 1. Verify manifest v2 parsing for Phase 1 & Phase 2 metadata/dtypes/ops/contracts.
    const std::string root   = "/tmp/flagos-iluvatar-manifest-p12-" + std::to_string(::getpid());
    const std::string nested = root + "/iluvatar/ivcore11";
    mkdir_p(nested);
    const std::string payload = "\x7f" "ELF-p12";
    const std::string cpath   = nested + "/k.cubin";
    write_file_str(cpath, payload);
    const std::string sha = iluvatar_sha256_hex(reinterpret_cast<const uint8_t *>(payload.data()), payload.size());
    const std::string mpath = nested + "/manifest.json";
    const std::string mjson = std::string("{\n") +
        "  \"schema_version\": 2,\n"
        "  \"target\": { \"backend\": \"corex\", \"arch\": \"ivcore11\", \"cc_major\": 7, \"cc_minor\": 1, \"warp_size\": 64 },\n"
        "  \"compiler\": { \"name\": \"flagtree-triton\", \"version\": \"3.6\", \"api\": \"triton.compile\" },\n"
        "  \"flaggems\": { \"backend\": \"_iluvatar\", \"commit\": \"27dc16d\", \"ext_commit\": \"5cb76c6\", "
        "\"runtime_dim_shim\": \"ast_strip_non_tile_constexpr_v1_trial\", \"autotune_mode\": \"offline\" },\n"
        "  \"kernels\": [\n"
        "    {\n"
        "      \"id\": \"moe_q4\", \"op\": \"MUL_MAT_ID\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"fused_moe_kernel_gptq_awq\", \"kernel_source\": \"fg::moe\",\n"
        "      \"contract\": { \"dtype_dst\": \"f16\", \"dtype_src\": [\"q4_0\", \"f16\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"wna16\", \"top_k\": 8, \"quant_bits\": 4, \"group_size\": 32 },\n"
        "      \"tune\": { \"group\": \"g1\", \"config_id\": \"c1\", \"num_stages\": 2, \"bench_ns\": 1000, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"moe_gemm_1d\", \"block_x\": 256, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 4, "
        "\"num_ctas\": 1, \"block_elems\": 16, \"tile_m\": 16, \"tile_n\": 64, \"tile_k\": 32, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_ptr\", \"kind\": \"ptr\", \"bytes\": 8 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"moe_q4_words\", \"op\": \"MUL_MAT_ID\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"w4a16_words_kernel_tk1_bn8\", \"kernel_source\": \"exp::words\",\n"
        "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_0\", \"f32\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"wna16_words\", \"top_k\": 1, \"quant_bits\": 4, \"group_size\": 32, \"even_k\": 1 },\n"
        "      \"tune\": { \"group\": \"g3\", \"config_id\": \"c3\", \"num_stages\": 1, \"bench_ns\": 800, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"moe_words_2d\", \"block_x\": 256, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 4, "
        "\"num_ctas\": 1, \"block_elems\": 8, \"tile_m\": 1, \"tile_n\": 8, \"tile_k\": 512, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"gdn\", \"op\": \"GATED_DELTA_NET\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"_recurrent_gdn_kernel\", \"kernel_source\": \"fg_vllm::gdn\",\n"
        "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": 128, \"variant\": \"recurrent\" },\n"
        "      \"tune\": { \"group\": \"g2\", \"config_id\": \"c2\", \"num_stages\": 1, \"bench_ns\": 2000, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"gdn_recurrent_1d\", \"block_x\": 64, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 1, "
        "\"num_ctas\": 1, \"block_elems\": 128, \"tile_m\": 1, \"tile_n\": 16, \"tile_k\": 128, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"gdn_beta_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"gdn_scale\", \"kind\": \"f32\", \"bytes\": 4 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"attn_msplitk\", \"op\": \"FLASH_ATTN_EXT\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"masked_attn_decode_splitk_f16_mf16_d128_g4_sk8\", \"kernel_source\": \"exp::masked_attn\",\n"
        "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f16\", \"f16\", \"f16\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": 128, \"group_head\": 4, \"split_k\": 8, \"has_mask\": 1, \"variant\": \"masked_decode_splitk\" },\n"
        "      \"tune\": { \"group\": \"g4\", \"config_id\": \"bkv64_w4_s1\", \"num_stages\": 1, \"bench_ns\": 12000, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"attn_masked_decode_2d\", \"block_x\": 256, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 4, "
        "\"num_ctas\": 1, \"block_elems\": 64, \"tile_m\": 1, \"tile_n\": 64, \"tile_k\": 1, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_kv_ctx\", \"kind\": \"i32\", \"bytes\": 4 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"attn_mreduce\", \"op\": \"FLASH_ATTN_EXT\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"masked_attn_decode_reduce_d128_sk8\", \"kernel_source\": \"exp::masked_attn\",\n"
        "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": 128, \"split_k\": 8, \"variant\": \"masked_decode_reduce\" },\n"
        "      \"tune\": { \"group\": \"g5\", \"config_id\": \"w4_s1\", \"num_stages\": 1, \"bench_ns\": 3000, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"attn_masked_reduce_1d\", \"block_x\": 256, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 4, "
        "\"num_ctas\": 1, \"block_elems\": 128, \"tile_m\": 1, \"tile_n\": 128, \"tile_k\": 1, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"attn_partial_out_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"w4a16_dense_fp16_q4_0_m1_k1024\", \"op\": \"MUL_MAT\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"w4a16_dense_fp16_valu_kernel_m1_bn8\", \"kernel_source\": \"exp::w4a16_dense_fp16\",\n"
        "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [\"q4_0\", \"f32\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"wna16_dense_fp16\", \"quant_bits\": 4, \"group_size\": 32, \"even_k\": 1, "
        "\"shape_bucket\": { \"min_m\": 1, \"max_m\": 1 } },\n"
        "      \"tune\": { \"group\": \"g6\", \"config_id\": \"bn8_w128_nw4_ef1\", \"num_stages\": 1, \"bench_ns\": 6000, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"mv_1d\", \"block_x\": 256, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 4, "
        "\"num_ctas\": 1, \"block_elems\": 8, \"tile_m\": 1, \"tile_n\": 8, \"tile_k\": 1024, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"dequant_q4_0_f16_evenk\", \"op\": \"MUL_MAT\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"dequant_q4_0_to_f16_kernel_bn16_bk128\", \"kernel_source\": \"exp::dequant_q4_0_f16\",\n"
        "      \"contract\": { \"dtype_dst\": \"f16\", \"dtype_src\": [\"q4_0\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"dequant_q4_0_f16\", \"quant_bits\": 4, \"group_size\": 32, \"even_k\": 1 },\n"
        "      \"tune\": { \"group\": \"g7\", \"config_id\": \"bn16_bk128_w4_s2_ev1\", \"num_stages\": 2, \"bench_ns\": 5000, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"dequant_q4_2d\", \"block_x\": 256, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 4, "
        "\"num_ctas\": 1, \"block_elems\": 128, \"tile_m\": 1, \"tile_n\": 16, \"tile_k\": 128, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"moe_b_scale_ptr\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"mv_ws_f16_f32_m2_evenk\", \"op\": \"MUL_MAT\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"mv_ws_valu_kernel_f16_m2_bn16\", \"kernel_source\": \"exp::mv_ws\",\n"
        "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [\"f16\", \"f32\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"mv_ws\", \"even_k\": 1, "
        "\"shape_bucket\": { \"min_m\": 2, \"max_m\": 2 } },\n"
        "      \"tune\": { \"group\": \"g8\", \"config_id\": \"bn16_bk256_w8_s2\", \"num_stages\": 2, \"bench_ns\": 8500, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"mv_1d\", \"block_x\": 512, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 8, "
        "\"num_ctas\": 1, \"block_elems\": 256, \"tile_m\": 2, \"tile_n\": 16, \"tile_k\": 256, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"src1\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"attn_mask_classify_v2_mf16\", \"op\": \"FLASH_ATTN_EXT\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"attn_mask_classify_v2_mf16\", \"kernel_source\": \"exp::prefill_v2\",\n"
        "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [\"f16\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"has_mask\": 1, \"variant\": \"mask_classify_v2\" },\n"
        "      \"tune\": { \"group\": \"g9\", \"config_id\": \"bm128_bn128_w4_s1\", \"num_stages\": 1, \"bench_ns\": 2000, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"attn_mask_classify_2d\", \"block_x\": 256, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 4, "
        "\"num_ctas\": 1, \"block_elems\": 128, \"tile_m\": 128, \"tile_n\": 128, \"tile_k\": 1, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"src3\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_tile_type\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_n_kv_blocks\", \"kind\": \"i32\", \"bytes\": 4 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"attn_mask_schedule_v2\", \"op\": \"FLASH_ATTN_EXT\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"attn_mask_schedule_v2\", \"kernel_source\": \"exp::prefill_v2\",\n"
        "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"variant\": \"mask_schedule_v2\" },\n"
        "      \"tune\": { \"group\": \"g10\", \"config_id\": \"bm128_bn128_w1_s1\", \"num_stages\": 1, \"bench_ns\": 1000, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"attn_mask_schedule_1d\", \"block_x\": 64, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 1, "
        "\"num_ctas\": 1, \"block_elems\": 128, \"tile_m\": 128, \"tile_n\": 128, \"tile_k\": 1, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"attn_tile_type\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_zero_range\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_idx\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_n_kv_blocks\", \"kind\": \"i32\", \"bytes\": 4 } ]\n"
        "    },\n"
        "    {\n"
        "      \"id\": \"attn_masked_prefill_v2_f16_mf16_d128_g4\", \"op\": \"FLASH_ATTN_EXT\", \"artifact\": \"k.cubin\", \"format\": \"cubin\", "
        "\"sha256\": \"" + sha + "\", \"symbol\": \"attn_masked_prefill_v2_f16_mf16_d128_g4\", \"kernel_source\": \"exp::prefill_v2\",\n"
        "      \"contract\": { \"dtype_dst\": \"f32\", \"dtype_src\": [\"f32\", \"f16\", \"f16\", \"f16\"], \"contiguous\": false, "
        "\"same_shape\": false, \"max_ne\": 2147483647, \"head_dim\": 128, \"group_head\": 4, \"has_mask\": 1, \"variant\": \"masked_prefill_v2\" },\n"
        "      \"tune\": { \"group\": \"g11\", \"config_id\": \"bm128_bn128_w8_s1\", \"num_stages\": 1, \"bench_ns\": 4000, \"is_default\": true },\n"
        "      \"launch\": { \"grid_mode\": \"attn_prefill_2d\", \"block_x\": 512, \"block_y\": 1, \"block_z\": 1, \"num_warps\": 8, "
        "\"num_ctas\": 1, \"block_elems\": 128, \"tile_m\": 128, \"tile_n\": 128, \"tile_k\": 1, \"shared_mem_bytes\": 0, "
        "\"global_scratch_bytes\": 0, \"global_scratch_align\": 1, \"profile_scratch_bytes\": 0, \"profile_scratch_align\": 1 },\n"
        "      \"args\": [ { \"role\": \"src0\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_zero_range\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"attn_partial_idx\", \"kind\": \"ptr\", \"bytes\": 8 }, { \"role\": \"dst\", \"kind\": \"ptr\", \"bytes\": 8 } ]\n"
        "    }\n"
        "  ]\n"
        "}\n";
    write_file_str(mpath, mjson);

    iluvatar_manifest m;
    std::string       detail;
    CHECK(iluvatar_manifest_load(mpath, "ivcore11", 64, &m, &detail));
    CHECK(m.flaggems_ext_commit == "5cb76c6");
    CHECK(m.runtime_dim_shim == "ast_strip_non_tile_constexpr_v1_trial");
    CHECK(m.kernels.size() == 11);
    CHECK(m.kernels[0].op == GGML_OP_MUL_MAT_ID && m.kernels[0].contract.dtype_src[0] == GGML_TYPE_Q4_0);
    CHECK(m.kernels[0].contract.top_k == 8 && m.kernels[0].contract.quant_bits == 4 && m.kernels[0].contract.group_size == 32);
    CHECK(m.kernels[1].op == GGML_OP_MUL_MAT_ID && m.kernels[1].launch.grid_mode == iluvatar_grid_mode::moe_words_2d);
    CHECK(m.kernels[1].contract.variant == "wna16_words" && m.kernels[1].contract.even_k == 1);
    CHECK(m.kernels[1].contract.dtype_dst == GGML_TYPE_F32 && m.kernels[1].contract.dtype_src.size() == 2 &&
          m.kernels[1].contract.dtype_src[0] == GGML_TYPE_Q4_0 && m.kernels[1].contract.dtype_src[1] == GGML_TYPE_F32);
    CHECK(m.kernels[2].op == GGML_OP_GATED_DELTA_NET && m.kernels[2].launch.grid_mode == iluvatar_grid_mode::gdn_recurrent_1d);
    CHECK(m.kernels[3].op == GGML_OP_FLASH_ATTN_EXT && m.kernels[3].launch.grid_mode == iluvatar_grid_mode::attn_masked_decode_2d);
    CHECK(m.kernels[3].contract.variant == "masked_decode_splitk" && m.kernels[3].contract.head_dim == 128 &&
          m.kernels[3].contract.group_head == 4 && m.kernels[3].contract.split_k == 8 && m.kernels[3].contract.has_mask == 1);
    CHECK(m.kernels[4].op == GGML_OP_FLASH_ATTN_EXT && m.kernels[4].launch.grid_mode == iluvatar_grid_mode::attn_masked_reduce_1d);
    CHECK(m.kernels[4].contract.variant == "masked_decode_reduce" && m.kernels[4].contract.head_dim == 128 &&
          m.kernels[4].contract.split_k == 8);
    CHECK(m.kernels[5].op == GGML_OP_MUL_MAT && m.kernels[5].launch.grid_mode == iluvatar_grid_mode::mv_1d);
    CHECK(m.kernels[5].contract.variant == "wna16_dense_fp16" && m.kernels[5].contract.quant_bits == 4 &&
          m.kernels[5].contract.group_size == 32 && m.kernels[5].contract.even_k == 1 &&
          m.kernels[5].contract.shape_bucket.min_m == 1 && m.kernels[5].contract.shape_bucket.max_m == 1);
    CHECK(m.kernels[6].op == GGML_OP_MUL_MAT && m.kernels[6].launch.grid_mode == iluvatar_grid_mode::dequant_q4_2d);
    CHECK(m.kernels[6].contract.variant == "dequant_q4_0_f16" && m.kernels[6].contract.dtype_dst == GGML_TYPE_F16 &&
          m.kernels[6].contract.dtype_src.size() == 1 && m.kernels[6].contract.dtype_src[0] == GGML_TYPE_Q4_0 &&
          m.kernels[6].contract.even_k == 1 && m.kernels[6].launch.tile_n == 16 && m.kernels[6].launch.tile_k == 128);
    CHECK(m.kernels[7].op == GGML_OP_MUL_MAT && m.kernels[7].launch.grid_mode == iluvatar_grid_mode::mv_1d);
    CHECK(m.kernels[7].contract.variant == "mv_ws" && m.kernels[7].contract.dtype_dst == GGML_TYPE_F32 &&
          m.kernels[7].contract.dtype_src.size() == 2 && m.kernels[7].contract.dtype_src[0] == GGML_TYPE_F16 &&
          m.kernels[7].contract.dtype_src[1] == GGML_TYPE_F32 && m.kernels[7].contract.even_k == 1 &&
          m.kernels[7].contract.shape_bucket.min_m == 2 && m.kernels[7].contract.shape_bucket.max_m == 2);
    CHECK(m.kernels[8].op == GGML_OP_FLASH_ATTN_EXT &&
          m.kernels[8].launch.grid_mode == iluvatar_grid_mode::attn_mask_classify_2d);
    CHECK(m.kernels[8].contract.variant == "mask_classify_v2" && m.kernels[8].contract.has_mask == 1 &&
          m.kernels[8].launch.tile_m == 128 && m.kernels[8].launch.tile_n == 128);
    CHECK(m.kernels[9].op == GGML_OP_FLASH_ATTN_EXT &&
          m.kernels[9].launch.grid_mode == iluvatar_grid_mode::attn_mask_schedule_1d);
    CHECK(m.kernels[9].contract.variant == "mask_schedule_v2" && m.kernels[9].contract.dtype_src.empty() &&
          m.kernels[9].launch.tile_m == 128 && m.kernels[9].launch.tile_n == 128);
    CHECK(m.kernels[10].op == GGML_OP_FLASH_ATTN_EXT &&
          m.kernels[10].launch.grid_mode == iluvatar_grid_mode::attn_prefill_2d);
    CHECK(m.kernels[10].contract.variant == "masked_prefill_v2" && m.kernels[10].contract.head_dim == 128 &&
          m.kernels[10].contract.group_head == 4 && m.kernels[10].contract.has_mask == 1);

    std::remove(mpath.c_str());
    std::remove(cpath.c_str());
    ::rmdir(nested.c_str());
    ::rmdir((root + "/iluvatar").c_str());
    ::rmdir(root.c_str());

    // 2. Verify lossless Q4_0 and Q8_0 split weight repack bijection (2-D & 3-D, non-64-aligned K=96, N=13).
    std::vector<uint8_t> mem(256 * 1024);
    ggml_init_params     p{ mem.size(), mem.data(), true };
    ggml_context *       ctx = ggml_init(p);

    for (enum ggml_type qt : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        ggml_tensor * w = ggml_new_tensor_3d(ctx, qt, 96, 13, 4);
        ggml_set_name(w, "blk.0.ffn_gate_exps.weight");
        CHECK(iluvatar_tensor_layout(w) ==
              (qt == GGML_TYPE_Q4_0 ? iluvatar_weight_layout::q4_0_w4a16_g32 : iluvatar_weight_layout::q8_0_w8a16_g32));

        iluvatar_weight_geometry geom;
        CHECK(iluvatar_tensor_weight_geometry(w, &geom));
        CHECK(geom.alloc_bytes >= ggml_nbytes(w));
        CHECK((geom.scales_offset % 256) == 0);

        const size_t         raw_nbytes = ggml_nbytes(w);
        std::vector<uint8_t> raw_in(raw_nbytes), raw_out(raw_nbytes, 0), dev_buf(geom.alloc_bytes, 0);
        for (size_t i = 0; i < raw_nbytes; ++i) {
            raw_in[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
        }
        CHECK(iluvatar_weight_pack(geom, raw_in.data(), dev_buf.data()));
        if (qt == GGML_TYPE_Q4_0) {
            // Directly verify K-contiguous [E, N, K/2] nibbles and [E, N, K/32] fp16 scales.
            const size_t e_chk = 2, n_chk = 5, g_chk = 1;
            const size_t N_chk  = static_cast<size_t>(geom.n);
            const size_t G_chk  = static_cast<size_t>(geom.k_groups);
            const size_t KP_chk = static_cast<size_t>(geom.k_pack);
            const size_t blk_off = ((e_chk * N_chk + n_chk) * G_chk + g_chk) * 18u;
            uint16_t     d_raw = 0, d_dev = 0;
            std::memcpy(&d_raw, raw_in.data() + blk_off, sizeof(d_raw));
            std::memcpy(&d_dev, dev_buf.data() + geom.scales_offset + ((e_chk * N_chk + n_chk) * G_chk + g_chk) * 2u,
                        sizeof(d_dev));
            CHECK(d_dev == d_raw);
            const uint8_t * qs  = raw_in.data() + blk_off + 2u;
            const uint8_t * w_e = dev_buf.data() + e_chk * KP_chk * N_chk;
            for (size_t r = 0; r < 8u; ++r) {
                const uint8_t q0  = static_cast<uint8_t>(qs[2u * r] & 0x0Fu);
                const uint8_t q1  = static_cast<uint8_t>(qs[2u * r + 1u] & 0x0Fu);
                const uint8_t q16 = static_cast<uint8_t>((qs[2u * r] >> 4) & 0x0Fu);
                const uint8_t q17 = static_cast<uint8_t>((qs[2u * r + 1u] >> 4) & 0x0Fu);
                CHECK(w_e[n_chk * KP_chk + g_chk * 16u + r] == static_cast<uint8_t>(q0 | (q1 << 4)));
                CHECK(w_e[n_chk * KP_chk + g_chk * 16u + 8u + r] == static_cast<uint8_t>(q16 | (q17 << 4)));
            }
        }
        CHECK(iluvatar_weight_unpack(geom, dev_buf.data(), raw_out.data()));
        CHECK(std::memcmp(raw_in.data(), raw_out.data(), raw_nbytes) == 0);
    }

    // Tied GPU LM-head (TENSOR_DUPLICATED "token_embd.weight") is repacked for GPU MUL_MAT;
    // KV/recurrent caches and FLAGOS_ILUVATAR_REPACK=0 stay plain.
    ggml_tensor * emb = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 16);
    ggml_set_name(emb, "token_embd.weight");
    CHECK(iluvatar_tensor_layout(emb) == iluvatar_weight_layout::q4_0_w4a16_g32);

    ggml_tensor * kvc = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 64, 16);
    ggml_set_name(kvc, "cache_k_l0");
    CHECK(iluvatar_tensor_layout(kvc) == iluvatar_weight_layout::plain);

    ggml_tensor * w_plain = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 64, 16);
    ggml_set_name(w_plain, "blk.0.attn_q.weight");
    CHECK(iluvatar_tensor_layout(w_plain) == iluvatar_weight_layout::q4_0_w4a16_g32);
    setenv("FLAGOS_ILUVATAR_REPACK", "0", 1);
    CHECK(iluvatar_tensor_layout(w_plain) == iluvatar_weight_layout::plain);
    unsetenv("FLAGOS_ILUVATAR_REPACK");
    CHECK(iluvatar_tensor_layout(w_plain) == iluvatar_weight_layout::q4_0_w4a16_g32);

    ggml_free(ctx);
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

void test_live_device(ggml_backend_dev_t dev_iluv, size_t dev_index) {
    // Verify device properties, profile, and strict memory capabilities
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(dev_iluv, &props);
    CHECK(std::strcmp(props.name, "FlagOS:Iluvatar:0") == 0);
    CHECK(props.type == GGML_BACKEND_DEVICE_TYPE_GPU);
    CHECK(props.memory_total > 0);
    CHECK(!props.caps.mmap_support);
    CHECK(!props.caps.buffer_from_host_ptr);

    flagos_device_profile profile = {};
    CHECK(flagos_registry_get_device_profile(dev_index, &profile));
    CHECK(profile.engine == flagos_engine_kind::gpu);
    CHECK((profile.features & FLAGOS_FEATURE_WAVE64) != 0);
    CHECK(profile.lane_count == 64);
    CHECK(profile.aot_format != nullptr && std::strcmp(profile.aot_format, "cubin") == 0);

    // Load CPU backend for scheduler acceptance/rejection checks
    ggml_backend_reg_t reg_cpu = ggml_backend_load(FLAGOS_ILUVATAR_CPU_MODULE);
    CHECK(reg_cpu != nullptr && ggml_backend_reg_dev_count(reg_cpu) >= 1);
    ggml_backend_dev_t dev_cpu = ggml_backend_reg_dev_get(reg_cpu, 0);
    CHECK(dev_cpu != nullptr);

    // Discrete GPU must reject CPU host buffer type
    CHECK(ggml_backend_dev_supports_buft(dev_iluv, ggml_backend_dev_buffer_type(dev_iluv)));
    CHECK(!ggml_backend_dev_supports_buft(dev_iluv, ggml_backend_dev_buffer_type(dev_cpu)));

    ggml_backend_t be_iluv = ggml_backend_dev_init(dev_iluv, nullptr);
    ggml_backend_t be_cpu  = ggml_backend_dev_init(dev_cpu, nullptr);
    CHECK(be_iluv != nullptr && be_cpu != nullptr);
    CHECK(ggml_backend_is_flagos(be_iluv));

    // Buffer clear, nonzero view offset transfer, D2D copy, and synchronize
    {
        std::vector<uint8_t> mem(2 * 1024 * 1024);
        ggml_init_params     p{ mem.size(), mem.data(), true };
        ggml_context *       ctx  = ggml_init(p);
        ggml_tensor *        t0   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_tensor *        t1   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_tensor *        v0   = ggml_view_1d(ctx, t0, 32, 16 * sizeof(float));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be_iluv);
        CHECK(buf != nullptr);

        ggml_backend_buffer_clear(buf, 0);
        std::vector<float> slice_in(32), slice_out(32, -1.0f), full_out(128, -1.0f);
        for (int i = 0; i < 32; ++i) {
            slice_in[static_cast<size_t>(i)] = static_cast<float>(i + 1) * 0.5f;
        }
        ggml_backend_tensor_set(v0, slice_in.data(), 0, slice_in.size() * sizeof(float));
        ggml_backend_tensor_get(v0, slice_out.data(), 0, slice_out.size() * sizeof(float));
        CHECK(max_abs_diff(slice_in, slice_out) == 0.0f);

        ggml_backend_tensor_copy(t0, t1);
        ggml_backend_tensor_get(t1, full_out.data(), 0, full_out.size() * sizeof(float));
        for (int i = 0; i < 16; ++i) {
            CHECK(full_out[static_cast<size_t>(i)] == 0.0f);
        }
        for (int i = 0; i < 32; ++i) {
            CHECK(full_out[static_cast<size_t>(16 + i)] == slice_in[static_cast<size_t>(i)]);
        }

        ggml_backend_synchronize(be_iluv);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Bound AOT kernels must release raw .cubin artifact_bytes (size and capacity) after module_load_data.
    CHECK(flagos_iluvatar_retained_artifact_bytes() == 0);

    // 5-case scheduler suite
    ggml_backend_t       backends[2] = { be_iluv, be_cpu };
    ggml_backend_sched_t sched       = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
    CHECK(sched != nullptr);

    const size_t         ctx_mem = 4 * 1024 * 1024;
    std::vector<uint8_t> ctx_in_buf(ctx_mem);
    std::vector<uint8_t> ctx_buf(ctx_mem);

    // Case 1: Accepted chained contiguous FP32 ADD -> FlagOS:Iluvatar:0
    {
        ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *        ctx_in = ggml_init(pin);
        ggml_context *        ctx    = ggml_init(p);
        constexpr int         N      = 1024;
        ggml_tensor *         a      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 64, 16);
        ggml_tensor *         b      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 64, 16);
        ggml_tensor *         c      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 64, 16);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);

        ggml_tensor * t1  = ggml_add(ctx, a, b);
        ggml_tensor * out = ggml_add(ctx, t1, c);
        ggml_set_output(out);
        CHECK(ggml_backend_dev_supports_op(dev_iluv, t1));
        CHECK(ggml_backend_dev_supports_op(dev_iluv, out));

        // GGML_FLAGOS_DISABLE_OPS check (unified comma-only core parser: comma lists disable, spaces do not)
        setenv("GGML_FLAGOS_DISABLE_OPS", "ADD", 1);
        flagos_core_diagnostics_reset();
        CHECK(!ggml_backend_dev_supports_op(dev_iluv, t1));
        setenv("GGML_FLAGOS_DISABLE_OPS", "MUL,ADD", 1);
        flagos_core_diagnostics_reset();
        CHECK(!ggml_backend_dev_supports_op(dev_iluv, t1));
        setenv("GGML_FLAGOS_DISABLE_OPS", "ADD MUL", 1);
        flagos_core_diagnostics_reset();
        CHECK(ggml_backend_dev_supports_op(dev_iluv, t1));
        unsetenv("GGML_FLAGOS_DISABLE_OPS");
        flagos_core_diagnostics_reset();
        CHECK(ggml_backend_dev_supports_op(dev_iluv, t1));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, t1) == be_iluv);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, out) == be_iluv);

        std::vector<float> hA(N), hB(N), hC(N), hOut(N, 0.0f), ref(N);
        for (int i = 0; i < N; ++i) {
            hA[static_cast<size_t>(i)]  = float((i * 7) % 17 - 8) * 0.25f;
            hB[static_cast<size_t>(i)]  = float((i * 5) % 13 - 6) * 0.25f;
            hC[static_cast<size_t>(i)]  = float((i * 3) % 11 - 5) * 0.25f;
            ref[static_cast<size_t>(i)] = (hA[static_cast<size_t>(i)] + hB[static_cast<size_t>(i)]) +
                                          hC[static_cast<size_t>(i)];
        }
        ggml_backend_tensor_set(a, hA.data(), 0, N * sizeof(float));
        ggml_backend_tensor_set(b, hB.data(), 0, N * sizeof(float));
        ggml_backend_tensor_set(c, hC.data(), 0, N * sizeof(float));
        flagos_core_plan_counters_take();
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        const flagos_core_plan_counters pc1 = flagos_core_plan_counters_take();
        CHECK(pc1.misses == 1 && pc1.hits_uid == 0);
        ggml_backend_tensor_get(out, hOut.data(), 0, N * sizeof(float));
        CHECK(max_abs_diff(hOut, ref) == 0.0f);

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Case 2: Accepted non-contiguous transposed src1 FP32 ADD -> FlagOS:Iluvatar:0 (bcast kernel)
    {
        ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *        ctx_in = ggml_init(pin);
        ggml_context *        ctx    = ggml_init(p);
        constexpr int         R = 8, C = 16, N = R * C;
        ggml_tensor *         a      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, C, R);
        ggml_tensor *         b_base = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, R, C);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);

        ggml_tensor * b_nc = ggml_transpose(ctx, b_base);
        CHECK(!ggml_is_contiguous(b_nc));
        ggml_tensor * out = ggml_add(ctx, a, b_nc);
        ggml_set_output(out);
        CHECK(ggml_backend_dev_supports_op(dev_iluv, out));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, out) == be_iluv);

        std::vector<float> hA(N), hB(N), hOut(N, 0.0f), ref(N);
        for (int i = 0; i < N; ++i) {
            hA[static_cast<size_t>(i)] = float(i % 11) * 0.5f;
            hB[static_cast<size_t>(i)] = float((i * 3) % 7) * 0.25f;
        }
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                ref[static_cast<size_t>(r * C + c)] =
                    hA[static_cast<size_t>(r * C + c)] + hB[static_cast<size_t>(c * R + r)];
            }
        }
        ggml_backend_tensor_set(a, hA.data(), 0, N * sizeof(float));
        ggml_backend_tensor_set(b_base, hB.data(), 0, N * sizeof(float));
        flagos_core_plan_counters_take();
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        const flagos_core_plan_counters pc2 = flagos_core_plan_counters_take();
        CHECK(pc2.misses == 1 && pc2.hits_uid == 0);
        ggml_backend_tensor_get(out, hOut.data(), 0, N * sizeof(float));
        CHECK(max_abs_diff(hOut, ref) == 0.0f);

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Case 3: Accepted broadcast FP32 ADD -> FlagOS:Iluvatar:0 (bcast kernel)
    {
        ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *        ctx_in = ggml_init(pin);
        ggml_context *        ctx    = ggml_init(p);
        ggml_tensor *         a      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 32, 8);
        ggml_tensor *         b      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 32, 1);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);

        ggml_tensor * out = ggml_add(ctx, a, b);
        ggml_set_output(out);
        CHECK(ggml_backend_dev_supports_op(dev_iluv, out));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, out) == be_iluv);

        std::vector<float> hA(256), hB(32), hOut(256, 0.0f), ref(256);
        for (size_t i = 0; i < 256; ++i) hA[i] = float(i) * 0.25f;
        for (size_t i = 0; i < 32; ++i)  hB[i] = float(int(i) - 16) * 0.5f;
        for (size_t r = 0; r < 8; ++r) {
            for (size_t c = 0; c < 32; ++c) {
                ref[r * 32 + c] = hA[r * 32 + c] + hB[c];
            }
        }
        ggml_backend_tensor_set(a, hA.data(), 0, hA.size() * sizeof(float));
        ggml_backend_tensor_set(b, hB.data(), 0, hB.size() * sizeof(float));
        flagos_core_plan_counters_take();
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        const flagos_core_plan_counters pc3 = flagos_core_plan_counters_take();
        CHECK(pc3.misses == 1 && pc3.hits_uid == 0);
        ggml_backend_tensor_get(out, hOut.data(), 0, hOut.size() * sizeof(float));
        CHECK(max_abs_diff(hOut, ref) == 0.0f);

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Case 4: Accepted FP16 ADD (FlagGems covers F16!) + fail-closed rejection of quantized Q4_K MUL_MAT to CPU
    {
        ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *        ctx_in = ggml_init(pin);
        ggml_context *        ctx    = ggml_init(p);
        ggml_tensor *         a      = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F16, 64);
        ggml_tensor *         b      = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F16, 64);
        ggml_tensor *         w_q4k  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_Q4_K, 256, 32);
        ggml_tensor *         x_f32  = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 256);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);

        ggml_tensor * out_f16 = ggml_add(ctx, a, b);
        ggml_set_output(out_f16);
        CHECK(ggml_backend_dev_supports_op(dev_iluv, out_f16));

        // Quantized Q4_K MUL_MAT must cleanly fail-closed to CPU (not covered by FlagGems).
        ggml_tensor * out_q4k = ggml_mul_mat(ctx, w_q4k, x_f32);
        ggml_set_output(out_q4k);
        CHECK(!ggml_backend_dev_supports_op(dev_iluv, out_q4k));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out_f16);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, out_f16) == be_iluv);

        std::vector<ggml_fp16_t> hA(64), hB(64), hOut(64);
        for (size_t i = 0; i < 64; ++i) {
            hA[i] = ggml_fp32_to_fp16(float(i) * 0.25f);
            hB[i] = ggml_fp32_to_fp16(1.5f);
        }
        ggml_backend_tensor_set(a, hA.data(), 0, hA.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(b, hB.data(), 0, hB.size() * sizeof(ggml_fp16_t));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out_f16, hOut.data(), 0, hOut.size() * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < 64; ++i) {
            CHECK(std::fabs(ggml_fp16_to_fp32(hOut[i]) - (float(i) * 0.25f + 1.5f)) < 1e-3f);
        }

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Case 5: Mixed graph (Iluvatar ADD -> CPU SIN fallback)
    {
        ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *        ctx_in = ggml_init(pin);
        ggml_context *        ctx    = ggml_init(p);
        ggml_tensor *         a      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 32, 8);
        ggml_tensor *         b      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 32, 8);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);

        ggml_tensor * sum = ggml_add(ctx, a, b);
        ggml_tensor * out = ggml_sin(ctx, sum);
        ggml_set_output(out);
        CHECK(ggml_backend_dev_supports_op(dev_iluv, sum));
        CHECK(!ggml_backend_dev_supports_op(dev_iluv, out));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_tensor_backend(sched, sum) == be_iluv);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, out) == be_cpu);

        std::vector<float> hA(256), hB(256), hOut(256, 0.0f), ref(256);
        for (size_t i = 0; i < 256; ++i) {
            hA[i]  = float(i % 9) * 0.25f;
            hB[i]  = float((i * 5) % 11) * 0.25f;
            ref[i] = std::sin(hA[i] + hB[i]);
        }
        ggml_backend_tensor_set(a, hA.data(), 0, hA.size() * sizeof(float));
        ggml_backend_tensor_set(b, hB.data(), 0, hB.size() * sizeof(float));
        flagos_core_plan_counters_take();
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        const flagos_core_plan_counters pc5 = flagos_core_plan_counters_take();
        CHECK(pc5.misses == 1 && pc5.hits_uid == 0);
        ggml_backend_tensor_get(out, hOut.data(), 0, hOut.size() * sizeof(float));
        CHECK(max_abs_diff(hOut, ref) < 1e-5f);

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Case 6: Chained elementwise/norm/copy pipeline (RMS_NORM -> MUL(bcast) -> SWIGLU_SPLIT -> SCALE -> CPY F32->F16->F32)
    {
        ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *        ctx_in = ggml_init(pin);
        ggml_context *        ctx    = ggml_init(p);
        constexpr int         C = 64, R = 4, N = C * R;
        ggml_tensor *         x      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, C, R);
        ggml_tensor *         w      = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, C);
        ggml_tensor *         up     = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, C, R);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);

        ggml_tensor * rn     = ggml_rms_norm(ctx, x, 1e-5f);
        ggml_tensor * scaled = ggml_mul(ctx, rn, w);
        ggml_tensor * glu    = ggml_swiglu_split(ctx, scaled, up);
        ggml_tensor * sc     = ggml_scale(ctx, glu, 0.5f);
        ggml_tensor * f16_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, R);
        ggml_tensor * cpy16  = ggml_cpy(ctx, sc, f16_t);
        ggml_tensor * f32_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, R);
        ggml_tensor * out    = ggml_cpy(ctx, cpy16, f32_t);
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, out) == be_iluv);

        std::vector<float> hX(N), hW(C), hUp(N), hOut(N, 0.0f), ref(N);
        for (int i = 0; i < N; ++i) {
            hX[static_cast<size_t>(i)]  = float((i % 13) - 6) * 0.25f;
            hUp[static_cast<size_t>(i)] = float((i % 7) - 3) * 0.5f;
        }
        for (int c = 0; c < C; ++c) {
            hW[static_cast<size_t>(c)] = 1.0f + float(c % 5) * 0.1f;
        }
        for (int r = 0; r < R; ++r) {
            double ss = 0.0;
            for (int c = 0; c < C; ++c) {
                const float v = hX[static_cast<size_t>(r * C + c)];
                ss += double(v) * double(v);
            }
            const float inv = 1.0f / std::sqrt(float(ss / C) + 1e-5f);
            for (int c = 0; c < C; ++c) {
                const size_t idx = static_cast<size_t>(r * C + c);
                const float  g   = hX[idx] * inv * hW[static_cast<size_t>(c)];
                const float  y   = (g / (1.0f + std::exp(-g))) * hUp[idx] * 0.5f;
                ref[idx]         = ggml_fp16_to_fp32(ggml_fp32_to_fp16(y));
            }
        }
        ggml_backend_tensor_set(x, hX.data(), 0, hX.size() * sizeof(float));
        ggml_backend_tensor_set(w, hW.data(), 0, hW.size() * sizeof(float));
        ggml_backend_tensor_set(up, hUp.data(), 0, hUp.size() * sizeof(float));
        flagos_core_plan_counters_take();
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        const flagos_core_plan_counters pc6 = flagos_core_plan_counters_take();
        CHECK(pc6.misses == 1 && pc6.hits_uid == 0);
        ggml_backend_tensor_get(out, hOut.data(), 0, hOut.size() * sizeof(float));
        CHECK(max_abs_diff(hOut, ref) < 1e-3f);

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Case 7: Mini-transformer block (GET_ROWS -> RMS_NORM -> ROPE -> SET_ROWS -> FLASH_ATTN_EXT -> MUL_MAT)
    // Runs in 1 graph split on FlagOS:Iluvatar:0 and exercises FlagGems MUL_MAT + workspace + FlashAttention under ASan/UBSan.
    {
        ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *        ctx_in = ggml_init(pin);
        ggml_context *        ctx    = ggml_init(p);
        constexpr int         D = 64, H = 4, H_KV = 2, N_TOK = 4, N_CTX = 8, V = 16;

        ggml_tensor * emb    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, D * H, V);
        ggml_tensor * tok    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, N_TOK);
        ggml_tensor * pos    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, N_TOK);
        ggml_tensor * w_k    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, D * H, D * H_KV);
        ggml_tensor * w_v    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_BF16, D * H, D * H_KV);
        ggml_tensor * w_o    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D * H, D * H);
        ggml_tensor * k_cac  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D, N_CTX, H_KV);
        ggml_tensor * v_cac  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D, N_CTX, H_KV);
        ggml_tensor * k_idx  = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I64, N_TOK);
        ggml_tensor * mask   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, N_CTX, N_TOK);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);
        ggml_backend_buffer_clear(in_buf, 0);

        ggml_tensor * h0   = ggml_get_rows(ctx, emb, tok);
        ggml_tensor * rn   = ggml_rms_norm(ctx, h0, 1e-5f);
        ggml_tensor * q    = ggml_reshape_3d(ctx, rn, D, H, N_TOK);
        q                  = ggml_rope_ext(ctx, q, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * k_in = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_k, rn), D, H_KV, N_TOK);
        k_in               = ggml_rope_ext(ctx, k_in, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_tensor * v_in = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, w_v, rn), D, H_KV, N_TOK);

        ggml_tensor * k_p  = ggml_permute(ctx, k_in, 0, 2, 1, 3);
        ggml_tensor * v_p  = ggml_permute(ctx, v_in, 0, 2, 1, 3);
        ggml_tensor * k_st = ggml_set_rows(ctx, k_cac, k_p, k_idx);
        ggml_tensor * v_st = ggml_set_rows(ctx, v_cac, v_p, k_idx);
        ggml_tensor * q_p  = ggml_permute(ctx, q, 0, 2, 1, 3);
        ggml_tensor * fa   = ggml_flash_attn_ext(ctx, q_p, k_st, v_st, mask, 1.0f / std::sqrt(float(D)), 0.0f, 0.0f);
        ggml_tensor * flat = ggml_reshape_2d(ctx, fa, D * H, N_TOK);
        ggml_tensor * out  = ggml_mul_mat(ctx, w_o, flat);
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, out) == be_iluv);

        std::vector<ggml_fp16_t> hEmb(static_cast<size_t>(D * H * V));
        for (size_t i = 0; i < hEmb.size(); ++i) hEmb[i] = ggml_fp32_to_fp16(float(int(i % 13) - 6) * 0.1f);
        std::vector<int32_t> hTok = { 1, 3, 5, 7 };
        std::vector<int32_t> hPos = { 0, 1, 2, 3 };
        std::vector<int64_t> hIdx = { 0, 1, 2, 3 };
        std::vector<ggml_fp16_t> hWk(static_cast<size_t>(D * H * D * H_KV), ggml_fp32_to_fp16(0.02f));
        std::vector<ggml_bf16_t> hWv(static_cast<size_t>(D * H * D * H_KV), ggml_fp32_to_bf16(0.02f));
        std::vector<float>       hWo(static_cast<size_t>(D * H * D * H), 0.01f);
        std::vector<ggml_fp16_t> hMask(static_cast<size_t>(N_CTX * N_TOK), ggml_fp32_to_fp16(0.0f));
        ggml_backend_tensor_set(emb, hEmb.data(), 0, hEmb.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(tok, hTok.data(), 0, hTok.size() * sizeof(int32_t));
        ggml_backend_tensor_set(pos, hPos.data(), 0, hPos.size() * sizeof(int32_t));
        ggml_backend_tensor_set(k_idx, hIdx.data(), 0, hIdx.size() * sizeof(int64_t));
        ggml_backend_tensor_set(w_k, hWk.data(), 0, hWk.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(w_v, hWv.data(), 0, hWv.size() * sizeof(ggml_bf16_t));
        ggml_backend_tensor_set(w_o, hWo.data(), 0, hWo.size() * sizeof(float));
        ggml_backend_tensor_set(mask, hMask.data(), 0, hMask.size() * sizeof(ggml_fp16_t));

        flagos_core_plan_counters_take();
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        const flagos_core_plan_counters pc7 = flagos_core_plan_counters_take();
        CHECK(pc7.misses == 1 && pc7.hits_uid == 0);

        std::vector<float> hOut(static_cast<size_t>(D * H * N_TOK), 0.0f);
        ggml_backend_tensor_get(out, hOut.data(), 0, hOut.size() * sizeof(float));
        bool any_nonzero = false;
        for (float v : hOut) {
            CHECK(!std::isnan(v) && !std::isinf(v));
            if (std::fabs(v) > 1e-6f) any_nonzero = true;
        }
        CHECK(any_nonzero);

        // Verify GGML_FLAGOS_DISABLE_OPS=FLASH_ATTN_EXT splits cleanly around FlashAttention
        setenv("GGML_FLAGOS_DISABLE_OPS", "FLASH_ATTN_EXT", 1);
        flagos_core_diagnostics_reset();
        CHECK(!ggml_backend_dev_supports_op(dev_iluv, fa));
        unsetenv("GGML_FLAGOS_DISABLE_OPS");
        flagos_core_diagnostics_reset();
        CHECK(ggml_backend_dev_supports_op(dev_iluv, fa));

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Case 8: Multi-config C++ runtime cuEvent autotuner + disk cache + FlagGems linear/mv/FlashAttention +
    //         NORM/GELU (+ optional CONCAT) + 0-row CPY no-op
    {
        ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *        ctx_in = ggml_init(pin);
        ggml_context *        ctx    = ggml_init(p);

        constexpr int K = 64, M_w = 32, N_x = 8;
        constexpr int D_DEC = 128, H_DEC = 4, HKV_DEC = 2, KV_DEC = 128;

        ggml_tensor * w_f32    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, M_w);
        ggml_tensor * x_f32    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, N_x);
        ggml_tensor * x_vec    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, K);
        ggml_tensor * w_f16    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, K, M_w);
        ggml_tensor * q_dec    = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D_DEC, 1, H_DEC);
        ggml_tensor * k_dec    = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D_DEC, KV_DEC, HKV_DEC);
        ggml_tensor * v_dec    = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D_DEC, KV_DEC, HKV_DEC);
        ggml_tensor * cat_a    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 16, 4);
        ggml_tensor * cat_b    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 16, 4);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);

        // Multi-config F32 linear_kernel (triggers cuEvent autotuner: _slow vs _fast)
        ggml_tensor * mm_lin   = ggml_mul_mat(ctx, w_f32, x_f32);
        // Decode GEMV (N == 1, F16 weight x F32 vec -> mv_kernel)
        ggml_tensor * mm_mv    = ggml_mul_mat(ctx, w_f16, x_vec);
        // Unmasked decode FlashAttention (Q_CTX == 1 -> _attn_decode_splitk + _attn_decode_reduce)
        ggml_tensor * fa_dec   = ggml_flash_attn_ext(ctx, q_dec, k_dec, v_dec, nullptr,
                                                     1.0f / std::sqrt(float(D_DEC)), 0.0f, 0.0f);
        // LayerNorm + GELU (+ CONCAT when the loaded FlagGems bundle ships _iluvatar concatenate kernels)
        ggml_tensor * cat_out    = ggml_concat(ctx, cat_a, cat_b, 0);
        const bool    has_concat = ggml_backend_dev_supports_op(dev_iluv, cat_out);
        ggml_tensor * ln_out     = ggml_norm(ctx, has_concat ? cat_out : cat_a, 1e-5f);
        ggml_tensor * gelu_out   = ggml_gelu(ctx, ln_out);
        ggml_set_output(mm_lin);
        ggml_set_output(mm_mv);
        ggml_set_output(fa_dec);
        ggml_set_output(gelu_out);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm_lin);
        ggml_build_forward_expand(gf, mm_mv);
        ggml_build_forward_expand(gf, fa_dec);
        ggml_build_forward_expand(gf, gelu_out);

        // Run with FlagGems Triton + runtime cuEvent autotuner enabled + disk cache verification
        const std::string at_cache_path = "/tmp/flagos-iluvatar-autotune-test-" + std::to_string(::getpid()) + ".cache";
        std::remove(at_cache_path.c_str());
        setenv("GGML_FLAGOS_AUTOTUNE", "on", 1);
        setenv("GGML_FLAGOS_AUTOTUNE_CACHE", at_cache_path.c_str(), 1);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, mm_lin) == be_iluv);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, mm_mv) == be_iluv);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, fa_dec) == be_iluv);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, gelu_out) == be_iluv);

        std::vector<float>       hW(static_cast<size_t>(K * M_w));
        std::vector<ggml_fp16_t> hWf16(static_cast<size_t>(K * M_w));
        std::vector<float>       hX(static_cast<size_t>(K * N_x));
        std::vector<float>       hXv(static_cast<size_t>(K));
        for (size_t i = 0; i < hW.size(); ++i) {
            hW[i]    = float(int(i % 11) - 5) * 0.05f;
            hWf16[i] = ggml_fp32_to_fp16(hW[i]);
        }
        for (size_t i = 0; i < hX.size(); ++i)  hX[i]  = float(int(i % 13) - 6) * 0.05f;
        for (size_t i = 0; i < hXv.size(); ++i) hXv[i] = float(int(i % 7) - 3) * 0.1f;

        std::vector<float>       hQd(static_cast<size_t>(D_DEC * H_DEC), 0.1f);
        std::vector<ggml_fp16_t> hKd(static_cast<size_t>(D_DEC * KV_DEC * HKV_DEC), ggml_fp32_to_fp16(0.05f));
        std::vector<ggml_fp16_t> hVd(static_cast<size_t>(D_DEC * KV_DEC * HKV_DEC), ggml_fp32_to_fp16(0.25f));
        std::vector<float>       hCatA(64, 0.5f), hCatB(64, -0.25f);

        ggml_backend_tensor_set(w_f32, hW.data(), 0, hW.size() * sizeof(float));
        ggml_backend_tensor_set(w_f16, hWf16.data(), 0, hWf16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(x_f32, hX.data(), 0, hX.size() * sizeof(float));
        ggml_backend_tensor_set(x_vec, hXv.data(), 0, hXv.size() * sizeof(float));
        ggml_backend_tensor_set(q_dec, hQd.data(), 0, hQd.size() * sizeof(float));
        ggml_backend_tensor_set(k_dec, hKd.data(), 0, hKd.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(v_dec, hVd.data(), 0, hVd.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(cat_a, hCatA.data(), 0, hCatA.size() * sizeof(float));
        ggml_backend_tensor_set(cat_b, hCatB.data(), 0, hCatB.size() * sizeof(float));

        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        std::vector<float> out_lin_triton(static_cast<size_t>(M_w * N_x), 0.0f);
        std::vector<float> out_mv(static_cast<size_t>(M_w), 0.0f);
        std::vector<float> out_fa(static_cast<size_t>(D_DEC * H_DEC), 0.0f);
        std::vector<float> out_gelu(static_cast<size_t>(ggml_nelements(gelu_out)), 0.0f);
        ggml_backend_tensor_get(mm_lin, out_lin_triton.data(), 0, out_lin_triton.size() * sizeof(float));
        ggml_backend_tensor_get(mm_mv, out_mv.data(), 0, out_mv.size() * sizeof(float));
        ggml_backend_tensor_get(fa_dec, out_fa.data(), 0, out_fa.size() * sizeof(float));
        ggml_backend_tensor_get(gelu_out, out_gelu.data(), 0, out_gelu.size() * sizeof(float));

        // Exact reference checks for linear_kernel & mv_kernel
        std::vector<float> ref_lin(static_cast<size_t>(M_w * N_x), 0.0f);
        for (int n = 0; n < N_x; ++n) {
            for (int m = 0; m < M_w; ++m) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += double(hW[size_t(m * K + k)]) * double(hX[size_t(n * K + k)]);
                ref_lin[size_t(n * M_w + m)] = float(s);
            }
        }
        CHECK(max_abs_diff(out_lin_triton, ref_lin) < 1e-4f);

        std::vector<float> ref_mv(static_cast<size_t>(M_w), 0.0f);
        for (int m = 0; m < M_w; ++m) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += double(ggml_fp16_to_fp32(hWf16[size_t(m * K + k)])) * double(hXv[size_t(k)]);
            ref_mv[size_t(m)] = float(s);
        }
        CHECK(max_abs_diff(out_mv, ref_mv) < 1e-3f);
        for (size_t i = 0; i < out_fa.size(); ++i) {
            if (std::fabs(out_fa[i] - 0.25f) >= 1e-3f) {
                std::fprintf(stderr, "fa_dec mismatch at i=%zu: got=%g expected=0.25\n", i, double(out_fa[i]));
                CHECK(std::fabs(out_fa[i] - 0.25f) < 1e-3f);
            }
        }
        for (float v : out_gelu) { CHECK(!std::isnan(v) && !std::isinf(v)); }

        unsetenv("GGML_FLAGOS_AUTOTUNE");
        unsetenv("GGML_FLAGOS_AUTOTUNE_CACHE");

        // Verify cuEvent autotuner deterministically chose the fast sibling on the host mock multi-config bundle
        // (on real hardware with offline-autotuned 1-cubin-per-group bundles, no runtime sibling race occurs).
        {
            const bool    is_host_mock = std::strstr(ggml_backend_dev_description(dev_iluv), "host mock") != nullptr;
            std::ifstream ifs(at_cache_path);
            std::string   cache_text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            if (is_host_mock) {
                CHECK(cache_text.find("linear_f32_out_f32_evenk__bm128_fast") != std::string::npos);
            } else if (!cache_text.empty()) {
                CHECK(cache_text.find("linear_f32_out_f32_evenk") != std::string::npos);
            }
            std::remove(at_cache_path.c_str());
        }

        // Verify b13186 optional operands fail-closed on otherwise-supported FLASH_ATTN_EXT and MUL_MAT_ID shapes
        {
            ggml_tensor * kv_rows   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, KV_DEC, 1);
            ggml_tensor * mask_f16  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, KV_DEC, 1);
            ggml_tensor * bias_tbl  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, 4, H_DEC, 1);
            ggml_tensor * bias_idxs = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, KV_DEC, 1);
            ggml_tensor * fa_base   = ggml_flash_attn_ext(ctx, q_dec, k_dec, v_dec, mask_f16,
                                                          1.0f / std::sqrt(float(D_DEC)), 0.0f, 0.0f);
            CHECK(ggml_backend_dev_supports_op(dev_iluv, fa_base));

            ggml_tensor * fa_rows = ggml_flash_attn_ext_rows(ctx, q_dec, k_dec, v_dec, mask_f16, kv_rows,
                                                             1.0f / std::sqrt(float(D_DEC)), 0.0f, 0.0f);
            CHECK(!ggml_backend_dev_supports_op(dev_iluv, fa_rows));

            ggml_tensor * fa_bias = ggml_flash_attn_ext(ctx, q_dec, k_dec, v_dec, mask_f16,
                                                        1.0f / std::sqrt(float(D_DEC)), 0.0f, 0.0f);
            ggml_flash_attn_ext_set_bias(fa_bias, bias_tbl, bias_idxs);
            CHECK(!ggml_backend_dev_supports_op(dev_iluv, fa_bias));

            // MUL_MAT_ID positive control + src[4] (scale_b) without src[3] (scalar & per-expert)
            ggml_tensor * mw       = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, 64, 32, 4);
            ggml_tensor * mx       = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, 64, 1, 2);
            ggml_tensor * mids     = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, 2, 2);
            ggml_tensor * mmid_ok  = ggml_mul_mat_id(ctx, mw, mx, mids);
            CHECK(ggml_backend_dev_supports_op(dev_iluv, mmid_ok));
            ggml_tensor * scale_scalar = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 1);
            ggml_tensor * scale_exp    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 4);
            ggml_tensor * mmid_sb_s    = ggml_mul_mat_id_ext(ctx, mw, mx, mids, nullptr, scale_scalar);
            CHECK(!ggml_backend_dev_supports_op(dev_iluv, mmid_sb_s));
            ggml_tensor * mmid_sb_e    = ggml_mul_mat_id_ext(ctx, mw, mx, mids, nullptr, scale_exp);
            CHECK(!ggml_backend_dev_supports_op(dev_iluv, mmid_sb_e));
        }

        // Verify autotune fault-injection outcomes on host mock:
        // (1) profiling event failure -> retains default uncached, succeeds;
        // (2) all candidate launches fail -> propagates error, skips caching;
        // (3) candidate 0 succeeds then candidate 1 stream_synchronize fails -> propagates error, skips caching.
        if (std::strstr(ggml_backend_dev_description(dev_iluv), "host mock") != nullptr) {
            auto run_autotune_fault = [&](int nx_val, const char * fault_env, const char * fault_val,
                                          enum ggml_status expect_status) {
                const std::string fcache =
                    "/tmp/flagos-iluvatar-autotune-fault-" + std::to_string(::getpid()) + "-" +
                    std::to_string(nx_val) + ".cache";
                std::remove(fcache.c_str());

                ggml_backend_t fbe = ggml_backend_dev_init(dev_iluv, nullptr);
                CHECK(fbe != nullptr);
                ggml_backend_t       fbes[2] = { fbe, be_cpu };
                ggml_backend_sched_t fsched  = ggml_backend_sched_new(fbes, nullptr, 2, 256, false, true);
                CHECK(fsched != nullptr);

                std::vector<uint8_t> fin_mem(ctx_mem), fg_mem(ctx_mem);
                ggml_init_params     fpin{ fin_mem.size(), fin_mem.data(), true };
                ggml_init_params     fpg{ fg_mem.size(), fg_mem.data(), true };
                ggml_context *       fctx_in = ggml_init(fpin);
                ggml_context *       fctx    = ggml_init(fpg);

                ggml_tensor *         fw  = ggml_new_tensor_2d(fctx_in, GGML_TYPE_F32, K, M_w);
                ggml_tensor *         fx  = ggml_new_tensor_2d(fctx_in, GGML_TYPE_F32, K, nx_val);
                ggml_backend_buffer_t fbf = ggml_backend_alloc_ctx_tensors(fctx_in, fbe);
                CHECK(fbf != nullptr);

                ggml_tensor * fmm = ggml_mul_mat(fctx, fw, fx);
                ggml_set_output(fmm);
                ggml_cgraph * fgf = ggml_new_graph(fctx);
                ggml_build_forward_expand(fgf, fmm);

                std::vector<float> fhw(static_cast<size_t>(K * M_w), 0.1f);
                std::vector<float> fhx(static_cast<size_t>(K * nx_val), 0.2f);
                ggml_backend_tensor_set(fw, fhw.data(), 0, fhw.size() * sizeof(float));
                ggml_backend_tensor_set(fx, fhx.data(), 0, fhx.size() * sizeof(float));

                setenv("GGML_FLAGOS_AUTOTUNE", "on", 1);
                setenv("GGML_FLAGOS_AUTOTUNE_CACHE", fcache.c_str(), 1);
                setenv(fault_env, fault_val, 1);

                CHECK(ggml_backend_sched_alloc_graph(fsched, fgf));
                const enum ggml_status got_st = ggml_backend_sched_graph_compute(fsched, fgf);

                unsetenv(fault_env);
                unsetenv("GGML_FLAGOS_AUTOTUNE");
                unsetenv("GGML_FLAGOS_AUTOTUNE_CACHE");

                CHECK(got_st == expect_status);
                std::ifstream fcheck(fcache);
                CHECK(!fcheck.good());
                std::remove(fcache.c_str());

                ggml_backend_sched_free(fsched);
                ggml_backend_buffer_free(fbf);
                ggml_free(fctx);
                ggml_free(fctx_in);
                ggml_backend_free(fbe);
            };

            run_autotune_fault(6,  "FLAGOS_ILUVATAR_TEST_FAIL_EVENT",        "1", GGML_STATUS_SUCCESS);
            run_autotune_fault(10, "FLAGOS_ILUVATAR_TEST_FAIL_LAUNCH",       "1", GGML_STATUS_FAILED);
            run_autotune_fault(12, "FLAGOS_ILUVATAR_TEST_FAIL_SYNC_ON_CALL", "2", GGML_STATUS_FAILED);
        }

        // Verify 0-row CPY into a pre-allocated device view is claimed & skipped cleanly as a no-op
        ggml_tensor * empty_src = ggml_view_2d(ctx, cat_a, cat_a->ne[0], 0, cat_a->nb[1], 0);
        ggml_tensor * empty_dst = ggml_view_2d(ctx, cat_a, cat_a->ne[0], 0, cat_a->nb[1], 0);
        ggml_tensor * empty_cpy = ggml_cpy(ctx, empty_src, empty_dst);
        CHECK(ggml_backend_dev_supports_op(dev_iluv, empty_cpy));
        ggml_cgraph * gf_empty = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf_empty, empty_cpy);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf_empty));
        CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
        CHECK(ggml_backend_sched_graph_compute(sched, gf_empty) == GGML_STATUS_SUCCESS);

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Case 9: CoreX graph capture lifecycle (eager vs capture parity, replay with new input,
    // and workspace-growth / plan-rebuild invalidation)
    {
        const char * prev_gc = std::getenv("GGML_FLAGOS_GRAPH_CAPTURE");
        std::string  saved_gc = prev_gc != nullptr ? std::string(prev_gc) : std::string();

        ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *        ctx_in = ggml_init(pin);
        ggml_context *        ctx    = ggml_init(p);
        constexpr int         C = 64, R = 4, N = C * R;
        ggml_tensor *         a      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, C, R);
        ggml_tensor *         b      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, C, R);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);

        ggml_tensor * t1  = ggml_add(ctx, a, b);
        ggml_tensor * t2  = ggml_rms_norm(ctx, t1, 1e-5f);
        ggml_tensor * t3  = ggml_silu(ctx, t2);
        ggml_tensor * t4  = ggml_scale(ctx, t3, 1.5f);
        ggml_tensor * out = ggml_add(ctx, t4, b);
        ggml_set_output(out);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_n_splits(sched) == 1);

        std::vector<float> hA1(N), hA2(N), hB(N), hEager1(N), hEager2(N), hCap1(N), hCap2(N);
        for (int i = 0; i < N; ++i) {
            hA1[static_cast<size_t>(i)] = float((i % 11) - 5) * 0.25f;
            hA2[static_cast<size_t>(i)] = float((i % 13) - 6) * 0.3f;
            hB[static_cast<size_t>(i)]  = float((i % 7) - 3) * 0.2f;
        }

        // Eager reference (off): assert zero capture/instantiation/replay activity
        iluvatar_graph_stats gs = {};
        CHECK(flagos_iluvatar_graph_stats_reset());
        setenv("GGML_FLAGOS_GRAPH_CAPTURE", "off", 1);
        ggml_backend_tensor_set(a, hA1.data(), 0, hA1.size() * sizeof(float));
        ggml_backend_tensor_set(b, hB.data(), 0, hB.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, hEager1.data(), 0, hEager1.size() * sizeof(float));

        ggml_backend_tensor_set(a, hA2.data(), 0, hA2.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, hEager2.data(), 0, hEager2.size() * sizeof(float));
        CHECK(flagos_iluvatar_graph_stats_get(&gs));
        CHECK(gs.capture_begins == 0 && gs.capture_ends == 0 && gs.graph_instantiations == 0 &&
              gs.graph_launches == 0 && gs.graph_destroys == 0);

        // Captured capture + replay (on): first run captures+instantiates+launches; second run replays only
        setenv("GGML_FLAGOS_GRAPH_CAPTURE", "on", 1);
        ggml_backend_tensor_set(a, hA1.data(), 0, hA1.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, hCap1.data(), 0, hCap1.size() * sizeof(float));
        CHECK(max_abs_diff(hCap1, hEager1) == 0.0f);
        CHECK(flagos_iluvatar_graph_stats_get(&gs));
        CHECK(gs.capture_begins == 1 && gs.capture_ends == 1 && gs.graph_instantiations == 1 &&
              gs.graph_launches == 1 && gs.graph_destroys == 0);

        // Second run hits captured graph with updated input data (no new capture)
        ggml_backend_tensor_set(a, hA2.data(), 0, hA2.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, hCap2.data(), 0, hCap2.size() * sizeof(float));
        CHECK(max_abs_diff(hCap2, hEager2) == 0.0f);
        CHECK(flagos_iluvatar_graph_stats_get(&gs));
        CHECK(gs.capture_begins == 1 && gs.capture_ends == 1 && gs.graph_instantiations == 1 &&
              gs.graph_launches == 2 && gs.graph_destroys == 0);

        // Plan eviction + hit-gated auto capture: a distinct graph destroys the previous captured exec,
        // runs eagerly on miss (run 1), captures+launches on first cache hit (run 2), and replays on run 3.
        std::vector<uint8_t> ctx_buf2(ctx_mem);
        ggml_init_params     p2{ ctx_mem, ctx_buf2.data(), true };
        ggml_context *       ctx2   = ggml_init(p2);
        ggml_tensor *        u1     = ggml_add(ctx2, a, b);
        ggml_tensor *        u2     = ggml_rms_norm(ctx2, u1, 1e-5f);
        ggml_tensor *        u3     = ggml_silu(ctx2, u2);
        ggml_tensor *        u4     = ggml_scale(ctx2, u3, 1.5f);
        ggml_tensor *        out2   = ggml_add(ctx2, u4, b);
        ggml_set_output(out2);
        ggml_cgraph * gf_auto = ggml_new_graph(ctx2);
        ggml_build_forward_expand(gf_auto, out2);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf_auto));
        CHECK(ggml_backend_sched_get_n_splits(sched) == 1);

        setenv("GGML_FLAGOS_GRAPH_CAPTURE", "auto", 1);
        std::vector<float> hAuto(N);
        ggml_backend_tensor_set(a, hA1.data(), 0, hA1.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf_auto) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out2, hAuto.data(), 0, hAuto.size() * sizeof(float));
        CHECK(max_abs_diff(hAuto, hEager1) == 0.0f);
        CHECK(flagos_iluvatar_graph_stats_get(&gs));
        CHECK(gs.capture_begins == 1 && gs.capture_ends == 1 && gs.graph_instantiations == 1 &&
              gs.graph_launches == 2 && gs.graph_destroys == 1);

        ggml_backend_tensor_set(a, hA2.data(), 0, hA2.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf_auto) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out2, hAuto.data(), 0, hAuto.size() * sizeof(float));
        CHECK(max_abs_diff(hAuto, hEager2) == 0.0f);
        CHECK(flagos_iluvatar_graph_stats_get(&gs));
        CHECK(gs.capture_begins == 2 && gs.capture_ends == 2 && gs.graph_instantiations == 2 &&
              gs.graph_launches == 3 && gs.graph_destroys == 1);

        ggml_backend_tensor_set(a, hA1.data(), 0, hA1.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf_auto) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out2, hAuto.data(), 0, hAuto.size() * sizeof(float));
        CHECK(max_abs_diff(hAuto, hEager1) == 0.0f);
        CHECK(flagos_iluvatar_graph_stats_get(&gs));
        CHECK(gs.capture_begins == 2 && gs.capture_ends == 2 && gs.graph_instantiations == 2 &&
              gs.graph_launches == 4 && gs.graph_destroys == 1);

        // Switching capture off invalidates and destroys the live captured graph exec
        setenv("GGML_FLAGOS_GRAPH_CAPTURE", "off", 1);
        ggml_backend_tensor_set(a, hA2.data(), 0, hA2.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf_auto) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out2, hAuto.data(), 0, hAuto.size() * sizeof(float));
        CHECK(max_abs_diff(hAuto, hEager2) == 0.0f);
        CHECK(flagos_iluvatar_graph_stats_get(&gs));
        CHECK(gs.capture_begins == 2 && gs.capture_ends == 2 && gs.graph_instantiations == 2 &&
              gs.graph_launches == 4 && gs.graph_destroys == 2);

        ggml_free(ctx2);

        if (prev_gc != nullptr) {
            setenv("GGML_FLAGOS_GRAPH_CAPTURE", saved_gc.c_str(), 1);
        } else {
            unsetenv("GGML_FLAGOS_GRAPH_CAPTURE");
        }

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Helper: run an identical single-output graph on CPU to produce golden reference values.
    auto run_cpu_graph = [&](ggml_cgraph * gf_cpu, ggml_tensor * out_cpu) -> std::vector<float> {
        CHECK(ggml_backend_graph_compute(be_cpu, gf_cpu) == GGML_STATUS_SUCCESS);
        std::vector<float> out(static_cast<size_t>(ggml_nelements(out_cpu)), 0.0f);
        ggml_backend_tensor_get(out_cpu, out.data(), 0, out.size() * sizeof(float));
        return out;
    };

    // Case 10: Quantized Q4_0 & Q8_0 repacked VRAM tensor_set/get (full + partial) + dense MUL_MAT parity vs CPU
    // - Q4_0 tests BOTH K=512 (even_k=1) and K=96, N=13 (even_k=0) on the SAME K-contiguous [E, N, K/2] weight buffer
    //   across M = 1, 2, 4 (_words path), M = 5, 37 (gptq_awq prefill fallback), and FLAGOS_ILUVATAR_W4_WORDS_MAX_M=0.
    // - Q8_0 tests M = 1, 37 on K=96, N=13 (unchanged [E, K, N] layout).
    {
        struct dense_q_case {
            enum ggml_type qt;
            int            K;
            int            N;
        };
        const dense_q_case cases[] = {
            { GGML_TYPE_Q4_0, 512, 20 },
            { GGML_TYPE_Q4_0,  96, 13 },
            { GGML_TYPE_Q8_0,  96, 13 },
        };
        const char * prev_max_m = std::getenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");
        const std::string saved_max_m = prev_max_m != nullptr ? std::string(prev_max_m) : std::string();

        for (const dense_q_case & dc : cases) {
            const enum ggml_type qt = dc.qt;
            const int            K  = dc.K;
            const int            N  = dc.N;

            // Allocate weight buffer once so _words (M=1..4) and gptq_awq (M=5, 37 & MAX_M=0) share the same device weights.
            std::vector<uint8_t> w_ctx_buf(256 * 1024);
            ggml_init_params     pw{ w_ctx_buf.size(), w_ctx_buf.data(), true };
            ggml_context *       ctx_w = ggml_init(pw);
            ggml_tensor *        w_dev = ggml_new_tensor_2d(ctx_w, qt, K, N);
            ggml_set_name(w_dev, "blk.0.ffn_up.weight");
            ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(ctx_w, be_iluv);
            CHECK(w_buf != nullptr);

            const float        w_amp = (K > 128) ? 0.25f : 0.4f;
            const float        x_amp = (K > 128) ? 0.30f : 0.5f;
            const float        tol   = (K > 128) ? 5e-2f : 2e-2f;
            std::vector<float> w_f32(static_cast<size_t>(K * N));
            for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = std::sin(float(i) * 0.13f) * w_amp;
            const size_t         qbytes = ggml_nbytes(w_dev);
            std::vector<uint8_t> w_quant(qbytes, 0);
            ggml_quantize_chunk(qt, w_f32.data(), w_quant.data(), 0, N, K, nullptr);

            // Full tensor_set + partial tensor_set/get round-trip on repacked VRAM tensor
            ggml_backend_tensor_set(w_dev, w_quant.data(), 0, qbytes);
            {
                const size_t         part_off = ggml_row_size(qt, K);
                const size_t         part_len = ggml_row_size(qt, K) * 2;
                std::vector<uint8_t> part_rb(part_len, 0);
                ggml_backend_tensor_set(w_dev, w_quant.data() + part_off, part_off, part_len);
                ggml_backend_tensor_get(w_dev, part_rb.data(), part_off, part_len);
                CHECK(std::memcmp(part_rb.data(), w_quant.data() + part_off, part_len) == 0);
            }

            struct dense_run_spec {
                int  M_tok;
                bool disable_words;
            };
            std::vector<dense_run_spec> runs;
            if (qt == GGML_TYPE_Q4_0) {
                runs = { { 1, false }, { 2, false }, { 4, false }, { 5, false }, { 37, false }, { 1, true } };
            } else {
                runs = { { 1, false }, { 37, false } };
            }

            for (const dense_run_spec & rs : runs) {
                if (rs.disable_words) {
                    setenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M", "0", 1);
                } else {
                    unsetenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");
                }

                ggml_init_params pin{ ctx_mem, ctx_in_buf.data(), true };
                ggml_init_params p{ ctx_mem, ctx_buf.data(), true };
                ggml_context *   ctx_in = ggml_init(pin);
                ggml_context *   ctx    = ggml_init(p);

                ggml_tensor *         x_dev  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, rs.M_tok);
                ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
                CHECK(in_buf != nullptr);

                std::vector<float> x_f32(static_cast<size_t>(K * rs.M_tok));
                for (size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = std::cos(float(i) * 0.17f) * x_amp;
                ggml_backend_tensor_set(x_dev, x_f32.data(), 0, x_f32.size() * sizeof(float));

                ggml_tensor * out_dev = ggml_mul_mat(ctx, w_dev, x_dev);
                ggml_set_output(out_dev);
                CHECK(ggml_backend_dev_supports_op(dev_iluv, out_dev));

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out_dev);
                ggml_backend_sched_reset(sched);
                CHECK(ggml_backend_sched_alloc_graph(sched, gf));
                CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
                CHECK(ggml_backend_sched_get_tensor_backend(sched, out_dev) == be_iluv);
                CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

                std::vector<float> got(static_cast<size_t>(N * rs.M_tok), 0.0f);
                ggml_backend_tensor_get(out_dev, got.data(), 0, got.size() * sizeof(float));

                // CPU golden reference
                std::vector<uint8_t>  cpu_mem(2 * 1024 * 1024);
                ggml_init_params      pc{ cpu_mem.size(), cpu_mem.data(), true };
                ggml_context *        ctx_c = ggml_init(pc);
                ggml_tensor *         wc    = ggml_new_tensor_2d(ctx_c, qt, K, N);
                ggml_tensor *         xc    = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, K, rs.M_tok);
                ggml_tensor *         oc    = ggml_mul_mat(ctx_c, wc, xc);
                ggml_backend_buffer_t cbuf  = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
                CHECK(cbuf != nullptr);
                ggml_backend_tensor_set(wc, w_quant.data(), 0, qbytes);
                ggml_backend_tensor_set(xc, x_f32.data(), 0, x_f32.size() * sizeof(float));
                ggml_cgraph * gfc = ggml_new_graph(ctx_c);
                ggml_build_forward_expand(gfc, oc);
                const std::vector<float> ref = run_cpu_graph(gfc, oc);

                CHECK(max_abs_diff(got, ref) < tol);

                ggml_backend_buffer_free(cbuf);
                ggml_free(ctx_c);
                ggml_backend_buffer_free(in_buf);
                ggml_free(ctx);
                ggml_free(ctx_in);
            }

            ggml_backend_buffer_free(w_buf);
            ggml_free(ctx_w);
        }

        if (prev_max_m != nullptr) {
            setenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M", saved_max_m.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");
        }
    }

    // Case 10b: Phase 2.2 Q4_0 Dense Decode FP16-VALU (wna16_dense_fp16) & 2-Step Prefill (dequant_q4_0_f16 + linear)
    // - Decode: M = 1, 2, 3, 4 across FLAGOS_ILUVATAR_W4_WORDS_V2 in {1, 0} on K=1024 (even_k=1) and K=640 (gen).
    // - Prefill: M = 5, 37 across FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL in {1, 0} on K=256 (even_k=1) and K=160 (genk).
    {
        const char *      prev_v2     = std::getenv("FLAGOS_ILUVATAR_W4_WORDS_V2");
        const std::string saved_v2    = prev_v2 != nullptr ? std::string(prev_v2) : std::string();
        const char *      prev_max_m  = std::getenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");
        const std::string saved_max_m = prev_max_m != nullptr ? std::string(prev_max_m) : std::string();
        const char *      prev_dq     = std::getenv("FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL");
        const std::string saved_dq    = prev_dq != nullptr ? std::string(prev_dq) : std::string();
        unsetenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");

        auto run_q4_dense_parity = [&](int K, int N, const std::vector<int> & ms,
                                       const char * toggle_env, float w_amp, float x_amp, float tol) {
            std::vector<uint8_t>  w_ctx_buf(256 * 1024);
            ggml_init_params      pw{ w_ctx_buf.size(), w_ctx_buf.data(), true };
            ggml_context *        ctx_w = ggml_init(pw);
            ggml_tensor *         w_dev = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_0, K, N);
            ggml_set_name(w_dev, "blk.0.ffn_gate.weight");
            ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(ctx_w, be_iluv);
            CHECK(w_buf != nullptr);

            std::vector<float> w_f32(static_cast<size_t>(K * N));
            for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = std::sin(float(i + 1) * 0.13f) * w_amp;
            const size_t         qbytes = ggml_nbytes(w_dev);
            std::vector<uint8_t> w_quant(qbytes, 0);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, w_f32.data(), w_quant.data(), 0, N, K, nullptr);
            ggml_backend_tensor_set(w_dev, w_quant.data(), 0, qbytes);

            for (int M_tok : ms) {
                std::vector<float> x_f32(static_cast<size_t>(K * M_tok));
                for (size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = std::cos(float(i + 3) * 0.17f) * x_amp;

                // CPU golden reference for this (K, N, M_tok)
                std::vector<uint8_t>  cpu_mem(4 * 1024 * 1024);
                ggml_init_params      pc{ cpu_mem.size(), cpu_mem.data(), true };
                ggml_context *        ctx_c = ggml_init(pc);
                ggml_tensor *         wc    = ggml_new_tensor_2d(ctx_c, GGML_TYPE_Q4_0, K, N);
                ggml_tensor *         xc    = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, K, M_tok);
                ggml_tensor *         oc    = ggml_mul_mat(ctx_c, wc, xc);
                ggml_backend_buffer_t cbuf  = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
                CHECK(cbuf != nullptr);
                ggml_backend_tensor_set(wc, w_quant.data(), 0, qbytes);
                ggml_backend_tensor_set(xc, x_f32.data(), 0, x_f32.size() * sizeof(float));
                ggml_cgraph * gfc = ggml_new_graph(ctx_c);
                ggml_build_forward_expand(gfc, oc);
                const std::vector<float> ref = run_cpu_graph(gfc, oc);

                for (const char * toggle_val : { "1", "0" }) {
                    setenv(toggle_env, toggle_val, 1);

                    ggml_init_params pin{ ctx_mem, ctx_in_buf.data(), true };
                    ggml_init_params p{ ctx_mem, ctx_buf.data(), true };
                    ggml_context *   ctx_in = ggml_init(pin);
                    ggml_context *   ctx    = ggml_init(p);

                    ggml_tensor *         x_dev  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, M_tok);
                    ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
                    CHECK(in_buf != nullptr);
                    ggml_backend_tensor_set(x_dev, x_f32.data(), 0, x_f32.size() * sizeof(float));

                    ggml_tensor * out_dev = ggml_mul_mat(ctx, w_dev, x_dev);
                    ggml_set_output(out_dev);
                    CHECK(ggml_backend_dev_supports_op(dev_iluv, out_dev));

                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, out_dev);
                    ggml_backend_sched_reset(sched);
                    CHECK(ggml_backend_sched_alloc_graph(sched, gf));
                    CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
                    CHECK(ggml_backend_sched_get_tensor_backend(sched, out_dev) == be_iluv);
                    CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

                    std::vector<float> got(static_cast<size_t>(N * M_tok), 0.0f);
                    ggml_backend_tensor_get(out_dev, got.data(), 0, got.size() * sizeof(float));
                    for (float v : got) {
                        CHECK(!std::isnan(v) && !std::isinf(v));
                    }
                    CHECK(max_abs_diff(got, ref) < tol);

                    ggml_backend_buffer_free(in_buf);
                    ggml_free(ctx);
                    ggml_free(ctx_in);
                }

                ggml_backend_buffer_free(cbuf);
                ggml_free(ctx_c);
            }

            ggml_backend_buffer_free(w_buf);
            ggml_free(ctx_w);
        };

        // Q4_0 decode (M = 1, 2, 3, 4): K=1024 (k1024 even_k=1) and K=640 (non-1024-multiple gen)
        run_q4_dense_parity(1024, 20, { 1, 2, 3, 4 }, "FLAGOS_ILUVATAR_W4_WORDS_V2", 0.20f, 0.25f, 5e-2f);
        run_q4_dense_parity(640,  13, { 1, 2, 3, 4 }, "FLAGOS_ILUVATAR_W4_WORDS_V2", 0.20f, 0.25f, 5e-2f);
        unsetenv("FLAGOS_ILUVATAR_W4_WORDS_V2");

        // Q4_0 prefill (M = 5, 37): K=256 (even_k=1) and K=160 (non-128-multiple genk)
        run_q4_dense_parity(256, 20, { 5, 37 }, "FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL", 0.25f, 0.30f, 5e-2f);
        run_q4_dense_parity(160, 13, { 5, 37 }, "FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL", 0.25f, 0.30f, 5e-2f);

        if (prev_v2 != nullptr) {
            setenv("FLAGOS_ILUVATAR_W4_WORDS_V2", saved_v2.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_W4_WORDS_V2");
        }
        if (prev_max_m != nullptr) {
            setenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M", saved_max_m.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");
        }
        if (prev_dq != nullptr) {
            setenv("FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL", saved_dq.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_Q4_DEQUANT_PREFILL");
        }
    }

    // Case 10c: Phase 2.2 F16 & BF16 Dense Small-Batch MUL_MAT (mv_ws vs mv/linear fallback)
    // - M = 1, 2 across FLAGOS_ILUVATAR_MV_WS in {1, 0} on K=512 (even_k=1, K % 256 == 0) and K=150 (non-multiple genk).
    {
        const char *      prev_mv_ws  = std::getenv("FLAGOS_ILUVATAR_MV_WS");
        const std::string saved_mv_ws = prev_mv_ws != nullptr ? std::string(prev_mv_ws) : std::string();

        struct float_mm_shape {
            int K;
            int N;
        };
        const float_mm_shape shapes[] = { { 512, 20 }, { 150, 13 } };

        for (enum ggml_type wt : { GGML_TYPE_F16, GGML_TYPE_BF16 }) {
            const float tol = (wt == GGML_TYPE_BF16) ? 6e-2f : 1e-2f;
            for (const float_mm_shape & sh : shapes) {
                const int K = sh.K;
                const int N = sh.N;

                std::vector<uint8_t>  w_ctx_buf(256 * 1024);
                ggml_init_params      pw{ w_ctx_buf.size(), w_ctx_buf.data(), true };
                ggml_context *        ctx_w = ggml_init(pw);
                ggml_tensor *         w_dev = ggml_new_tensor_2d(ctx_w, wt, K, N);
                ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(ctx_w, be_iluv);
                CHECK(w_buf != nullptr);

                const size_t         wbytes = ggml_nbytes(w_dev);
                std::vector<uint8_t> w_raw(wbytes, 0);
                for (int i = 0; i < K * N; ++i) {
                    const float fv = std::sin(float(i + 1) * 0.13f) * 0.20f;
                    if (wt == GGML_TYPE_F16) {
                        const ggml_fp16_t hv = ggml_fp32_to_fp16(fv);
                        std::memcpy(w_raw.data() + static_cast<size_t>(i) * sizeof(hv), &hv, sizeof(hv));
                    } else {
                        const ggml_bf16_t bv = ggml_fp32_to_bf16(fv);
                        std::memcpy(w_raw.data() + static_cast<size_t>(i) * sizeof(bv), &bv, sizeof(bv));
                    }
                }
                ggml_backend_tensor_set(w_dev, w_raw.data(), 0, wbytes);

                for (int M_tok : { 1, 2 }) {
                    std::vector<float> x_f32(static_cast<size_t>(K * M_tok));
                    for (size_t i = 0; i < x_f32.size(); ++i) x_f32[i] = std::cos(float(i + 5) * 0.19f) * 0.25f;

                    // CPU golden reference
                    std::vector<uint8_t>  cpu_mem(2 * 1024 * 1024);
                    ggml_init_params      pc{ cpu_mem.size(), cpu_mem.data(), true };
                    ggml_context *        ctx_c = ggml_init(pc);
                    ggml_tensor *         wc    = ggml_new_tensor_2d(ctx_c, wt, K, N);
                    ggml_tensor *         xc    = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, K, M_tok);
                    ggml_tensor *         oc    = ggml_mul_mat(ctx_c, wc, xc);
                    ggml_backend_buffer_t cbuf  = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
                    CHECK(cbuf != nullptr);
                    ggml_backend_tensor_set(wc, w_raw.data(), 0, wbytes);
                    ggml_backend_tensor_set(xc, x_f32.data(), 0, x_f32.size() * sizeof(float));
                    ggml_cgraph * gfc = ggml_new_graph(ctx_c);
                    ggml_build_forward_expand(gfc, oc);
                    const std::vector<float> ref = run_cpu_graph(gfc, oc);

                    for (const char * mv_ws_val : { "1", "0" }) {
                        setenv("FLAGOS_ILUVATAR_MV_WS", mv_ws_val, 1);

                        ggml_init_params pin{ ctx_mem, ctx_in_buf.data(), true };
                        ggml_init_params p{ ctx_mem, ctx_buf.data(), true };
                        ggml_context *   ctx_in = ggml_init(pin);
                        ggml_context *   ctx    = ggml_init(p);

                        ggml_tensor *         x_dev  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, M_tok);
                        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
                        CHECK(in_buf != nullptr);
                        ggml_backend_tensor_set(x_dev, x_f32.data(), 0, x_f32.size() * sizeof(float));

                        ggml_tensor * out_dev = ggml_mul_mat(ctx, w_dev, x_dev);
                        ggml_set_output(out_dev);
                        CHECK(ggml_backend_dev_supports_op(dev_iluv, out_dev));

                        ggml_cgraph * gf = ggml_new_graph(ctx);
                        ggml_build_forward_expand(gf, out_dev);
                        ggml_backend_sched_reset(sched);
                        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
                        CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
                        CHECK(ggml_backend_sched_get_tensor_backend(sched, out_dev) == be_iluv);
                        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

                        std::vector<float> got(static_cast<size_t>(N * M_tok), 0.0f);
                        ggml_backend_tensor_get(out_dev, got.data(), 0, got.size() * sizeof(float));
                        for (float v : got) {
                            CHECK(!std::isnan(v) && !std::isinf(v));
                        }
                        CHECK(max_abs_diff(got, ref) < tol);

                        ggml_backend_buffer_free(in_buf);
                        ggml_free(ctx);
                        ggml_free(ctx_in);
                    }

                    ggml_backend_buffer_free(cbuf);
                    ggml_free(ctx_c);
                }

                ggml_backend_buffer_free(w_buf);
                ggml_free(ctx_w);
            }
        }

        if (prev_mv_ws != nullptr) {
            setenv("FLAGOS_ILUVATAR_MV_WS", saved_mv_ws.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_MV_WS");
        }
    }

    // Case 11: End-to-end MoE Router + Expert Block (Q4_0, Q8_0, and F16) for decode (T=1, 2) & prefill (T=5)
    // Exercises: MUL_MAT(router) -> SOFT_MAX -> ARGSORT(DESC)+VIEW -> GET_ROWS -> SUM_ROWS -> CLAMP -> DIV
    //            -> MUL_MAT_ID(gate, up, down) -> SWIGLU_SPLIT -> MUL -> ADD — 100% GPU (1 split) vs CPU parity!
    for (enum ggml_type wt : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16 }) {
        const std::vector<int> tok_counts = (wt == GGML_TYPE_Q4_0) ? std::vector<int>{ 1, 2, 5 } : std::vector<int>{ 1, 5 };
        for (int n_tok : tok_counts) {
            constexpr int D = 64, H_FFN = 32, E = 4, TOP_K = 2;
            ggml_init_params pin{ ctx_mem, ctx_in_buf.data(), true };
            ggml_init_params p{ ctx_mem, ctx_buf.data(), true };
            ggml_context *   ctx_in = ggml_init(pin);
            ggml_context *   ctx    = ggml_init(p);

            ggml_tensor * x      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, n_tok);
            ggml_tensor * w_gate = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, E);
            ggml_tensor * w_gexp = ggml_new_tensor_3d(ctx_in, wt, D, H_FFN, E);
            ggml_tensor * w_uexp = ggml_new_tensor_3d(ctx_in, wt, D, H_FFN, E);
            ggml_tensor * w_dexp = ggml_new_tensor_3d(ctx_in, wt, H_FFN, D, E);
            ggml_set_name(w_gexp, "blk.0.ffn_gate_exps.weight");
            ggml_set_name(w_uexp, "blk.0.ffn_up_exps.weight");
            ggml_set_name(w_dexp, "blk.0.ffn_down_exps.weight");
            ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
            CHECK(in_buf != nullptr);

            auto build_moe = [&](ggml_context * c, ggml_tensor * tx, ggml_tensor * twg,
                                 ggml_tensor * tg, ggml_tensor * tu, ggml_tensor * td) -> ggml_tensor * {
                ggml_tensor * logits   = ggml_mul_mat(c, twg, tx);                   // [E, n_tok]
                ggml_tensor * probs    = ggml_soft_max(c, logits);                   // [E, n_tok]
                ggml_tensor * sorted   = ggml_argsort(c, probs, GGML_SORT_ORDER_DESC);
                ggml_tensor * top_ids  = ggml_view_2d(c, sorted, TOP_K, n_tok, sorted->nb[1], 0); // non-contig VIEW!
                ggml_tensor * probs_r  = ggml_reshape_3d(c, probs, 1, E, n_tok);
                ggml_tensor * raw_w    = ggml_get_rows(c, probs_r, top_ids);         // [1, TOP_K, n_tok]
                ggml_tensor * raw_w2d  = ggml_reshape_2d(c, raw_w, TOP_K, n_tok);
                ggml_tensor * w_sum    = ggml_sum_rows(c, raw_w2d);                  // [1, n_tok]
                ggml_tensor * w_denom  = ggml_clamp(c, w_sum, 1e-6f, INFINITY);
                ggml_tensor * norm_w   = ggml_div(c, raw_w2d, w_denom);              // [TOP_K, n_tok]
                ggml_tensor * norm_w3d = ggml_reshape_3d(c, norm_w, 1, TOP_K, n_tok);

                ggml_tensor * x_3d     = ggml_reshape_3d(c, tx, D, 1, n_tok);
                ggml_tensor * gate_out = ggml_mul_mat_id(c, tg, x_3d, top_ids);      // [H_FFN, TOP_K, n_tok]
                ggml_tensor * up_out   = ggml_mul_mat_id(c, tu, x_3d, top_ids);      // [H_FFN, TOP_K, n_tok]
                ggml_tensor * act      = ggml_swiglu_split(c, gate_out, up_out);     // [H_FFN, TOP_K, n_tok]
                ggml_tensor * down_out = ggml_mul_mat_id(c, td, act, top_ids);       // [D, TOP_K, n_tok]
                ggml_tensor * weighted = ggml_mul(c, down_out, norm_w3d);            // [D, TOP_K, n_tok]
                ggml_tensor * e0       = ggml_view_2d(c, weighted, D, n_tok, weighted->nb[2], 0);
                ggml_tensor * e1       = ggml_view_2d(c, weighted, D, n_tok, weighted->nb[2], weighted->nb[1]);
                return ggml_add(c, e0, e1);
            };

            ggml_tensor * out_dev = build_moe(ctx, x, w_gate, w_gexp, w_uexp, w_dexp);
            ggml_set_output(out_dev);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out_dev);
            ggml_backend_sched_reset(sched);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf));
            CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, out_dev) == be_iluv);

            std::vector<float> hX(static_cast<size_t>(D * n_tok));
            std::vector<float> hWg(static_cast<size_t>(D * E));
            for (size_t i = 0; i < hX.size(); ++i)  hX[i]  = std::sin(float(i + 1) * 0.21f) * 0.5f;
            for (size_t i = 0; i < hWg.size(); ++i) hWg[i] = std::cos(float(i + 3) * 0.19f) * 0.3f;

            auto make_exp_bytes = [&](int k, int n, int e, float seed) -> std::vector<uint8_t> {
                std::vector<float> f(static_cast<size_t>(k * n * e));
                for (size_t i = 0; i < f.size(); ++i) f[i] = std::sin(float(i) * seed + 0.1f) * 0.35f;
                const size_t nb = ggml_row_size(wt, k) * static_cast<size_t>(n * e);
                std::vector<uint8_t> raw(nb, 0);
                if (wt == GGML_TYPE_F16) {
                    ggml_fp32_to_fp16_row(f.data(), reinterpret_cast<ggml_fp16_t *>(raw.data()),
                                          static_cast<int64_t>(f.size()));
                } else {
                    ggml_quantize_chunk(wt, f.data(), raw.data(), 0, n * e, k, nullptr);
                }
                return raw;
            };
            const std::vector<uint8_t> hG = make_exp_bytes(D, H_FFN, E, 0.11f);
            const std::vector<uint8_t> hU = make_exp_bytes(D, H_FFN, E, 0.17f);
            const std::vector<uint8_t> hD = make_exp_bytes(H_FFN, D, E, 0.23f);

            ggml_backend_tensor_set(x, hX.data(), 0, hX.size() * sizeof(float));
            ggml_backend_tensor_set(w_gate, hWg.data(), 0, hWg.size() * sizeof(float));
            ggml_backend_tensor_set(w_gexp, hG.data(), 0, hG.size());
            ggml_backend_tensor_set(w_uexp, hU.data(), 0, hU.size());
            ggml_backend_tensor_set(w_dexp, hD.data(), 0, hD.size());

            CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
            std::vector<float> got(static_cast<size_t>(D * n_tok), 0.0f);
            ggml_backend_tensor_get(out_dev, got.data(), 0, got.size() * sizeof(float));

            // CPU golden reference
            std::vector<uint8_t> cpu_mem(4 * 1024 * 1024);
            ggml_init_params     pc{ cpu_mem.size(), cpu_mem.data(), true };
            ggml_context *       ctx_c = ggml_init(pc);
            ggml_tensor *        xc    = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, D, n_tok);
            ggml_tensor *        wgc   = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, D, E);
            ggml_tensor *        tgc   = ggml_new_tensor_3d(ctx_c, wt, D, H_FFN, E);
            ggml_tensor *        tuc   = ggml_new_tensor_3d(ctx_c, wt, D, H_FFN, E);
            ggml_tensor *        tdc   = ggml_new_tensor_3d(ctx_c, wt, H_FFN, D, E);
            ggml_tensor *        oc    = build_moe(ctx_c, xc, wgc, tgc, tuc, tdc);
            ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
            CHECK(cbuf != nullptr);
            ggml_backend_tensor_set(xc, hX.data(), 0, hX.size() * sizeof(float));
            ggml_backend_tensor_set(wgc, hWg.data(), 0, hWg.size() * sizeof(float));
            ggml_backend_tensor_set(tgc, hG.data(), 0, hG.size());
            ggml_backend_tensor_set(tuc, hU.data(), 0, hU.size());
            ggml_backend_tensor_set(tdc, hD.data(), 0, hD.size());
            ggml_cgraph * gfc = ggml_new_graph(ctx_c);
            ggml_build_forward_expand(gfc, oc);
            const std::vector<float> ref = run_cpu_graph(gfc, oc);

            CHECK(max_abs_diff(got, ref) < 2e-2f);

            ggml_backend_buffer_free(cbuf);
            ggml_free(ctx_c);
            ggml_backend_buffer_free(in_buf);
            ggml_free(ctx);
            ggml_free(ctx_in);
        }
    }

    // Case 11b: MoE Q4_0 MUL_MAT_ID with -1 skipped expert slots across M = 1, 2 (_words) & M = 5 (align + gptq_awq)
    // plus FLAGOS_ILUVATAR_W4_WORDS_MAX_M=0 kill-switch, on both K=512 (even_k=1) and K=96, N=13 (even_k=0).
    {
        struct moe_q4_shape {
            int K;
            int N;
        };
        const moe_q4_shape shapes[] = { { 512, 13 }, { 96, 13 } };
        constexpr int      E        = 4;
        constexpr int      TOP_K    = 4;

        const char *      prev_max_m  = std::getenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");
        const std::string saved_max_m = prev_max_m != nullptr ? std::string(prev_max_m) : std::string();

        for (const moe_q4_shape & sh : shapes) {
            const int   K     = sh.K;
            const int   N     = sh.N;
            const float w_amp = (K > 128) ? 0.25f : 0.35f;
            const float x_amp = (K > 128) ? 0.30f : 0.50f;
            const float tol   = (K > 128) ? 5e-2f : 2e-2f;

            std::vector<uint8_t>  w_ctx_buf(256 * 1024);
            ggml_init_params      pw{ w_ctx_buf.size(), w_ctx_buf.data(), true };
            ggml_context *        ctx_w = ggml_init(pw);
            ggml_tensor *         w_exp = ggml_new_tensor_3d(ctx_w, GGML_TYPE_Q4_0, K, N, E);
            ggml_set_name(w_exp, "blk.0.ffn_gate_exps.weight");
            ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(ctx_w, be_iluv);
            CHECK(w_buf != nullptr);

            std::vector<float> w_f32(static_cast<size_t>(K * N * E));
            for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = std::sin(float(i + 1) * 0.11f) * w_amp;
            const size_t         qbytes = ggml_nbytes(w_exp);
            std::vector<uint8_t> w_quant(qbytes, 0);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, w_f32.data(), w_quant.data(), 0, N * E, K, nullptr);
            ggml_backend_tensor_set(w_exp, w_quant.data(), 0, qbytes);

            struct moe_run_spec {
                int  M_tok;
                bool disable_words;
            };
            const moe_run_spec runs[] = { { 1, false }, { 2, false }, { 5, false }, { 1, true } };
            for (const moe_run_spec & rs : runs) {
                if (rs.disable_words) {
                    setenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M", "0", 1);
                } else {
                    unsetenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");
                }

                ggml_init_params pin{ ctx_mem, ctx_in_buf.data(), true };
                ggml_init_params p{ ctx_mem, ctx_buf.data(), true };
                ggml_context *   ctx_in = ggml_init(pin);
                ggml_context *   ctx    = ggml_init(p);

                ggml_tensor *         x_dev  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, 1, rs.M_tok);
                ggml_tensor *         ids    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, TOP_K, rs.M_tok);
                ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
                CHECK(in_buf != nullptr);

                std::vector<float> hX(static_cast<size_t>(K * rs.M_tok));
                for (size_t i = 0; i < hX.size(); ++i) hX[i] = std::cos(float(i + 3) * 0.19f) * x_amp;
                std::vector<int32_t> hIds(static_cast<size_t>(TOP_K * rs.M_tok));
                for (int t = 0; t < rs.M_tok; ++t) {
                    for (int r = 0; r < TOP_K; ++r) {
                        const size_t idx = static_cast<size_t>(t * TOP_K + r);
                        hIds[idx]        = ((r + t) % 3 == 1) ? -1 : ((r + 2 * t) % E);
                    }
                }
                ggml_backend_tensor_set(x_dev, hX.data(), 0, hX.size() * sizeof(float));
                ggml_backend_tensor_set(ids, hIds.data(), 0, hIds.size() * sizeof(int32_t));

                ggml_tensor * out_dev = ggml_mul_mat_id(ctx, w_exp, x_dev, ids);
                ggml_set_output(out_dev);
                CHECK(ggml_backend_dev_supports_op(dev_iluv, out_dev));

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out_dev);
                ggml_backend_sched_reset(sched);
                CHECK(ggml_backend_sched_alloc_graph(sched, gf));
                CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
                CHECK(ggml_backend_sched_get_tensor_backend(sched, out_dev) == be_iluv);
                CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

                std::vector<float> got(static_cast<size_t>(N * TOP_K * rs.M_tok), -1.0f);
                ggml_backend_tensor_get(out_dev, got.data(), 0, got.size() * sizeof(float));

                // Verify every -1 skipped expert slot produces exact 0.0f
                for (int t = 0; t < rs.M_tok; ++t) {
                    for (int r = 0; r < TOP_K; ++r) {
                        const size_t route = static_cast<size_t>(t * TOP_K + r);
                        if (hIds[route] < 0) {
                            for (int n = 0; n < N; ++n) {
                                CHECK(got[route * static_cast<size_t>(N) + static_cast<size_t>(n)] == 0.0f);
                            }
                        }
                    }
                }

                // CPU golden reference
                std::vector<uint8_t>  cpu_mem(2 * 1024 * 1024);
                ggml_init_params      pc{ cpu_mem.size(), cpu_mem.data(), true };
                ggml_context *        ctx_c = ggml_init(pc);
                ggml_tensor *         wc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_Q4_0, K, N, E);
                ggml_tensor *         xc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, K, 1, rs.M_tok);
                ggml_tensor *         idsc  = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, TOP_K, rs.M_tok);
                ggml_tensor *         oc    = ggml_mul_mat_id(ctx_c, wc, xc, idsc);
                ggml_backend_buffer_t cbuf  = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
                CHECK(cbuf != nullptr);
                ggml_backend_tensor_set(wc, w_quant.data(), 0, qbytes);
                ggml_backend_tensor_set(xc, hX.data(), 0, hX.size() * sizeof(float));
                ggml_backend_tensor_set(idsc, hIds.data(), 0, hIds.size() * sizeof(int32_t));
                ggml_cgraph * gfc = ggml_new_graph(ctx_c);
                ggml_build_forward_expand(gfc, oc);
                const std::vector<float> ref = run_cpu_graph(gfc, oc);

                CHECK(max_abs_diff(got, ref) < tol);

                ggml_backend_buffer_free(cbuf);
                ggml_free(ctx_c);
                ggml_backend_buffer_free(in_buf);
                ggml_free(ctx);
                ggml_free(ctx_in);
            }

            ggml_backend_buffer_free(w_buf);
            ggml_free(ctx_w);
        }

        if (prev_max_m != nullptr) {
            setenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M", saved_max_m.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_W4_WORDS_MAX_M");
        }
    }

    // Case 12: End-to-end Qwen3.5 Hybrid Block (SSM_CONV -> SILU -> L2_NORM + SOFTPLUS extreme negative
    //          + GATED_DELTA_NET with cyclic H_v=2*H_k head repeat + partial IMROPE [11,11,10,0]) — 100% GPU vs CPU!
    {
        constexpr int S_v = 64, H_k = 2, H_v = 4, N_TOK = 5, N_SEQ = 2, D_CONV = 4, D_INNER = 64;
        constexpr int ROPE_HD = 256, ROPE_DIM = 64, ROPE_H = 4;
        int           imrope_sections[4] = { 11, 11, 10, 0 };

        ggml_init_params pin{ ctx_mem, ctx_in_buf.data(), true };
        ggml_init_params p{ ctx_mem, ctx_buf.data(), true };
        ggml_context *   ctx_in = ggml_init(pin);
        ggml_context *   ctx    = ggml_init(p);

        ggml_tensor * conv_x = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D_CONV - 1 + N_TOK, D_INNER, N_SEQ);
        ggml_tensor * conv_w = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D_CONV, D_INNER);
        ggml_tensor * sp_in  = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 16);
        ggml_tensor * q_gdn  = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S_v, H_k, N_TOK, N_SEQ);
        ggml_tensor * k_gdn  = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S_v, H_k, N_TOK, N_SEQ);
        ggml_tensor * v_gdn  = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S_v, H_v, N_TOK, N_SEQ);
        ggml_tensor * g_gdn  = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H_v, N_TOK, N_SEQ);
        ggml_tensor * b_gdn  = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, 1, H_v, N_TOK, N_SEQ);
        ggml_tensor * s_gdn  = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S_v, S_v, H_v, N_SEQ);
        ggml_tensor * r_in   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, ROPE_HD, ROPE_H, N_TOK);
        ggml_tensor * r_pos  = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, N_TOK * 4);
        ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
        CHECK(in_buf != nullptr);

        auto build_qwen35 = [&](ggml_context * c, ggml_tensor * cx, ggml_tensor * cw, ggml_tensor * sp,
                                ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * g,
                                ggml_tensor * b, ggml_tensor * st, ggml_tensor * ri, ggml_tensor * rp,
                                ggml_tensor ** out_conv_l2, ggml_tensor ** out_sp,
                                ggml_tensor ** out_gdn, ggml_tensor ** out_rope) {
            ggml_tensor * sc = ggml_ssm_conv(c, cx, cw);
            ggml_tensor * sa = ggml_silu(c, sc);
            *out_conv_l2     = ggml_l2_norm(c, sa, 1e-6f);
            *out_sp          = ggml_softplus(c, sp);
            *out_gdn         = ggml_gated_delta_net_ext(c, q, k, v, g, b, st, nullptr, nullptr, nullptr, nullptr, false);
            *out_rope        = ggml_rope_multi(c, ri, rp, nullptr, ROPE_DIM, imrope_sections,
                                               GGML_ROPE_TYPE_IMROPE, 0, 10000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        };

        ggml_tensor * o_cl2 = nullptr, * o_sp = nullptr, * o_gdn = nullptr, * o_rp = nullptr;
        build_qwen35(ctx, conv_x, conv_w, sp_in, q_gdn, k_gdn, v_gdn, g_gdn, b_gdn, s_gdn, r_in, r_pos,
                     &o_cl2, &o_sp, &o_gdn, &o_rp);
        ggml_set_output(o_cl2);
        ggml_set_output(o_sp);
        ggml_set_output(o_gdn);
        ggml_set_output(o_rp);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, o_cl2);
        ggml_build_forward_expand(gf, o_sp);
        ggml_build_forward_expand(gf, o_gdn);
        ggml_build_forward_expand(gf, o_rp);
        ggml_backend_sched_reset(sched);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, o_cl2) == be_iluv);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, o_sp)  == be_iluv);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, o_gdn) == be_iluv);
        CHECK(ggml_backend_sched_get_tensor_backend(sched, o_rp)  == be_iluv);

        auto fill_sin = [](size_t n, float freq, float amp, float bias = 0.0f) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = std::sin(float(i + 1) * freq) * amp + bias;
            return v;
        };
        const std::vector<float> hCx = fill_sin(static_cast<size_t>(ggml_nelements(conv_x)), 0.13f, 0.8f);
        const std::vector<float> hCw = fill_sin(static_cast<size_t>(ggml_nelements(conv_w)), 0.19f, 0.5f);
        std::vector<float>       hSp(16);
        for (int i = 0; i < 16; ++i) hSp[static_cast<size_t>(i)] = -30.0f + float(i) * 4.0f;
        const std::vector<float> hQ  = fill_sin(static_cast<size_t>(ggml_nelements(q_gdn)), 0.11f, 0.4f);
        const std::vector<float> hK  = fill_sin(static_cast<size_t>(ggml_nelements(k_gdn)), 0.17f, 0.3f);
        const std::vector<float> hV  = fill_sin(static_cast<size_t>(ggml_nelements(v_gdn)), 0.23f, 0.5f);
        const std::vector<float> hG  = fill_sin(static_cast<size_t>(ggml_nelements(g_gdn)), 0.29f, 0.2f, -0.5f);
        const std::vector<float> hB  = fill_sin(static_cast<size_t>(ggml_nelements(b_gdn)), 0.31f, 0.2f, 0.5f);
        const std::vector<float> hS  = fill_sin(static_cast<size_t>(ggml_nelements(s_gdn)), 0.07f, 0.1f);
        const std::vector<float> hRi = fill_sin(static_cast<size_t>(ggml_nelements(r_in)),  0.09f, 1.0f);
        std::vector<int32_t>     hRp(N_TOK * 4);
        for (int i = 0; i < N_TOK; ++i) {
            hRp[static_cast<size_t>(i)]             = i * 3;
            hRp[static_cast<size_t>(N_TOK + i)]     = i * 5 + 1;
            hRp[static_cast<size_t>(N_TOK * 2 + i)] = i * 7 + 2;
            hRp[static_cast<size_t>(N_TOK * 3 + i)] = 0;
        }

        ggml_backend_tensor_set(conv_x, hCx.data(), 0, hCx.size() * sizeof(float));
        ggml_backend_tensor_set(conv_w, hCw.data(), 0, hCw.size() * sizeof(float));
        ggml_backend_tensor_set(sp_in,  hSp.data(), 0, hSp.size() * sizeof(float));
        ggml_backend_tensor_set(q_gdn,  hQ.data(),  0, hQ.size() * sizeof(float));
        ggml_backend_tensor_set(k_gdn,  hK.data(),  0, hK.size() * sizeof(float));
        ggml_backend_tensor_set(v_gdn,  hV.data(),  0, hV.size() * sizeof(float));
        ggml_backend_tensor_set(g_gdn,  hG.data(),  0, hG.size() * sizeof(float));
        ggml_backend_tensor_set(b_gdn,  hB.data(),  0, hB.size() * sizeof(float));
        ggml_backend_tensor_set(s_gdn,  hS.data(),  0, hS.size() * sizeof(float));
        ggml_backend_tensor_set(r_in,   hRi.data(), 0, hRi.size() * sizeof(float));
        ggml_backend_tensor_set(r_pos,  hRp.data(), 0, hRp.size() * sizeof(int32_t));

        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        auto fetch = [](ggml_tensor * t) {
            std::vector<float> v(static_cast<size_t>(ggml_nelements(t)), 0.0f);
            ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
            return v;
        };
        const std::vector<float> got_cl2 = fetch(o_cl2);
        const std::vector<float> got_sp  = fetch(o_sp);
        const std::vector<float> got_gdn = fetch(o_gdn);
        const std::vector<float> got_rp  = fetch(o_rp);

        // CPU golden reference
        std::vector<uint8_t> cpu_mem(8 * 1024 * 1024);
        ggml_init_params     pc{ cpu_mem.size(), cpu_mem.data(), true };
        ggml_context *       ctx_c = ggml_init(pc);
        ggml_tensor *        c_cx  = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, D_CONV - 1 + N_TOK, D_INNER, N_SEQ);
        ggml_tensor *        c_cw  = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, D_CONV, D_INNER);
        ggml_tensor *        c_sp  = ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, 16);
        ggml_tensor *        c_q   = ggml_new_tensor_4d(ctx_c, GGML_TYPE_F32, S_v, H_k, N_TOK, N_SEQ);
        ggml_tensor *        c_k   = ggml_new_tensor_4d(ctx_c, GGML_TYPE_F32, S_v, H_k, N_TOK, N_SEQ);
        ggml_tensor *        c_v   = ggml_new_tensor_4d(ctx_c, GGML_TYPE_F32, S_v, H_v, N_TOK, N_SEQ);
        ggml_tensor *        c_g   = ggml_new_tensor_4d(ctx_c, GGML_TYPE_F32, 1, H_v, N_TOK, N_SEQ);
        ggml_tensor *        c_b   = ggml_new_tensor_4d(ctx_c, GGML_TYPE_F32, 1, H_v, N_TOK, N_SEQ);
        ggml_tensor *        c_s   = ggml_new_tensor_4d(ctx_c, GGML_TYPE_F32, S_v, S_v, H_v, N_SEQ);
        ggml_tensor *        c_ri  = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, ROPE_HD, ROPE_H, N_TOK);
        ggml_tensor *        c_rp  = ggml_new_tensor_1d(ctx_c, GGML_TYPE_I32, N_TOK * 4);
        ggml_tensor *        r_cl2 = nullptr, * r_sp = nullptr, * r_gdn = nullptr, * r_rp = nullptr;
        build_qwen35(ctx_c, c_cx, c_cw, c_sp, c_q, c_k, c_v, c_g, c_b, c_s, c_ri, c_rp, &r_cl2, &r_sp, &r_gdn, &r_rp);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
        CHECK(cbuf != nullptr);
        ggml_backend_tensor_set(c_cx, hCx.data(), 0, hCx.size() * sizeof(float));
        ggml_backend_tensor_set(c_cw, hCw.data(), 0, hCw.size() * sizeof(float));
        ggml_backend_tensor_set(c_sp, hSp.data(), 0, hSp.size() * sizeof(float));
        ggml_backend_tensor_set(c_q,  hQ.data(),  0, hQ.size() * sizeof(float));
        ggml_backend_tensor_set(c_k,  hK.data(),  0, hK.size() * sizeof(float));
        ggml_backend_tensor_set(c_v,  hV.data(),  0, hV.size() * sizeof(float));
        ggml_backend_tensor_set(c_g,  hG.data(),  0, hG.size() * sizeof(float));
        ggml_backend_tensor_set(c_b,  hB.data(),  0, hB.size() * sizeof(float));
        ggml_backend_tensor_set(c_s,  hS.data(),  0, hS.size() * sizeof(float));
        ggml_backend_tensor_set(c_ri, hRi.data(), 0, hRi.size() * sizeof(float));
        ggml_backend_tensor_set(c_rp, hRp.data(), 0, hRp.size() * sizeof(int32_t));
        ggml_cgraph * gfc = ggml_new_graph(ctx_c);
        ggml_build_forward_expand(gfc, r_cl2);
        ggml_build_forward_expand(gfc, r_sp);
        ggml_build_forward_expand(gfc, r_gdn);
        ggml_build_forward_expand(gfc, r_rp);
        CHECK(ggml_backend_graph_compute(be_cpu, gfc) == GGML_STATUS_SUCCESS);

        CHECK(max_abs_diff(got_cl2, fetch(r_cl2)) < 1e-4f);
        CHECK(max_abs_diff(got_sp,  fetch(r_sp))  < 1e-5f);
        // Verify log1p-stable softplus did not underflow to 0 at x = -30.0f
        CHECK(got_sp[0] > 0.0f && std::fabs(got_sp[0] - std::exp(-30.0f)) < 1e-18f);
        CHECK(max_abs_diff(got_gdn, fetch(r_gdn)) < 1e-4f);
        CHECK(max_abs_diff(got_rp,  fetch(r_rp))  < 1e-4f);

        ggml_backend_buffer_free(cbuf);
        ggml_free(ctx_c);
        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
    }

    // Case 13: Masked Split-KV Decode FlashAttention (Commit 2)
    // - Q_CTX = 1 and Q_CTX = 2 (llama-server c=2 unified KV cache with opposite halves masked to -inf)
    //   across n_kv = 128, 512, 2048 (SPLIT_K = 1, 4, 8), GQA Hq=8 / Hkv=2 (g=4), D=128, F16 KV + F16 mask vs CPU.
    // - Unmasked decode (mask = nullptr), all-masked split & all-masked query edge cases (zero NaNs),
    //   FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q=0 fallback toggle, and prefill (Q_CTX = 16 > max_q) -> _attn_fwd.
    {
        constexpr int   D   = 128;
        constexpr int   Hq  = 8;
        constexpr int   Hkv = 2;
        const float     sc  = 1.0f / std::sqrt(static_cast<float>(D));
        const ggml_fp16_t neg_inf_f16 = ggml_fp32_to_fp16(-INFINITY);
        const ggml_fp16_t zero_f16    = ggml_fp32_to_fp16(0.0f);

        const char *      prev_max_q   = std::getenv("FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q");
        const std::string saved_max_q  = prev_max_q != nullptr ? std::string(prev_max_q) : std::string();
        const char *      prev_sk_frc  = std::getenv("FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE");
        const std::string saved_sk_frc = prev_sk_frc != nullptr ? std::string(prev_sk_frc) : std::string();
        const char *      prev_gqa      = std::getenv("FLAGOS_ILUVATAR_ATTN_GQA");
        const std::string saved_gqa     = prev_gqa != nullptr ? std::string(prev_gqa) : std::string();
        const char *      prev_prefill  = std::getenv("FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM");
        const std::string saved_prefill = prev_prefill != nullptr ? std::string(prev_prefill) : std::string();
        const char *      prev_pref_v2  = std::getenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2");
        const std::string saved_pref_v2 = prev_pref_v2 != nullptr ? std::string(prev_pref_v2) : std::string();
        unsetenv("FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q");
        unsetenv("FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE");
        unsetenv("FLAGOS_ILUVATAR_ATTN_GQA");
        unsetenv("FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM");
        unsetenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2");

        auto run_fa_check = [&](int n_q, int n_kv, const std::vector<ggml_fp16_t> * hMask,
                                float tol, int all_masked_q_slot) {
            ggml_init_params pin{ ctx_mem, ctx_in_buf.data(), true };
            ggml_init_params p{ ctx_mem, ctx_buf.data(), true };
            ggml_context *   ctx_in = ggml_init(pin);
            ggml_context *   ctx    = ggml_init(p);

            ggml_tensor * q_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, n_q, Hq);
            ggml_tensor * k_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor * v_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor * m_dev = hMask != nullptr ? ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, n_kv, n_q) : nullptr;
            ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
            CHECK(in_buf != nullptr);

            std::vector<float>       hQ(static_cast<size_t>(D * n_q * Hq));
            std::vector<ggml_fp16_t> hK(static_cast<size_t>(D * n_kv * Hkv));
            std::vector<ggml_fp16_t> hV(static_cast<size_t>(D * n_kv * Hkv));
            for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = std::sin(static_cast<float>(i + 1) * 0.17f) * 0.6f;
            for (size_t i = 0; i < hK.size(); ++i) hK[i] = ggml_fp32_to_fp16(std::cos(static_cast<float>(i + 3) * 0.13f) * 0.5f);
            for (size_t i = 0; i < hV.size(); ++i) hV[i] = ggml_fp32_to_fp16(std::sin(static_cast<float>(i + 7) * 0.11f) * 0.4f);

            ggml_backend_tensor_set(q_dev, hQ.data(), 0, hQ.size() * sizeof(float));
            ggml_backend_tensor_set(k_dev, hK.data(), 0, hK.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(v_dev, hV.data(), 0, hV.size() * sizeof(ggml_fp16_t));
            if (m_dev != nullptr) {
                CHECK(hMask->size() == static_cast<size_t>(n_kv * n_q));
                ggml_backend_tensor_set(m_dev, hMask->data(), 0, hMask->size() * sizeof(ggml_fp16_t));
            }

            ggml_tensor * out_dev = ggml_flash_attn_ext(ctx, q_dev, k_dev, v_dev, m_dev, sc, 0.0f, 0.0f);
            ggml_set_output(out_dev);
            CHECK(ggml_backend_dev_supports_op(dev_iluv, out_dev));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out_dev);
            ggml_backend_sched_reset(sched);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf));
            CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, out_dev) == be_iluv);
            CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

            const size_t       n_out = static_cast<size_t>(D * Hq * n_q);
            std::vector<float> got(n_out, -1.0f);
            ggml_backend_tensor_get(out_dev, got.data(), 0, n_out * sizeof(float));
            for (float v : got) {
                CHECK(!std::isnan(v) && !std::isinf(v));
            }

            // CPU golden reference
            std::vector<uint8_t>  cpu_mem(2 * 1024 * 1024);
            ggml_init_params      pc{ cpu_mem.size(), cpu_mem.data(), true };
            ggml_context *        ctx_c = ggml_init(pc);
            ggml_tensor *         qc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, D, n_q, Hq);
            ggml_tensor *         kc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor *         vc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor *         mc    = hMask != nullptr ? ggml_new_tensor_2d(ctx_c, GGML_TYPE_F16, n_kv, n_q) : nullptr;
            ggml_tensor *         oc    = ggml_flash_attn_ext(ctx_c, qc, kc, vc, mc, sc, 0.0f, 0.0f);
            ggml_backend_buffer_t cbuf  = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
            CHECK(cbuf != nullptr);
            ggml_backend_tensor_set(qc, hQ.data(), 0, hQ.size() * sizeof(float));
            ggml_backend_tensor_set(kc, hK.data(), 0, hK.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(vc, hV.data(), 0, hV.size() * sizeof(ggml_fp16_t));
            if (mc != nullptr) {
                ggml_backend_tensor_set(mc, hMask->data(), 0, hMask->size() * sizeof(ggml_fp16_t));
            }
            ggml_cgraph * gfc = ggml_new_graph(ctx_c);
            ggml_build_forward_expand(gfc, oc);
            const std::vector<float> ref = run_cpu_graph(gfc, oc);

            if (all_masked_q_slot >= 0) {
                const size_t slot_elems = static_cast<size_t>(D * Hq);
                for (int qi = 0; qi < n_q; ++qi) {
                    const size_t base = static_cast<size_t>(qi) * slot_elems;
                    if (qi == all_masked_q_slot) {
                        for (size_t i = 0; i < slot_elems; ++i) {
                            CHECK(got[base + i] == 0.0f);
                        }
                    } else {
                        for (size_t i = 0; i < slot_elems; ++i) {
                            CHECK(std::fabs(got[base + i] - ref[base + i]) < tol);
                        }
                    }
                }
            } else {
                CHECK(max_abs_diff(got, ref) < tol);
            }

            ggml_backend_buffer_free(cbuf);
            ggml_free(ctx_c);
            ggml_backend_buffer_free(in_buf);
            ggml_free(ctx);
            ggml_free(ctx_in);
        };

        // 13a. Masked & unmasked decode across Q_CTX in {1, 2} and n_kv in {128, 512, 2048} (SPLIT_K = 1, 4, 8)
        for (int n_kv : { 128, 512, 2048 }) {
            // Q_CTX = 1 masked (first half valid with finite bias, second half -inf) & unmasked
            {
                std::vector<ggml_fp16_t> hMask(static_cast<size_t>(n_kv), neg_inf_f16);
                for (int ki = 0; ki < n_kv / 2; ++ki) {
                    hMask[static_cast<size_t>(ki)] = ggml_fp32_to_fp16(-0.125f * static_cast<float>(ki % 5));
                }
                run_fa_check(1, n_kv, &hMask, 1e-3f, -1);
                run_fa_check(1, n_kv, nullptr, 1e-3f, -1);
            }
            // Q_CTX = 2 unified KV cache: slot 0 attends [0, n_kv/2), slot 1 attends [n_kv/2, n_kv)
            {
                std::vector<ggml_fp16_t> hMask(static_cast<size_t>(2 * n_kv), neg_inf_f16);
                for (int ki = 0; ki < n_kv / 2; ++ki) {
                    hMask[static_cast<size_t>(ki)] = zero_f16;
                }
                for (int ki = n_kv / 2; ki < n_kv; ++ki) {
                    hMask[static_cast<size_t>(n_kv + ki)] = ggml_fp32_to_fp16(-0.25f * static_cast<float>(ki % 4));
                }
                run_fa_check(2, n_kv, &hMask, 1e-3f, -1);
                run_fa_check(2, n_kv, nullptr, 1e-3f, -1);
            }
        }

        // 13b. All-masked split edge cases (n_kv = 512 -> SPLIT_K = 4):
        //      - Partial-row all-masked splits (3 of 4 splits 100% -inf) vs CPU
        //      - Full-row all-masked slot 0 (4 of 4 splits 100% -inf -> exact 0.0f, zero NaNs) + active slot 1 vs CPU
        {
            constexpr int            n_kv = 512;
            std::vector<ggml_fp16_t> hMaskSplit(static_cast<size_t>(2 * n_kv), neg_inf_f16);
            for (int ki = n_kv - 16; ki < n_kv; ++ki) {
                hMaskSplit[static_cast<size_t>(ki)] = zero_f16;
            }
            for (int ki = 0; ki < 16; ++ki) {
                hMaskSplit[static_cast<size_t>(n_kv + ki)] = zero_f16;
            }
            run_fa_check(2, n_kv, &hMaskSplit, 1e-3f, -1);

            std::vector<ggml_fp16_t> hMaskAll(static_cast<size_t>(2 * n_kv), neg_inf_f16);
            for (int ki = 256; ki < 320; ++ki) {
                hMaskAll[static_cast<size_t>(n_kv + ki)] = zero_f16;
            }
            run_fa_check(2, n_kv, &hMaskAll, 1e-3f, /*all_masked_q_slot=*/0);
        }

        // 13c. FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q=0 fallback toggle (routes to _attn_fwd / legacy decode;
        //      both rows keep valid leading prefix tokens so upstream _attn_fwd does not hit an all--inf first tile)
        {
            constexpr int            n_kv = 512;
            std::vector<ggml_fp16_t> hMask(static_cast<size_t>(2 * n_kv), neg_inf_f16);
            for (int ki = 0; ki < n_kv / 2; ++ki) {
                hMask[static_cast<size_t>(ki)] = zero_f16;
            }
            for (int ki = 0; ki < (3 * n_kv) / 4; ++ki) {
                hMask[static_cast<size_t>(n_kv + ki)] = zero_f16;
            }
            setenv("FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q", "0", 1);
            run_fa_check(2, n_kv, &hMask, 5e-3f, -1);
            run_fa_check(1, n_kv, nullptr, 1e-3f, -1);
            unsetenv("FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q");
        }

        // 13d. Prefill (Q_CTX = 16 > max_q=8) continues routing to _attn_fwd with causal mask
        {
            constexpr int            n_q  = 16;
            constexpr int            n_kv = 128;
            std::vector<ggml_fp16_t> hMask(static_cast<size_t>(n_q * n_kv), neg_inf_f16);
            for (int qi = 0; qi < n_q; ++qi) {
                const int limit = n_kv - n_q + qi + 1;
                for (int ki = 0; ki < limit; ++ki) {
                    hMask[static_cast<size_t>(qi * n_kv + ki)] = zero_f16;
                }
            }
            run_fa_check(n_q, n_kv, &hMask, 5e-3f, -1);
        }

        // 13e. FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE runtime SPLIT_K override (n_kv=512 -> force 1, 8, auto;
        //      n_kv=2048 -> force 64, 128 on GQA Stage 1 + Stage 2 reduce)
        {
            constexpr int            n_kv = 512;
            std::vector<ggml_fp16_t> hMask(static_cast<size_t>(2 * n_kv), neg_inf_f16);
            for (int ki = 0; ki < n_kv / 2; ++ki) {
                hMask[static_cast<size_t>(ki)] = zero_f16;
            }
            for (int ki = n_kv / 2; ki < n_kv; ++ki) {
                hMask[static_cast<size_t>(n_kv + ki)] = ggml_fp32_to_fp16(-0.125f * static_cast<float>(ki % 4));
            }
            for (const char * force_val : { "1", "8", "auto" }) {
                setenv("FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE", force_val, 1);
                run_fa_check(1, n_kv, nullptr, 1e-3f, -1);
                run_fa_check(2, n_kv, &hMask, 1e-3f, -1);
            }

            constexpr int            n_kv_long = 2048;
            std::vector<ggml_fp16_t> hMaskLong(static_cast<size_t>(2 * n_kv_long), neg_inf_f16);
            for (int ki = 0; ki < n_kv_long / 2; ++ki) {
                hMaskLong[static_cast<size_t>(ki)] = zero_f16;
            }
            for (int ki = n_kv_long / 2; ki < n_kv_long; ++ki) {
                hMaskLong[static_cast<size_t>(n_kv_long + ki)] = zero_f16;
            }
            for (const char * force_val : { "64", "128" }) {
                setenv("FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE", force_val, 1);
                run_fa_check(1, n_kv_long, nullptr, 1e-3f, -1);
                run_fa_check(2, n_kv_long, &hMaskLong, 1e-3f, -1);
            }
            unsetenv("FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE");
        }

        // 13f. FLAGOS_ILUVATAR_ATTN_GQA=0 fallback toggle + per-head mask (mask->ne[2] == Hq) fallback to per-Q-head Split-KV
        {
            constexpr int            n_kv = 512;
            std::vector<ggml_fp16_t> hMask(static_cast<size_t>(2 * n_kv), neg_inf_f16);
            for (int ki = 0; ki < n_kv / 2; ++ki) {
                hMask[static_cast<size_t>(ki)] = zero_f16;
            }
            for (int ki = n_kv / 2; ki < n_kv; ++ki) {
                hMask[static_cast<size_t>(n_kv + ki)] = zero_f16;
            }
            setenv("FLAGOS_ILUVATAR_ATTN_GQA", "0", 1);
            run_fa_check(1, n_kv, nullptr, 1e-3f, -1);
            run_fa_check(2, n_kv, &hMask, 1e-3f, -1);
            unsetenv("FLAGOS_ILUVATAR_ATTN_GQA");

            // Per-head mask (ne[2] == Hq): GQA path must fall back to per-Q-head masked_decode_splitk
            ggml_init_params pin{ ctx_mem, ctx_in_buf.data(), true };
            ggml_init_params p{ ctx_mem, ctx_buf.data(), true };
            ggml_context *   ctx_in = ggml_init(pin);
            ggml_context *   ctx    = ggml_init(p);

            ggml_tensor * q_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, 1, Hq);
            ggml_tensor * k_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor * v_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor * m_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, n_kv, 1, Hq);
            ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
            CHECK(in_buf != nullptr);

            std::vector<float>       hQ(static_cast<size_t>(D * Hq));
            std::vector<ggml_fp16_t> hK(static_cast<size_t>(D * n_kv * Hkv));
            std::vector<ggml_fp16_t> hV(static_cast<size_t>(D * n_kv * Hkv));
            std::vector<ggml_fp16_t> hM3(static_cast<size_t>(n_kv * Hq), neg_inf_f16);
            for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = std::sin(static_cast<float>(i + 1) * 0.17f) * 0.6f;
            for (size_t i = 0; i < hK.size(); ++i) hK[i] = ggml_fp32_to_fp16(std::cos(static_cast<float>(i + 3) * 0.13f) * 0.5f);
            for (size_t i = 0; i < hV.size(); ++i) hV[i] = ggml_fp32_to_fp16(std::sin(static_cast<float>(i + 7) * 0.11f) * 0.4f);
            for (int h = 0; h < Hq; ++h) {
                const int start = (h % 2 == 0) ? 0 : (n_kv / 2);
                const int end   = start + n_kv / 2;
                for (int ki = start; ki < end; ++ki) {
                    hM3[static_cast<size_t>(h * n_kv + ki)] = ggml_fp32_to_fp16(-0.0625f * static_cast<float>(h));
                }
            }
            ggml_backend_tensor_set(q_dev, hQ.data(), 0, hQ.size() * sizeof(float));
            ggml_backend_tensor_set(k_dev, hK.data(), 0, hK.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(v_dev, hV.data(), 0, hV.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(m_dev, hM3.data(), 0, hM3.size() * sizeof(ggml_fp16_t));

            ggml_tensor * out_dev = ggml_flash_attn_ext(ctx, q_dev, k_dev, v_dev, m_dev, sc, 0.0f, 0.0f);
            ggml_set_output(out_dev);
            CHECK(ggml_backend_dev_supports_op(dev_iluv, out_dev));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out_dev);
            ggml_backend_sched_reset(sched);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf));
            CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
            CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> got(static_cast<size_t>(D * Hq), -1.0f);
            ggml_backend_tensor_get(out_dev, got.data(), 0, got.size() * sizeof(float));
            for (float v : got) { CHECK(!std::isnan(v) && !std::isinf(v)); }

            std::vector<uint8_t>  cpu_mem(2 * 1024 * 1024);
            ggml_init_params      pc{ cpu_mem.size(), cpu_mem.data(), true };
            ggml_context *        ctx_c = ggml_init(pc);
            ggml_tensor *         qc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, D, 1, Hq);
            ggml_tensor *         kc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor *         vc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D, n_kv, Hkv);
            ggml_tensor *         mc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, n_kv, 1, Hq);
            ggml_tensor *         oc    = ggml_flash_attn_ext(ctx_c, qc, kc, vc, mc, sc, 0.0f, 0.0f);
            ggml_backend_buffer_t cbuf  = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
            CHECK(cbuf != nullptr);
            ggml_backend_tensor_set(qc, hQ.data(), 0, hQ.size() * sizeof(float));
            ggml_backend_tensor_set(kc, hK.data(), 0, hK.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(vc, hV.data(), 0, hV.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(mc, hM3.data(), 0, hM3.size() * sizeof(ggml_fp16_t));
            ggml_cgraph * gfc = ggml_new_graph(ctx_c);
            ggml_build_forward_expand(gfc, oc);
            const std::vector<float> ref = run_cpu_graph(gfc, oc);
            CHECK(max_abs_diff(got, ref) < 1e-3f);

            ggml_backend_buffer_free(cbuf);
            ggml_free(ctx_c);
            ggml_backend_buffer_free(in_buf);
            ggml_free(ctx);
            ggml_free(ctx_in);
        }

        // 13g. Custom NaN-safe tile-skipping prefill FlashAttention (masked_attn_prefill_kernel):
        //      - Leading 128x64 all--inf block at column 0 (exact failure mode of test-backend-ops on upstream _attn_fwd)
        //        plus a full-row all--inf query row (must output exact 0.0f with zero NaNs), g=8, Q_CTX=128, KV=1024
        //      - Causal upper-triangular mask (50% tile-skip) on Q_CTX=128, KV=256, g=4
        //      - FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM=0 fallback toggle on causal Q_CTX=16, KV=128
        {
            constexpr int n_q_p  = 128;
            constexpr int n_kv_p = 1024;
            constexpr int hq_p   = 16;
            constexpr int hkv_p  = 2;  // g = 8

            ggml_init_params pin{ ctx_mem, ctx_in_buf.data(), true };
            ggml_init_params p{ ctx_mem, ctx_buf.data(), true };
            ggml_context *   ctx_in = ggml_init(pin);
            ggml_context *   ctx    = ggml_init(p);

            ggml_tensor * q_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, n_q_p, hq_p);
            ggml_tensor * k_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D, n_kv_p, hkv_p);
            ggml_tensor * v_dev = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D, n_kv_p, hkv_p);
            ggml_tensor * m_dev = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, n_kv_p, n_q_p);
            ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
            CHECK(in_buf != nullptr);

            std::vector<float>       hQ(static_cast<size_t>(D * n_q_p * hq_p));
            std::vector<ggml_fp16_t> hK(static_cast<size_t>(D * n_kv_p * hkv_p));
            std::vector<ggml_fp16_t> hV(static_cast<size_t>(D * n_kv_p * hkv_p));
            std::vector<ggml_fp16_t> hM(static_cast<size_t>(n_kv_p * n_q_p));
            for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = std::sin(static_cast<float>(i + 1) * 0.17f) * 0.5f;
            for (size_t i = 0; i < hK.size(); ++i) hK[i] = ggml_fp32_to_fp16(std::cos(static_cast<float>(i + 3) * 0.13f) * 0.5f);
            for (size_t i = 0; i < hV.size(); ++i) hV[i] = ggml_fp32_to_fp16(std::sin(static_cast<float>(i + 7) * 0.11f) * 0.4f);
            for (int qi = 0; qi < n_q_p; ++qi) {
                for (int ki = 0; ki < n_kv_p; ++ki) {
                    const float bias = 0.125f * static_cast<float>((qi + ki) % 7 - 3);
                    hM[static_cast<size_t>(qi * n_kv_p + ki)] = ggml_fp32_to_fp16(bias);
                }
            }
            // Stamp deterministic 128x64 leading -inf block on rows [0, 64), cols [0, 128),
            // plus a mid-row 128x64 -inf block on rows [32, 96), cols [256, 384),
            // plus a full-row all--inf row at qi = 127.
            for (int qi = 0; qi < 64; ++qi) {
                for (int ki = 0; ki < 128; ++ki) {
                    hM[static_cast<size_t>(qi * n_kv_p + ki)] = neg_inf_f16;
                }
            }
            for (int qi = 32; qi < 96; ++qi) {
                for (int ki = 256; ki < 384; ++ki) {
                    hM[static_cast<size_t>(qi * n_kv_p + ki)] = neg_inf_f16;
                }
            }
            for (int ki = 0; ki < n_kv_p; ++ki) {
                hM[static_cast<size_t>((n_q_p - 1) * n_kv_p + ki)] = neg_inf_f16;
            }

            ggml_backend_tensor_set(q_dev, hQ.data(), 0, hQ.size() * sizeof(float));
            ggml_backend_tensor_set(k_dev, hK.data(), 0, hK.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(v_dev, hV.data(), 0, hV.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(m_dev, hM.data(), 0, hM.size() * sizeof(ggml_fp16_t));

            ggml_tensor * out_dev = ggml_flash_attn_ext(ctx, q_dev, k_dev, v_dev, m_dev, sc, 0.0f, 0.0f);
            ggml_set_output(out_dev);
            CHECK(ggml_backend_dev_supports_op(dev_iluv, out_dev));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out_dev);
            ggml_backend_sched_reset(sched);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf));
            CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
            CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> got(static_cast<size_t>(D * hq_p * n_q_p), -1.0f);
            ggml_backend_tensor_get(out_dev, got.data(), 0, got.size() * sizeof(float));
            for (float v : got) { CHECK(!std::isnan(v) && !std::isinf(v)); }

            std::vector<uint8_t>  cpu_mem(2 * 1024 * 1024);
            ggml_init_params      pc{ cpu_mem.size(), cpu_mem.data(), true };
            ggml_context *        ctx_c = ggml_init(pc);
            ggml_tensor *         qc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, D, n_q_p, hq_p);
            ggml_tensor *         kc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D, n_kv_p, hkv_p);
            ggml_tensor *         vc    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D, n_kv_p, hkv_p);
            ggml_tensor *         mc    = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F16, n_kv_p, n_q_p);
            ggml_tensor *         oc    = ggml_flash_attn_ext(ctx_c, qc, kc, vc, mc, sc, 0.0f, 0.0f);
            ggml_backend_buffer_t cbuf  = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
            CHECK(cbuf != nullptr);
            ggml_backend_tensor_set(qc, hQ.data(), 0, hQ.size() * sizeof(float));
            ggml_backend_tensor_set(kc, hK.data(), 0, hK.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(vc, hV.data(), 0, hV.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(mc, hM.data(), 0, hM.size() * sizeof(ggml_fp16_t));
            ggml_cgraph * gfc = ggml_new_graph(ctx_c);
            ggml_build_forward_expand(gfc, oc);
            const std::vector<float> ref = run_cpu_graph(gfc, oc);

            const size_t row_elems = static_cast<size_t>(D * hq_p);
            for (int qi = 0; qi < n_q_p; ++qi) {
                const size_t base = static_cast<size_t>(qi) * row_elems;
                if (qi == n_q_p - 1) {
                    for (size_t i = 0; i < row_elems; ++i) {
                        CHECK(got[base + i] == 0.0f);
                    }
                } else {
                    for (size_t i = 0; i < row_elems; ++i) {
                        CHECK(std::fabs(got[base + i] - ref[base + i]) < 2e-3f);
                    }
                }
            }

            ggml_backend_buffer_free(cbuf);
            ggml_free(ctx_c);
            ggml_backend_buffer_free(in_buf);
            ggml_free(ctx);
            ggml_free(ctx_in);

            // Causal mask (50% tile-skip) on Q_CTX=128, KV=256, plus PREFILL_CUSTOM=0 fallback toggle
            std::vector<ggml_fp16_t> hCausal(static_cast<size_t>(128 * 256), neg_inf_f16);
            for (int qi = 0; qi < 128; ++qi) {
                const int limit = 256 - 128 + qi + 1;
                for (int ki = 0; ki < limit; ++ki) {
                    hCausal[static_cast<size_t>(qi * 256 + ki)] = zero_f16;
                }
            }
            run_fa_check(128, 256, &hCausal, 2e-3f, -1);

            std::vector<ggml_fp16_t> hSmall(static_cast<size_t>(16 * 128), neg_inf_f16);
            for (int qi = 0; qi < 16; ++qi) {
                const int limit = 128 - 16 + qi + 1;
                for (int ki = 0; ki < limit; ++ki) {
                    hSmall[static_cast<size_t>(qi * 128 + ki)] = zero_f16;
                }
            }
            setenv("FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM", "0", 1);
            run_fa_check(16, 128, &hSmall, 5e-3f, -1);
            unsetenv("FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM");
        }

        // 13h. Scheduled dirKT + CoreX SME Prefill FlashAttention v2 (classify -> schedule -> masked_prefill_v2):
        //      - Odd causal Q=130, KV=257 (F16 KV, F16 mask, D=128, Hq=8, Hkv=2, G=4)
        //      - c=2 disjoint 2-slot mask (Q=256, KV=512) exercising per-Q-block ZeroRange + PartialIdx schedules
        //      - Leading all-masked 128x128 block + finite ALiBi-like non-zero bias + all-masked row (zero NaNs)
        //      - FLAGOS_ILUVATAR_ATTN_PREFILL_V2=0 fallback check (verifying parity when v2 is disabled)
        {
            // (a) Odd causal Q=130, KV=257 (both v2=1 default and v2=0 fallback)
            constexpr int            q_odd  = 130;
            constexpr int            kv_odd = 257;
            std::vector<ggml_fp16_t> hOddCausal(static_cast<size_t>(q_odd * kv_odd), neg_inf_f16);
            for (int qi = 0; qi < q_odd; ++qi) {
                const int limit = kv_odd - q_odd + qi + 1;
                for (int ki = 0; ki < limit; ++ki) {
                    hOddCausal[static_cast<size_t>(qi * kv_odd + ki)] = zero_f16;
                }
            }
            setenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2", "1", 1);
            run_fa_check(q_odd, kv_odd, &hOddCausal, 2e-3f, -1);
            setenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2", "0", 1);
            run_fa_check(q_odd, kv_odd, &hOddCausal, 2e-3f, -1);

            // (b) c=2 disjoint 2-slot mask: Q=256, KV=512
            //     Slot 0 (qi in [0, 128)) attends causal within [0, 256);
            //     Slot 1 (qi in [128, 256)) attends causal within [256, 512).
            //     Block (bm=0, bn=0) is all-zero (ZeroRange=[0,1)); (bm=1, bn=2) is all-zero (ZeroRange=[2,3)).
            constexpr int            q_c2  = 256;
            constexpr int            kv_c2 = 512;
            std::vector<ggml_fp16_t> hC2Disjoint(static_cast<size_t>(q_c2 * kv_c2), neg_inf_f16);
            for (int qi = 0; qi < 128; ++qi) {
                const int limit = 128 + qi + 1;
                for (int ki = 0; ki < limit; ++ki) {
                    hC2Disjoint[static_cast<size_t>(qi * kv_c2 + ki)] = zero_f16;
                }
            }
            for (int qi = 128; qi < 256; ++qi) {
                const int local_q = qi - 128;
                const int limit   = 256 + 128 + local_q + 1;
                for (int ki = 256; ki < limit; ++ki) {
                    hC2Disjoint[static_cast<size_t>(qi * kv_c2 + ki)] = zero_f16;
                }
            }
            setenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2", "1", 1);
            run_fa_check(q_c2, kv_c2, &hC2Disjoint, 2e-3f, -1);
            setenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2", "0", 1);
            run_fa_check(q_c2, kv_c2, &hC2Disjoint, 2e-3f, -1);

            // (c) Leading all-masked 128x128 block + finite non-zero ALiBi-like bias + all-masked last row
            constexpr int            q_alibi  = 130;
            constexpr int            kv_alibi = 384;
            std::vector<ggml_fp16_t> hAlibi(static_cast<size_t>(q_alibi * kv_alibi), neg_inf_f16);
            for (int qi = 0; qi < q_alibi - 1; ++qi) {
                const int k_start = (qi < 128) ? 128 : 0;
                for (int ki = k_start; ki < kv_alibi; ++ki) {
                    // Mix an all-zero middle block [128, 256) on qi >= 128 with finite ALiBi-like bias elsewhere
                    const float bias = (qi >= 128 && ki >= 128 && ki < 256)
                                           ? 0.0f
                                           : (-0.01f * static_cast<float>(std::abs(ki - qi) % 37 + 1));
                    hAlibi[static_cast<size_t>(qi * kv_alibi + ki)] = ggml_fp32_to_fp16(bias);
                }
            }
            setenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2", "1", 1);
            run_fa_check(q_alibi, kv_alibi, &hAlibi, 2e-3f, /*all_masked_q_slot=*/q_alibi - 1);
            unsetenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2");
        }

        if (prev_max_q != nullptr) {
            setenv("FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q", saved_max_q.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_ATTN_SPLITK_MAX_Q");
        }
        if (prev_sk_frc != nullptr) {
            setenv("FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE", saved_sk_frc.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_ATTN_SPLITK_FORCE");
        }
        if (prev_gqa != nullptr) {
            setenv("FLAGOS_ILUVATAR_ATTN_GQA", saved_gqa.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_ATTN_GQA");
        }
        if (prev_prefill != nullptr) {
            setenv("FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM", saved_prefill.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_ATTN_PREFILL_CUSTOM");
        }
        if (prev_pref_v2 != nullptr) {
            setenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2", saved_pref_v2.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_ATTN_PREFILL_V2");
        }
    }

    // Case 14: Contiguous 1D / row-broadcast elementwise fast paths (FLAGOS_ILUVATAR_CONTIG_ELEMWISE=1 vs =0):
    //          cpy_f32_to_f16_flat, cpy_f32_to_f32_flat, add_f32_rowbcast, mul_f32_rowbcast (odd ne0=131, nrows=17),
    //          swiglu_f32_split_flat (odd ne=197), and single-tensor ggml_glu(..., swapped=true) vs CPU parity.
    {
        const char *      prev_ce  = std::getenv("FLAGOS_ILUVATAR_CONTIG_ELEMWISE");
        const std::string saved_ce = prev_ce != nullptr ? std::string(prev_ce) : std::string();

        constexpr int NE0    = 131;
        constexpr int NROWS  = 17;
        constexpr int N      = NE0 * NROWS;
        constexpr int NE_GLU = 197;

        std::vector<float> hA(N), hB(NE0), hG(NE_GLU), hU(NE_GLU), hGU(2 * NE_GLU);
        for (int i = 0; i < N; ++i) {
            hA[static_cast<size_t>(i)] = std::sin(static_cast<float>(i + 1) * 0.13f) * 1.5f;
        }
        for (int i = 0; i < NE0; ++i) {
            hB[static_cast<size_t>(i)] = std::cos(static_cast<float>(i + 3) * 0.19f) * 0.75f;
        }
        for (int i = 0; i < NE_GLU; ++i) {
            hG[static_cast<size_t>(i)]            = std::sin(static_cast<float>(i + 5) * 0.17f) * 2.0f;
            hU[static_cast<size_t>(i)]            = std::cos(static_cast<float>(i + 7) * 0.11f) * 1.25f;
            hGU[static_cast<size_t>(i)]           = hU[static_cast<size_t>(i)];
            hGU[static_cast<size_t>(NE_GLU + i)]  = hG[static_cast<size_t>(i)];
        }

        auto build_ce_graph = [&](ggml_context * c, ggml_tensor * a, ggml_tensor * b,
                                  ggml_tensor * g, ggml_tensor * u, ggml_tensor * gu,
                                  ggml_tensor ** out_cpy16, ggml_tensor ** out_cpy32,
                                  ggml_tensor ** out_add, ggml_tensor ** out_mul,
                                  ggml_tensor ** out_glu0, ggml_tensor ** out_glu1) {
            ggml_tensor * d_f16 = ggml_new_tensor_2d(c, GGML_TYPE_F16, NE0, NROWS);
            ggml_tensor * d_f32 = ggml_new_tensor_2d(c, GGML_TYPE_F32, NE0, NROWS);
            *out_cpy16          = ggml_cpy(c, a, d_f16);
            *out_cpy32          = ggml_cpy(c, a, d_f32);
            *out_add            = ggml_add(c, a, b);
            *out_mul            = ggml_mul(c, a, b);
            *out_glu0           = ggml_swiglu_split(c, g, u);
            *out_glu1           = ggml_glu(c, gu, GGML_GLU_OP_SWIGLU, true);
        };

        // CPU golden reference
        std::vector<uint8_t>  cpu_mem(2 * 1024 * 1024);
        ggml_init_params      pc{ cpu_mem.size(), cpu_mem.data(), true };
        ggml_context *        ctx_c = ggml_init(pc);
        ggml_tensor *         ca    = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, NE0, NROWS);
        ggml_tensor *         cb    = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, NE0, 1);
        ggml_tensor *         cg    = ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, NE_GLU);
        ggml_tensor *         cu    = ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, NE_GLU);
        ggml_tensor *         cgu   = ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, 2 * NE_GLU);
        ggml_tensor *         rc16  = nullptr, * rc32 = nullptr, * radd = nullptr, * rmul = nullptr, * rglu0 = nullptr,
                      * rglu1       = nullptr;
        build_ce_graph(ctx_c, ca, cb, cg, cu, cgu, &rc16, &rc32, &radd, &rmul, &rglu0, &rglu1);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
        CHECK(cbuf != nullptr);
        ggml_backend_tensor_set(ca,  hA.data(),  0, hA.size()  * sizeof(float));
        ggml_backend_tensor_set(cb,  hB.data(),  0, hB.size()  * sizeof(float));
        ggml_backend_tensor_set(cg,  hG.data(),  0, hG.size()  * sizeof(float));
        ggml_backend_tensor_set(cu,  hU.data(),  0, hU.size()  * sizeof(float));
        ggml_backend_tensor_set(cgu, hGU.data(), 0, hGU.size() * sizeof(float));
        ggml_cgraph * gfc = ggml_new_graph(ctx_c);
        ggml_build_forward_expand(gfc, rc16);
        ggml_build_forward_expand(gfc, rc32);
        ggml_build_forward_expand(gfc, radd);
        ggml_build_forward_expand(gfc, rmul);
        ggml_build_forward_expand(gfc, rglu0);
        ggml_build_forward_expand(gfc, rglu1);
        CHECK(ggml_backend_graph_compute(be_cpu, gfc) == GGML_STATUS_SUCCESS);

        std::vector<ggml_fp16_t> ref_c16(N);
        std::vector<float>       ref_c32(N), ref_add(N), ref_mul(N), ref_glu0(NE_GLU), ref_glu1(NE_GLU);
        ggml_backend_tensor_get(rc16,  ref_c16.data(),  0, ref_c16.size()  * sizeof(ggml_fp16_t));
        ggml_backend_tensor_get(rc32,  ref_c32.data(),  0, ref_c32.size()  * sizeof(float));
        ggml_backend_tensor_get(radd,  ref_add.data(),  0, ref_add.size()  * sizeof(float));
        ggml_backend_tensor_get(rmul,  ref_mul.data(),  0, ref_mul.size()  * sizeof(float));
        ggml_backend_tensor_get(rglu0, ref_glu0.data(), 0, ref_glu0.size() * sizeof(float));
        ggml_backend_tensor_get(rglu1, ref_glu1.data(), 0, ref_glu1.size() * sizeof(float));

        for (const char * ce_val : { "1", "0" }) {
            setenv("FLAGOS_ILUVATAR_CONTIG_ELEMWISE", ce_val, 1);

            ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
            ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
            ggml_context *        ctx_in = ggml_init(pin);
            ggml_context *        ctx    = ggml_init(p);
            ggml_tensor *         da     = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, NE0, NROWS);
            ggml_tensor *         db     = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, NE0, 1);
            ggml_tensor *         dg     = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, NE_GLU);
            ggml_tensor *         du     = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, NE_GLU);
            ggml_tensor *         dgu    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 2 * NE_GLU);
            ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
            CHECK(in_buf != nullptr);

            ggml_tensor * oc16 = nullptr, * oc32 = nullptr, * oadd = nullptr, * omul = nullptr, * oglu0 = nullptr,
                          * oglu1 = nullptr;
            build_ce_graph(ctx, da, db, dg, du, dgu, &oc16, &oc32, &oadd, &omul, &oglu0, &oglu1);
            ggml_set_output(oc16);
            ggml_set_output(oc32);
            ggml_set_output(oadd);
            ggml_set_output(omul);
            ggml_set_output(oglu0);
            ggml_set_output(oglu1);
            CHECK(ggml_backend_dev_supports_op(dev_iluv, oc16));
            CHECK(ggml_backend_dev_supports_op(dev_iluv, oc32));
            CHECK(ggml_backend_dev_supports_op(dev_iluv, oadd));
            CHECK(ggml_backend_dev_supports_op(dev_iluv, omul));
            CHECK(ggml_backend_dev_supports_op(dev_iluv, oglu0));
            CHECK(ggml_backend_dev_supports_op(dev_iluv, oglu1));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, oc16);
            ggml_build_forward_expand(gf, oc32);
            ggml_build_forward_expand(gf, oadd);
            ggml_build_forward_expand(gf, omul);
            ggml_build_forward_expand(gf, oglu0);
            ggml_build_forward_expand(gf, oglu1);
            ggml_backend_sched_reset(sched);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf));
            CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, oc16) == be_iluv);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, oc32) == be_iluv);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, oadd) == be_iluv);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, omul) == be_iluv);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, oglu0) == be_iluv);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, oglu1) == be_iluv);

            ggml_backend_tensor_set(da,  hA.data(),  0, hA.size()  * sizeof(float));
            ggml_backend_tensor_set(db,  hB.data(),  0, hB.size()  * sizeof(float));
            ggml_backend_tensor_set(dg,  hG.data(),  0, hG.size()  * sizeof(float));
            ggml_backend_tensor_set(du,  hU.data(),  0, hU.size()  * sizeof(float));
            ggml_backend_tensor_set(dgu, hGU.data(), 0, hGU.size() * sizeof(float));
            CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

            std::vector<ggml_fp16_t> got_c16(N);
            std::vector<float>       got_c32(N), got_add(N), got_mul(N), got_glu0(NE_GLU), got_glu1(NE_GLU);
            ggml_backend_tensor_get(oc16,  got_c16.data(),  0, got_c16.size()  * sizeof(ggml_fp16_t));
            ggml_backend_tensor_get(oc32,  got_c32.data(),  0, got_c32.size()  * sizeof(float));
            ggml_backend_tensor_get(oadd,  got_add.data(),  0, got_add.size()  * sizeof(float));
            ggml_backend_tensor_get(omul,  got_mul.data(),  0, got_mul.size()  * sizeof(float));
            ggml_backend_tensor_get(oglu0, got_glu0.data(), 0, got_glu0.size() * sizeof(float));
            ggml_backend_tensor_get(oglu1, got_glu1.data(), 0, got_glu1.size() * sizeof(float));

            for (int i = 0; i < N; ++i) {
                const float g16 = ggml_fp16_to_fp32(got_c16[static_cast<size_t>(i)]);
                const float r16 = ggml_fp16_to_fp32(ref_c16[static_cast<size_t>(i)]);
                CHECK(std::fabs(g16 - r16) <= 1e-3f);
            }
            CHECK(max_abs_diff(got_c32,  ref_c32)  == 0.0f);
            CHECK(max_abs_diff(got_add,  ref_add)  < 1e-5f);
            CHECK(max_abs_diff(got_mul,  ref_mul)  < 1e-5f);
            CHECK(max_abs_diff(got_glu0, ref_glu0) < 1e-5f);
            CHECK(max_abs_diff(got_glu1, ref_glu1) < 1e-5f);

            ggml_backend_buffer_free(in_buf);
            ggml_free(ctx);
            ggml_free(ctx_in);
        }

        ggml_backend_buffer_free(cbuf);
        ggml_free(ctx_c);

        if (prev_ce != nullptr) {
            setenv("FLAGOS_ILUVATAR_CONTIG_ELEMWISE", saved_ce.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_CONTIG_ELEMWISE");
        }
    }

    // Case 14b: Multi-node plan cache reuse (FLAGOS_ILUVATAR_PLAN_CACHE_REUSE=1 vs =0):
    //           - Two F16 MUL_MAT nodes (gate & up, M=32, K=128, N=16) sharing the same F32 input X
    //             (deduplicating F32->F16 activation cast in persistent workspace)
    //           - Two FLASH_ATTN_EXT nodes (Q=130, KV=257, D=128, Hq=8, Hkv=2) sharing the same KQ_mask
    //             (deduplicating mask_classify_v2 + mask_schedule_v2 in persistent workspace)
    {
        const char *      prev_pcr  = std::getenv("FLAGOS_ILUVATAR_PLAN_CACHE_REUSE");
        const std::string saved_pcr = prev_pcr != nullptr ? std::string(prev_pcr) : std::string();

        constexpr int M_MM = 32, K_MM = 128, N_MM = 16;
        constexpr int D_FA = 128, Hq_FA = 8, Hkv_FA = 2, Q_FA = 130, KV_FA = 257;
        const float   sc_fa = 1.0f / std::sqrt(static_cast<float>(D_FA));
        const ggml_fp16_t neg_inf_f16 = ggml_fp32_to_fp16(-INFINITY);
        const ggml_fp16_t zero_f16    = ggml_fp32_to_fp16(0.0f);

        std::vector<ggml_fp16_t> hWg(K_MM * N_MM), hWu(K_MM * N_MM);
        std::vector<float>       hX(K_MM * M_MM);
        for (int i = 0; i < K_MM * N_MM; ++i) {
            hWg[static_cast<size_t>(i)] = ggml_fp32_to_fp16(std::sin(static_cast<float>(i + 1) * 0.13f) * 0.25f);
            hWu[static_cast<size_t>(i)] = ggml_fp32_to_fp16(std::cos(static_cast<float>(i + 3) * 0.11f) * 0.25f);
        }
        for (int i = 0; i < K_MM * M_MM; ++i) {
            hX[static_cast<size_t>(i)] = std::sin(static_cast<float>(i + 5) * 0.17f) * 0.4f;
        }

        std::vector<float>       hQ1(D_FA * Q_FA * Hq_FA), hQ2(D_FA * Q_FA * Hq_FA);
        std::vector<ggml_fp16_t> hK1(D_FA * KV_FA * Hkv_FA), hV1(D_FA * KV_FA * Hkv_FA);
        std::vector<ggml_fp16_t> hK2(D_FA * KV_FA * Hkv_FA), hV2(D_FA * KV_FA * Hkv_FA);
        std::vector<ggml_fp16_t> hMask(Q_FA * KV_FA, neg_inf_f16);
        for (size_t i = 0; i < hQ1.size(); ++i) {
            hQ1[i] = std::sin(static_cast<float>(i + 1) * 0.17f) * 0.5f;
            hQ2[i] = std::cos(static_cast<float>(i + 2) * 0.15f) * 0.5f;
        }
        for (size_t i = 0; i < hK1.size(); ++i) {
            hK1[i] = ggml_fp32_to_fp16(std::cos(static_cast<float>(i + 3) * 0.13f) * 0.4f);
            hV1[i] = ggml_fp32_to_fp16(std::sin(static_cast<float>(i + 7) * 0.11f) * 0.4f);
            hK2[i] = ggml_fp32_to_fp16(std::sin(static_cast<float>(i + 5) * 0.19f) * 0.4f);
            hV2[i] = ggml_fp32_to_fp16(std::cos(static_cast<float>(i + 9) * 0.07f) * 0.4f);
        }
        for (int qi = 0; qi < Q_FA; ++qi) {
            const int limit = KV_FA - Q_FA + qi + 1;
            for (int ki = 0; ki < limit; ++ki) {
                hMask[static_cast<size_t>(qi * KV_FA + ki)] = zero_f16;
            }
        }

        // CPU golden reference
        std::vector<uint8_t>  cpu_mem(8 * 1024 * 1024);
        ggml_init_params      pc{ cpu_mem.size(), cpu_mem.data(), true };
        ggml_context *        ctx_c = ggml_init(pc);
        ggml_tensor *         c_wg  = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F16, K_MM, N_MM);
        ggml_tensor *         c_wu  = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F16, K_MM, N_MM);
        ggml_tensor *         c_x   = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F32, K_MM, M_MM);
        ggml_tensor *         c_q1  = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, D_FA, Q_FA, Hq_FA);
        ggml_tensor *         c_k1  = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D_FA, KV_FA, Hkv_FA);
        ggml_tensor *         c_v1  = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D_FA, KV_FA, Hkv_FA);
        ggml_tensor *         c_q2  = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, D_FA, Q_FA, Hq_FA);
        ggml_tensor *         c_k2  = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D_FA, KV_FA, Hkv_FA);
        ggml_tensor *         c_v2  = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F16, D_FA, KV_FA, Hkv_FA);
        ggml_tensor *         c_m   = ggml_new_tensor_2d(ctx_c, GGML_TYPE_F16, KV_FA, Q_FA);

        ggml_tensor *         c_gate = ggml_mul_mat(ctx_c, c_wg, c_x);
        ggml_tensor *         c_up   = ggml_mul_mat(ctx_c, c_wu, c_x);
        ggml_tensor *         c_glu  = ggml_swiglu_split(ctx_c, c_gate, c_up);
        ggml_tensor *         c_fa1  = ggml_flash_attn_ext(ctx_c, c_q1, c_k1, c_v1, c_m, sc_fa, 0.0f, 0.0f);
        ggml_tensor *         c_fa2  = ggml_flash_attn_ext(ctx_c, c_q2, c_k2, c_v2, c_m, sc_fa, 0.0f, 0.0f);
        ggml_tensor *         c_fas  = ggml_add(ctx_c, c_fa1, c_fa2);
        ggml_backend_buffer_t cbuf   = ggml_backend_alloc_ctx_tensors(ctx_c, be_cpu);
        CHECK(cbuf != nullptr);
        ggml_backend_tensor_set(c_wg, hWg.data(),   0, hWg.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(c_wu, hWu.data(),   0, hWu.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(c_x,  hX.data(),    0, hX.size()    * sizeof(float));
        ggml_backend_tensor_set(c_q1, hQ1.data(),   0, hQ1.size()   * sizeof(float));
        ggml_backend_tensor_set(c_k1, hK1.data(),   0, hK1.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(c_v1, hV1.data(),   0, hV1.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(c_q2, hQ2.data(),   0, hQ2.size()   * sizeof(float));
        ggml_backend_tensor_set(c_k2, hK2.data(),   0, hK2.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(c_v2, hV2.data(),   0, hV2.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(c_m,  hMask.data(), 0, hMask.size() * sizeof(ggml_fp16_t));
        ggml_cgraph * gfc = ggml_new_graph(ctx_c);
        ggml_build_forward_expand(gfc, c_glu);
        ggml_build_forward_expand(gfc, c_fas);
        CHECK(ggml_backend_graph_compute(be_cpu, gfc) == GGML_STATUS_SUCCESS);

        std::vector<float> ref_glu(N_MM * M_MM), ref_fas(D_FA * Q_FA * Hq_FA);
        ggml_backend_tensor_get(c_glu, ref_glu.data(), 0, ref_glu.size() * sizeof(float));
        ggml_backend_tensor_get(c_fas, ref_fas.data(), 0, ref_fas.size() * sizeof(float));

        for (const char * pcr_val : { "1", "0" }) {
            setenv("FLAGOS_ILUVATAR_PLAN_CACHE_REUSE", pcr_val, 1);

            ggml_init_params      pin{ ctx_mem, ctx_in_buf.data(), true };
            ggml_init_params      p{ ctx_mem, ctx_buf.data(), true };
            ggml_context *        ctx_in = ggml_init(pin);
            ggml_context *        ctx    = ggml_init(p);
            ggml_tensor *         d_wg   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, K_MM, N_MM);
            ggml_tensor *         d_wu   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, K_MM, N_MM);
            ggml_tensor *         d_x    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K_MM, M_MM);
            ggml_tensor *         d_q1   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D_FA, Q_FA, Hq_FA);
            ggml_tensor *         d_k1   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D_FA, KV_FA, Hkv_FA);
            ggml_tensor *         d_v1   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D_FA, KV_FA, Hkv_FA);
            ggml_tensor *         d_q2   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D_FA, Q_FA, Hq_FA);
            ggml_tensor *         d_k2   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D_FA, KV_FA, Hkv_FA);
            ggml_tensor *         d_v2   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, D_FA, KV_FA, Hkv_FA);
            ggml_tensor *         d_m    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F16, KV_FA, Q_FA);
            ggml_backend_buffer_t in_buf = ggml_backend_alloc_ctx_tensors(ctx_in, be_iluv);
            CHECK(in_buf != nullptr);

            ggml_tensor * d_gate = ggml_mul_mat(ctx, d_wg, d_x);
            ggml_tensor * d_up   = ggml_mul_mat(ctx, d_wu, d_x);
            ggml_tensor * d_glu  = ggml_swiglu_split(ctx, d_gate, d_up);
            ggml_tensor * d_fa1  = ggml_flash_attn_ext(ctx, d_q1, d_k1, d_v1, d_m, sc_fa, 0.0f, 0.0f);
            ggml_tensor * d_fa2  = ggml_flash_attn_ext(ctx, d_q2, d_k2, d_v2, d_m, sc_fa, 0.0f, 0.0f);
            ggml_tensor * d_fas  = ggml_add(ctx, d_fa1, d_fa2);
            ggml_set_output(d_glu);
            ggml_set_output(d_fas);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, d_glu);
            ggml_build_forward_expand(gf, d_fas);
            ggml_backend_sched_reset(sched);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf));
            CHECK(ggml_backend_sched_get_n_splits(sched) == 1);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, d_glu) == be_iluv);
            CHECK(ggml_backend_sched_get_tensor_backend(sched, d_fas) == be_iluv);

            ggml_backend_tensor_set(d_wg, hWg.data(),   0, hWg.size()   * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(d_wu, hWu.data(),   0, hWu.size()   * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(d_x,  hX.data(),    0, hX.size()    * sizeof(float));
            ggml_backend_tensor_set(d_q1, hQ1.data(),   0, hQ1.size()   * sizeof(float));
            ggml_backend_tensor_set(d_k1, hK1.data(),   0, hK1.size()   * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(d_v1, hV1.data(),   0, hV1.size()   * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(d_q2, hQ2.data(),   0, hQ2.size()   * sizeof(float));
            ggml_backend_tensor_set(d_k2, hK2.data(),   0, hK2.size()   * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(d_v2, hV2.data(),   0, hV2.size()   * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(d_m,  hMask.data(), 0, hMask.size() * sizeof(ggml_fp16_t));
            CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

            std::vector<float> got_glu(N_MM * M_MM), got_fas(D_FA * Q_FA * Hq_FA);
            ggml_backend_tensor_get(d_glu, got_glu.data(), 0, got_glu.size() * sizeof(float));
            ggml_backend_tensor_get(d_fas, got_fas.data(), 0, got_fas.size() * sizeof(float));
            CHECK(max_abs_diff(got_glu, ref_glu) < 1e-2f);
            CHECK(max_abs_diff(got_fas, ref_fas) < 4e-3f);

            ggml_backend_buffer_free(in_buf);
            ggml_free(ctx);
            ggml_free(ctx_in);
        }

        ggml_backend_buffer_free(cbuf);
        ggml_free(ctx_c);

        if (prev_pcr != nullptr) {
            setenv("FLAGOS_ILUVATAR_PLAN_CACHE_REUSE", saved_pcr.c_str(), 1);
        } else {
            unsetenv("FLAGOS_ILUVATAR_PLAN_CACHE_REUSE");
        }
    }

    ggml_backend_sched_free(sched);
    ggml_backend_free(be_iluv);
    ggml_backend_free(be_cpu);
}

}  // namespace

int main(int argc, char ** argv) {
    bool expect_device = false;
    bool expect_none   = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--expect-device") == 0) {
            expect_device = true;
        } else if (std::strcmp(argv[i], "--expect-none") == 0) {
            expect_none = true;
        } else {
            std::fprintf(stderr, "Usage: %s [--expect-device|--expect-none]\n", argv[0]);
            return 1;
        }
    }
    CHECK(!(expect_device && expect_none));

    test_sha256_vectors();
    test_loader_negative_matrix();
    test_manifest_validation_and_resolution();
    test_manifest_phase1_phase2_and_weight_repack();

    ggml_backend_reg_t reg = ggml_backend_flagos_reg();
    CHECK(reg != nullptr);

    ggml_backend_dev_t dev_iluv  = nullptr;
    size_t             dev_index = 0;
    const size_t       n_devs    = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < n_devs; ++i) {
        ggml_backend_dev_t d = ggml_backend_reg_dev_get(reg, i);
        if (d != nullptr && std::strcmp(ggml_backend_dev_name(d), "FlagOS:Iluvatar:0") == 0) {
            dev_iluv  = d;
            dev_index = i;
            break;
        }
    }

    if (expect_none) {
        CHECK(dev_iluv == nullptr);
        std::printf("FlagOS Iluvatar checks passed (expected no device)\n");
        return 0;
    }
    if (expect_device) {
        CHECK(dev_iluv != nullptr);
    }

    if (dev_iluv != nullptr) {
        test_live_device(dev_iluv, dev_index);
        std::printf("FlagOS Iluvatar checks passed (device active)\n");
    } else {
        std::printf("FlagOS Iluvatar checks passed (offline checks only; no device)\n");
    }
    return 0;
}
