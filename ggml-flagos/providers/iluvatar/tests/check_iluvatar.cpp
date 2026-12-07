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
#include "providers/iluvatar/core/flagos-iluvatar-loader.h"
#include "providers/iluvatar/core/flagos-iluvatar-manifest.h"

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

        // GGML_FLAGOS_DISABLE_OPS check
        setenv("GGML_FLAGOS_DISABLE_OPS", "ADD", 1);
        flagos_core_diagnostics_reset();
        CHECK(!ggml_backend_dev_supports_op(dev_iluv, t1));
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
        for (float v : out_fa) { CHECK(std::fabs(v - 0.25f) < 1e-3f); }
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

        // Eager reference (off)
        setenv("GGML_FLAGOS_GRAPH_CAPTURE", "off", 1);
        ggml_backend_tensor_set(a, hA1.data(), 0, hA1.size() * sizeof(float));
        ggml_backend_tensor_set(b, hB.data(), 0, hB.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, hEager1.data(), 0, hEager1.size() * sizeof(float));

        ggml_backend_tensor_set(a, hA2.data(), 0, hA2.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, hEager2.data(), 0, hEager2.size() * sizeof(float));

        // Captured capture + replay (on)
        setenv("GGML_FLAGOS_GRAPH_CAPTURE", "on", 1);
        ggml_backend_tensor_set(a, hA1.data(), 0, hA1.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, hCap1.data(), 0, hCap1.size() * sizeof(float));
        CHECK(max_abs_diff(hCap1, hEager1) == 0.0f);

        // Second run hits captured graph with updated input data
        ggml_backend_tensor_set(a, hA2.data(), 0, hA2.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(out, hCap2.data(), 0, hCap2.size() * sizeof(float));
        CHECK(max_abs_diff(hCap2, hEager2) == 0.0f);

        if (prev_gc != nullptr) {
            setenv("GGML_FLAGOS_GRAPH_CAPTURE", saved_gc.c_str(), 1);
        } else {
            unsetenv("GGML_FLAGOS_GRAPH_CAPTURE");
        }

        ggml_backend_buffer_free(in_buf);
        ggml_free(ctx);
        ggml_free(ctx_in);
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
