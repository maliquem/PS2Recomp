// ps2x_hwbench: banco de prova da ficha gs-hibrido-a (passos 4 e 5) do Shadow Hearts recomp.
// Lê uma captura PS2X_GS_CAPTURE (eDRAM 1x no começo de cada quadro + os GSPrimitiveBatch em ordem) e, por quadro,
// desenha os draws que um caminho de hardware aceitaria (sem textura, sem fog, alpha test, DATE, FBMSK, FBA, PABE ou
// dither; mistura (A-B)*C+D com A=Cs, B=Cd|0, C=As|FIX, D=Cd) do alvo principal numa imagem S x maior (scissor do alvo):
//   ref: o GSVulkanBackend de hoje em modo B (sample), lido dos planos escalados (ReadScaledForTests);
//   (a) ROP: pipeline gráfico, mistura dual-source As/128 (como o PCSX2), Z em D32_SFLOAT (z*2^-32), raster normal;
//   (b) interlock: fragment shader com VK_EXT_fragment_shader_interlock e a conta inteira do gs_tile_raster.comp
//       (cobertura e pesos em inteiro/double, Z e cor em imagens R32UI), raster conservador;
//   (c) ROP com a cor do PS2 calculada no shader (pesos fp32) e viés de -0,496 nível: o arredondamento do ROP vira o
//       piso do PS2. Cobertura à parte: os mesmos draws opacos, cor = número do draw, ref x (a) x (b).
// --todos 1: só tempo, com todo draw do alvo (textura, fog e testes ignorados, cor do vértice).
// O centro do pixel S x é deslocado meio subpixel (+0.5) para cair na amostra (p + i/S) do modo B.
// Tempo: timestamps em volta do render pass, N repetições a partir da mesma imagem inicial, mediana.
//   ps2x_hwbench <captura> <pasta saída> [--scale 8] [--reps 30] [--frames a,b,c] [--every N] [--todos 1] [--hw 1]
// --hw 1 (ficha gs-hibrido-b): the runtime's gs_hw.vert/.frag on the reference's own draw records, textures included
// (captures with CLUT and transfers), against today's mode B; Z from the raster or exact (gl_FragDepth).
// Saída: uma linha "frame ..." por quadro no stdout e PNGs por quadro na pasta (ref, a-rop e c-rop-cor-shader
// reduzidos a 1x, mapas de diferença a-diff/c-diff, recortes 1:1 do centro ref-crop/a-crop).
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_hw_key.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "hw_bench_replay.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#include <Windows.h>
#endif

// gs_vulkan_backend.cpp: subsample centers of a triangle inside the scissor (the GsHw count of step 1).
uint64_t gsCoveredSamples(const int32_t (&x)[3], const int32_t (&y)[3], const GSScissorReg &sc, uint32_t S);
bool hwbenchReference(const std::vector<uint8_t> &vram1x, const std::vector<GSPrimitiveBatch> &batches, uint32_t S,
                      uint32_t psm, uint32_t base, uint32_t bw, uint32_t w, uint32_t h, std::vector<uint32_t> &out);

namespace
{
// ---------------------------------------------------------------- Vulkan loading (instance + device functions)
#define VK_FUNCS(X)                                                                                                    \
    X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceQueueFamilyProperties)         \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr) X(vkGetDeviceQueue)                \
    X(vkCreateBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkBindBufferMemory) X(vkMapMemory)        \
    X(vkCreateImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) X(vkCreateImageView)                         \
    X(vkCreateShaderModule) X(vkCreatePipelineLayout) X(vkCreateGraphicsPipelines) X(vkCreateDescriptorSetLayout)      \
    X(vkCreateDescriptorPool) X(vkCreateSampler) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets) X(vkCreateCommandPool)             \
    X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkQueueSubmit) X(vkQueueWaitIdle)      \
    X(vkCmdPipelineBarrier) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer) X(vkCmdCopyBuffer)                     \
    X(vkCmdBeginRendering) X(vkCmdEndRendering) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets)                        \
    X(vkCmdBindVertexBuffers) X(vkCmdPushConstants) X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdDraw)                \
    X(vkCreateQueryPool) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp) X(vkCmdBeginQuery) X(vkCmdEndQuery)             \
    X(vkGetQueryPoolResults) X(vkResetCommandBuffer) X(vkDestroyBuffer) X(vkFreeMemory) X(vkCmdFillBuffer)             \
    X(vkGetPipelineExecutablePropertiesKHR) X(vkGetPipelineExecutableStatisticsKHR)
#define DECL(f) PFN_##f f = nullptr;
VK_FUNCS(DECL)
PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
PFN_vkCreateInstance vkCreateInstance = nullptr;

[[noreturn]] void die(const char *what)
{
    std::fprintf(stderr, "hwbench: %s\n", what);
    std::exit(2);
}
#define VKCHECK(x)                                                                                                     \
    do                                                                                                                 \
    {                                                                                                                  \
        if ((x) != VK_SUCCESS)                                                                                         \
            die(#x);                                                                                                   \
    } while (0)

// ---------------------------------------------------------------- shaderc (GLSL -> SPIR-V at run time)
std::vector<uint32_t> compileGlsl(const char *src, int kind /*0 vertex, 1 fragment*/, const char *name)
{
    static HMODULE dll = [] {
        const char *env = std::getenv("SHADERC_DLL");
        return LoadLibraryA(env ? env : "shaderc_shared.dll");
    }();
    if (!dll)
        die("shaderc_shared.dll not found (set SHADERC_DLL)");
    using Init = void *(*)();
    using Opts = void *(*)();
    using SetOpt = void (*)(void *, int);
    using SetEnv = void (*)(void *, int, uint32_t);
    using Comp = void *(*)(void *, const char *, size_t, int, const char *, const char *, void *);
    using Status = int (*)(void *);
    using Len = size_t (*)(void *);
    using Bytes = const char *(*)(void *);
    auto get = [](const char *f) { void *p = reinterpret_cast<void *>(GetProcAddress(dll, f)); if (!p) die(f); return p; };
    void *comp = reinterpret_cast<Init>(get("shaderc_compiler_initialize"))();
    void *opts = reinterpret_cast<Opts>(get("shaderc_compile_options_initialize"))();
    reinterpret_cast<SetOpt>(get("shaderc_compile_options_set_optimization_level"))(opts, 2);
    reinterpret_cast<SetEnv>(get("shaderc_compile_options_set_target_env"))(opts, 0 /*vulkan*/, (1u << 22) | (3u << 12));
    void *res = reinterpret_cast<Comp>(get("shaderc_compile_into_spv"))(comp, src, std::strlen(src), kind, name, "main", opts);
    if (reinterpret_cast<Status>(get("shaderc_result_get_compilation_status"))(res) != 0)
    {
        std::fprintf(stderr, "%s\n", reinterpret_cast<Bytes>(get("shaderc_result_get_error_message"))(res));
        die("shader compile");
    }
    const size_t n = reinterpret_cast<Len>(get("shaderc_result_get_length"))(res);
    std::vector<uint32_t> spv(n / 4);
    std::memcpy(spv.data(), reinterpret_cast<Bytes>(get("shaderc_result_get_bytes"))(res), n);
    return spv;
}

const char *kVs = R"(#version 450
layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 col;
layout(location = 2) in uint idx;
layout(push_constant) uniform P { vec2 size; float fix; uint mode; } pc;
layout(location = 0) out vec4 vcol;
layout(location = 1) flat out uint vidx;
void main()
{
    gl_Position = vec4(pos.xy / pc.size * 2.0 - 1.0, pos.z, 1.0);
    vcol = col;
    vidx = idx;
}
)";

// (a) ROP: integer color as the PS2 interpolates it (truncated), alpha factor As/128 or FIX/128 on the second output.
const char *kFsRop = R"(#version 450
layout(location = 0) in vec4 vcol;
layout(location = 0, index = 0) out vec4 o0;
layout(location = 0, index = 1) out vec4 o1;
layout(push_constant) uniform P { vec2 size; float fix; uint mode; } pc;
void main()
{
    vec4 c = floor(vcol * 255.0 + 0.0001);
    o0 = c / 255.0;
    o1 = vec4((pc.mode == 1u ? pc.fix : c.a) / 128.0);
}
)";

// (b) interlock: the gs_tile_raster.comp math (mode B subsample), for the states the bench keeps.
const char *kFsIlk = R"(#version 450
#extension GL_ARB_fragment_shader_interlock : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(pixel_interlock_ordered) in;
layout(location = 1) flat in uint vidx;
struct D { dvec4 z; double invArea; double pad; ivec4 vx; ivec4 vy; uvec4 rgba; uvec4 info; };
layout(std430, binding = 0) readonly buffer Ds { D d[]; };
layout(binding = 1, r32ui) uniform coherent uimage2D colorImg;
layout(binding = 2, r32ui) uniform coherent uimage2D zImg;
int64_t cross2d(ivec2 a, ivec2 b) { return int64_t(a.x) * int64_t(b.y) - int64_t(a.y) * int64_t(b.x); }
bool covered(int64_t v, ivec2 e) { return v > int64_t(0) || (v == int64_t(0) && (e.y < 0 || (e.y == 0 && e.x > 0))); }
ivec4 unpackRgba(uint v) { return ivec4(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u, v >> 24u); }
int pick(uint sel, int s, int dd) { return sel == 0u ? s : (sel == 1u ? dd : 0); }
void main()
{
    D t = d[vidx];
    ivec2 X = ivec2(gl_FragCoord.xy);
    ivec2 p = X * 16;
    bool live = true;
    uint zVal;
    ivec4 color;
    if (t.vy.w == 0)
    {
        ivec2 a = ivec2(t.vx.x, t.vy.x), b = ivec2(t.vx.y, t.vy.y), c = ivec2(t.vx.z, t.vy.z);
        int wnd = t.vx.w;
        ivec2 d0 = (c - b) * wnd, d1 = (a - c) * wnd, d2 = (b - a) * wnd;
        int64_t e0i = cross2d(d0, p - b), e1i = cross2d(d1, p - c), e2i = cross2d(d2, p - a);
        live = covered(e0i, d0) && covered(e1i, d1) && covered(e2i, d2);
        precise double weight0 = double(e0i) * t.invArea;
        precise double weight1 = double(e1i) * t.invArea;
        precise float w0 = float(weight0);
        precise float w1 = float(weight1);
        precise double z = t.z.z + (t.z.x - t.z.z) * weight0 + (t.z.y - t.z.z) * weight1;
        zVal = uint(clamp(z, 0.0lf, 4294967295.0lf));
        ivec4 c0 = unpackRgba(t.rgba.x), c1 = unpackRgba(t.rgba.y), c2 = unpackRgba(t.rgba.z);
        if ((t.info.w & 4u) != 0u)
        {
            precise vec4 cf = vec4(c2) + vec4(c0 - c2) * w0 + vec4(c1 - c2) * w1;
            color = clamp(ivec4(cf), 0, 255);
        }
        else
            color = c2;
    }
    else
    {
        live = p.x >= t.vx.x && p.x < t.vx.y && p.y >= t.vy.x && p.y < t.vy.y;
        zVal = uint(clamp(t.z.y, 0.0lf, 4294967295.0lf));
        color = unpackRgba(t.rgba.y);
    }
    uint zpsm = (t.info.w >> 8u) & 0x3Fu;
    zVal = min(zVal, 0xFFFFFFFFu >> ((zpsm & 3u) * 8u));
    beginInvocationInterlockARB();
    if (live)
    {
        uint testLo = t.info.z, alphaLo = t.info.x;
        uint ztst = (testLo >> 17u) & 3u;
        bool pass = ztst != 0u;
        if (ztst >= 2u)
        {
            uint stored = imageLoad(zImg, X).x;
            pass = ztst == 2u ? zVal >= stored : zVal > stored;
        }
        if (pass)
        {
            ivec3 rgb = color.rgb;
            if ((t.info.w & 1u) != 0u)
            {
                ivec4 dst = unpackRgba(imageLoad(colorImg, X).x);
                uint as = alphaLo & 3u, bs = (alphaLo >> 2u) & 3u, cs = (alphaLo >> 4u) & 3u, ds = (alphaLo >> 6u) & 3u;
                int ca = cs == 0u ? color.a : (cs == 1u ? dst.a : int(t.info.y));
                for (int i = 0; i < 3; ++i)
                    rgb[i] = clamp((((pick(as, rgb[i], dst[i]) - pick(bs, rgb[i], dst[i])) * ca) >> 7) + pick(ds, rgb[i], dst[i]), 0, 255);
            }
            imageStore(colorImg, X, uvec4(uint(rgb.r) | uint(rgb.g) << 8u | uint(rgb.b) << 16u | uint(color.a) << 24u));
            if ((t.info.w & 2u) == 0u)
                imageStore(zImg, X, uvec4(zVal));
        }
    }
    endInvocationInterlockARB();
}
)";

// (c) ROP "exact": the PS2 color as (b) computes it, and Cs moved down by 0.496/A' levels so the ROP's
// round(Cs*A' + Cd*(1-A') - 0.496) equals the PS2's floor (the products have denominator 128, so the margin is 1/256).
const char *kFsRopExact = R"(#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(location = 1) flat in uint vidx;
struct D { dvec4 z; double invArea; double pad; ivec4 vx; ivec4 vy; uvec4 rgba; uvec4 info; };
layout(std430, binding = 0) readonly buffer Ds { D d[]; };
layout(push_constant) uniform P { vec2 size; float fix; uint mode; } pc;
layout(location = 0, index = 0) out vec4 o0;
layout(location = 0, index = 1) out vec4 o1;
int64_t cross2d(ivec2 a, ivec2 b) { return int64_t(a.x) * int64_t(b.y) - int64_t(a.y) * int64_t(b.x); }
ivec4 unpackRgba(uint v) { return ivec4(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u, v >> 24u); }
void main()
{
    D t = d[vidx];
    ivec2 p = ivec2(gl_FragCoord.xy) * 16;
    ivec4 color;
    if (t.vy.w == 0 && (t.info.w & 4u) != 0u)
    {
        ivec2 a = ivec2(t.vx.x, t.vy.x), b = ivec2(t.vx.y, t.vy.y), c = ivec2(t.vx.z, t.vy.z);
        int wnd = t.vx.w;
        ivec2 d0 = (c - b) * wnd, d1 = (a - c) * wnd;
        // fp32 weights (the compute uses fp64; consumer GPUs run fp64 at 1/64 rate)
        float invArea = float(t.invArea);
        precise float w0 = float(cross2d(d0, p - b)) * invArea;
        precise float w1 = float(cross2d(d1, p - c)) * invArea;
        ivec4 c0 = unpackRgba(t.rgba.x), c1 = unpackRgba(t.rgba.y), c2 = unpackRgba(t.rgba.z);
        precise vec4 cf = vec4(c2) + vec4(c0 - c2) * w0 + vec4(c1 - c2) * w1;
        color = clamp(ivec4(cf), 0, 255);
    }
    else
        color = unpackRgba(t.vy.w == 0 ? t.rgba.z : t.rgba.y);
    float a = (pc.mode == 1u ? pc.fix : float(color.a)) / 128.0;
    vec3 c = vec3(color.rgb);
    if ((t.info.w & 1u) != 0u && a > 0.0)
        c -= 0.49609375 / a;
    o0 = vec4(c / 255.0, float(color.a) / 255.0);
    o1 = vec4(a);
}
)";

// ---------------------------------------------------------------- capture reading
struct Frame
{
    int index = 0;
    std::vector<uint8_t> vram;
    std::vector<GSPrimitiveBatch> batches;
    std::vector<uint8_t> clutState; // 'K': CLUT + CBP cache at the snapshot (captures from ficha gs-hibrido-b on)
    std::vector<HwEvent> events;    // CLUT loads, transfers and draws in order
};

bool readFrame(FILE *f, int index, Frame &out)
{
    out = Frame{};
    out.index = index;
    for (;;)
    {
        const int tag = std::fgetc(f);
        uint32_t size = 0;
        if (tag == EOF || std::fread(&size, 4, 1, f) != 1)
            return !out.batches.empty();
        if (tag == 'P')
        {
            if (!out.batches.empty())
                return true;
            out.events.clear(); // a frame without draws: its transfers belong before the next snapshot
            continue;
        }
        std::vector<uint8_t> buf(size);
        if (size && std::fread(buf.data(), 1, size, f) != size)
            return false;
        if (tag == 'V')
            out.vram = std::move(buf);
        else if (tag == 'K')
            out.clutState = std::move(buf);
        else if (tag == 'B' && size == sizeof(GSPrimitiveBatch))
        {
            GSPrimitiveBatch b;
            std::memcpy(&b, buf.data(), sizeof(b));
            out.events.push_back({'B', uint32_t(out.batches.size()), {}});
            out.batches.push_back(b);
        }
        else if (tag == 'C' || tag == 'T' || tag == 'U')
            out.events.push_back({char(tag), 0u, std::move(buf)});
    }
}


struct Target
{
    uint32_t fbp, fbw, fpsm, zbp, zpsm;
    bool operator<(const Target &o) const
    {
        return std::tie(fbp, fbw, fpsm, zbp, zpsm) < std::tie(o.fbp, o.fbw, o.fpsm, o.zbp, o.zpsm);
    }
};
Target targetOf(const GSContext &c) { return {c.frame.fbp, std::max<uint32_t>(c.frame.fbw, 1u), c.frame.psm, c.zbuf.zbp, c.zbuf.psm}; }

bool isTriangle(const GSPrimitiveBatch &b)
{
    const auto t = b.state.prim.type;
    return b.vertexCount >= 3 && (t == GS_PRIM_TRIANGLE || t == GS_PRIM_TRISTRIP || t == GS_PRIM_TRIFAN);
}
bool isSprite(const GSPrimitiveBatch &b) { return b.vertexCount >= 2 && b.state.prim.type == GS_PRIM_SPRITE; }

// Pipeline key of a kept draw, or -1 when the hardware path of the bench does not take it.
// bits: 0-1 blend (0 none, 1 dual (Cs-Cd)*X+Cd, 2 add Cs*X+Cd), 2 X=FIX, 3-4 ztst, 5 zwrite, 6 ZTE
// --todos (timing only): every triangle and sprite of the target is kept, texture/fog/alpha test/DATE/masks ignored and
// any other blend drawn as the dual one, so (a) and (b) time the whole frame's fill, Z and ROP without texture fetch.
bool g_todos = false;

int stateKey(const GSPrimitiveBatch &b)
{
    const GSDrawState &st = b.state;
    const GSContext &c = st.context;
    const uint64_t t = c.test;
    if (!(isTriangle(b) || isSprite(b)))
        return -1;
    if (!g_todos && (st.prim.tme || st.prim.fge || (t & 1u) || ((t >> 14) & 1u) || c.frame.fbmsk ||
                     (c.frame.psm != GS_PSM_CT32 && c.frame.psm != GS_PSM_CT24) || (c.fba & 1u) || st.pabe ||
                     (st.dthe & 1u) || !(st.colclamp & 1u)))
        return -1;
    int blend = 0, fix = 0;
    if (st.prim.abe)
    {
        const uint32_t a = c.alpha & 3u, bb = (c.alpha >> 2) & 3u, cc = (c.alpha >> 4) & 3u, d = (c.alpha >> 6) & 3u;
        const bool supported = a == 0u && d == 1u && cc != 1u && (bb == 1u || bb == 2u);
        if (!supported && !g_todos)
            return -1;
        blend = !supported || bb == 1u ? 1 : 2;
        fix = cc == 2u;
    }
    const int zte = int((t >> 16) & 1u), ztst = int((t >> 17) & 3u);
    return blend | fix << 2 | ztst << 3 | int(!c.zbuf.zmask) << 5 | zte << 6;
}

// ---------------------------------------------------------------- PNG (stored deflate, RGB8)
void writePng(const std::string &path, uint32_t w, uint32_t h, const std::vector<uint8_t> &rgb)
{
    auto crc = [](const uint8_t *p, size_t n, uint32_t c = 0xFFFFFFFFu) {
        for (size_t i = 0; i < n; ++i)
        {
            c ^= p[i];
            for (int k = 0; k < 8; ++k)
                c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
        return c;
    };
    std::vector<uint8_t> raw;
    raw.reserve((size_t(w) * 3 + 1) * h);
    for (uint32_t y = 0; y < h; ++y)
    {
        raw.push_back(0);
        raw.insert(raw.end(), rgb.begin() + size_t(y) * w * 3, rgb.begin() + size_t(y + 1) * w * 3);
    }
    std::vector<uint8_t> z{0x78, 0x01};
    uint32_t s1 = 1, s2 = 0;
    for (uint8_t v : raw) { s1 = (s1 + v) % 65521u; s2 = (s2 + s1) % 65521u; }
    for (size_t off = 0; off < raw.size(); off += 65535)
    {
        const size_t n = std::min<size_t>(65535, raw.size() - off);
        z.push_back(off + n == raw.size() ? 1 : 0);
        z.push_back(uint8_t(n)); z.push_back(uint8_t(n >> 8)); z.push_back(uint8_t(~n)); z.push_back(uint8_t(~n >> 8));
        z.insert(z.end(), raw.begin() + off, raw.begin() + off + n);
    }
    const uint32_t ad = s2 << 16 | s1;
    for (int i = 3; i >= 0; --i) z.push_back(uint8_t(ad >> (i * 8)));
    FILE *f = std::fopen(path.c_str(), "wb");
    if (!f)
        return;
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    std::fwrite(sig, 1, 8, f);
    auto chunk = [&](const char *type, const std::vector<uint8_t> &data) {
        const uint32_t n = uint32_t(data.size());
        const uint8_t len[4] = {uint8_t(n >> 24), uint8_t(n >> 16), uint8_t(n >> 8), uint8_t(n)};
        std::fwrite(len, 1, 4, f);
        std::vector<uint8_t> td(type, type + 4);
        td.insert(td.end(), data.begin(), data.end());
        std::fwrite(td.data(), 1, td.size(), f);
        const uint32_t c = crc(td.data(), td.size()) ^ 0xFFFFFFFFu;
        const uint8_t cb[4] = {uint8_t(c >> 24), uint8_t(c >> 16), uint8_t(c >> 8), uint8_t(c)};
        std::fwrite(cb, 1, 4, f);
    };
    std::vector<uint8_t> ihdr{uint8_t(w >> 24), uint8_t(w >> 16), uint8_t(w >> 8), uint8_t(w),
                              uint8_t(h >> 24), uint8_t(h >> 16), uint8_t(h >> 8), uint8_t(h), 8, 2, 0, 0, 0};
    chunk("IHDR", ihdr);
    chunk("IDAT", z);
    chunk("IEND", {});
    std::fclose(f);
}

// ---------------------------------------------------------------- Vulkan bench device
struct Buf
{
    VkBuffer b = VK_NULL_HANDLE;
    VkDeviceMemory m = VK_NULL_HANDLE;
    void *map = nullptr;
    VkDeviceSize size = 0;
};
struct Img
{
    VkImage i = VK_NULL_HANDLE;
    VkImageView v = VK_NULL_HANDLE;
};

struct Gpu
{
    VkInstance inst{};
    VkPhysicalDevice pd{};
    VkDevice dev{};
    VkQueue q{};
    uint32_t qf = 0;
    VkPhysicalDeviceMemoryProperties mem{};
    double tsPeriod = 1.0;
    VkCommandPool pool{};
    VkCommandBuffer cb{};
    VkQueryPool ts{}, occ{};

    uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) const
    {
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & want) == want)
                return i;
        die("memory type");
    }
    // shortcut: nothing is freed except per-frame buffers; the bench runs a handful of frames and exits.
    Buf buffer(VkDeviceSize size, VkBufferUsageFlags usage, bool host)
    {
        Buf r;
        r.size = size;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = size;
        bi.usage = usage;
        VKCHECK(vkCreateBuffer(dev, &bi, nullptr, &r.b));
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, r.b, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType(mr.memoryTypeBits, host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                                             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VKCHECK(vkAllocateMemory(dev, &ai, nullptr, &r.m));
        VKCHECK(vkBindBufferMemory(dev, r.b, r.m, 0));
        if (host)
            VKCHECK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map));
        return r;
    }
    void freeBuf(Buf &b)
    {
        if (b.b)
            vkDestroyBuffer(dev, b.b, nullptr);
        if (b.m)
            vkFreeMemory(dev, b.m, nullptr);
        b = Buf{};
    }
    Img image(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect)
    {
        Img r;
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = fmt;
        ii.extent = {w, h, 1};
        ii.mipLevels = ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = usage;
        VKCHECK(vkCreateImage(dev, &ii, nullptr, &r.i));
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev, r.i, &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = memType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkDeviceMemory m;
        VKCHECK(vkAllocateMemory(dev, &ai, nullptr, &m));
        VKCHECK(vkBindImageMemory(dev, r.i, m, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = r.i;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = fmt;
        vi.subresourceRange = {aspect, 0, 1, 0, 1};
        VKCHECK(vkCreateImageView(dev, &vi, nullptr, &r.v));
        return r;
    }
    void begin()
    {
        VKCHECK(vkResetCommandBuffer(cb, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VKCHECK(vkBeginCommandBuffer(cb, &bi));
    }
    void submitWait()
    {
        VKCHECK(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VKCHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
        VKCHECK(vkQueueWaitIdle(q));
    }
    void barrier(VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to)
    {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = from;
        b.newLayout = to;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {aspect, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    }
    void copyIn(const Buf &src, VkImage img, VkImageAspectFlags aspect, uint32_t w, uint32_t h)
    {
        VkBufferImageCopy r{};
        r.imageSubresource = {aspect, 0, 0, 1};
        r.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(cb, src.b, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    }
    void copyOut(VkImage img, VkImageLayout layout, VkImageAspectFlags aspect, const Buf &dst, uint32_t w, uint32_t h)
    {
        VkBufferImageCopy r{};
        r.imageSubresource = {aspect, 0, 0, 1};
        r.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cb, img, layout, dst.b, 1, &r);
    }
    VkShaderModule module(const std::vector<uint32_t> &spv)
    {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = spv.size() * 4;
        mi.pCode = spv.data();
        VkShaderModule m;
        VKCHECK(vkCreateShaderModule(dev, &mi, nullptr, &m));
        return m;
    }
};

Gpu initGpu()
{
    Gpu g;
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib)
        die("vulkan-1.dll");
    vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(lib, "vkGetInstanceProcAddr"));
    vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr(nullptr, "vkCreateInstance"));
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ic{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ic.pApplicationInfo = &app;
    VKCHECK(vkCreateInstance(&ic, nullptr, &g.inst));
#define LOADI(f) f = reinterpret_cast<PFN_##f>(vkGetInstanceProcAddr(g.inst, #f));
    VK_FUNCS(LOADI)
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(g.inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(g.inst, &n, pds.data());
    for (VkPhysicalDevice pd : pds)
    {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        if (!g.pd || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        {
            g.pd = pd;
            g.tsPeriod = p.limits.timestampPeriod;
        }
    }
    if (!g.pd)
        die("no GPU");
    vkGetPhysicalDeviceMemoryProperties(g.pd, &g.mem);
    vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(n);
    vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &n, qfs.data());
    for (uint32_t i = 0; i < n; ++i)
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)
        {
            g.qf = i;
            break;
        }
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = g.qf;
    qi.queueCount = 1;
    qi.pQueuePriorities = &prio;
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT ilk{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT};
    ilk.fragmentShaderPixelInterlock = VK_TRUE;
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.dynamicRendering = VK_TRUE;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    pep.pipelineExecutableInfo = VK_TRUE;
    ilk.pNext = &pep;
    v13.pNext = &ilk;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    f2.features.shaderFloat64 = VK_TRUE;
    f2.features.shaderInt64 = VK_TRUE;
    f2.features.dualSrcBlend = VK_TRUE;
    f2.features.fragmentStoresAndAtomics = VK_TRUE;
    f2.features.occlusionQueryPrecise = VK_TRUE;
    f2.pNext = &v13;
    const char *exts[] = {VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME, VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
                          VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME};
    VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dc.pNext = &f2;
    dc.queueCreateInfoCount = 1;
    dc.pQueueCreateInfos = &qi;
    dc.enabledExtensionCount = 3;
    dc.ppEnabledExtensionNames = exts;
    VKCHECK(vkCreateDevice(g.pd, &dc, nullptr, &g.dev));
#define LOADD(f) if (auto p = vkGetDeviceProcAddr(g.dev, #f)) f = reinterpret_cast<PFN_##f>(p);
    VK_FUNCS(LOADD)
    vkGetDeviceQueue(g.dev, g.qf, 0, &g.q);
    VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pc.queueFamilyIndex = g.qf;
    VKCHECK(vkCreateCommandPool(g.dev, &pc, nullptr, &g.pool));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = g.pool;
    ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ca.commandBufferCount = 1;
    VKCHECK(vkAllocateCommandBuffers(g.dev, &ca, &g.cb));
    VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qp.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qp.queryCount = 2;
    VKCHECK(vkCreateQueryPool(g.dev, &qp, nullptr, &g.ts));
    qp.queryType = VK_QUERY_TYPE_OCCLUSION;
    qp.queryCount = 1;
    VKCHECK(vkCreateQueryPool(g.dev, &qp, nullptr, &g.occ));
    return g;
}

struct Vtx
{
    float x, y, z;
    uint32_t rgba;
    uint32_t idx;
};
struct alignas(32) DrawRec // std430 layout of D in kFsIlk
{
    double z[4];
    double invArea, pad;
    int32_t vx[4], vy[4];
    uint32_t rgba[4], info[4];
    uint8_t tail[16];
};
static_assert(sizeof(DrawRec) == 128, "std430 stride");

struct Run
{
    int key;
    uint32_t first, count;
    VkRect2D scissor;
    float fix;
};

struct Pipes
{
    VkPipelineLayout layoutA{}, layoutB{};
    VkDescriptorSetLayout dslB{};
    VkShaderModule vs{}, fsA{}, fsB{}, fsC{};
    std::map<int, VkPipeline> a, b;
};

struct Push
{
    float w, h, fix;
    uint32_t mode;
};

// v: 0 (a) ROP, 1 (b) interlock, 2 (c) ROP with the shader's PS2 color
VkPipeline makePipeline(Gpu &g, Pipes &P, int key, int v)
{
    const bool ilk = v == 1;
    if (ilk)
        key = 0;
    auto &cache = ilk ? P.b : P.a;
    auto it = cache.find(key | v << 8);
    if (it != cache.end())
        return it->second;
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, P.vs, "main"};
    st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, ilk ? P.fsB : v == 2 ? P.fsC : P.fsA, "main"};
    VkVertexInputBindingDescription bind{0, sizeof(Vtx), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription at[3] = {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
                                               {1, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(Vtx, rgba)},
                                               {2, 0, VK_FORMAT_R32_UINT, offsetof(Vtx, idx)}};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = 3;
    vi.pVertexAttributeDescriptions = at;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationConservativeStateCreateInfoEXT cons{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    cons.conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.pNext = ilk ? &cons : nullptr;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    const int ztst = (key >> 3) & 3, zte = (key >> 6) & 1;
    ds.depthTestEnable = !ilk;
    ds.depthWriteEnable = !ilk && ((key >> 5) & 1) && ztst != 0;
    ds.depthCompareOp = (!zte || ztst == 1) ? VK_COMPARE_OP_ALWAYS
                        : ztst == 0          ? VK_COMPARE_OP_NEVER
                        : ztst == 2          ? VK_COMPARE_OP_GREATER_OR_EQUAL
                                             : VK_COMPARE_OP_GREATER;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    const int blend = key & 3;
    if (blend)
    {
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC1_COLOR;
        cba.dstColorBlendFactor = blend == 1 ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR : VK_BLEND_FACTOR_ONE;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; // the PS2 writes As as is
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = ilk ? 0 : 1;
    cb.pAttachments = &cba;
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;
    const VkFormat colorFmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = ilk ? 0 : 1;
    ri.pColorAttachmentFormats = &colorFmt;
    ri.depthAttachmentFormat = ilk ? VK_FORMAT_UNDEFINED : VK_FORMAT_D32_SFLOAT;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pi.pNext = &ri;
    pi.stageCount = 2;
    pi.pStages = st;
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &ds;
    pi.pColorBlendState = &cb;
    pi.pDynamicState = &dy;
    pi.layout = v == 0 ? P.layoutA : P.layoutB;
    VkPipeline p;
    VKCHECK(vkCreateGraphicsPipelines(g.dev, VK_NULL_HANDLE, 1, &pi, nullptr, &p));
    cache[key | v << 8] = p;
    return p;
}

Pipes makePipes(Gpu &g)
{
    Pipes P;
    P.vs = g.module(compileGlsl(kVs, 0, "vs"));
    P.fsA = g.module(compileGlsl(kFsRop, 1, "fs_rop"));
    P.fsB = g.module(compileGlsl(kFsIlk, 1, "fs_interlock"));
    P.fsC = g.module(compileGlsl(kFsRopExact, 1, "fs_rop_exact"));
    VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &pr;
    VKCHECK(vkCreatePipelineLayout(g.dev, &li, nullptr, &P.layoutA));
    VkDescriptorSetLayoutBinding bs[3] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                          {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                                          {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}};
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = 3;
    dl.pBindings = bs;
    VKCHECK(vkCreateDescriptorSetLayout(g.dev, &dl, nullptr, &P.dslB));
    li.setLayoutCount = 1;
    li.pSetLayouts = &P.dslB;
    VKCHECK(vkCreatePipelineLayout(g.dev, &li, nullptr, &P.layoutB));
    return P;
}

double median(std::vector<double> v)
{
    if (v.empty())
        return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Opts
{
    uint32_t scale = 8;
    int reps = 30;
    int every = 1;
    bool hw = false;
    bool modos = false; // --modos 1: the whole frame in the backend's mode B and C (GSScaleMode::Hardware)
    std::vector<int> frames;
};

// Builds the kept draw list of a frame for its main target. Returns false when nothing is kept.
struct Kept
{
    Target tgt{};
    std::vector<GSPrimitiveBatch> batches;
    uint64_t covAll = 0, covKept = 0, covTarget = 0;
    uint32_t w1 = 0, h1 = 0;
};

uint64_t batchCoverage(const GSPrimitiveBatch &b, uint32_t S)
{
    const GSContext &c = b.state.context;
    if (isTriangle(b))
    {
        int32_t x[3], y[3];
        for (int i = 0; i < 3; ++i)
        {
            x[i] = int32_t(b.vertices[i].x * 16.0f) - int32_t(c.xyoffset.ofx);
            y[i] = int32_t(b.vertices[i].y * 16.0f) - int32_t(c.xyoffset.ofy);
        }
        return gsCoveredSamples(x, y, c.scissor, S);
    }
    if (isSprite(b))
    {
        const int32_t x0 = int32_t(std::min(b.vertices[0].x, b.vertices[1].x) * 16.0f) - int32_t(c.xyoffset.ofx);
        const int32_t x1 = int32_t(std::max(b.vertices[0].x, b.vertices[1].x) * 16.0f) - int32_t(c.xyoffset.ofx);
        const int32_t y0 = int32_t(std::min(b.vertices[0].y, b.vertices[1].y) * 16.0f) - int32_t(c.xyoffset.ofy);
        const int32_t y1 = int32_t(std::max(b.vertices[0].y, b.vertices[1].y) * 16.0f) - int32_t(c.xyoffset.ofy);
        auto span = [&](int32_t a, int32_t b2, int32_t lo, int32_t hi) -> int64_t {
            const int64_t s0 = std::max<int64_t>((int64_t(a) * S + 15) / 16, int64_t(lo) * S);
            const int64_t s1 = std::min<int64_t>((int64_t(b2) * S + 15) / 16 - 1, int64_t(hi) * S + S - 1);
            return std::max<int64_t>(0, s1 - s0 + 1);
        };
        return uint64_t(span(x0, x1, c.scissor.x0, c.scissor.x1) * span(y0, y1, c.scissor.y0, c.scissor.y1));
    }
    return 0;
}

Kept selectDraws(const Frame &fr, uint32_t S)
{
    Kept k;
    std::map<Target, uint64_t> byTarget;
    for (const auto &b : fr.batches)
    {
        const uint64_t cov = batchCoverage(b, S);
        k.covAll += cov;
        if (stateKey(b) >= 0)
            byTarget[targetOf(b.state.context)] += cov;
    }
    if (byTarget.empty())
        return k;
    k.tgt = std::max_element(byTarget.begin(), byTarget.end(), [](auto &a, auto &b) { return a.second < b.second; })->first;
    for (const auto &b : fr.batches)
    {
        const Target t = targetOf(b.state.context);
        if (t.fbp != k.tgt.fbp || t.fbw != k.tgt.fbw || t.fpsm != k.tgt.fpsm)
            continue;
        const uint64_t cov = batchCoverage(b, S);
        k.covTarget += cov;
        if (stateKey(b) < 0 || t.zbp != k.tgt.zbp || t.zpsm != k.tgt.zpsm)
            continue;
        k.covKept += cov;
        k.batches.push_back(b);
        k.w1 = std::max<uint32_t>(k.w1, uint32_t(b.state.context.scissor.x1) + 1u);
        k.h1 = std::max<uint32_t>(k.h1, uint32_t(b.state.context.scissor.y1) + 1u);
    }
    k.w1 = std::min<uint32_t>(k.w1, k.tgt.fbw * 64u);
    k.h1 = std::min<uint32_t>(k.h1, 1024u);
    return k;
}

void buildGeometry(const Kept &k, uint32_t S, std::vector<Vtx> &vtx, std::vector<DrawRec> &recs, std::vector<Run> &runs)
{
    const uint32_t W = k.w1 * S, H = k.h1 * S;
    for (const auto &b : k.batches)
    {
        const GSContext &c = b.state.context;
        const int key = stateKey(b);
        const uint32_t idx = uint32_t(recs.size());
        DrawRec r{};
        const uint32_t zpsm = c.zbuf.psm;
        r.info[0] = uint32_t(c.alpha & 0xFFu);
        r.info[1] = uint32_t((c.alpha >> 32) & 0xFFu);
        r.info[2] = uint32_t(c.test & 0xFFFFFFFFu);
        r.info[3] = uint32_t(b.state.prim.abe) | uint32_t(c.zbuf.zmask) << 1 | uint32_t(b.state.prim.iip) << 2 | (zpsm & 0x3Fu) << 8;
        auto packC = [](const GSVertex &v) { return uint32_t(v.r) | uint32_t(v.g) << 8 | uint32_t(v.b) << 16 | uint32_t(v.a) << 24; };
        auto zf = [&](double z) {
            const double zmax = double(0xFFFFFFFFu >> ((zpsm & 3u) * 8u));
            return float(std::min(std::max(z, 0.0), zmax) * 0x1p-32);
        };
        const uint32_t before = uint32_t(vtx.size());
        if (isTriangle(b))
        {
            int32_t x[3], y[3];
            for (int i = 0; i < 3; ++i)
            {
                x[i] = int32_t(b.vertices[i].x * 16.0f) - int32_t(c.xyoffset.ofx);
                y[i] = int32_t(b.vertices[i].y * 16.0f) - int32_t(c.xyoffset.ofy);
            }
            const int64_t area = int64_t(x[1] - x[0]) * (y[2] - y[0]) - int64_t(y[1] - y[0]) * (x[2] - x[0]);
            if (area == 0)
                continue;
            const int32_t wnd = area > 0 ? 1 : -1;
            r.invArea = (1.0 / double(area * wnd)) / double(S * S); // S a power of two: exact either way
            for (int i = 0; i < 3; ++i)
            {
                r.vx[i] = x[i] * int32_t(S);
                r.vy[i] = y[i] * int32_t(S);
                r.z[i] = b.vertices[i].z;
                r.rgba[i] = packC(b.vertices[i]);
            }
            r.vx[3] = wnd;
            r.vy[3] = 0;
            const uint32_t flat = packC(b.vertices[2]);
            for (int i = 0; i < 3; ++i)
                vtx.push_back({x[i] * float(S) / 16.0f + 0.5f, y[i] * float(S) / 16.0f + 0.5f, zf(b.vertices[i].z),
                               b.state.prim.iip ? r.rgba[i] : flat, idx});
        }
        else
        {
            const int32_t x0 = int32_t(std::min(b.vertices[0].x, b.vertices[1].x) * 16.0f) - int32_t(c.xyoffset.ofx);
            const int32_t x1 = int32_t(std::max(b.vertices[0].x, b.vertices[1].x) * 16.0f) - int32_t(c.xyoffset.ofx);
            const int32_t y0 = int32_t(std::min(b.vertices[0].y, b.vertices[1].y) * 16.0f) - int32_t(c.xyoffset.ofy);
            const int32_t y1 = int32_t(std::max(b.vertices[0].y, b.vertices[1].y) * 16.0f) - int32_t(c.xyoffset.ofy);
            r.vx[0] = x0 * int32_t(S); r.vx[1] = x1 * int32_t(S);
            r.vy[0] = y0 * int32_t(S); r.vy[1] = y1 * int32_t(S);
            r.vy[3] = 1;
            r.z[1] = b.vertices[1].z;
            r.rgba[1] = packC(b.vertices[1]);
            const float fx0 = x0 * float(S) / 16.0f + 0.5f, fx1 = x1 * float(S) / 16.0f + 0.5f;
            const float fy0 = y0 * float(S) / 16.0f + 0.5f, fy1 = y1 * float(S) / 16.0f + 0.5f;
            const float z = zf(b.vertices[1].z);
            const uint32_t col = r.rgba[1];
            const Vtx q[6] = {{fx0, fy0, z, col, idx}, {fx1, fy0, z, col, idx}, {fx0, fy1, z, col, idx},
                              {fx1, fy0, z, col, idx}, {fx1, fy1, z, col, idx}, {fx0, fy1, z, col, idx}};
            vtx.insert(vtx.end(), q, q + 6);
        }
        recs.push_back(r);
        VkRect2D sc;
        sc.offset = {int32_t(c.scissor.x0 * S), int32_t(c.scissor.y0 * S)};
        sc.extent = {std::min<uint32_t>((uint32_t(c.scissor.x1) + 1u) * S, W) - std::min<uint32_t>(uint32_t(sc.offset.x), W),
                     std::min<uint32_t>((uint32_t(c.scissor.y1) + 1u) * S, H) - std::min<uint32_t>(uint32_t(sc.offset.y), H)};
        const float fix = float((c.alpha >> 32) & 0xFFu);
        const uint32_t n = uint32_t(vtx.size()) - before;
        if (!runs.empty() && runs.back().key == key && runs.back().fix == fix &&
            std::memcmp(&runs.back().scissor, &sc, sizeof(sc)) == 0 && runs.back().first + runs.back().count == before)
            runs.back().count += n;
        else
            runs.push_back({key, before, n, sc, fix});
    }
}

struct Result
{
    double msA = 0, msB = 0, msC = 0;
    uint64_t passedA = 0;
    std::vector<uint32_t> colorA, colorB, colorC;
};

Result runVariants(Gpu &g, Pipes &P, const Kept &k, uint32_t S, int reps, const std::vector<uint32_t> &initC,
                   const std::vector<uint32_t> &initZ)
{
    const uint32_t W = k.w1 * S, H = k.h1 * S;
    std::vector<Vtx> vtx;
    std::vector<DrawRec> recs;
    std::vector<Run> runs;
    buildGeometry(k, S, vtx, recs, runs);
    Result res;
    const VkDeviceSize px = VkDeviceSize(W) * H * 4;
    Buf up = g.buffer(std::max<VkDeviceSize>(px, vtx.size() * sizeof(Vtx) + recs.size() * sizeof(DrawRec) + 64),
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    Buf initCb = g.buffer(px, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf initZb = g.buffer(px, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf initDb = g.buffer(px, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf vb = g.buffer(std::max<size_t>(vtx.size(), 1) * sizeof(Vtx), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf sb = g.buffer(std::max<size_t>(recs.size(), 1) * sizeof(DrawRec), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf rd = g.buffer(px, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    // Upload: initial color, raw Z, float depth, then geometry.
    std::vector<float> initD(initZ.size());
    for (size_t i = 0; i < initZ.size(); ++i)
        initD[i] = float(double(initZ[i]) * 0x1p-32);
    auto upload = [&](const void *data, VkDeviceSize n, const Buf &dst) {
        std::memcpy(up.map, data, size_t(n));
        g.begin();
        VkBufferCopy c{0, 0, n};
        vkCmdCopyBuffer(g.cb, up.b, dst.b, 1, &c);
        g.submitWait();
    };
    upload(initC.data(), px, initCb);
    upload(initZ.data(), px, initZb);
    upload(initD.data(), px, initDb);
    if (!vtx.empty())
        upload(vtx.data(), vtx.size() * sizeof(Vtx), vb);
    if (!recs.empty())
        upload(recs.data(), recs.size() * sizeof(DrawRec), sb);

    static Img colorA, depthA, colorU, zU;
    static uint32_t imgW = 0, imgH = 0;
    if (imgW != W || imgH != H)
    {
        // shortcut: images of an earlier size are leaked; frames of one capture share the size.
        colorA = g.image(W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        depthA = g.image(W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        colorU = g.image(W, H, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        zU = g.image(W, H, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        imgW = W;
        imgH = H;
    }
    static VkDescriptorPool dpool = VK_NULL_HANDLE;
    static VkDescriptorSet set = VK_NULL_HANDLE;
    if (!dpool)
    {
        VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 1;
        pi.poolSizeCount = 2;
        pi.pPoolSizes = ps;
        VKCHECK(vkCreateDescriptorPool(g.dev, &pi, nullptr, &dpool));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = dpool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &P.dslB;
        VKCHECK(vkAllocateDescriptorSets(g.dev, &ai, &set));
    }
    VkDescriptorBufferInfo dbi{sb.b, 0, VK_WHOLE_SIZE};
    VkDescriptorImageInfo dii[2] = {{VK_NULL_HANDLE, colorU.v, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, zU.v, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet wr[3]{};
    for (int i = 0; i < 3; ++i)
    {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = set;
        wr[i].dstBinding = uint32_t(i);
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (i == 0)
            wr[i].pBufferInfo = &dbi;
        else
            wr[i].pImageInfo = &dii[i - 1];
    }
    vkUpdateDescriptorSets(g.dev, 3, wr, 0, nullptr);

    const VkViewport vp{0, 0, float(W), float(H), 0, 1};
    auto drawRuns = [&](int v) {
        const bool ilk = v == 1;
        const VkPipelineLayout layout = v == 0 ? P.layoutA : P.layoutB;
        Push pc{float(W), float(H), 0, 0};
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(g.cb, 0, 1, &vb.b, &off);
        vkCmdSetViewport(g.cb, 0, 1, &vp);
        if (v != 0)
            vkCmdBindDescriptorSets(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, P.layoutB, 0, 1, &set, 0, nullptr);
        if (ilk)
        {
            vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, makePipeline(g, P, 0, 1));
            vkCmdPushConstants(g.cb, P.layoutB, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
        }
        int bound = -1;
        for (const Run &r : runs)
        {
            if (!ilk && r.key != bound)
            {
                vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, makePipeline(g, P, r.key, v));
                bound = r.key;
            }
            if (!ilk)
            {
                pc.fix = r.fix;
                pc.mode = (r.key >> 2) & 1;
                vkCmdPushConstants(g.cb, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            }
            vkCmdSetScissor(g.cb, 0, 1, &r.scissor);
            vkCmdDraw(g.cb, r.count, 1, r.first, 0);
        }
    };
    auto timestamps = [&]() {
        uint64_t t[2] = {};
        VKCHECK(vkGetQueryPoolResults(g.dev, g.ts, 0, 2, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return double(t[1] - t[0]) * g.tsPeriod * 1e-6;
    };
    std::vector<double> ta, tb, tc;
    for (int rep = 0; rep < reps; ++rep)
    {
        const bool last = rep == reps - 1;
        for (int v : {0, 2})
        {
        // (a) ROP, (c) ROP with the shader's PS2 color
        g.begin();
        vkCmdResetQueryPool(g.cb, g.ts, 0, 2);
        vkCmdResetQueryPool(g.cb, g.occ, 0, 1);
        g.barrier(colorA.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        g.barrier(depthA.i, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        g.copyIn(initCb, colorA.i, VK_IMAGE_ASPECT_COLOR_BIT, W, H);
        g.copyIn(initDb, depthA.i, VK_IMAGE_ASPECT_DEPTH_BIT, W, H);
        g.barrier(colorA.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        g.barrier(depthA.i, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
        vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g.ts, 0);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = colorA.v;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo da = ca;
        da.imageView = depthA.v;
        da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ri.pDepthAttachment = &da;
        vkCmdBeginQuery(g.cb, g.occ, 0, VK_QUERY_CONTROL_PRECISE_BIT);
        vkCmdBeginRendering(g.cb, &ri);
        drawRuns(v);
        vkCmdEndRendering(g.cb);
        vkCmdEndQuery(g.cb, g.occ, 0);
        vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g.ts, 1);
        if (last)
        {
            g.barrier(colorA.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            g.copyOut(colorA.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, rd, W, H);
        }
        g.submitWait();
        (v == 0 ? ta : tc).push_back(timestamps());
        if (last)
        {
            (v == 0 ? res.colorA : res.colorC).assign(static_cast<uint32_t *>(rd.map), static_cast<uint32_t *>(rd.map) + size_t(W) * H);
            if (v == 0)
                VKCHECK(vkGetQueryPoolResults(g.dev, g.occ, 0, 1, 8, &res.passedA, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        }
        }

        // (b) interlock
        g.begin();
        vkCmdResetQueryPool(g.cb, g.ts, 0, 2);
        g.barrier(colorU.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        g.barrier(zU.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        g.copyIn(initCb, colorU.i, VK_IMAGE_ASPECT_COLOR_BIT, W, H);
        g.copyIn(initZb, zU.i, VK_IMAGE_ASPECT_COLOR_BIT, W, H);
        g.barrier(colorU.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        g.barrier(zU.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g.ts, 0);
        VkRenderingInfo rb{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rb.renderArea = {{0, 0}, {W, H}};
        rb.layerCount = 1;
        vkCmdBeginRendering(g.cb, &rb);
        drawRuns(1);
        vkCmdEndRendering(g.cb);
        vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g.ts, 1);
        if (last)
        {
            g.barrier(colorU.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
            g.copyOut(colorU.i, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT, rd, W, H);
        }
        g.submitWait();
        tb.push_back(timestamps());
        if (last)
            res.colorB.assign(static_cast<uint32_t *>(rd.map), static_cast<uint32_t *>(rd.map) + size_t(W) * H);
    }
    res.msA = median(ta);
    res.msB = median(tb);
    res.msC = median(tc);
    for (Buf *b : {&up, &initCb, &initZb, &initDb, &vb, &sb, &rd})
        g.freeBuf(*b);
    return res;
}

struct Diff
{
    uint64_t covDiff = 0, both = 0, exact = 0, d1 = 0, d2 = 0, d4 = 0, d8 = 0, dBig = 0, maxD = 0, up = 0, down = 0;
    double sumAbs = 0;
};

// Coverage: a sample changed (vs the initial image) in one image and not the other. Color: max channel |delta| (RGB)
// over samples changed in both.
Diff compare(const std::vector<uint32_t> &ref, const std::vector<uint32_t> &got, const std::vector<uint32_t> &init)
{
    Diff d;
    for (size_t i = 0; i < ref.size(); ++i)
    {
        const uint32_t m = 0x00FFFFFFu;
        const bool cr = (ref[i] & m) != (init[i] & m), cg = (got[i] & m) != (init[i] & m);
        if (cr != cg)
        {
            ++d.covDiff;
            continue;
        }
        if (!cr)
            continue;
        ++d.both;
        int mx = 0;
        for (int k = 0; k < 3; ++k)
        {
            const int a = int((ref[i] >> (k * 8)) & 255u), b = int((got[i] >> (k * 8)) & 255u);
            mx = std::max(mx, std::abs(a - b));
            d.sumAbs += std::abs(a - b);
            d.up += b > a, d.down += b < a; // per channel: the tested image above / below the reference
        }
        d.maxD = std::max<uint64_t>(d.maxD, mx);
        (mx == 0 ? d.exact : mx == 1 ? d.d1 : mx == 2 ? d.d2 : mx <= 4 ? d.d4 : mx <= 8 ? d.d8 : d.dBig)++;
    }
    return d;
}

// Diagnostic of coverage differences: which side covers, where in the 1x pixel, the bounding box.
std::string covWhere(const std::vector<uint32_t> &ref, const std::vector<uint32_t> &got, const std::vector<uint32_t> &init,
                     uint32_t W, uint32_t S)
{
    uint64_t refOnly = 0, gotOnly = 0, sub0 = 0, edgeX0 = 0, edgeY0 = 0, near1 = 0; // near1: |delta to init| <= 1
    uint32_t x0 = ~0u, y0 = ~0u, x1 = 0, y1 = 0;
    const uint32_t m = 0x00FFFFFFu;
    for (size_t i = 0; i < ref.size(); ++i)
    {
        const bool cr = (ref[i] & m) != (init[i] & m), cg = (got[i] & m) != (init[i] & m);
        if (cr == cg)
            continue;
        (cr ? refOnly : gotOnly)++;
        const uint32_t v = cr ? ref[i] : got[i];
        int mx = 0;
        for (int k = 0; k < 3; ++k)
            mx = std::max(mx, std::abs(int((v >> (k * 8)) & 255u) - int((init[i] >> (k * 8)) & 255u)));
        near1 += mx <= 1;
        const uint32_t X = uint32_t(i % W), Y = uint32_t(i / W);
        sub0 += X % S == 0 && Y % S == 0;
        edgeX0 += X % S == 0;
        edgeY0 += Y % S == 0;
        x0 = std::min(x0, X / S), y0 = std::min(y0, Y / S), x1 = std::max(x1, X / S), y1 = std::max(y1, Y / S);
    }
    char buf[300];
    std::snprintf(buf, sizeof(buf), "so ref %llu, so hw %llu (a 1 nivel do inicial %llu), subamostra 0 %llu, coluna 0 %llu, linha 0 %llu, caixa 1x (%u,%u)-(%u,%u)",
                  (unsigned long long)refOnly, (unsigned long long)gotOnly, (unsigned long long)near1, (unsigned long long)sub0,
                  (unsigned long long)edgeX0, (unsigned long long)edgeY0, x0, y0, x1, y1);
    return buf;
}

std::string fmtDiff(const char *name, const Diff &d)
{
    char buf[400];
    const double n = double(std::max<uint64_t>(d.both, 1));
    std::snprintf(buf, sizeof(buf),
                  "%s: cobertura %llu | cor em %llu: =0 %.2f%% 1 %.2f%% 2 %.2f%% 3-4 %.2f%% 5-8 %.3f%% >8 %.3f%% max %llu media %.3f, canais acima %llu abaixo %llu",
                  name, (unsigned long long)d.covDiff, (unsigned long long)d.both, 100.0 * d.exact / n, 100.0 * d.d1 / n,
                  100.0 * d.d2 / n, 100.0 * d.d4 / n, 100.0 * d.d8 / n, 100.0 * d.dBig / n, (unsigned long long)d.maxD,
                  d.sumAbs / (3.0 * n), (unsigned long long)d.up, (unsigned long long)d.down);
    return buf;
}

// PS2X_HW_CROP "frame:x,y;...": the 1x center of the photo crop for that frame (false: none given for it).
bool cropCenter(int frame, int &cx, int &cy)
{
    const char *at = std::getenv("PS2X_HW_CROP");
    for (std::string e = at ? at : ""; !e.empty();)
    {
        const size_t semi = e.find(';');
        int f = -1, x = 0, y = 0;
        if (std::sscanf(e.substr(0, semi).c_str(), "%d:%d,%d", &f, &x, &y) == 3 && f == frame)
        {
            cx = x;
            cy = y;
            return true;
        }
        e = semi == std::string::npos ? "" : e.substr(semi + 1);
    }
    return false;
}

void writeImages(const std::string &dir, int frame, uint32_t w1, uint32_t h1, uint32_t S, const std::vector<uint32_t> &ref,
                 const std::vector<uint32_t> &a, const std::vector<uint32_t> &c, const char *nameA = "a-rop",
                 const char *nameC = "c-rop-cor-shader", const char *diffA = "a-diff", const char *diffC = "c-diff")
{
    const uint32_t W = w1 * S;
    auto down = [&](const std::vector<uint32_t> &img) {
        std::vector<uint8_t> o(size_t(w1) * h1 * 3);
        for (uint32_t y = 0; y < h1; ++y)
            for (uint32_t x = 0; x < w1; ++x)
                for (int k = 0; k < 3; ++k)
                {
                    uint32_t s = 0;
                    for (uint32_t j = 0; j < S; ++j)
                        for (uint32_t i = 0; i < S; ++i)
                            s += (img[size_t(y * S + j) * W + x * S + i] >> (k * 8)) & 255u;
                    o[(size_t(y) * w1 + x) * 3 + k] = uint8_t(s / (S * S));
                }
        return o;
    };
    auto heat = [&](const std::vector<uint32_t> &img) {
        std::vector<uint8_t> o(size_t(w1) * h1 * 3);
        for (uint32_t y = 0; y < h1; ++y)
            for (uint32_t x = 0; x < w1; ++x)
            {
                int mx = 0;
                for (uint32_t j = 0; j < S; ++j)
                    for (uint32_t i = 0; i < S; ++i)
                    {
                        const size_t p = size_t(y * S + j) * W + x * S + i;
                        for (int k = 0; k < 3; ++k)
                            mx = std::max(mx, std::abs(int((ref[p] >> (k * 8)) & 255u) - int((img[p] >> (k * 8)) & 255u)));
                    }
                uint8_t *q = &o[(size_t(y) * w1 + x) * 3];
                q[0] = uint8_t(std::min(255, mx * 32)); // red: |delta| x 32
                q[1] = uint8_t(mx == 0 ? 0 : mx <= 2 ? 160 : 0); // green: 1-2 levels
                q[2] = 0;
            }
        return o;
    };
    auto crop = [&](const std::vector<uint32_t> &img) {
        const uint32_t cw = std::min<uint32_t>(W, 960), ch = std::min<uint32_t>(h1 * S, 540);
        uint32_t x0 = (W - cw) / 2, y0 = (h1 * S - ch) / 2;
        if (int cx = 0, cy = 0; cropCenter(frame, cx, cy))
        {
            x0 = uint32_t(std::clamp<int>(cx * int(S) - int(cw) / 2, 0, int(W - cw)));
            y0 = uint32_t(std::clamp<int>(cy * int(S) - int(ch) / 2, 0, int(h1 * S - ch)));
        }
        std::vector<uint8_t> o(size_t(cw) * ch * 3);
        for (uint32_t y = 0; y < ch; ++y)
            for (uint32_t x = 0; x < cw; ++x)
                for (int k = 0; k < 3; ++k)
                    o[(size_t(y) * cw + x) * 3 + k] = uint8_t((img[size_t(y0 + y) * W + x0 + x] >> (k * 8)) & 255u);
        return std::make_pair(std::make_pair(cw, ch), o);
    };
    const std::string p = dir + "/f" + std::to_string(frame) + "-";
    writePng(p + "ref.png", w1, h1, down(ref));
    writePng(p + nameA + ".png", w1, h1, down(a));
    writePng(p + nameC + ".png", w1, h1, down(c));
    writePng(p + diffA + ".png", w1, h1, heat(a));
    writePng(p + diffC + ".png", w1, h1, heat(c));
    const auto cr = crop(ref), ca = crop(a);
    writePng(p + "ref-crop.png", cr.first.first, cr.first.second, cr.second);
    writePng(p + "a-crop.png", ca.first.first, ca.first.second, ca.second);
}
// ---------------------------------------------------------------- --hw: the runtime's gs_hw.vert/.frag (ficha gs-hibrido-b)
// The draw records of today's mode B (taken from the reference replay) drawn by the GPU's raster with the shared
// per-sample shading (gs_shade.glsl) and the (c) blend, textures, CLUT, fog and alpha test included.

// Eligibility for the GPU raster and its pipeline key, or -(reason) when the draw stays in the compute (gs_hw_key.h).
// PS2X_HW_SPEC=1: TME in the key (bit 10), so pipelines of draws without a texture drop the texture code (kTex).
int hwKey(const GSPrimitiveBatch &b)
{
    static const bool spec = std::getenv("PS2X_HW_SPEC") != nullptr;
    int k = gsHwKey(b.state, isTriangle(b) || isSprite(b));
    if (k >= 0 && (k & kHwKeyMsk)) // the bench's own pipelines have no logic-op passes nor the subtract blend
        k = -kHwFbmsk;
    else if (k >= 0 && (k & 3) == 3)
        k = -kHwBlend;
    return k >= 0 && spec && b.state.prim.tme ? k | 1 << 10 : k;
}

std::string readText(const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        die(("shader source " + path).c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Same expansion as compile_shaders.py: includes inlined, defines after #version.
std::vector<uint32_t> compileRuntimeShader(const char *file, int kind, const std::vector<std::string> &defines)
{
    const std::string dir = PS2X_GS_SHADER_DIR;
    std::string src = readText(dir + "/" + file);
    auto replace = [&](const std::string &what, const std::string &with) {
        const size_t p = src.find(what);
        if (p != std::string::npos)
            src.replace(p, what.size(), with);
    };
    replace("#extension GL_GOOGLE_include_directive : require", "");
    replace("#include \"gs_common.glsl\"", readText(dir + "/gs_common.glsl"));
    replace("#include \"gs_shade.glsl\"", readText(dir + "/gs_shade.glsl"));
    const size_t eol = src.find('\n');
    std::string defs;
    for (const auto &d : defines)
        defs += "#define " + d + "\n";
    if (const char *extra = std::getenv("PS2X_HW_DEFINE")) // diagnostic: more "NAME VALUE" defines, separated by ';'
        for (std::string e = extra; !e.empty();)
        {
            const size_t semi = e.find(';');
            defs += "#define " + e.substr(0, semi) + "\n";
            e = semi == std::string::npos ? "" : e.substr(semi + 1);
        }
    if (std::getenv("PS2X_HW_TEXCACHE"))
        defs += "#define GS_HW_TEXCACHE\n";
    src.insert(eol + 1, defs);
    return compileGlsl(src.c_str(), kind, file);
}

struct HwPipes
{
    VkDescriptorSetLayout dsl{};
    VkPipelineLayout layout{};
    VkShaderModule vs{}, fs[3]{}; // fs: 0 hardware Z, 1 exact Z (gl_FragDepth), 2 counters
    VkShaderModule decVs{}, decFs{}; // texture cache decode (PS2X_HW_TEXCACHE)
    VkPipeline decode{};
    std::map<int, VkPipeline> cache;
};

HwPipes makeHwPipes(Gpu &g)
{
    HwPipes P;
    P.vs = g.module(compileRuntimeShader("gs_hw.vert", 0, {}));
    P.fs[0] = g.module(compileRuntimeShader("gs_hw.frag", 1, {}));
    P.fs[1] = g.module(compileRuntimeShader("gs_hw.frag", 1, {"GS_HW_EXACT_Z"}));
    P.fs[2] = g.module(compileRuntimeShader("gs_hw.frag", 1, {"GS_HW_COUNT"}));
    P.decVs = g.module(compileRuntimeShader("gs_hw_texdecode.vert", 0, {}));
    P.decFs = g.module(compileRuntimeShader("gs_hw_texdecode.frag", 1, {}));
    VkDescriptorSetLayoutBinding bs[10];
    for (uint32_t i = 0; i < 7; ++i)
        bs[i] = {i, i < 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    // 7: a 1024x1024 RGBA8 image holding the VRAM words (GS_HW_TEXIMG: the cost of textures as images, not the content)
    bs[7] = {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    // 8: the atlas rect of each record's cached texture (PS2X_HW_TEXCACHE)
    bs[8] = {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    // 9: the atlas through a linear sampler (GS_HW_SAMPLER, ficha gpu-modo-c passo 6)
    bs[9] = {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = 10;
    dl.pBindings = bs;
    VKCHECK(vkCreateDescriptorSetLayout(g.dev, &dl, nullptr, &P.dsl));
    VkPushConstantRange pr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32}; // 32: the decode's
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &P.dsl;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &pr;
    VKCHECK(vkCreatePipelineLayout(g.dev, &li, nullptr, &P.layout));
    return P;
}

// The texture cache decode: one rect per cached texture into the RGBA8 atlas, no depth, no blend.
VkPipeline decodePipeline(Gpu &g, HwPipes &P)
{
    if (P.decode)
        return P.decode;
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, P.decVs, "main"};
    st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, P.decFs, "main"};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;
    const VkFormat colorFmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &colorFmt;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pi.pNext = &ri;
    pi.stageCount = 2;
    pi.pStages = st;
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &ds;
    pi.pColorBlendState = &cb;
    pi.pDynamicState = &dy;
    pi.layout = P.layout;
    VKCHECK(vkCreateGraphicsPipelines(g.dev, VK_NULL_HANDLE, 1, &pi, nullptr, &P.decode));
    return P.decode;
}

VkPipeline hwPipeline(Gpu &g, HwPipes &P, int key, int fsVariant)
{
    auto it = P.cache.find(key | fsVariant << 16);
    if (it != P.cache.end())
        return it->second;
    VkPipelineShaderStageCreateInfo st[2]{};
    st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, P.vs, "main"};
    st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, P.fs[fsVariant], "main"};
    static const bool spec = std::getenv("PS2X_HW_SPEC") != nullptr;
    const VkBool32 sc[2] = {VkBool32((key >> 9) & 1), VkBool32(spec ? (key >> 10) & 1 : 1)}; // kAlphaTest, kTex
    const VkSpecializationMapEntry se[2] = {{0, 0, sizeof(VkBool32)}, {1, sizeof(VkBool32), sizeof(VkBool32)}};
    const VkSpecializationInfo si{2, se, sizeof(sc), sc};
    st[1].pSpecializationInfo = &si;
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    const int ztst = (key >> 6) & 3;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = (key >> 8) & 1;
    ds.depthCompareOp = ztst == 0 ? VK_COMPARE_OP_NEVER : ztst == 1 ? VK_COMPARE_OP_ALWAYS
                        : ztst == 2 ? VK_COMPARE_OP_GREATER_OR_EQUAL : VK_COMPARE_OP_GREATER;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VkColorComponentFlags((key >> 2) & 0xF);
    const int blend = key & 3;
    if (blend)
    {
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = blend == 1 ? VK_BLEND_FACTOR_SRC1_COLOR : VK_BLEND_FACTOR_ONE;
        cba.dstColorBlendFactor = blend == 1 ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR : VK_BLEND_FACTOR_ONE;
        cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; // the PS2 writes As (or As | 0x80 with FBA) as is
        cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cba.alphaBlendOp = VK_BLEND_OP_ADD;
    }
    // PS2X_HW_PIPE (diagnosis, what bounds the raster): "noblend", "single" (SRC_ALPHA x INV_SRC_ALPHA for the dual
    // blend), "nodepth", "nozwrite"; any mix.
    if (const char *pipe = std::getenv("PS2X_HW_PIPE"))
    {
        const std::string o(pipe);
        if (o.find("noblend") != std::string::npos)
            cba.blendEnable = VK_FALSE;
        if (o.find("single") != std::string::npos && blend == 1)
        {
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        }
        // "asconst": the dual blend as SRC_ALPHA x INV_SRC_ALPHA with A' in the alpha output and the written alpha
        // A' * 128/255 = As/255 (CONSTANT_ALPHA); needs GS_HW_ALPHA_FACTOR in the FS, C = As, no FBA, As <= 128.
        if (o.find("asconst") != std::string::npos && blend == 1)
        {
            cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        }
        if (o.find("nodepth") != std::string::npos)
            ds.depthTestEnable = ds.depthWriteEnable = VK_FALSE;
        if (o.find("nozwrite") != std::string::npos)
            ds.depthWriteEnable = VK_FALSE;
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    cb.blendConstants[3] = 128.0f / 255.0f;
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;
    const VkFormat colorFmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = 1;
    ri.pColorAttachmentFormats = &colorFmt;
    ri.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;
    VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pi.pNext = &ri;
    pi.stageCount = 2;
    pi.pStages = st;
    pi.pVertexInputState = &vi;
    pi.pInputAssemblyState = &ia;
    pi.pViewportState = &vp;
    pi.pRasterizationState = &rs;
    pi.pMultisampleState = &ms;
    pi.pDepthStencilState = &ds;
    pi.pColorBlendState = &cb;
    pi.pDynamicState = &dy;
    pi.layout = P.layout;
    // PS2X_HW_STATS=1: the driver's statistics of each shader (registers, instructions), once per pipeline.
    static const bool stats = std::getenv("PS2X_HW_STATS") != nullptr;
    if (stats)
        pi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    VkPipeline p;
    VKCHECK(vkCreateGraphicsPipelines(g.dev, VK_NULL_HANDLE, 1, &pi, nullptr, &p));
    P.cache[key | fsVariant << 16] = p;
    if (stats && vkGetPipelineExecutablePropertiesKHR)
    {
        VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
        info.pipeline = p;
        uint32_t ne = 0;
        vkGetPipelineExecutablePropertiesKHR(g.dev, &info, &ne, nullptr);
        std::vector<VkPipelineExecutablePropertiesKHR> ex(ne, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
        vkGetPipelineExecutablePropertiesKHR(g.dev, &info, &ne, ex.data());
        for (uint32_t e = 0; e < ne; ++e)
        {
            VkPipelineExecutableInfoKHR ei{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
            ei.pipeline = p;
            ei.executableIndex = e;
            uint32_t ns = 0;
            vkGetPipelineExecutableStatisticsKHR(g.dev, &ei, &ns, nullptr);
            std::vector<VkPipelineExecutableStatisticKHR> st2(ns, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
            vkGetPipelineExecutableStatisticsKHR(g.dev, &ei, &ns, st2.data());
            std::printf("  shader chave %x variante %d %s:", key, fsVariant, ex[e].name);
            for (const auto &v : st2)
            {
                if (v.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)
                    std::printf(" %s %llu;", v.name, (unsigned long long)v.value.u64);
                else if (v.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR)
                    std::printf(" %s %lld;", v.name, (long long)v.value.i64);
                else if (v.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR)
                    std::printf(" %s %.2f;", v.name, v.value.f64);
            }
            std::printf("\n");
        }
    }
    return p;
}

struct HwRun
{
    int key;
    uint32_t seg, first, count;
    VkRect2D scissor;
};

struct HwResult
{
    double ms[2] = {};
    uint64_t passed = 0;
    uint32_t count[4] = {};
    std::vector<uint32_t> color[2];
    size_t runs = 0, sprites = 0, tris = 0, patchPages = 0;
};

HwResult runHw(Gpu &g, HwPipes &P, const Frame &fr, const HwReplay &rp, uint32_t S, uint32_t w1, uint32_t h1, int reps,
               const std::vector<uint32_t> &initC, const std::vector<uint32_t> &initZ)
{
    const uint32_t W = w1 * S, H = h1 * S;
    HwResult res;
    // Records into the shaders' two arrays (staging references dropped: the segment's VRAM holds the upload), and
    // the entry list in draw order, cut into runs of one pipeline, scissor and VRAM/CLUT segment.
    std::vector<uint8_t> spr, tri;
    std::vector<uint32_t> entries;
    std::vector<HwRun> runs;
    for (size_t p = 0, r = 0; p < rp.records.size(); ++r)
    {
        const bool isTri = rp.records[p] != 0;
        const size_t n = isTri ? 256 : 112;
        const uint8_t *rec = &rp.records[p + 1];
        p += 1 + n;
        uint32_t entry;
        if (isTri)
        {
            entry = uint32_t(tri.size() / 256) | 0x80000000u;
            tri.insert(tri.end(), rec, rec + n);
        }
        else
        {
            entry = uint32_t(spr.size() / 112);
            const size_t base = spr.size();
            spr.insert(spr.end(), rec, rec + n);
            uint32_t off;
            std::memcpy(&off, &spr[base + 104], 4); // stagingTexOff
            off &= 0x7FFFFFFFu;
            std::memcpy(&spr[base + 104], &off, 4);
        }
        const GSPrimitiveBatch &b = fr.batches[rp.recBatch[r]];
        const GSScissorReg &sc = b.state.context.scissor;
        VkRect2D rect;
        rect.offset = {int32_t(std::min<uint32_t>(sc.x0 * S, W)), int32_t(std::min<uint32_t>(sc.y0 * S, H))};
        rect.extent = {std::min<uint32_t>((uint32_t(sc.x1) + 1u) * S, W) - uint32_t(rect.offset.x),
                       std::min<uint32_t>((uint32_t(sc.y1) + 1u) * S, H) - uint32_t(rect.offset.y)};
        const int key = hwKey(b);
        const uint32_t seg = rp.recSeg[r];
        if (!runs.empty() && runs.back().key == key && runs.back().seg == seg &&
            std::memcmp(&runs.back().scissor, &rect, sizeof(rect)) == 0)
            ++runs.back().count;
        else
            runs.push_back({key, seg, uint32_t(entries.size()), 1u, rect});
        entries.push_back(entry);
    }
    // PS2X_HW_TEXCACHE=1: each record's texture goes to an atlas rect, decoded once per distinct content (TEX0
    // fields, TEXA, the CLUT of palettized formats, the bytes of every block the texture covers in its segment's
    // VRAM): the hash a texture cache (and an HD replacement) keys on.
    struct TexDecode
    {
        uint32_t seg;
        int32_t x, y, w, h;
        uint32_t tbp0, texMeta, texDim, texaPacked;
    };
    std::vector<TexDecode> decodes;
    std::vector<uint32_t> slots;
    static const bool texCache = std::getenv("PS2X_HW_TEXCACHE") != nullptr;
    size_t cacheLookups = 0;
    std::map<uint64_t, int> noClut; // distinct textures if the CLUT stayed out of the key (palette in the shader)
    if (texCache)
    {
        static const bool tablesReady = (GSMem::InitLookupTables(), true);
        (void)tablesReady;
        slots.assign(0x100000u + tri.size() / 256, 0u);
        std::map<uint64_t, uint32_t> byContent;
        std::map<std::pair<uint64_t, uint32_t>, uint32_t> byFields; // (fields, segment): skips the block hash
        int32_t ax = 0, ay = 0, shelf = 0;
        auto fnv = [](uint64_t h, const void *p, size_t n) {
            const uint8_t *b = static_cast<const uint8_t *>(p);
            for (size_t i = 0; i < n; ++i)
                h = (h ^ b[i]) * 0x100000001B3ull;
            return h;
        };
        size_t si = 0, ti = 0;
        for (size_t p = 0, r = 0; p < rp.records.size(); ++r)
        {
            const bool isTri = rp.records[p] != 0;
            const uint8_t *rec = isTri ? &tri[ti * 256] : &spr[si * 112];
            const uint32_t slotIndex = isTri ? 0x100000u + uint32_t(ti++) : uint32_t(si++);
            p += 1 + (isTri ? 256 : 112);
            auto field = [&](size_t triOff, size_t sprOff) {
                uint32_t v;
                std::memcpy(&v, rec + (isTri ? triOff : sprOff), 4);
                return v;
            };
            if (((field(180, 56) >> 26) & 1u) == 0u)
                continue;
            const uint32_t tbp0 = field(204, 80), texMeta = field(208, 84) & 0x07FF8FFFu, texDim = field(212, 88);
            const uint32_t clampLo = field(216, 92), clampHi = field(220, 96), texa = field(224, 100);
            const uint32_t seg = rp.recSeg[r];
            const int texW = int(texDim & 0xFFFFu), texH = int(texDim >> 16);
            auto extent = [](int size, uint32_t mode, uint32_t mn, uint32_t mx) {
                const int e = mode == 2u ? int(mx) + 1 : mode == 3u ? int(mn | mx) + 1 : size;
                return std::min(std::max(size, e), 1024);
            };
            const int w = extent(texW, clampLo & 3u, (clampLo >> 4) & 0x3FFu, (clampLo >> 14) & 0x3FFu);
            const int h = extent(texH, (clampLo >> 2) & 3u, ((clampLo >> 24) & 0xFFu) | ((clampHi & 3u) << 8),
                                 (clampHi >> 2) & 0x3FFu);
            const uint32_t fields[6] = {tbp0, texMeta, texDim, texa, uint32_t(w), uint32_t(h)};
            const uint64_t fh = fnv(0xCBF29CE484222325ull, fields, sizeof(fields));
            ++cacheLookups;
            auto known = byFields.find({fh, seg});
            if (known != byFields.end())
            {
                slots[slotIndex] = known->second;
                continue;
            }
            uint64_t ch = fh;
            const uint32_t tpsm = (texMeta >> 6) & 0x3Fu, tbw = std::max(texMeta & 0x3Fu, 1u);
            if (tpsm == GS_PSM_T8 || tpsm == GS_PSM_T8H || tpsm == GS_PSM_T4 || tpsm == GS_PSM_T4HL || tpsm == GS_PSM_T4HH)
                ch = fnv(ch, rp.clut[seg].data(), rp.clut[seg].size());
            std::vector<uint32_t> blocks;
            for (int y = 0; y < h + 8; y += 8)
                for (int x = 0; x < w + 8; x += 8)
                    blocks.push_back(GSMem::BlockOf(tpsm, tbp0, tbw, uint32_t(std::min(x, w - 1)), uint32_t(std::min(y, h - 1))));
            std::sort(blocks.begin(), blocks.end());
            blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
            uint64_t nh = fh;
            for (uint32_t bk : blocks)
            {
                ch = fnv(ch, rp.vram[seg].data() + size_t(bk) * 256u, 256);
                nh = fnv(nh, rp.vram[seg].data() + size_t(bk) * 256u, 256);
            }
            noClut[nh] = 1;
            auto hit = byContent.find(ch);
            uint32_t slot;
            if (hit != byContent.end())
                slot = hit->second;
            else
            {
                if (ax + w > 8192)
                {
                    ax = 0;
                    ay += shelf;
                    shelf = 0;
                }
                if (ay + h > 8192)
                    die("texture cache atlas full");
                slot = uint32_t(ax) | uint32_t(ay) << 16;
                decodes.push_back({seg, ax, ay, w, h, tbp0, texMeta, texDim, texa});
                ax += w;
                shelf = std::max(shelf, h);
                byContent[ch] = slot;
            }
            byFields[{fh, seg}] = slot;
            slots[slotIndex] = slot;
        }
    }
    res.runs = runs.size();
    res.sprites = spr.size() / 112;
    res.tris = tri.size() / 256;
    if (entries.empty())
        return res;

    const VkDeviceSize vramBytes = 4u << 20, clutBytes = 1024;
    const size_t nseg = rp.vram.size();
    const VkDeviceSize px = VkDeviceSize(W) * H * 4;
    const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    // One 1x VRAM (segment 0) and, per later segment, its 8 KB pages that differ from the previous segment: copied
    // into the VRAM between draws (the render pass breaks there, as uploads between draws would in the backend).
    const VkDeviceSize pageBytes = 8192;
    std::vector<uint8_t> patchData;
    std::vector<VkBufferCopy> patchCopies;
    std::vector<uint32_t> segFirstCopy(nseg + 1, 0);
    for (size_t sgi = 1; sgi < nseg; ++sgi)
    {
        segFirstCopy[sgi] = uint32_t(patchCopies.size());
        for (VkDeviceSize pg = 0; pg < vramBytes / pageBytes; ++pg)
        {
            const uint8_t *a = rp.vram[sgi - 1].data() + pg * pageBytes, *b = rp.vram[sgi].data() + pg * pageBytes;
            if (std::memcmp(a, b, size_t(pageBytes)) == 0)
                continue;
            patchCopies.push_back({VkDeviceSize(patchData.size()), pg * pageBytes, pageBytes});
            patchData.insert(patchData.end(), b, b + pageBytes);
        }
    }
    segFirstCopy[nseg] = uint32_t(patchCopies.size());
    res.patchPages = patchCopies.size();
    Buf vramB = g.buffer(vramBytes, ssbo, false), clutB = g.buffer(clutBytes * nseg, ssbo, false);
    Buf vram0B = g.buffer(vramBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf patchB = g.buffer(std::max<VkDeviceSize>(patchData.size(), 16), VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf stagB = g.buffer(256, ssbo, false), sprB = g.buffer(std::max<size_t>(spr.size(), 112), ssbo, false);
    Buf triB = g.buffer(std::max<size_t>(tri.size(), 256), ssbo, false), entB = g.buffer(entries.size() * 4, ssbo, false);
    Buf cntB = g.buffer(64, ssbo, true);
    Buf slotB = g.buffer(std::max<VkDeviceSize>(slots.size() * 4, 16), ssbo, false);
    Buf up = g.buffer(std::max<VkDeviceSize>({px, vramBytes, VkDeviceSize(spr.size()), VkDeviceSize(tri.size()),
                                              VkDeviceSize(patchData.size())}),
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    Buf initCb = g.buffer(px, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf initDb = g.buffer(px, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    Buf rd = g.buffer(px, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    auto upload = [&](const void *data, VkDeviceSize n, const Buf &dst, VkDeviceSize dstOff) {
        if (!n)
            return;
        std::memcpy(up.map, data, size_t(n));
        g.begin();
        VkBufferCopy c{0, dstOff, n};
        vkCmdCopyBuffer(g.cb, up.b, dst.b, 1, &c);
        g.submitWait();
    };
    // Memory barrier from (stage, access) to the next transfer and shader reads/writes of the VRAM buffer.
    auto bufferBarrier = [&](VkPipelineStageFlags from, VkAccessFlags fromAccess) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = fromAccess;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(g.cb, from,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                             1, &mb, 0, nullptr, 0, nullptr);
    };
    upload(rp.vram[0].data(), vramBytes, vram0B, 0);
    upload(patchData.data(), patchData.size(), patchB, 0);
    for (size_t sgi = 0; sgi < nseg; ++sgi)
        upload(rp.clut[sgi].data(), clutBytes, clutB, clutBytes * sgi);
    upload(spr.data(), spr.size(), sprB, 0);
    upload(tri.data(), tri.size(), triB, 0);
    upload(entries.data(), entries.size() * 4, entB, 0);
    if (!slots.empty())
        upload(slots.data(), slots.size() * 4, slotB, 0);
    std::vector<float> initD(initZ.size());
    for (size_t i = 0; i < initZ.size(); ++i)
        initD[i] = float(double(initZ[i]) * 0x1p-32);
    upload(initC.data(), px, initCb, 0);
    upload(initD.data(), px, initDb, 0);

    // 8192x8192: the texture cache atlas (PS2X_HW_TEXCACHE), or the raw VRAM words in its corner (GS_HW_TEXIMG)
    static Img texImg = g.image(8192, 8192, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                    VK_IMAGE_USAGE_SAMPLED_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    if (!texCache)
    {
        g.begin();
        g.barrier(texImg.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        g.copyIn(vram0B, texImg.i, VK_IMAGE_ASPECT_COLOR_BIT, 1024, 1024);
        g.barrier(texImg.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        g.submitWait();
    }
    static Img color, depth;
    static uint32_t imgW = 0, imgH = 0;
    if (imgW != W || imgH != H)
    {
        // shortcut: images of an earlier size are leaked; frames of one capture share the size.
        color = g.image(W, H, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        depth = g.image(W, H, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        imgW = W;
        imgH = H;
    }
    static VkDescriptorPool dpool = VK_NULL_HANDLE;
    static VkDescriptorSet set = VK_NULL_HANDLE;
    if (!dpool)
    {
        VkDescriptorPoolSize ps[4] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1}};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets = 1;
        pi.poolSizeCount = 4;
        pi.pPoolSizes = ps;
        VKCHECK(vkCreateDescriptorPool(g.dev, &pi, nullptr, &dpool));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = dpool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &P.dsl;
        VKCHECK(vkAllocateDescriptorSets(g.dev, &ai, &set));
    }
    const VkDescriptorBufferInfo dbi[7] = {{vramB.b, 0, vramBytes}, {clutB.b, 0, clutBytes}, {stagB.b, 0, VK_WHOLE_SIZE},
                                           {sprB.b, 0, VK_WHOLE_SIZE}, {triB.b, 0, VK_WHOLE_SIZE},
                                           {entB.b, 0, VK_WHOLE_SIZE}, {cntB.b, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wr[10]{};
    for (uint32_t i = 0; i < 7; ++i)
    {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = set;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    const VkDescriptorImageInfo dii{VK_NULL_HANDLE, texImg.v, VK_IMAGE_LAYOUT_GENERAL};
    wr[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii, nullptr, nullptr};
    const VkDescriptorBufferInfo sbi{slotB.b, 0, VK_WHOLE_SIZE};
    wr[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &sbi, nullptr};
    static VkSampler smp = [&]
    {
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = VK_FILTER_LINEAR;
        si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VkSampler s = VK_NULL_HANDLE;
        VKCHECK(vkCreateSampler(g.dev, &si, nullptr, &s));
        return s;
    }();
    const VkDescriptorImageInfo smi{smp, texImg.v, VK_IMAGE_LAYOUT_GENERAL};
    wr[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &smi, nullptr, nullptr};
    vkUpdateDescriptorSets(g.dev, 10, wr, 0, nullptr);

    // Power-of-two viewport: 2 / size is exact in float, so vertices stay on the half-pixel grid where the
    // top-left tie rule decides coverage (2 / 5120 would move them by a rounding step).
    uint32_t VW = 1, VH = 1;
    while (VW < W)
        VW <<= 1;
    while (VH < H)
        VH <<= 1;
    const VkViewport vp{0, 0, float(VW), float(VH), 0, 1};
    struct
    {
        float ndc[2];
        uint32_t first, scale;
    } pc{{2.0f / float(VW), 2.0f / float(VH)}, 0u, S};
    auto timestamps = [&]() {
        uint64_t t[2] = {};
        VKCHECK(vkGetQueryPoolResults(g.dev, g.ts, 0, 2, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        return double(t[1] - t[0]) * g.tsPeriod * 1e-6;
    };
    if (texCache)
    {
        // The decodes in segment order, each over its segment's VRAM and CLUT (pages patched in between, as the draws).
        g.begin();
        vkCmdResetQueryPool(g.cb, g.ts, 0, 2);
        const VkBufferCopy whole{0, 0, vramBytes};
        vkCmdCopyBuffer(g.cb, vram0B.b, vramB.b, 1, &whole);
        bufferBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        g.barrier(texImg.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g.ts, 0);
        VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        ca.imageView = texImg.v;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea = {{0, 0}, {8192, 8192}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        const VkViewport avp{0, 0, 8192.0f, 8192.0f, 0, 1};
        uint32_t segNow = 0;
        bool open = false;
        for (const TexDecode &d : decodes)
        {
            if (d.seg != segNow || !open)
            {
                if (open)
                    vkCmdEndRendering(g.cb);
                const uint32_t c0 = segFirstCopy[segNow + 1], c1 = segFirstCopy[d.seg + 1];
                if (d.seg > segNow && c1 > c0)
                {
                    bufferBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                    vkCmdCopyBuffer(g.cb, patchB.b, vramB.b, c1 - c0, &patchCopies[c0]);
                    bufferBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                }
                segNow = d.seg;
                vkCmdBeginRendering(g.cb, &ri);
                open = true;
                vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, decodePipeline(g, P));
                vkCmdSetViewport(g.cb, 0, 1, &avp);
                const uint32_t offs[2] = {0u, uint32_t(clutBytes * d.seg)};
                vkCmdBindDescriptorSets(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, P.layout, 0, 1, &set, 2, offs);
            }
            const VkRect2D sc{{d.x, d.y}, {uint32_t(d.w), uint32_t(d.h)}};
            vkCmdSetScissor(g.cb, 0, 1, &sc);
            vkCmdPushConstants(g.cb, P.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32, &d.x);
            vkCmdDraw(g.cb, 6, 1, 0, 0);
        }
        if (open)
            vkCmdEndRendering(g.cb);
        vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g.ts, 1);
        g.barrier(texImg.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        g.submitWait();
        uint64_t texels = 0;
        for (const TexDecode &d : decodes)
            texels += uint64_t(d.w) * uint64_t(d.h);
        std::printf("  cache de texturas: %zu consultas, %zu texturas decodificadas (%.2f M texels), decode %.3f ms, %zu sem a CLUT na chave\n",
                    cacheLookups, decodes.size(), texels * 1e-6, timestamps(), noClut.size());
    }
    // fs variant 0 / 1 timed reps times, then 2 (counters) once.
    std::vector<double> times[2];
    for (int rep = 0; rep < reps; ++rep)
        for (int v = 0; v < 3; ++v)
        {
            if (v == 2 && rep != reps - 1)
                continue;
            const bool last = rep == reps - 1 && v < 2;
            g.begin();
            vkCmdResetQueryPool(g.cb, g.ts, 0, 2);
            vkCmdResetQueryPool(g.cb, g.occ, 0, 1);
            if (v == 2)
                vkCmdFillBuffer(g.cb, cntB.b, 0, VK_WHOLE_SIZE, 0);
            g.barrier(color.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            g.barrier(depth.i, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            g.copyIn(initCb, color.i, VK_IMAGE_ASPECT_COLOR_BIT, W, H);
            g.copyIn(initDb, depth.i, VK_IMAGE_ASPECT_DEPTH_BIT, W, H);
            g.barrier(color.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            g.barrier(depth.i, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
            const VkBufferCopy whole{0, 0, vramBytes};
            vkCmdCopyBuffer(g.cb, vram0B.b, vramB.b, 1, &whole);
            bufferBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g.ts, 0);
            VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            ca.imageView = color.v;
            ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo da = ca;
            da.imageView = depth.v;
            da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
            ri.renderArea = {{0, 0}, {W, H}};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &ca;
            ri.pDepthAttachment = &da;
            vkCmdBeginQuery(g.cb, g.occ, 0, VK_QUERY_CONTROL_PRECISE_BIT);
            vkCmdBeginRendering(g.cb, &ri);
            vkCmdSetViewport(g.cb, 0, 1, &vp);
            int bound = -1;
            uint32_t boundSeg = ~0u;
            for (const HwRun &r : runs)
            {
                if (r.key != bound)
                {
                    vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, hwPipeline(g, P, r.key, v));
                    bound = r.key;
                }
                if (r.seg != boundSeg)
                {
                    // Pages of the segments since the bound one, copied into the VRAM outside the render pass.
                    const uint32_t c0 = boundSeg == ~0u ? 0u : segFirstCopy[boundSeg + 1], c1 = segFirstCopy[r.seg + 1];
                    static const bool noPatch = std::getenv("PS2X_HW_NOPATCH") != nullptr; // timing only: draws without the page copies (wrong texels)
                    if (boundSeg != ~0u && c1 > c0 && !noPatch)
                    {
                        vkCmdEndRendering(g.cb);
                        bufferBarrier(VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
                        vkCmdCopyBuffer(g.cb, patchB.b, vramB.b, c1 - c0, &patchCopies[c0]);
                        bufferBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                        vkCmdBeginRendering(g.cb, &ri);
                        vkCmdSetViewport(g.cb, 0, 1, &vp);
                        vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, hwPipeline(g, P, r.key, v));
                    }
                    const uint32_t offs[2] = {0u, uint32_t(clutBytes * r.seg)};
                    vkCmdBindDescriptorSets(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, P.layout, 0, 1, &set, 2, offs);
                    boundSeg = r.seg;
                }
                pc.first = r.first;
                vkCmdPushConstants(g.cb, P.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                vkCmdSetScissor(g.cb, 0, 1, &r.scissor);
                vkCmdDraw(g.cb, r.count * 6u, 1, 0, 0);
            }
            vkCmdEndRendering(g.cb);
            vkCmdEndQuery(g.cb, g.occ, 0);
            vkCmdWriteTimestamp(g.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g.ts, 1);
            if (last)
            {
                g.barrier(color.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                g.copyOut(color.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, rd, W, H);
            }
            g.submitWait();
            if (v < 2)
                times[v].push_back(timestamps());
            if (last)
            {
                res.color[v].assign(static_cast<uint32_t *>(rd.map), static_cast<uint32_t *>(rd.map) + size_t(W) * H);
                if (v == 0)
                    VKCHECK(vkGetQueryPoolResults(g.dev, g.occ, 0, 1, 8, &res.passed, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            }
            if (v == 2)
                std::memcpy(res.count, cntB.map, sizeof(res.count));
        }
    res.ms[0] = median(times[0]);
    res.ms[1] = median(times[1]);
    for (Buf *b : {&vramB, &vram0B, &patchB, &clutB, &stagB, &sprB, &triB, &entB, &cntB, &up, &initCb, &initDb, &rd})
        g.freeBuf(*b);
    return res;
}

// One frame of --hw: main target = the most covered among eligible draws; every draw of that target and its Z
// that hwKey takes is kept, the others reported by reason.
void hwFrame(Gpu &g, HwPipes &P, const Frame &fr, uint32_t S, int reps, const std::string &outDir)
{
    std::map<Target, uint64_t> byTarget;
    uint64_t covAll = 0;
    std::vector<uint64_t> cov(fr.batches.size());
    for (size_t i = 0; i < fr.batches.size(); ++i)
    {
        cov[i] = batchCoverage(fr.batches[i], S);
        covAll += cov[i];
        if (hwKey(fr.batches[i]) >= 0)
            byTarget[targetOf(fr.batches[i].state.context)] += cov[i];
    }
    if (byTarget.empty())
    {
        std::printf("frame %d: nenhum draw elegivel (%zu draws)\n", fr.index, fr.batches.size());
        return;
    }
    std::vector<std::pair<Target, uint64_t>> order(byTarget.begin(), byTarget.end());
    std::sort(order.begin(), order.end(), [](const auto &a, const auto &b) { return a.second > b.second; });
    // PS2X_HW_ALVOS=1: every target with eligible draws (the frame's whole hardware share), most covered first.
    const size_t nTargets = std::getenv("PS2X_HW_ALVOS") ? order.size() : 1u;
    for (size_t ti = 0; ti < nTargets; ++ti)
    {
        const Target tgt = order[ti].first;
        std::vector<char> keep(fr.batches.size(), 0);
        uint64_t covTarget = 0, covKept = 0, covWhy[kHwReasons] = {}, covOtherZ = 0;
        uint64_t covClass[5] = {}, covAsNoA = 0, covSpr = 0, covTme = 0, covAtst = 0;
        uint32_t w1 = 0, h1 = 0;
        size_t kept = 0;
        for (size_t i = 0; i < fr.batches.size(); ++i)
        {
            const GSPrimitiveBatch &b = fr.batches[i];
            const Target t = targetOf(b.state.context);
            if (t.fbp != tgt.fbp || t.fbw != tgt.fbw || t.fpsm != tgt.fpsm)
                continue;
            covTarget += cov[i];
            const int key = hwKey(b);
            if (key < 0)
            {
                covWhy[-key] += cov[i];
                continue;
            }
            if (t.zbp != tgt.zbp || t.zpsm != tgt.zpsm)
            {
                covOtherZ += cov[i];
                continue;
            }
            // PS2X_HW_ONLY=spr|tri|tri0|tri1|add|dual: one kind only (diagnostic; tri0/tri1: triangles without/with
            // blending, add/dual: blend key 2/1).
            static const std::string only = std::getenv("PS2X_HW_ONLY") ? std::getenv("PS2X_HW_ONLY") : "";
            if (!only.empty() && !(only == "spr"    ? isSprite(b)
                                   : only == "tri"  ? !isSprite(b)
                                   : only == "tri0" ? !isSprite(b) && (key & 3) == 0
                                   : only == "tri1" ? !isSprite(b) && (key & 3) != 0
                                   : only == "add"  ? (key & 3) == 2
                                                    : (key & 3) == 1))
                continue;
            keep[i] = 1;
            ++kept;
            covKept += cov[i];
            { // PS2X_HW_CLASSES: kept samples by blend class (none, add, dual C=FIX 128, dual C=FIX, dual C=As)
                const uint32_t al = uint32_t(b.state.context.alpha), cc = (al >> 4) & 3u, fix = uint32_t(al >> 32) & 0xFFu;
                const int bc = (key & 3) == 0 ? 0 : (key & 3) == 2 ? 1 : cc == 2u ? (fix == 128u ? 2 : 3) : 4;
                covClass[bc] += cov[i];
                if (bc == 4 && !((key >> 5) & 1))
                    covAsNoA += cov[i];
                if (isSprite(b))
                    covSpr += cov[i];
                if (b.state.prim.tme)
                    covTme += cov[i];
                if ((key >> 9) & 1)
                    covAtst += cov[i];
            }
            w1 = std::max<uint32_t>(w1, uint32_t(b.state.context.scissor.x1) + 1u);
            h1 = std::max<uint32_t>(h1, uint32_t(b.state.context.scissor.y1) + 1u);
        }
        w1 = std::min<uint32_t>(w1, tgt.fbw * 64u);
        h1 = std::min<uint32_t>(h1, 1024u);
        const uint32_t W = w1 * S, H = h1 * S;
        GSCpuBackend view;
        std::vector<uint8_t> vram = fr.vram;
        view.Initialize(vram.data(), uint32_t(vram.size()));
        std::vector<uint32_t> initC(size_t(W) * H), initZ(size_t(W) * H);
        for (uint32_t y = 0; y < h1; ++y)
            for (uint32_t x = 0; x < w1; ++x)
            {
                const uint32_t c = view.ReadVram(tgt.fpsm, tgt.fbp << 5, tgt.fbw, x, y);
                const uint32_t z = view.ReadVram(tgt.zpsm, tgt.zbp << 5, tgt.fbw, x, y);
                for (uint32_t j = 0; j < S; ++j)
                    for (uint32_t i = 0; i < S; ++i)
                    {
                        initC[size_t(y * S + j) * W + x * S + i] = c;
                        initZ[size_t(y * S + j) * W + x * S + i] = z;
                    }
            }
        HwReplay rp;
        if (!hwbenchReplay(fr.vram, fr.clutState, fr.events, fr.batches, keep, S, tgt.fpsm, tgt.fbp << 5, tgt.fbw, w1, h1, rp))
        {
            std::printf("frame %d: referencia falhou\n", fr.index);
            continue;
        }
        const HwResult r = runHw(g, P, fr, rp, S, w1, h1, reps, initC, initZ);
        const double all = double(std::max<uint64_t>(covAll, 1));
        std::printf("frame %d: alvo fbp %x fbw %u psm %x zbp %x zpsm %x %ux%u | draws %zu de %zu, registros %zu spr + %zu tri, runs %zu, "
                    "segmentos %zu (paginas copiadas %zu)%s | subamostras M: quadro %.1f, alvo %.1f, banco %.1f, gravadas %.1f | fora:",
                    fr.index, tgt.fbp, tgt.fbw, tgt.fpsm, tgt.zbp, tgt.zpsm, W, H, kept, fr.batches.size(), r.sprites, r.tris,
                    r.runs, rp.vram.size(), r.patchPages, fr.clutState.empty() ? " (captura sem CLUT)" : "", covAll * 1e-6,
                    covTarget * 1e-6, covKept * 1e-6, r.passed * 1e-6);
        for (int k = 1; k < kHwReasons; ++k)
            if (covWhy[k])
                std::printf(" %s %.2f%%", kHwReasonName[k], 100.0 * covWhy[k] / all);
        if (covOtherZ)
            std::printf(" outro-Z %.2f%%", 100.0 * covOtherZ / all);
        std::printf(" | Z do raster %.3f ms, Z exato %.3f ms | CLUT do modelo CPU diferente em %u segmentos\n", r.ms[0], r.ms[1],
                    rp.clutMismatch);
        if (std::getenv("PS2X_HW_CLASSES"))
        {
            const double k = 100.0 / double(std::max<uint64_t>(covKept, 1));
            std::printf("  classes: sem mistura %.1f%%, aditiva %.1f%%, dupla C=FIX 128 %.1f%%, dupla C=FIX %.1f%%, dupla C=As %.1f%% "
                        "(com alfa mascarado %.1f%%) | sprite %.1f%%, textura %.1f%%, alpha test %.1f%%\n",
                        covClass[0] * k, covClass[1] * k, covClass[2] * k, covClass[3] * k, covClass[4] * k, covAsNoA * k,
                        covSpr * k, covTme * k, covAtst * k);
        }
        std::printf("  contadores: amostras %.1f M, mistura com Cs-0,496/A' < 0: %u, A' > 1: %u, alpha test descartou %u\n",
                    r.count[0] * 1e-6, r.count[1], r.count[2], r.count[3]);
        if (r.color[0].empty())
            continue;
        std::printf("  %s\n  %s\n", fmtDiff("Z do raster x ref", compare(rp.refC, r.color[0], initC)).c_str(),
                    fmtDiff("Z exato x ref", compare(rp.refC, r.color[1], initC)).c_str());
        std::printf("  cobertura: %s\n", covWhere(rp.refC, r.color[0], initC, W, S).c_str());
        // PS2X_HW_DIAG=n: the first n samples off by more than 8 levels and the sprite records over their 1x pixel.
        if (const char *diag = std::getenv("PS2X_HW_DIAG"))
        {
            int left = std::atoi(diag);
            const int minD = std::getenv("PS2X_HW_DIAG_MIN") ? std::atoi(std::getenv("PS2X_HW_DIAG_MIN")) : 9; // smallest |delta| shown
            auto far8 = [minD](uint32_t a, uint32_t b) {
                for (int k = 0; k < 3; ++k)
                    if (std::abs(int((a >> (k * 8)) & 255u) - int((b >> (k * 8)) & 255u)) >= minD)
                        return true;
                return false;
            };
            const size_t step = std::getenv("PS2X_HW_DIAG_STEP") ? size_t(std::atoi(std::getenv("PS2X_HW_DIAG_STEP"))) : 997;
            for (size_t i = 0; i < rp.refC.size() && left > 0; i += step) // sparse scan by default: spread over the image
            {
                if (!far8(rp.refC[i], r.color[0][i]))
                    continue;
                --left;
                const int X = int(i % W), Y = int(i / W), px = X / int(S), py = Y / int(S);
                std::printf("  diag (%d,%d) 1x (%d,%d): ref %08x hw %08x inicial %08x\n", X, Y, px, py, rp.refC[i], r.color[0][i], initC[i]);
                size_t rec = 0;
                for (size_t p = 0; p < rp.records.size(); p += 1 + (rp.records[p] ? 256 : 112), ++rec)
                {
                    if (rp.records[p])
                        continue;
                    uint32_t d[28];
                    std::memcpy(d, &rp.records[p + 1], sizeof(d));
                    const int x0 = int(d[0]), y0 = int(d[1]), w = int(d[2]), h = int(d[3]);
                    if (px < x0 || px >= x0 + w || py < y0 || py >= y0 + h)
                        continue;
                    std::printf("    spr %zu seg %u lote %u: (%d,%d) %dx%d frameInfo %08x texMeta %08x tbp0 %x dim %08x alpha %08x test %08x rgba %08x "
                                "uBase %d uStep %d v0 %g v1 %g staging %08x z %u depthInfo %08x fbmsk %08x\n",
                                rec, rp.recSeg[rec], rp.recBatch[rec], x0, y0, w, h, d[14], d[21], d[20], d[22], d[18], d[17], d[12],
                                int(d[6]), int(d[7]), *reinterpret_cast<float *>(&d[8]), *reinterpret_cast<float *>(&d[9]), d[26], d[11], d[16], d[15]);
                    if ((d[14] >> 26) & 1u) // TME: the texel at the sample's (u, v) in the segment's VRAM and in the reference's frame start
                    {
                        const int u = (int(d[6]) + (px - x0) * int(d[7])) >> 16;
                        const float v0 = *reinterpret_cast<float *>(&d[8]), v1 = *reinterpret_cast<float *>(&d[9]);
                        const int v = int(v0 + (float(py - y0) + 0.5f) * (v1 - v0) / float(h));
                        auto segBox = std::make_unique<GSCpuBackend>(), startBox = std::make_unique<GSCpuBackend>(); // 260 KB each
                        GSCpuBackend &segView = *segBox, &startView = *startBox;
                        std::vector<uint8_t> sv = rp.vram[rp.recSeg[rec]], fv = fr.vram;
                        segView.Initialize(sv.data(), uint32_t(sv.size()));
                        startView.Initialize(fv.data(), uint32_t(fv.size()));
                        const uint32_t tpsm = (d[21] >> 6) & 63u, tbw = d[21] & 63u;
                        std::printf("      texel (%d,%d): segmento %08x, inicio do quadro %08x\n", u, v,
                                    segView.ReadVram(tpsm, d[20], tbw, uint32_t(u), uint32_t(v)),
                                    startView.ReadVram(tpsm, d[20], tbw, uint32_t(u), uint32_t(v)));
                    }
                }
            }
        }
        if (ti == 0)
            writeImages(outDir, fr.index, w1, h1, S, rp.refC, r.color[0], r.color[1], "hw-zraster", "hw-zexato", "hw-zraster-diff",
                        "hw-zexato-diff");
        std::fflush(stdout);
    }
}

// ---------------------------------------------------------------- --rop: the GPU's blend arithmetic (ficha gs-hibrido-b
// step 1). One layer of Cs * A' + Cd * (1 - A') (dual source, UNORM8) over every Cs, Cd and C = 0..255 (A' = C / 128),
// compared with the exact value: per fraction k/128 of the exact value, the share of samples the ROP rounded up.
// PS2X_HW_DEFINE="GS_ROP_BIAS b" moves Cs down by b / A' levels, as gs_hw.frag does.
void ropSweep(Gpu &g)
{
    VkPhysicalDeviceProperties pp;
    vkGetPhysicalDeviceProperties(g.pd, &pp);
    std::printf("GPU %s, driver 0x%x\n", pp.deviceName, pp.driverVersion);
    const char *vs = "#version 450\n"
                     "void main() { vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);"
                     " gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }\n";
    std::string fs = "#version 450\n";
    if (const char *extra = std::getenv("PS2X_HW_DEFINE"))
        fs += std::string("#define ") + extra + "\n";
    fs += "#ifndef GS_ROP_BIAS\n#define GS_ROP_BIAS 0.0\n#endif\n"
          "layout(location = 0, index = 0) out vec4 o0;\n"
          "layout(location = 0, index = 1) out vec4 o1;\n"
          "void main() { ivec2 X = ivec2(gl_FragCoord.xy); int cs = X.x & 255; int c = (X.x >> 8) + 16 * (X.y >> 8);"
          " float a = float(c) / 128.0; float v = float(cs); if (a > 0.0) v -= GS_ROP_BIAS / a;"
          " o0 = vec4(vec3(v / 255.0), 0.0); o1 = vec4(a); }\n";
    HwPipes P = makeHwPipes(g);
    P.vs = g.module(compileGlsl(vs, 0, "rop.vert"));
    P.fs[0] = g.module(compileGlsl(fs.c_str(), 1, "rop.frag"));
    const int key = 1 | 0xF << 2 | 1 << 6; // dual blend, RGBA, ZTST ALWAYS, no Z write
    const VkPipeline pipe = hwPipeline(g, P, key, 0);
    const uint32_t N = 4096;
    Img color = g.image(N, N, VK_FORMAT_R8G8B8A8_UNORM,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT);
    Img depth = g.image(N, N, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    Buf in = g.buffer(VkDeviceSize(N) * N * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    Buf out = g.buffer(VkDeviceSize(N) * N * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);
    uint32_t *cd = static_cast<uint32_t *>(in.map);
    for (uint32_t y = 0; y < N; ++y)
        for (uint32_t x = 0; x < N; ++x)
            cd[size_t(y) * N + x] = (y & 255u) * 0x010101u; // Cd = y & 255 in RGB
    g.begin();
    g.barrier(color.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    g.copyIn(in, color.i, VK_IMAGE_ASPECT_COLOR_BIT, N, N);
    g.barrier(color.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    g.barrier(depth.i, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView = color.v;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingAttachmentInfo da = ca;
    da.imageView = depth.v;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {N, N}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    vkCmdBeginRendering(g.cb, &ri);
    const VkViewport vp{0, 0, float(N), float(N), 0, 1};
    const VkRect2D sc{{0, 0}, {N, N}};
    vkCmdSetViewport(g.cb, 0, 1, &vp);
    vkCmdSetScissor(g.cb, 0, 1, &sc);
    vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdDraw(g.cb, 3, 1, 0, 0);
    vkCmdEndRendering(g.cb);
    g.barrier(color.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    g.copyOut(color.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, out, N, N);
    g.submitWait();
    const uint32_t *r = static_cast<const uint32_t *>(out.map);
    // up[k] / tot[k]: rounded up at exact fraction k/128; ps2ok: equal to the PS2's (Cs - Cd) * C >> 7 + Cd.
    uint64_t up[128] = {}, tot[128] = {}, other = 0, ps2ok = 0, all = 0, ps2okC[129] = {}, totC[129] = {}, model = 0;
    for (uint32_t y = 0; y < N; ++y)
        for (uint32_t x = 0; x < N; ++x)
        {
            const int cs = int(x & 255u), dst = int(y & 255u), c = int(x >> 8) + 16 * int(y >> 8);
            if (c > 128)
                continue;
            const int got = int(r[size_t(y) * N + x] & 255u);
            const int num = cs * c + dst * (128 - c); // exact value * 128
            const int lo = num >> 7, k = num & 127;
            ++tot[k];
            if (got == lo + 1)
                ++up[k];
            else if (got != lo)
                ++other;
            const int ps2 = std::clamp((((cs - dst) * c) >> 7) + dst, 0, 255);
            ps2ok += got == ps2, ++all;
            // model: the factor quantized to 8 bits (F = round(A' * 255) / 255), then round to nearest
            const double fq = std::nearbyint(c * 255.0 / 128.0);
            model += got == int(std::floor((cs * fq + dst * (255.0 - fq)) / 255.0 + 0.5));
            ps2okC[c] += got == ps2, ++totC[c];
        }
    std::printf("PS2 exato: %.3f%% de %llu | fora de floor/ceil: %llu | modelo fator de 8 bits: %.3f%%\n", 100.0 * ps2ok / all,
                (unsigned long long)all, (unsigned long long)other, 100.0 * model / all);
    std::printf("arredondou para cima, por fracao k/128 do valor exato:\n");
    for (int k = 0; k < 128; ++k)
        std::printf("%3d:%5.1f%s", k, tot[k] ? 100.0 * up[k] / tot[k] : -1.0, k % 8 == 7 ? "\n" : " ");
    std::printf("PS2 exato por C (so os < 100%%):");
    for (int c = 0; c <= 128; ++c)
        if (ps2okC[c] != totC[c])
            std::printf(" %d:%.1f", c, 100.0 * ps2okC[c] / totC[c]);
    std::printf("\n");
}

} // namespace

bool hwbenchMode(const std::vector<uint8_t> &vram1x, const std::vector<uint8_t> &clutState,
                 const std::vector<HwEvent> &events, const std::vector<GSPrimitiveBatch> &batches, uint32_t S,
                 GSScaleMode mode, uint32_t psm, uint32_t base, uint32_t bw, uint32_t w, uint32_t h,
                 std::vector<uint32_t> &out);

// Pages [first, last] a buffer of bw*64 px per row and h rows covers from page `first` (page sizes per PSM).
static std::pair<uint32_t, uint32_t> pageRange(uint32_t first, uint32_t bw, uint32_t psm, uint32_t h)
{
    const bool p16 = psm == 0x02u || psm == 0x0Au || psm == 0x32u || psm == 0x3Au;
    const uint32_t pw = psm == 0x13u || psm == 0x14u ? 128u : 64u, ph = psm == 0x14u ? 128u : (p16 || psm == 0x13u) ? 64u : 32u;
    const uint32_t across = std::max<uint32_t>(1u, (std::max<uint32_t>(bw, 1u) * 64u + pw - 1u) / pw);
    return {first, first + std::max<uint32_t>(1u, (h + ph - 1u) / ph) * across - 1u};
}

// Régua 8x (estudo 18, seção 11): the class of the last draw on each subsample, from a mode B replay of the frame
// with every draw flat in its class color (r = g = b = class * 64 + 32): 1 color only, 2 texture, 3 texture whose
// pages an earlier draw of the frame wrote (framebuffer texture). Texture, fog, blend, alpha test, DATE and masks
// are off (a cutout's hole counts as the cutout's class); the target starts at 0 (class 0: not drawn, or uploaded).
static bool classMap(const Frame &fr, uint32_t S, const Target &tgt, uint32_t w1, uint32_t h1, std::vector<uint8_t> &cls)
{
    std::vector<GSPrimitiveBatch> bs = fr.batches;
    std::vector<std::pair<uint32_t, uint32_t>> drawn; // pages written by the draws so far
    for (GSPrimitiveBatch &bt : bs)
    {
        GSContext &cx = bt.state.context;
        int k = 1;
        if (bt.state.prim.tme)
        {
            const auto t = pageRange(cx.tex0.tbp0 >> 5, cx.tex0.tbw, cx.tex0.psm, 1u << std::min<uint32_t>(cx.tex0.th, 10u));
            k = 2;
            for (const auto &r : drawn)
                if (t.first <= r.second && r.first <= t.second)
                {
                    k = 3;
                    break;
                }
        }
        drawn.push_back(pageRange(cx.frame.fbp, cx.frame.fbw, cx.frame.psm, uint32_t(cx.scissor.y1) + 1u));
        for (GSVertex &v : bt.vertices)
        {
            v.r = v.g = v.b = uint8_t(k * 64 + 32);
            v.a = 0x80;
        }
        bt.state.prim.tme = bt.state.prim.fge = bt.state.prim.abe = false;
        cx.test &= ~(1ull | (1ull << 14)); // ATE, DATE
        cx.frame.fbmsk = 0;
        cx.fba = 0;
        bt.state.pabe = false;
        bt.state.dthe = 0;
        bt.state.colclamp |= 1u;
    }
    std::vector<uint8_t> vram = fr.vram;
    const auto t = pageRange(tgt.fbp, tgt.fbw, tgt.fpsm, h1);
    if (t.first < 512u)
        std::memset(vram.data() + size_t(t.first) * 8192u, 0, (std::min<size_t>(t.second + 1u, 512u) - t.first) * 8192u);
    std::vector<uint32_t> m;
    if (!hwbenchMode(vram, fr.clutState, fr.events, bs, S, GSScaleMode::Sample, tgt.fpsm, tgt.fbp << 5, tgt.fbw, w1, h1, m))
        return false;
    cls.resize(m.size());
    for (size_t i = 0; i < m.size(); ++i)
    {
        const uint32_t r = m[i] & 255u, g = (m[i] >> 8) & 255u, b = (m[i] >> 16) & 255u;
        cls[i] = r == g && g == b && (r & 63u) >= 32u && (r & 63u) < 40u ? uint8_t(r >> 6) : 0u; // 16-bit keeps r>>3
    }
    return true;
}

// --modos: the frame's most drawn target in mode B and C, compared per subsample (rule (c): identical, within 4
// levels per channel); both images and their difference go to <out>/modos-<frame>-{b,c,dif}.png (and 8x crops).
// The "regua" line is the 8x ruler per class (classMap): the max step of color (class 0 and 1), texture and
// framebuffer texture, and the SxS blocks (one 1x pixel) where more than 25% of the S*S samples are color/fbtex ones over 4.
void modesFrame(const Frame &fr, uint32_t S, const std::string &outDir)
{
    std::map<Target, uint64_t> byTarget;
    for (const GSPrimitiveBatch &b : fr.batches)
        byTarget[targetOf(b.state.context)] += batchCoverage(b, S);
    if (byTarget.empty())
        return;
    const Target tgt = std::max_element(byTarget.begin(), byTarget.end(), [](const auto &a, const auto &b) {
                           return a.second < b.second;
                       })->first;
    uint32_t w1 = 0, h1 = 0;
    for (const GSPrimitiveBatch &b : fr.batches)
        if (targetOf(b.state.context).fbp == tgt.fbp)
        {
            w1 = std::max<uint32_t>(w1, uint32_t(b.state.context.scissor.x1) + 1u);
            h1 = std::max<uint32_t>(h1, uint32_t(b.state.context.scissor.y1) + 1u);
        }
    w1 = std::min<uint32_t>(w1, tgt.fbw * 64u);
    h1 = std::min<uint32_t>(h1, 512u);
    std::vector<uint32_t> b, c;
    if (!hwbenchMode(fr.vram, fr.clutState, fr.events, fr.batches, S, GSScaleMode::Sample, tgt.fpsm, tgt.fbp << 5,
                     tgt.fbw, w1, h1, b) ||
        !hwbenchMode(fr.vram, fr.clutState, fr.events, fr.batches, S, GSScaleMode::Hardware, tgt.fpsm, tgt.fbp << 5,
                     tgt.fbw, w1, h1, c) ||
        b.size() != c.size())
    {
        std::printf("frame %d: modos falhou\n", fr.index);
        return;
    }
    uint64_t same = 0, near4 = 0, far16 = 0;
    int worst = 0;
    std::vector<uint32_t> dif(b.size());
    const int channels = tgt.fpsm == 0u ? 4 : 3; // PSMCT32 keeps alpha, which later blends and alpha tests read
    for (size_t i = 0; i < b.size(); ++i)
    {
        int m = 0;
        for (int k = 0; k < channels; ++k)
            m = std::max(m, std::abs(int((b[i] >> (8 * k)) & 255u) - int((c[i] >> (8 * k)) & 255u)));
        same += m == 0;
        near4 += m <= 4;
        far16 += m > 16;
        worst = std::max(worst, m);
        dif[i] = m > 16 ? 0xFFFFFFu : m > 4 ? 0x0000FFu : m > 0 ? 0x003000u : 0u;
    }
    // Ficha gpu-modo-c passos 1-2: the classes those steps move to the raster, as a share of the frame coverage.
    uint64_t covAll = 0, covNever[4] = {}, covFbmsk = 0;
    for (const GSPrimitiveBatch &bt : fr.batches)
    {
        const uint64_t cv = batchCoverage(bt, S), t = bt.state.context.test;
        const uint32_t m = bt.state.context.frame.fbmsk;
        covAll += cv;
        if ((t & 1u) && ((t >> 1) & 7u) == 0u)
            covNever[(t >> 12) & 3u] += cv;
        for (int k = 0; k < 4; ++k)
            if (((m >> (8 * k)) & 255u) != 0u && ((m >> (8 * k)) & 255u) != 255u)
            {
                covFbmsk += cv;
                break;
            }
    }
    const double ca = double(std::max<uint64_t>(covAll, 1));
    std::printf("frame %d: NEVER keep/fb/zb/rgb %.2f/%.2f/%.2f/%.2f%%, fbmsk parcial %.2f%%\n", fr.index, 100.0 * covNever[0] / ca,
                100.0 * covNever[1] / ca, 100.0 * covNever[2] / ca, 100.0 * covNever[3] / ca, 100.0 * covFbmsk / ca);
    const double n = double(std::max<size_t>(b.size(), 1));
    std::printf("frame %d: alvo fbp %x fbw %u psm %x %ux%u | B x C: iguais %.2f%%, <=4 %.2f%%, >16 %.3f%%, max %d\n",
                fr.index, tgt.fbp, tgt.fbw, tgt.fpsm, w1 * S, h1 * S, 100.0 * same / n, 100.0 * near4 / n,
                100.0 * far16 / n, worst);
    std::vector<uint8_t> cls;
    if (!classMap(fr, S, tgt, w1, h1, cls) || cls.size() != b.size())
        std::printf("frame %d: regua falhou (mapa de classes)\n", fr.index);
    else
    {
        int top[4] = {};
        uint64_t perClass[4] = {}, blocks = 0, corOver = 0;
        size_t corWorst = 0; // the color-class sample with the largest step (where to point PS2X_HW_CROP)
        const uint32_t W = w1 * S;
        std::vector<uint32_t> over(size_t(w1) * h1);
        for (size_t i = 0; i < b.size(); ++i)
        {
            int m = 0;
            for (int k = 0; k < channels; ++k)
                m = std::max(m, std::abs(int((b[i] >> (8 * k)) & 255u) - int((c[i] >> (8 * k)) & 255u)));
            top[cls[i]] = std::max(top[cls[i]], m);
            ++perClass[cls[i]];
            if (cls[i] != 2u && m > 4)
                ++over[(i / W / S) * w1 + (i % W) / S];
            if (cls[i] <= 1u && m > 4 && ++corOver && m >= top[cls[i]])
                corWorst = i;
        }
        for (uint32_t v : over)
            blocks += v * 4u > S * S;
        std::printf("frame %d: regua cor %d tex %d fbtex %d | blocos %llu | iguais %.2f%% | amostras cor/tex/fbtex/nada "
                    "%.1f/%.1f/%.1f/%.1f%%\n",
                    fr.index, std::max(top[0], top[1]), top[2], top[3], (unsigned long long)blocks, 100.0 * same / n,
                    100.0 * perClass[1] / n, 100.0 * perClass[2] / n, 100.0 * perClass[3] / n, 100.0 * perClass[0] / n);
        if (corOver)
            std::printf("frame %d: regua cor > 4 em %llu amostras, a pior no px 1x (%u,%u): B %08x C %08x\n", fr.index,
                        (unsigned long long)corOver, uint32_t(corWorst % W) / S, uint32_t(corWorst / W) / S, b[corWorst], c[corWorst]);
    }
    // PNGs at full resolution: the 1x crop around PS2X_HW_CROP's center for this frame, else the top left 160x112.
    int cx = 0, cy = 0;
    cropCenter(fr.index, cx, cy);
    const uint32_t cw = std::min<uint32_t>(160u, w1), ch = std::min<uint32_t>(112u, h1);
    const uint32_t x0 = uint32_t(std::clamp<int>(cx - int(cw / 2), 0, int(w1 - cw))) * S;
    const uint32_t y0 = uint32_t(std::clamp<int>(cy - int(ch / 2), 0, int(h1 - ch))) * S;
    auto crop = [&](const std::vector<uint32_t> &img) {
        std::vector<uint8_t> rgb(size_t(cw * S) * ch * S * 3);
        for (uint32_t y = 0; y < ch * S; ++y)
            for (uint32_t x = 0; x < cw * S; ++x)
                for (int k = 0; k < 3; ++k)
                    rgb[(size_t(y) * cw * S + x) * 3 + k] = uint8_t(img[size_t(y0 + y) * w1 * S + x0 + x] >> (8 * k));
        return rgb;
    };
    auto whole = [&](const std::vector<uint32_t> &img) { // subsample 0 of every pixel
        std::vector<uint8_t> rgb(size_t(w1) * h1 * 3);
        for (uint32_t y = 0; y < h1; ++y)
            for (uint32_t x = 0; x < w1; ++x)
                for (int k = 0; k < 3; ++k)
                    rgb[(size_t(y) * w1 + x) * 3 + k] = uint8_t(img[size_t(y * S) * w1 * S + x * S] >> (8 * k));
        return rgb;
    };
    const std::string base = outDir + "/modos-" + std::to_string(fr.index);
    writePng(base + "-b.png", w1, h1, whole(b));
    writePng(base + "-c.png", w1, h1, whole(c));
    writePng(base + "-dif.png", w1, h1, whole(dif));
    writePng(base + "-b-crop.png", cw * S, ch * S, crop(b));
    writePng(base + "-c-crop.png", cw * S, ch * S, crop(c));
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: ps2x_hwbench <capture> <out dir> [--scale 8] [--reps 30] [--frames a,b] [--every N] [--todos 1]\n");
        return 1;
    }
    if (std::string(argv[1]) == "--rop")
    {
        Gpu g = initGpu();
        ropSweep(g);
        return 0;
    }
    Opts o;
    for (int i = 3; i + 1 < argc; i += 2)
    {
        const std::string k = argv[i];
        if (k == "--scale")
            o.scale = uint32_t(std::atoi(argv[i + 1]));
        else if (k == "--reps")
            o.reps = std::atoi(argv[i + 1]);
        else if (k == "--hw")
            o.hw = std::atoi(argv[i + 1]) != 0;
        else if (k == "--modos")
            o.modos = std::atoi(argv[i + 1]) != 0;
        else if (k == "--todos")
            g_todos = std::atoi(argv[i + 1]) != 0;
        else if (k == "--every")
            o.every = std::max(1, std::atoi(argv[i + 1]));
        else if (k == "--frames")
        {
            std::string s = argv[i + 1];
            for (size_t p = 0; p < s.size();)
            {
                const size_t q = s.find(',', p);
                o.frames.push_back(std::atoi(s.substr(p, q - p).c_str()));
                p = q == std::string::npos ? s.size() : q + 1;
            }
        }
    }
    const uint32_t S = o.scale;
    FILE *f = std::fopen(argv[1], "rb");
    if (!f)
        return 1;
    const std::string outDir = argv[2];
    Gpu g = initGpu();
    Pipes P = makePipes(g);
    HwPipes HP;
    if (o.hw)
        HP = makeHwPipes(g);
    Frame fr;
    for (int index = 0; readFrame(f, index, fr); ++index)
    {
        const bool wanted = o.frames.empty() ? (index % o.every) == 0
                                             : std::find(o.frames.begin(), o.frames.end(), index) != o.frames.end();
        if (!wanted || fr.vram.size() != 4u * 1024u * 1024u)
            continue;
        if (o.modos)
        {
            modesFrame(fr, S, outDir);
            continue;
        }
        if (o.hw)
        {
            hwFrame(g, HP, fr, S, o.reps, outDir);
            continue;
        }
        const Kept k = selectDraws(fr, S);
        if (k.batches.empty() || k.w1 == 0 || k.h1 == 0)
        {
            std::printf("frame %d: nenhum draw elegivel (%zu draws)\n", index, fr.batches.size());
            continue;
        }
        const uint32_t W = k.w1 * S, H = k.h1 * S;
        // Initial images: the 1x target and Z replicated to S x S.
        GSCpuBackend view;
        std::vector<uint8_t> vram = fr.vram;
        view.Initialize(vram.data(), uint32_t(vram.size()));
        std::vector<uint32_t> initC(size_t(W) * H), initZ(size_t(W) * H);
        for (uint32_t y = 0; y < k.h1; ++y)
            for (uint32_t x = 0; x < k.w1; ++x)
            {
                const uint32_t c = view.ReadVram(k.tgt.fpsm, k.tgt.fbp << 5, k.tgt.fbw, x, y);
                const uint32_t z = view.ReadVram(k.tgt.zpsm, k.tgt.zbp << 5, k.tgt.fbw, x, y);
                for (uint32_t j = 0; j < S; ++j)
                    for (uint32_t i = 0; i < S; ++i)
                    {
                        initC[size_t(y * S + j) * W + x * S + i] = c;
                        initZ[size_t(y * S + j) * W + x * S + i] = z;
                    }
            }
        const Result r = runVariants(g, P, k, S, o.reps, initC, initZ);
        std::printf("frame %d: alvo fbp %x fbw %u psm %x zbp %x zpsm %x %ux%u | draws %zu de %zu | subamostras cobertas: alvo %.1f%% "
                    "do quadro, banco %.1f%% (%.1f M) | (a) ROP %.3f ms, gravadas %.1f M | (b) interlock %.3f ms | (c) ROP cor do shader %.3f ms\n",
                    index, k.tgt.fbp, k.tgt.fbw, k.tgt.fpsm, k.tgt.zbp, k.tgt.zpsm, W, H, k.batches.size(), fr.batches.size(),
                    100.0 * double(k.covTarget) / double(std::max<uint64_t>(k.covAll, 1)),
                    100.0 * double(k.covKept) / double(std::max<uint64_t>(k.covAll, 1)), double(k.covKept) * 1e-6, r.msA,
                    double(r.passedA) * 1e-6, r.msB, r.msC);
        std::fflush(stdout);
        if (g_todos)
            continue;
        // Color: today's mode B on the same draws from the same eDRAM.
        std::vector<uint32_t> refC;
        if (!hwbenchReference(fr.vram, k.batches, S, k.tgt.fpsm, k.tgt.fbp << 5, k.tgt.fbw, k.w1, k.h1, refC))
        {
            std::printf("frame %d: referencia falhou\n", index);
            continue;
        }
        const Diff da = compare(refC, r.colorA, initC), db = compare(refC, r.colorB, initC), dc = compare(refC, r.colorC, initC);
        std::printf("  %s\n  %s\n  %s\n", fmtDiff("(a) ROP x ref", da).c_str(), fmtDiff("(b) interlock x ref", db).c_str(),
                    fmtDiff("(c) ROP cor do shader x ref", dc).c_str());
        writeImages(outDir, index, k.w1, k.h1, S, refC, r.colorA, r.colorC);
        // Coverage alone: the same draws opaque and flat, each with its own color (draw number), so a sample differs
        // only when another draw (or none) won it.
        Kept km = k;
        for (size_t d = 0; d < km.batches.size(); ++d)
        {
            GSPrimitiveBatch &b = km.batches[d];
            b.state.prim.abe = false;
            b.state.prim.iip = false;
            const uint32_t id = uint32_t(d + 1);
            for (GSVertex &v : b.vertices)
            {
                v.r = uint8_t(id);
                v.g = uint8_t(id >> 8);
                v.b = uint8_t(id >> 16);
                v.a = 0x80;
            }
        }
        std::vector<uint32_t> refM;
        if (!hwbenchReference(fr.vram, km.batches, S, k.tgt.fpsm, k.tgt.fbp << 5, k.tgt.fbw, k.w1, k.h1, refM))
            continue;
        const Result m = runVariants(g, P, km, S, 1, initC, initZ);
        uint64_t missA = 0, missB = 0, missC = 0;
        for (size_t q = 0; q < refM.size(); ++q)
        {
            missA += ((refM[q] ^ m.colorA[q]) & 0x00FFFFFFu) != 0u;
            missB += ((refM[q] ^ m.colorB[q]) & 0x00FFFFFFu) != 0u;
            missC += ((refM[q] ^ m.colorC[q]) & 0x00FFFFFFu) != 0u;
        }
        std::printf("  cobertura (opaco, cor por draw): (a) %llu, (b) %llu, (c) %llu subamostras diferentes de %zu\n",
                    (unsigned long long)missA, (unsigned long long)missB, (unsigned long long)missC, refM.size());
        std::fflush(stdout);
    }
    return 0;
}
