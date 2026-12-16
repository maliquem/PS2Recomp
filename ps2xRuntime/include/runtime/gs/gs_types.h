#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

enum GSPrimType : uint8_t
{
    GS_PRIM_POINT = 0,
    GS_PRIM_LINE = 1,
    GS_PRIM_LINESTRIP = 2,
    GS_PRIM_TRIANGLE = 3,
    GS_PRIM_TRISTRIP = 4,
    GS_PRIM_TRIFAN = 5,
    GS_PRIM_SPRITE = 6,
};

enum GSPsm : uint8_t
{
    GS_PSM_CT32 = 0,
    GS_PSM_CT24 = 1,
    GS_PSM_CT16 = 2,
    GS_PSM_CT16S = 10,
    GS_PSM_T8 = 19,
    GS_PSM_T4 = 20,
    GS_PSM_T8H = 27,
    GS_PSM_T4HL = 36,
    GS_PSM_T4HH = 44,
    GS_PSM_Z32 = 48,
    GS_PSM_Z24 = 49,
    GS_PSM_Z16 = 50,
    GS_PSM_Z16S = 58,
};

enum GSGifFormat : uint8_t
{
    GIF_FMT_PACKED = 0,
    GIF_FMT_REGLIST = 1,
    GIF_FMT_IMAGE = 2,
    GIF_FMT_DISABLED = 3,
};

enum GSRegId : uint8_t
{
    GS_REG_PRIM = 0x00,
    GS_REG_RGBAQ = 0x01,
    GS_REG_ST = 0x02,
    GS_REG_UV = 0x03,
    GS_REG_XYZF2 = 0x04,
    GS_REG_XYZ2 = 0x05,
    GS_REG_TEX0_1 = 0x06,
    GS_REG_TEX0_2 = 0x07,
    GS_REG_CLAMP_1 = 0x08,
    GS_REG_CLAMP_2 = 0x09,
    GS_REG_FOG = 0x0A,
    GS_REG_XYZF3 = 0x0C,
    GS_REG_XYZ3 = 0x0D,
    GS_REG_AD = 0x0F,
    GS_REG_TEX1_1 = 0x14,
    GS_REG_TEX1_2 = 0x15,
    GS_REG_TEX2_1 = 0x16,
    GS_REG_TEX2_2 = 0x17,
    GS_REG_XYOFFSET_1 = 0x18,
    GS_REG_XYOFFSET_2 = 0x19,
    GS_REG_PRMODECONT = 0x1A,
    GS_REG_PRMODE = 0x1B,
    GS_REG_TEXCLUT = 0x1C,
    GS_REG_SCANMSK = 0x22,
    GS_REG_MIPTBP1_1 = 0x34,
    GS_REG_MIPTBP1_2 = 0x35,
    GS_REG_MIPTBP2_1 = 0x36,
    GS_REG_MIPTBP2_2 = 0x37,
    GS_REG_TEXA = 0x3B,
    GS_REG_FOGCOL = 0x3D,
    GS_REG_TEXFLUSH = 0x3F,
    GS_REG_SCISSOR_1 = 0x40,
    GS_REG_SCISSOR_2 = 0x41,
    GS_REG_ALPHA_1 = 0x42,
    GS_REG_ALPHA_2 = 0x43,
    GS_REG_DIMX = 0x44,
    GS_REG_DTHE = 0x45,
    GS_REG_COLCLAMP = 0x46,
    GS_REG_TEST_1 = 0x47,
    GS_REG_TEST_2 = 0x48,
    GS_REG_PABE = 0x49,
    GS_REG_FBA_1 = 0x4A,
    GS_REG_FBA_2 = 0x4B,
    GS_REG_FRAME_1 = 0x4C,
    GS_REG_FRAME_2 = 0x4D,
    GS_REG_ZBUF_1 = 0x4E,
    GS_REG_ZBUF_2 = 0x4F,
    GS_REG_BITBLTBUF = 0x50,
    GS_REG_TRXPOS = 0x51,
    GS_REG_TRXREG = 0x52,
    GS_REG_TRXDIR = 0x53,
    GS_REG_HWREG = 0x54,
    GS_REG_SIGNAL = 0x60,
    GS_REG_FINISH = 0x61,
    GS_REG_LABEL = 0x62,
};

struct GSVertex
{
    float x = 0.0f;
    float y = 0.0f;
    double z = 0.0;
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t a = 0;
    float q = 1.0f;
    float s = 0.0f;
    float t = 0.0f;
    uint16_t u = 0;
    uint16_t v = 0;
    uint8_t fog = 0;
};

struct GSFrameReg
{
    uint32_t fbp = 0;
    uint32_t fbw = 0;
    uint8_t psm = 0;
    uint32_t fbmsk = 0;
};

struct GSZbufReg
{
    uint32_t zbp = 0;
    uint8_t psm = 0;
    bool zmask = false;
};

struct GSScissorReg
{
    uint16_t x0 = 0;
    uint16_t x1 = 0;
    uint16_t y0 = 0;
    uint16_t y1 = 0;
};

struct GSTex0Reg
{
    uint32_t tbp0 = 0;
    uint8_t tbw = 0;
    uint8_t psm = 0;
    uint8_t tw = 0;
    uint8_t th = 0;
    uint8_t tcc = 0;
    uint8_t tfx = 0;
    uint32_t cbp = 0;
    uint8_t cpsm = 0;
    uint8_t csm = 0;
    uint8_t csa = 0;
    uint8_t cld = 0;
};

struct GSXYOffsetReg
{
    uint16_t ofx = 0;
    uint16_t ofy = 0;
};

struct GSTexaReg
{
    uint8_t ta0 = 0;
    bool aem = false;
    uint8_t ta1 = 0;
};

struct GSTexClutReg
{
    uint8_t cbw = 0;
    uint8_t cou = 0;
    uint16_t cov = 0;
};

struct GSContext
{
    GSFrameReg frame;
    GSScissorReg scissor;
    GSTex0Reg tex0;
    GSXYOffsetReg xyoffset;
    GSZbufReg zbuf;
    uint64_t tex1 = 0;
    uint64_t miptbp1 = 0;
    uint64_t miptbp2 = 0;
    uint64_t clamp = 0;
    uint64_t alpha = 0;
    uint64_t test = 0;
    uint64_t fba = 0;
};

struct GSPrimReg
{
    GSPrimType type = GS_PRIM_POINT;
    bool iip = false;
    bool tme = false;
    bool fge = false;
    bool abe = false;
    bool aa1 = false;
    bool fst = false;
    bool ctxt = false;
    bool fix = false;
};

struct GSBitBltBuf
{
    uint32_t sbp = 0;
    uint8_t sbw = 0;
    uint8_t spsm = 0;
    uint32_t dbp = 0;
    uint8_t dbw = 0;
    uint8_t dpsm = 0;
};

struct GSTrxPos
{
    uint16_t ssax = 0;
    uint16_t ssay = 0;
    uint16_t dsax = 0;
    uint16_t dsay = 0;
    uint8_t dir = 0;
};

struct GSTrxReg
{
    uint16_t rrw = 0;
    uint16_t rrh = 0;
};

enum class GSDrawTag : uint8_t
{
    Scene = 0,      // CENA: 3D world, characters, effects
    Background = 1, // FUNDO: pre-rendered backdrops, sky, battle backgrounds
    Ui = 2,         // UI: HUD, dialog, fonts, menus, title/logo
    Transition = 3, // TRANSICAO: full-screen fades / wipes
};

enum class GSSeparateUiMode : uint8_t
{
    Auto = 0,
    Off = 1,
    On = 2,
};

inline constexpr uint32_t kDrawTagSceneMask = 1u << static_cast<uint32_t>(GSDrawTag::Scene);
inline constexpr uint32_t kDrawTagBackgroundMask = 1u << static_cast<uint32_t>(GSDrawTag::Background);
inline constexpr uint32_t kDrawTagUiMask = 1u << static_cast<uint32_t>(GSDrawTag::Ui);
inline constexpr uint32_t kDrawTagTransitionMask = 1u << static_cast<uint32_t>(GSDrawTag::Transition);

constexpr uint32_t drawTagBit(GSDrawTag tag)
{
    return 1u << static_cast<uint32_t>(tag);
}

struct GSDrawState
{
    GSContext context{};
    GSPrimReg prim{};
    GSTexaReg texa{};
    GSTexClutReg texclut{};
    bool pabe = false;
    uint64_t scanmsk = 0;
    uint64_t dimx = 0;
    uint64_t dthe = 0;
    uint64_t colclamp = 0;
    uint8_t fogR = 0;
    uint8_t fogG = 0;
    uint8_t fogB = 0;
    uint16_t textureWidth = 1;
    uint16_t textureHeight = 1;
    bool linearFilter = false;
    // Game option (GS::setSpriteFieldBlend): a nearest sprite that squeezes texture rows also reads the row the
    // other interlace field would show, and the two are averaged.
    bool spriteFieldBlend = false;
    GSDrawTag drawTag = GSDrawTag::Scene;
    bool drawTagExplicit = false;
    uint32_t overrideHdId = 0u;
    uint64_t overrideHdKey = 0u;
};

enum class GSVertexSourceKind : uint8_t
{
    None = 0,
    Vu1World = 1,
    Vu1Skinned = 2,
    Vu1Fx = 3,
    Vu1ShadowFloat = 4,
};

struct GSVertexSource
{
    uint64_t vertexId = 0u;
    float pos[3]{};
    float h = 0.0f;
    uint16_t screenX16 = 0u;
    uint16_t screenY16 = 0u;
    GSVertexSourceKind kind = GSVertexSourceKind::None;
};

struct GSPrimitiveBatch
{
    std::array<GSVertex, 3> vertices{};
    std::array<GSVertexSource, 3> vertexSources{};
    uint8_t vertexCount = 0;
    GSDrawState state{};
};

struct GSTransferCommand
{
    GSBitBltBuf bitbltbuf{};
    GSTrxPos trxpos{};
    GSTrxReg trxreg{};
    uint32_t direction = 3;
};

struct GSTransferSnapshot
{
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t totalPixels = 0;
    uint32_t copiedPixels = 0;
    uint32_t direction = 3;
    size_t localToHostPendingBytes = 0;
};

struct GSPresentationRequest
{
    uint64_t pmode = 0;
    uint64_t smode2 = 0;
    uint64_t dispfb1 = 0;
    uint64_t display1 = 0;
    uint64_t dispfb2 = 0;
    uint64_t display2 = 0;
    uint64_t bgcolor = 0;
    uint64_t vsyncTick = 0;
    GSFrameReg contextFrames[2]{};
    GSFrameReg preferredSource{};
    uint32_t preferredDestFbp = 0;
    bool hasPreferredSource = false;
    bool movie = false; // MPEG movie on screen: presented at 1x even when the render scale is above 1
};

struct PresentationFrame
{
    std::vector<uint8_t> pixels;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t displayFbp = 0;
    uint32_t sourceFbp = 0;
    bool usedPreferred = false;

    explicit operator bool() const
    {
        return !pixels.empty() && width != 0u && height != 0u;
    }
};

enum class GSDepthProjKind : uint8_t
{
    Unknown = 0,
    GsScreen = 1,
    ClipNeg1To1 = 2,
    Clip0To1 = 3,
    FusedMatrixNoMetricZ = 4,
};

struct GSCameraData
{
    float view[16]{};
    float proj[16]{};
    float viewport[4]{};
    bool valid = false;
    bool clipSpace = true; // true: view + proj from engine; false: fused VU1 screen/clip matrix in proj
    GSDepthProjKind depthProjKind = GSDepthProjKind::Unknown;
    float nearZ = 0.0f; // optional positive eye-space near distance (for sub-range screen Z matrices)
    float farZ = 0.0f;  // optional positive eye-space far distance (> nearZ)
};

struct GpuSpriteDraw
{
    int32_t drawX0, drawY0, drawW, drawH;
    int32_t unclippedX0, unclippedY0, uBaseFixed, uStepFixed;
    float v0f, v1f, invH;
    uint32_t zVal;
    uint32_t rgba;
    uint32_t fogAndColor;
    uint32_t frameInfo;
    uint32_t fbmsk;
    uint32_t depthInfo;
    uint32_t testLo;
    uint32_t alphaLo;
    uint32_t alphaFix;
    uint32_t tbp0;
    uint32_t texMeta;
    uint32_t texDim;
    uint32_t clampLo;
    uint32_t clampHi;
    uint32_t texaPacked;
    uint32_t stagingTexOff;
    uint32_t stagingTexRect;
};

struct alignas(16) GpuTriangleDraw
{
    int32_t bounds[4];
    int32_t vx[4];
    int32_t vy[4];
    float s[4];
    float t[4];
    float q[4];
    float uv01[4];
    float uv2_pad[4];
    double z0, z1, z2, invArea;
    uint32_t rgba[4];
    uint32_t fogColor;
    uint32_t frameInfo;
    uint32_t fbmsk;
    uint32_t depthInfo;
    uint32_t testLo;
    uint32_t alphaLo;
    uint32_t alphaFix;
    uint32_t tbp0;
    uint32_t texMeta;
    uint32_t texDim;
    uint32_t clampLo;
    uint32_t clampHi;
    uint32_t texaPacked;
    uint32_t pad0, pad1, hdSubRect;
    double invAreaSample; // mode B: invArea / S^2 for subsamples k > 0 (edge values grow by S^2)
};

static_assert(sizeof(GpuSpriteDraw) == 112u);
static_assert(sizeof(GpuTriangleDraw) == 256u);

struct GSRedrawDraw
{
    bool isTriangle = false;
    GSDrawTag drawTag = GSDrawTag::Scene;
    uint8_t gsPath = 0u;
    bool isTexFb = false;
    bool fst = false;
    bool texFromGpuFb = false;
    bool vramTexInvalidated = false;
    int hwKey = -1;
    uint32_t fbp = 0u;
    uint32_t fbw = 1u;
    uint32_t fpsm = 0u;
    uint32_t zbp = 0u;
    uint32_t zpsm = 0u;
    int32_t binX0 = 0;
    int32_t binY0 = 0;
    int32_t binX1 = 0;
    int32_t binY1 = 0;
    int32_t scissorX0 = 0;
    int32_t scissorY0 = 0;
    int32_t scissorX1 = 0;
    int32_t scissorY1 = 0;
    uint64_t hdKey = 0u;
    uint32_t hdOrigW = 0u;
    uint32_t hdOrigH = 0u;
    uint32_t hdSubRect = 0u;
    bool isWidescreen = false;
    uint32_t texDim = 0u;
    uint32_t texMeta = 0u;
    uint32_t texaPacked = 0u;
    uint32_t tbp0 = 0u;
    uint32_t texFirst = 0u;
    uint32_t texLast = 0u;
    uint32_t frameEpoch = 0u;
    uint32_t texWriteGen = 0u;
    uint64_t clutWriteGen = 0u;
    uint64_t clutSnapId = 0u;
    uint32_t clutSnapSlot = 0u;
    bool usesVramTex = false;
    std::array<GSVertexSource, 3> sources{};
    float origX[3]{};
    float origY[3]{};
    float s[3]{};
    float t[3]{};
    float q[3]{};
    alignas(16) uint8_t gpuDraw[256]{};
};

inline void gsTexClampExtent(int32_t texW, int32_t texH, uint32_t clampLo, uint32_t clampHi, int32_t &w, int32_t &h)
{
    auto ext = [](int32_t size, uint32_t mode, uint32_t mn, uint32_t mx) -> int32_t {
        const int32_t e = mode == 2u ? static_cast<int32_t>(mx) + 1 : mode == 3u ? static_cast<int32_t>(mn | mx) + 1 : size;
        return std::clamp(e, 1, 1024);
    };
    w = ext(texW, clampLo & 3u, (clampLo >> 4u) & 0x3FFu, (clampLo >> 14u) & 0x3FFu);
    h = ext(texH, (clampLo >> 2u) & 3u, ((clampLo >> 24u) & 0xFFu) | ((clampHi & 3u) << 8u), (clampHi >> 2u) & 0x3FFu);
}

inline void gsRedrawTexExtent(const GSRedrawDraw &rd, int32_t &w, int32_t &h)
{
    uint32_t clampLo = 0u, clampHi = 0u;
    if (rd.isTriangle)
    {
        GpuTriangleDraw td{};
        std::memcpy(&td, rd.gpuDraw, sizeof(td));
        clampLo = td.clampLo;
        clampHi = td.clampHi;
    }
    else
    {
        GpuSpriteDraw sd{};
        std::memcpy(&sd, rd.gpuDraw, sizeof(sd));
        clampLo = sd.clampLo;
        clampHi = sd.clampHi;
    }
    gsTexClampExtent(static_cast<int32_t>(rd.texDim & 0xFFFFu), static_cast<int32_t>(rd.texDim >> 16u), clampLo, clampHi, w, h);
}

struct GSRedrawSnapshot
{
    uint32_t displayFbp = 0u;
    uint32_t sourceFbp = 0u;
    uint32_t fbw = 1u;
    uint32_t psm = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t originX = 0u;
    uint32_t originY = 0u;
    uint32_t scale = 1u;
    uint64_t drawSequence = 0u;
    bool hasUnsupportedDraws = false;
    bool hasTruncatedDraws = false;
    uint64_t vramBuffer = 0u;
    uint64_t clutBuffer = 0u;
    uint32_t clutSlotCount = 1u;
    std::shared_ptr<const void> memoryLease;
    std::string hdPackDir;
    std::string hdGameId;
    std::vector<GSRedrawDraw> draws;
};

struct GSHdrLightBox
{
    float x0 = 0.0f; // normalized [0, 1] inside the display rect
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
};

enum GSSceneLightFlags : uint32_t
{
    kSceneLightPoint2d3d = 1u << 0u,    // 0x01: Point 2D+3D (ETE lights.tsv)
    kSceneLight2dOnly = 1u << 1u,       // 0x02: Emissive 2D-only (ETE lights.tsv)
    kSceneLight3dAccent = 1u << 2u,     // 0x04: 3D highlight / practical
    kSceneLightFlicker = 1u << 3u,      // 0x08: Warm flicker
    kSceneLightHas2d = 1u << 8u,        // u, v, radius2d valid on canvas
    kSceneLightHas3d = 1u << 9u,        // posX, posY, posZ, radius3d valid in world space
    kSceneLightDirectional = 1u << 10u, // posX/Y/Z is world-space direction to light (e.g. GsxLight Direct)
    kSceneLightAmbient = 1u << 11u,     // Ambient tint (e.g. GsxLight slot 0)
};

struct GSSceneLight
{
    float u = 0.0f;
    float v = 0.0f;
    float radius2d = 0.0f;
    float intensity = 1.0f;
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    float posX = 0.0f;
    float posY = 0.0f;
    float posZ = 0.0f;
    float radius3d = 0.0f;
    uint16_t origW = 0u;
    uint16_t origH = 0u;
    uint16_t wideW = 0u;
    uint16_t anchorX = 0u;
    uint32_t flags = 0u;
};

struct GSEteDepthMap
{
    uint64_t key = 0u;
    uint8_t depthFormat = 0u;  // 0: Png16 (R16_UNORM), 1: DdsR16f (R16_SFLOAT), 2: DdsBc4 (BC4_UNORM)
    uint8_t normalFormat = 0u; // 0: None, 1: Png (RGBA8), 2: DdsBc5 (BC5_UNORM)
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint16_t origW = 0u;
    uint16_t origH = 0u;
    uint16_t wideW = 0u;
    uint16_t anchorX = 0u;
    float depthScale = 1.0f;
    float depthBias = 0.0f;
    std::vector<uint8_t> depthData;
    std::vector<uint8_t> normalData;
};

// A presented field that stays on the GPU: rows of `rowPixels` RGBA8 texels in a device buffer.
// `mapped` lets a caller read it back on demand (captures, parity); valid until the next latch.
struct GSGpuFrame
{
    uint64_t buffer = 0;        // VkBuffer handle (0 when image != 0 on direct image present)
    uint64_t image = 0;         // Optional optimal VkImage handle (TRANSFER_SRC_OPTIMAL)
    uint64_t imageView = 0;     // Matching VkImageView for zero-copy sampling in VkPresenter
    uint32_t imageCapW = 0;     // Backing VkImage extent width (>= width)
    uint32_t imageCapH = 0;     // Backing VkImage extent height (>= height)
    const uint8_t *mapped = nullptr;
    uint32_t rowPixels = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t displayFbp = 0;
    uint32_t sourceFbp = 0;
    bool usedPreferred = false;
    bool movie = false; // an MPEG movie frame (sceMpeg presentation active): the presenter may scale it with a filter
    uint64_t smode2 = 0;
    uint64_t vsyncTick = 0;
    uint32_t nativeWidth = 0;
    uint32_t nativeHeight = 0;
    uint32_t scale = 1u;
    bool fieldMode = false; // SMODE2 INT=1, FFMD=0
    bool oddField = false;  // vsyncTick parity

    // Separated premultiplied RGBA8 UI plane (populated when UI separation is active and UI draws occur).
    uint64_t uiBuffer = 0;
    uint32_t uiWidth = 0;
    uint32_t uiHeight = 0;
    uint32_t uiFormat = 0;
    bool uiValid = false;
    // Resolved normalized GS depth plane (R32_SFLOAT [0,1]; populated only when Etapa J depth effects are active and !movie).
    uint64_t depthBuffer = 0;
    uint32_t depthWidth = 0;
    uint32_t depthHeight = 0;
    uint32_t depthZpsm = 0;
    bool depthValid = false;
    bool depthReverseZ = false;
    uint64_t bgSceneKey = 0u;
    float fogR = 0.0f;
    float fogG = 0.0f;
    float fogB = 0.0f;
    bool fogEnabled = false;
    uint32_t drawTagMask = 0u;
    bool widescreen2dBackdrop = false;
    GSCameraData camera{};
    float contentAspect = 0.0f;
    std::shared_ptr<const GSRedrawSnapshot> redraw;
    std::vector<GSHdrLightBox> hdrLights;
    std::shared_ptr<const GSEteDepthMap> eteDepth;
    std::vector<GSSceneLight> sceneLights;

    explicit operator bool() const { return (buffer != 0u || image != 0u) && width != 0u && height != 0u; }
};

// Extensible frame payload between the GS core and VkPresenter (plan §2.1 / study 02 §7.2).
// Kept free of Vulkan/SDL headers so runtime and host layers share one contract cleanly.
struct FramePacket
{
    struct OptionalPlane
    {
        uint64_t buffer = 0;
        uint64_t image = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t format = 0;
        uint32_t zpsm = 0;
        bool isReverseZ = false;
        bool valid = false;
    };

    using CameraData = GSCameraData;

    GSGpuFrame color{};

    // Video mode metadata for deinterlacing, CRT scanline grid, grain, etc.
    uint64_t smode2 = 0;
    uint64_t vsyncTick = 0;
    uint32_t nativeWidth = 0;
    uint32_t nativeHeight = 0;
    uint32_t scale = 1u;
    bool fieldMode = false;
    bool oddField = false;
    bool movie = false;

    // Extensible hooks for future stages (UI tags, VU1 matrices, Z buffer, motion vectors):
    // unused planes keep valid=false and dependent passes remain off.
    OptionalPlane depth{};
    OptionalPlane ui{};
    OptionalPlane uiMask{};
    OptionalPlane motionVectors{};
    CameraData camera{};
    uint64_t bgSceneKey = 0u;
    float fogR = 0.0f;
    float fogG = 0.0f;
    float fogB = 0.0f;
    bool fogEnabled = false;
    uint32_t drawTagMask = 0u;
    bool widescreen2dBackdrop = false;
    float contentAspect = 0.0f;
    std::shared_ptr<const GSRedrawSnapshot> redraw;
    std::vector<GSHdrLightBox> hdrLights;
    std::shared_ptr<const GSEteDepthMap> eteDepth;
    std::vector<GSSceneLight> sceneLights;

    explicit operator bool() const { return static_cast<bool>(color); }

    static FramePacket fromGpuFrame(const GSGpuFrame &gpu)
    {
        FramePacket pkt{};
        pkt.color = gpu;
        pkt.smode2 = gpu.smode2;
        pkt.vsyncTick = gpu.vsyncTick;
        pkt.nativeWidth = gpu.nativeWidth ? gpu.nativeWidth : gpu.width;
        pkt.nativeHeight = gpu.nativeHeight ? gpu.nativeHeight : gpu.height;
        pkt.scale = gpu.scale ? gpu.scale : 1u;
        pkt.fieldMode = gpu.fieldMode;
        pkt.oddField = gpu.oddField;
        pkt.movie = gpu.movie;
        pkt.camera = gpu.camera;
        pkt.bgSceneKey = gpu.bgSceneKey;
        pkt.fogR = gpu.fogR;
        pkt.fogG = gpu.fogG;
        pkt.fogB = gpu.fogB;
        pkt.fogEnabled = gpu.fogEnabled;
        pkt.drawTagMask = gpu.drawTagMask;
        pkt.widescreen2dBackdrop = gpu.widescreen2dBackdrop;
        pkt.contentAspect = gpu.contentAspect;
        pkt.redraw = gpu.redraw;
        pkt.hdrLights = gpu.hdrLights;
        pkt.eteDepth = gpu.eteDepth;
        pkt.sceneLights = gpu.sceneLights;
        if (gpu.depthValid && gpu.depthBuffer != 0u && gpu.depthWidth != 0u && gpu.depthHeight != 0u)
        {
            pkt.depth.buffer = gpu.depthBuffer;
            pkt.depth.width = gpu.depthWidth;
            pkt.depth.height = gpu.depthHeight;
            pkt.depth.zpsm = gpu.depthZpsm;
            pkt.depth.isReverseZ = gpu.depthReverseZ;
            pkt.depth.valid = true;
        }
        if (gpu.uiValid && gpu.uiBuffer != 0u && gpu.uiWidth != 0u && gpu.uiHeight != 0u)
        {
            pkt.ui.buffer = gpu.uiBuffer;
            pkt.ui.width = gpu.uiWidth;
            pkt.ui.height = gpu.uiHeight;
            pkt.ui.format = gpu.uiFormat;
            pkt.ui.valid = true;
        }
        return pkt;
    }
};

// Vulkan objects a host presenter may share with the GS backend (handles as opaque pointers so this
// header needs no Vulkan include). When `queueLock` is set, the queue is the one the GS backend
// submits on and every host vkQueueSubmit/vkQueuePresentKHR must hold that lock.
struct GSHostGpuContext
{
    void *instance = nullptr;
    void *physicalDevice = nullptr;
    void *device = nullptr;
    void *queue = nullptr;
    uint32_t queueFamily = 0;
    void *getInstanceProcAddr = nullptr;
    std::mutex *queueLock = nullptr;
    bool swapchainEnabled = false;
    bool pipelinedPresent = false;
};

enum class GSSyncReason : uint8_t
{
    Finish,
    LocalToHost,
    Presentation,
    DebugReadback,
    Reset,
};
