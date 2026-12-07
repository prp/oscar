// A multi-token call's gated activation over the (token, slot) rows a layer's or a wave's experts own. Compiled from
// source under a row kernel's pragmas, so it keeps the bits of the candle chain it replaces.
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)
#pragma clang fp reassociate(off)

// One per expert id: its quantised bytes, or null where not to be read (not held, or outside this prefill wave).
struct ExpertRow {
  device const char *base;
};

// The host chain's arithmetic (`oscar_models::ffn::apply_expert_activation`): Silu and its clamp are `fused_glu`'s
// expression, SiTU-GLU candle's ops in `oscar_models::situ`'s order; `p` is β₁, 1/β₁, β₂, 1/β₂ or the clamp's limit.
struct RowsSilu {
  static float apply(float g, float u, float4) { return (g / (1.f + exp(-g))) * u; }
};
struct RowsSiluClamp {
  static float apply(float g, float u, float4 p) { return RowsSilu::apply(min(g, p.x), clamp(u, -p.x, p.x), p); }
};
struct RowsSituGlu {
  static float apply(float g, float u, float4 p) {
    const float gate = fma(precise::tanh(fma(g, p.y, 0.f)), p.x, 0.f);
    const float gated = gate * (1.f / (1.f + exp(-g)));
    return gated * fma(precise::tanh(fma(u, p.w, 0.f)), p.z, 0.f);
  }
};

// `out[r,:] = Act(g[r,:], u[r,:])` over the rows `r` whose expert `row` resolves; another wave's rows are left alone.
// `out` is `g` itself, or halves for the down GEMM's tiles. Grid (tokens × topk), a threadgroup of 64 a row.
template <class Act, typename Out>
kernel void gated(
    device const float *g [[buffer(0)]],
    device const float *u [[buffer(1)]],
    device Out *out [[buffer(2)]],
    device const ExpertRow *row [[buffer(3)]],
    device const uint32_t *topk_ids [[buffer(4)]],
    constant int64_t &n [[buffer(5)]],
    constant int64_t &num_experts [[buffer(6)]],
    constant float4 &p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]]) {
  const uint32_t e = topk_ids[tgpig.x];
  if ((int64_t)e >= num_experts || row[e].base == nullptr) return;
  const ulong at = (ulong)tgpig.x * (ulong)n;
  for (ulong i = at + tiitg; i < at + (ulong)n; i += 64) {
    out[i] = (Out)Act::apply(g[i], u[i], p);
  }
}

#define OSCAR_ACTIVATE(name, Act)                                                                              \
  template [[host_name("oscar_moe_activate_" #name "_f32")]] kernel decltype(gated<Act, float>) gated<Act, float>; \
  template [[host_name("oscar_moe_activate_" #name "_f16")]] kernel decltype(gated<Act, half>) gated<Act, half>;
OSCAR_ACTIVATE(silu, RowsSilu)
OSCAR_ACTIVATE(siluclamp, RowsSiluClamp)
OSCAR_ACTIVATE(situ, RowsSituGlu)
