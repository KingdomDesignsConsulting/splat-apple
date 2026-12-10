"""Experimental fixed-list bound and stable compaction kernels. No product imports."""

HEADER = """
constant float UP = 0x1.00001p0f;
constant float DOWN = 0x1.ffffep-1f;
constant float MAX_COMPONENT = 0x1p30f;
constant float FACTOR_PAD = 0x1p-64f;
constant float OFFSET_PAD = 0x1p-48f;
constant float ERROR_MULTIPLIER = 0x1p-18f;
constant float Q_UNDERFLOW_PAD = 0x1p-32f;
constant uint GROUP_WIDTH = 128;
constant uint TILE_SIZE = 16;
constant uint FACTOR_SIZE = 7;
"""
ROW_FACTORS = """
    uint i = thread_position_in_grid.x;
    if (i >= spec[0]) return;
    auto q = conics + 4*i;
    float a = q[0], b1 = q[1], b2 = q[2], c = q[3], o = opacity[i];
    bool safe = a >= 0x1p-30f && c >= 0x1p-30f && a <= MAX_COMPONENT && c <= MAX_COMPONENT
                && fabs(b1) <= MAX_COMPONENT && fabs(b2) <= MAX_COMPONENT && o >= 0.f && o <= 1.f;
    auto out = factors + FACTOR_SIZE*i;
    if (!safe) {
        for (uint k = 0; k < FACTOR_SIZE; ++k) out[k] = 0.f;
        return;
    }
    float cross = (fabs(b1)+fabs(b2))*UP+FACTOR_PAD;
    float h = .5f*cross;
    float hx = (h*h/c)*UP+FACTOR_PAD, hy = (h*h/a)*UP+FACTOR_PAD;
    float kx = (a-hx)*DOWN, ky = (c-hy)*DOWN;
    float selected = 12.5f, cap = .5f;
    const float levels[9] = {11.125f, 9.75f, 8.375f, 7.f, 5.625f, 4.25f, 2.875f, 1.5f, 0.f};
    for (uint k=0; k<9; ++k) {
        if (o <= cap) selected = levels[k];
        cap *= .5f;
    }
    out[0] = a; out[1] = c; out[2] = cross; out[3] = kx;
    out[4] = ky; out[5] = selected; out[6] = float(kx > 0.f && ky > 0.f);
"""
CLASSIFY = """
    uint i = thread_position_in_grid.x;
    uint t = i/GROUP_WIDTH, lane = i%GROUP_WIDTH;
    uint width = spec[0], height = spec[1];
    uint columns = (width+TILE_SIZE-1)/TILE_SIZE, rows = (height+TILE_SIZE-1)/TILE_SIZE;
    if (t >= columns*rows) return;
    uint left = (t%columns)*TILE_SIZE, top = (t/columns)*TILE_SIZE;
    float2 lo = float2(left, top);
    float2 hi = float2(min(width-1,left+TILE_SIZE-1), min(height-1,top+TILE_SIZE-1));
    for (int j = offsets[t] + int(lane); j < offsets[t+1]; j += int(GROUP_WIDTH)) {
        uint row = uint(ids[j]);
        auto f = factors + FACTOR_SIZE*row;
        float2 center = float2(means[2*row], means[2*row+1]);
        float2 lower = lo-center, upper = hi-center;
        float2 magnitude = max(fabs(lower), fabs(upper));
        bool safe = f[6] > 0.f && all(isfinite(magnitude)) && all(magnitude <= MAX_COMPONENT);
        if (!safe) { keep[j] = 1; continue; }
        if (f[5] == 0.f) { keep[j] = 0; continue; }
        float2 small = max(float2(0.f), max(lower,-upper)*DOWN-OFFSET_PAD);
        float2 large = magnitude*UP+OFFSET_PAD;
        float quadratic_lower = max(f[3]*small.x*small.x, f[4]*small.y*small.y)*DOWN;
        float terms_upper = (f[0]*large.x*large.x+f[2]*large.x*large.y+f[1]*large.y*large.y)*UP;
        float error = terms_upper*ERROR_MULTIPLIER+Q_UNDERFLOW_PAD;
        keep[j] = int(!(quadratic_lower > (f[5]+error)*UP));
    }
"""
SCATTER = """
    uint i = thread_position_in_grid.x;
    if (i < spec[0] && keep[i]) ordered_ids[prefix[i+1]-1] = ids[i];
"""


def kernels(mx):
    return (
        mx.fast.metal_kernel("splat_phase373_row_factors", ["conics", "opacity", "spec"], ["factors"],
                             ROW_FACTORS, header=HEADER),
        mx.fast.metal_kernel("splat_phase373_bound_mask", ["means", "factors", "ids", "offsets", "spec"], ["keep"],
                             CLASSIFY, header=HEADER),
        mx.fast.metal_kernel("splat_phase373_stable_scatter", ["ids", "keep", "prefix", "spec"], ["ordered_ids"], SCATTER),
    )
