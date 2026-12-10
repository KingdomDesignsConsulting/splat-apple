"""Private probe kernel for the isolated reduced world-mean pullback."""

HEADER = """
inline float wedge(float2 a, float2 b) {
    float rounded = a.y*b.x;
    return fma(a.x, b.y, -rounded) + fma(-a.y, b.x, rounded);
}

inline float2 local_coordinates(float2 e, float2 v) {
    return float2(wedge(e, float2(-v.y, v.x)), wedge(e, v));
}

inline float2 whiten(float2 e, float2 v, float inv0, float ratio, float inv1) {
    float2 p = local_coordinates(e, v);
    return float2(p.x * inv0, fma(-ratio, p.x, p.y) * inv1);
}

inline float3 apply_rotation(float4 q, float3 axis) {
    return axis + 2.0f * (q.x * cross(q.yzw, axis) + cross(q.yzw, cross(q.yzw, axis)));
}
"""

SOURCE = """
uint index = thread_position_in_grid.x;
if (index >= count[0]) return;
auto row = inputs + 24 * index;
auto result = output + 4 * index;
float z = row[2];
float trace = row[3] + row[6];
bool eligible = z > 0.01f && z <= 0.02f && row[23] == 0.0f && isfinite(trace) && trace > 0.0f;
if (eligible) {
    float4 scaled = float4(row[3], row[4], row[5], row[6]) / trace;
    float rho = scaled.x * scaled.w - scaled.y * scaled.z;
    eligible = rho > 0.0f && rho <= 0.000030517578125f;
}
result[3] = eligible ? 1.0f : 0.0f;
if (!eligible) {
    for (uint j=0; j<3; ++j) result[j] = row[20+j];
    return;
}

float2 focal = float2(camera[16], camera[17]);
float2 center = float2((row[0]-camera[18])/focal.x, (row[1]-camera[19])/focal.y);
float3 rz = float3(camera[8], camera[9], camera[10]);
float3 vx = float3(camera[0], camera[1], camera[2]) - center.x * rz;
float3 vy = float3(camera[4], camera[5], camera[6]) - center.y * rz;
float3 mx = focal.x * vx / z;
float3 my = focal.y * vy / z;
float2 df = -focal / (z*z);
float4 q = float4(row[10], row[11], row[12], row[13]);
q /= sqrt(dot(q,q) + 1e-12f);
float3 scales = exp(float3(row[7], row[8], row[9]));
float3 world[3];
float2 axes[3];
uint longest = 0;
for (uint k=0; k<3; ++k) {
    float3 unit = float3(0.0f);
    unit[k] = 1.0f;
    world[k] = apply_rotation(q, unit) * scales[k];
    axes[k] = float2(dot(mx,world[k]), dot(my,world[k]));
    if (dot(axes[k],axes[k]) > dot(axes[longest],axes[longest])) longest=k;
}
float magnitude = length(axes[longest]);
float2 basis = magnitude > 0.0f ? axes[longest]/magnitude : float2(1.0f, 0.0f);
float c00 = 0.3f, c10 = 0.0f, determinant = 0.09f;
for (uint k=0; k<3; ++k) {
    float2 p = local_coordinates(basis, axes[k]);
    c00 += p.x*p.x;
    c10 += p.x*p.y;
    determinant += 0.3f * dot(axes[k],axes[k]);
    for (uint j=0; j<k; ++j) {
        float area = wedge(axes[k],axes[j]);
        determinant += area*area;
    }
}
float inv0 = 1.0f/sqrt(c00), ratio = c10/c00, inv1 = 1.0f/sqrt(determinant/c00);
float2 u0 = basis * inv0;
float2 u1 = (float2(-basis.y,basis.x) - ratio*basis) * inv1;
float off = 0.5f*(row[17]+row[18]);
float2 g0 = float2(row[16],off);
float2 g1 = float2(off,row[19]);
float2 p0 = float2(dot(u0,g0),dot(u0,g1));
float2 p1 = float2(dot(u1,g0),dot(u1,g1));
float2 h0 = float2(dot(p0,u0),dot(p0,u1));
float2 h1 = float2(dot(p1,u0),dot(p1,u1));
float2 products[3];
for (uint k=0; k<3; ++k) {
    float2 u = whiten(basis,axes[k],inv0,ratio,inv1);
    products[k] = float2(dot(h0,u),dot(h1,u));
}
for (uint j=0; j<3; ++j) {
    float3 dx = df.x * (rz[j]*vx + vx[j]*rz);
    float3 dy = df.y * (rz[j]*vy + vy[j]*rz);
    float contraction = 0.0f;
    for (uint k=0; k<3; ++k) {
        float2 d = float2(dot(dx,world[k]), dot(dy,world[k]));
        contraction += dot(products[k],whiten(basis,d,inv0,ratio,inv1));
    }
    result[j] = mx[j]*row[14] + my[j]*row[15] - 2.0f*contraction;
}
"""


def kernel(mx):
    return mx.fast.metal_kernel(
        "phase363_reduced_mean_pullback", ["inputs", "camera", "count"], ["output"], SOURCE, header=HEADER
    )
