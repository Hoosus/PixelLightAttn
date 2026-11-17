// sh.h
// Spherical harmonics utility functions (real SH, Condon-Shortley convention)

#ifndef PBRT_UTIL_SH_H
#define PBRT_UTIL_SH_H

#include <pbrt/pbrt.h>
#include <pbrt/util/math.h>
#include <pbrt/util/vecmath.h>

namespace pbrt {

constexpr int SH_MAX_ORDER = 4;

constexpr int SHCoeffCount(int l_max) { return (l_max + 1) * (l_max + 1); }

PBRT_CPU_GPU inline float sh_factorial(int n) {
    float f = 1.f;
    for (int i = 2; i <= n; ++i) f *= (float)i;
    return f;
}

// Normalization constant K(l,m) including Condon-Shortley phase and sqrt(2) for m>0
PBRT_CPU_GPU inline float SHNorm(int l, int m) {
    float temp = sqrtf((2.f * l + 1.f) / (4.f * (float)Pi) *
                       sh_factorial(l - m) / sh_factorial(l + m));
    if (m != 0) temp *= sqrtf(2.f);
    if (m % 2 != 0) temp = -temp;
    return temp;
}

// Associated Legendre polynomials P_l^m(cos_theta).
// P is indexed as P[l * S + m] where S = SH_MAX_ORDER + 1.
PBRT_CPU_GPU inline void SHLegendre(int l_max, float cos_theta, float *P) {
    constexpr int S = SH_MAX_ORDER + 1;
    float sin_theta = SafeSqrt(1.f - cos_theta * cos_theta);

    P[0] = 1.f;

    for (int l = 1; l <= l_max; ++l) {
        P[l * S + l] = -(2 * l - 1) * sin_theta * P[(l - 1) * S + (l - 1)];
        P[l * S + (l - 1)] = (2 * l - 1) * cos_theta * P[(l - 1) * S + (l - 1)];
        for (int m = 0; m <= l - 2; ++m) {
            P[l * S + m] = ((2 * l - 1) * cos_theta * P[(l - 1) * S + m] -
                            (l + m - 1) * P[(l - 2) * S + m]) /
                           (l - m);
        }
    }
}

// Evaluate single real SH basis function Y_l^m at unit direction (x,y,z).
PBRT_CPU_GPU inline float SHBasis(int l, int m, float x, float y, float z) {
    constexpr int S = SH_MAX_ORDER + 1;
    float P[S * S];
    SHLegendre(l, z, P);

    float phi = atan2f(y, x);
    int absM = (m >= 0) ? m : -m;
    float result = SHNorm(l, absM) * P[l * S + absM];
    if (m > 0)
        result *= cosf((float)m * phi);
    else if (m < 0)
        result *= sinf((float)absM * phi);
    return result;
}

// Evaluate all real SH basis functions up to l_max.
// basis[idx] for idx = l*(l+1) + l + m, with (l,m) in row-major order.
PBRT_CPU_GPU inline void EvalSHBasisAll(int l_max, Vector3f dir, float *basis) {
    constexpr int S = SH_MAX_ORDER + 1;
    float P[S * S];
    SHLegendre(l_max, dir.z, P);

    float phi = atan2f(dir.y, dir.x);
    int idx = 0;
    for (int l = 0; l <= l_max; ++l) {
        for (int m = -l; m <= l; ++m) {
            int absM = (m >= 0) ? m : -m;
            float result = SHNorm(l, absM) * P[l * S + absM];
            if (m > 0)
                result *= cosf((float)m * phi);
            else if (m < 0)
                result *= sinf((float)absM * phi);
            basis[idx++] = result;
        }
    }
}

// Evaluate an SH expansion: sum_k coeffs[k] * Y_k(dir).
PBRT_CPU_GPU inline float EvaluateSH(int l_max, const float *coeffs, Vector3f dir) {
    float basis[SHCoeffCount(SH_MAX_ORDER)];
    EvalSHBasisAll(l_max, dir, basis);
    float result = 0.f;
    for (int i = 0; i < SHCoeffCount(l_max); ++i) result += coeffs[i] * basis[i];
    return result;
}

}  // namespace pbrt

#endif  // PBRT_UTIL_SH_H
