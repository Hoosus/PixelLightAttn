#include <cmath>
using std::isfinite;
using std::sqrt;
using std::sin;
using std::cos;
using std::acos;

#include <gtest/gtest.h>

#include <pbrt/pbrt.h>
#include <pbrt/util/math.h>
#include <pbrt/util/sh.h>
#include <pbrt/util/vecmath.h>

using namespace pbrt;

static constexpr float kEps = 1e-5f;

// ─── SHNorm: verify normalization constants analytically ──────────────────

TEST(SHNorm, Order0) {
    float expected = 1.f / (2.f * sqrt((float)Pi));
    EXPECT_NEAR(SHNorm(0, 0), expected, kEps);
}

TEST(SHNorm, Order1) {
    float k = sqrt(3.f / (4.f * (float)Pi));
    EXPECT_NEAR(SHNorm(1, 0), k, kEps);
    EXPECT_NEAR(SHNorm(1, 1), -k, kEps);
}

TEST(SHNorm, Order2) {
    float y20 = 0.5f * sqrt(5.f / (float)Pi);
    EXPECT_NEAR(SHNorm(2, 0), y20, kEps);
    float y21 = -sqrt(2.f) * sqrt(5.f / (24.f * (float)Pi));
    EXPECT_NEAR(SHNorm(2, 1), y21, kEps);
    float y22 = sqrt(2.f) * sqrt(5.f / (96.f * (float)Pi));
    EXPECT_NEAR(SHNorm(2, 2), y22, kEps);
}

TEST(SHNorm, Order3ValuesMatchAnalytic) {
    EXPECT_NEAR(SHNorm(3, 0), 0.5f * sqrt(7.f / (float)Pi), kEps);
    float y33 = -sqrt(2.f) * sqrt(7.f / (4.f * (float)Pi * 720.f));
    EXPECT_NEAR(SHNorm(3, 3), y33, kEps);
}

// ─── SHLegendre: associated Legendre polynomials ───────────────────────────

TEST(SHLegendre, P00) {
    constexpr int S = SH_MAX_ORDER + 1;
    float P[S * S];
    SHLegendre(0, 0.5f, P);
    EXPECT_NEAR(P[0], 1.f, kEps);
}

TEST(SHLegendre, P10) {
    constexpr int S = SH_MAX_ORDER + 1;
    float P[S * S];
    SHLegendre(1, 0.6f, P);
    EXPECT_NEAR(P[1 * S + 0], 0.6f, kEps);
    EXPECT_NEAR(P[1 * S + 1], -0.8f, kEps);
}

TEST(SHLegendre, P20) {
    constexpr int S = SH_MAX_ORDER + 1;
    float P[S * S];
    float cos_t = 0.5f;
    SHLegendre(2, cos_t, P);
    float expected = (3.f * cos_t * cos_t - 1.f) / 2.f;
    EXPECT_NEAR(P[2 * S + 0], expected, kEps);
}

TEST(SHLegendre, P30) {
    constexpr int S = SH_MAX_ORDER + 1;
    float P[S * S];
    float cos_t = 0.3f;
    SHLegendre(3, cos_t, P);
    float expected = (5.f * cos_t * cos_t * cos_t - 3.f * cos_t) / 2.f;
    EXPECT_NEAR(P[3 * S + 0], expected, kEps);
}

TEST(SHLegendre, AtPole) {
    constexpr int S = SH_MAX_ORDER + 1;
    float P[S * S];
    SHLegendre(2, 1.0f, P);
    EXPECT_NEAR(P[0 * S + 0], 1.f, kEps);
    EXPECT_NEAR(P[1 * S + 0], 1.f, kEps);
    EXPECT_NEAR(P[2 * S + 0], 1.f, kEps);
    EXPECT_NEAR(P[1 * S + 1], 0.f, kEps);
    EXPECT_NEAR(P[2 * S + 1], 0.f, kEps);
    EXPECT_NEAR(P[2 * S + 2], 0.f, kEps);
}

TEST(SHLegendre, AtEquator) {
    constexpr int S = SH_MAX_ORDER + 1;
    float P[S * S];
    SHLegendre(2, 0.0f, P);
    EXPECT_NEAR(P[0 * S + 0], 1.f, kEps);
    EXPECT_NEAR(P[1 * S + 0], 0.f, kEps);
    EXPECT_NEAR(P[1 * S + 1], -1.f, kEps);
    EXPECT_NEAR(P[2 * S + 0], -0.5f, kEps);
}

// ─── SHBasis: single basis function evaluation ────────────────────────────

TEST(SHBasis, Y00AtNorthPole) {
    float y = SHBasis(0, 0, 0.f, 0.f, 1.f);
    EXPECT_NEAR(y, 1.f / (2.f * sqrt((float)Pi)), kEps);
}

TEST(SHBasis, Y10AtNorthPole) {
    float y = SHBasis(1, 0, 0.f, 0.f, 1.f);
    EXPECT_NEAR(y, sqrt(3.f / (4.f * (float)Pi)), kEps);
}

TEST(SHBasis, Y1m1AndY11VanishAtNorthPole) {
    EXPECT_NEAR(SHBasis(1, -1, 0.f, 0.f, 1.f), 0.f, kEps);
    EXPECT_NEAR(SHBasis(1, 1, 0.f, 0.f, 1.f), 0.f, kEps);
}

TEST(SHBasis, Y10VanishesAtEquator) {
    EXPECT_NEAR(SHBasis(1, 0, 1.f, 0.f, 0.f), 0.f, kEps);
}

TEST(SHBasis, Y11AlongPositiveX) {
    float expected = SHNorm(1, 1) * (-1.f) * 1.f;
    EXPECT_NEAR(SHBasis(1, 1, 1.f, 0.f, 0.f), expected, kEps);
}

TEST(SHBasis, Y1m1AlongPositiveY) {
    float expected = SHNorm(1, 1) * (-1.f) * 1.f;
    EXPECT_NEAR(SHBasis(1, -1, 0.f, 1.f, 0.f), expected, kEps);
}

TEST(SHBasis, Y00IsConstant) {
    float ref = SHBasis(0, 0, 0.f, 0.f, 1.f);
    EXPECT_NEAR(SHBasis(0, 0, 1.f, 0.f, 0.f), ref, kEps);
    EXPECT_NEAR(SHBasis(0, 0, 0.f, 1.f, 0.f), ref, kEps);
    EXPECT_NEAR(SHBasis(0, 0, 0.57735026919f, 0.57735026919f, 0.57735026919f),
                ref, kEps);
}

// ─── EvalSHBasisAll vs SHBasis consistency ────────────────────────────────

TEST(EvalSHBasisAll, MatchesSHBasis) {
    Vector3f dirs[] = {
        {0.f, 0.f, 1.f},
        {1.f, 0.f, 0.f},
        {0.f, 1.f, 0.f},
        {0.57735026919f, 0.57735026919f, 0.57735026919f},
        {-0.70710678118f, 0.70710678118f, 0.f},
        {0.26726124191f, 0.53452248382f, 0.80178372573f},
    };

    for (int l_max = 0; l_max <= 3; ++l_max) {
        constexpr int K = SHCoeffCount(SH_MAX_ORDER);
        float basis[K];

        for (auto omega : dirs) {
            EvalSHBasisAll(l_max, omega, basis);
            int idx = 0;
            for (int l = 0; l <= l_max; ++l)
                for (int m = -l; m <= l; ++m, ++idx) {
                    float single = SHBasis(l, m, omega.x, omega.y, omega.z);
                    EXPECT_NEAR(basis[idx], single, kEps * 10.f)
                        << "mismatch at l=" << l << " m=" << m
                        << " dir=(" << omega.x << "," << omega.y << "," << omega.z << ")";
                }
        }
    }
}

// ─── EvaluateSH ───────────────────────────────────────────────────────────

TEST(EvaluateSH, DeltaCoeffSelectsBasisFunction) {
    Vector3f omega(0.57735026919f, 0.57735026919f, 0.57735026919f);
    int l_max = 2;
    int K = SHCoeffCount(l_max);

    for (int k = 0; k < K; ++k) {
        float coeffs[SHCoeffCount(SH_MAX_ORDER)] = {};
        coeffs[k] = 1.f;

        float result = EvaluateSH(l_max, coeffs, omega);

        int idx = 0;
        for (int l = 0; l <= l_max; ++l)
            for (int m = -l; m <= l; ++m, ++idx)
                if (idx == k) {
                    float expected = SHBasis(l, m, omega.x, omega.y, omega.z);
                    EXPECT_NEAR(result, expected, kEps * 10.f)
                        << "mismatch for k=" << k << " (l=" << l << " m=" << m << ")";
                }
    }
}

TEST(EvaluateSH, AllOnesCoeffs) {
    Vector3f omega(0.3f, -0.7f, 0.64807407f);
    float len = sqrt(omega.x * omega.x + omega.y * omega.y + omega.z * omega.z);
    omega.x /= len;
    omega.y /= len;
    omega.z /= len;

    int l_max = 2;
    int K = SHCoeffCount(l_max);
    float coeffs[SHCoeffCount(SH_MAX_ORDER)];
    for (int i = 0; i < K; ++i) coeffs[i] = 1.f;

    float result = EvaluateSH(l_max, coeffs, omega);

    float expected = 0.f;
    for (int l = 0; l <= l_max; ++l)
        for (int m = -l; m <= l; ++m)
            expected += SHBasis(l, m, omega.x, omega.y, omega.z);

    EXPECT_NEAR(result, expected, kEps * 10.f);
}

// ─── Orthogonality via numerical integration ──────────────────────────────

static float IntegrateBasisProduct(int l1, int m1, int l2, int m2, int N) {
    double sum = 0.0;
    double dN = static_cast<double>(N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            double theta = acos(1.0 - 2.0 * (i + 0.5) / dN);
            double phi = 2.0 * (double)Pi * (j + 0.5) / dN;
            double st = sin(theta);
            float x = (float)(st * cos(phi));
            float y = (float)(st * sin(phi));
            float z = (float)(cos(theta));
            sum += (double)SHBasis(l1, m1, x, y, z) *
                   (double)SHBasis(l2, m2, x, y, z);
        }
    }
    return (float)(sum * 4.0 * (double)Pi / (dN * dN));
}

TEST(SHOrthogonality, SelfProduct) {
    int N = 80;
    EXPECT_NEAR(IntegrateBasisProduct(0, 0, 0, 0, N), 1.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(1, 0, 1, 0, N), 1.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(1, 1, 1, 1, N), 1.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(1, -1, 1, -1, N), 1.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(2, 0, 2, 0, N), 1.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(2, 2, 2, 2, N), 1.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(2, -2, 2, -2, N), 1.f, 0.02f);
}

TEST(SHOrthogonality, CrossProductVanishes) {
    int N = 80;
    EXPECT_NEAR(IntegrateBasisProduct(0, 0, 1, 0, N), 0.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(1, 0, 1, 1, N), 0.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(1, 1, 1, -1, N), 0.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(2, 0, 2, 1, N), 0.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(1, 0, 2, 0, N), 0.f, 0.02f);
    EXPECT_NEAR(IntegrateBasisProduct(0, 0, 2, 1, N), 0.f, 0.02f);
}

// ─── SHCoeffCount ─────────────────────────────────────────────────────────

TEST(SHCoeffCount, Values) {
    EXPECT_EQ(SHCoeffCount(0), 1);
    EXPECT_EQ(SHCoeffCount(1), 4);
    EXPECT_EQ(SHCoeffCount(2), 9);
    EXPECT_EQ(SHCoeffCount(3), 16);
    EXPECT_EQ(SHCoeffCount(4), 25);
    EXPECT_EQ(SHCoeffCount(5), 36);
}

// ─── Y_0^0 rotation invariance ────────────────────────────────────────────

TEST(SHBasis, Y00RotationInvariant) {
    float v = SHBasis(0, 0, 0.f, 0.f, 1.f);
    EXPECT_NEAR(SHBasis(0, 0, 1.f, 0.f, 0.f), v, kEps);
    EXPECT_NEAR(SHBasis(0, 0, -1.f, 0.f, 0.f), v, kEps);
    EXPECT_NEAR(SHBasis(0, 0, 0.f, 1.f, 0.f), v, kEps);
    EXPECT_NEAR(SHBasis(0, 0, 0.f, -1.f, 0.f), v, kEps);
    EXPECT_NEAR(SHBasis(0, 0, 0.f, 0.f, -1.f), v, kEps);
    EXPECT_NEAR(SHBasis(0, 0, 0.707f, 0.707f, 0.f), v, kEps);
    EXPECT_NEAR(SHBasis(0, 0, -0.577f, 0.577f, -0.577f), v, kEps);
}
