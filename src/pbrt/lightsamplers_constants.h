// lightsamplers_constants.h
// Copyright (c) Pedro Figueiredo

#ifndef LIGHTSAMPLERS_CONSTANTS_H
#define LIGHTSAMPLERS_CONSTANTS_H

template <uint32_t base, uint32_t exponent> struct powi_compiletime {
    static const uint32_t value = base * powi_compiletime<base, exponent - 1>::value;
};

template <uint32_t base> struct powi_compiletime<base, 0> {
    static const uint32_t value = 1;
};

template <uint32_t dim, uint32_t multiple> struct padded_dim_compiletime {
    static const uint32_t value = (dim + multiple - 1) / multiple * multiple;
};


#define LEARN_PRODUCT_SAMPLING 1 // Learn product of Li*BSDF*cos term
#define NEEONLY 1 // Only direct illumination, no BSDF sampling
#define RESIDUAL_LEARNING 1 // Use residual learning on top of baseline method
#define VPL_USED false // Set to true for rendering scenes with VPLs (e.g. San Miguel), otherwise false
#define NEURAL_GRID_DISCRETIZATION 0 // Use grid discretization for neural network inputs

#if (NEEONLY == 1)
    #define MAX_TRAIN_DEPTH 2u // We set this to 2 because we ignore specular bounces (e.g. mirror)
#else
    #define MAX_TRAIN_DEPTH 5u
#endif

#define MAX_CUT_SIZE 64

constexpr uint32_t NEURAL_HEIGHT = 6u; // k height in the paper
constexpr uint32_t NEURAL_OUTPUT_DIM_MAX = powi_compiletime<2, NEURAL_HEIGHT>::value;
constexpr uint32_t NEURAL_OUTPUT_DIM_MAX_PADDED = padded_dim_compiletime<NEURAL_OUTPUT_DIM_MAX, 16>::value;
#if (LEARN_PRODUCT_SAMPLING == 1)
    #if (NEURAL_GRID_DISCRETIZATION == 1)
        constexpr uint32_t NEURAL_INPUT_DIM = 6u; // Adds wo to input. Does not include normal input
    #else
        constexpr uint32_t NEURAL_INPUT_DIM = 8u; // Adds wo to input
    #endif
#else
    #if (NEURAL_GRID_DISCRETIZATION == 1)
        constexpr uint32_t NEURAL_INPUT_DIM = 3u; // Does not include normal input
    #else
        constexpr uint32_t NEURAL_INPUT_DIM = 5u;
    #endif
#endif
constexpr unsigned int MAX_RESOLUTION = 1920 * 1080; // max size of the rendering frame 
constexpr int MAX_INFERENCE_NUM = MAX_RESOLUTION;
constexpr int TRAIN_BATCH_SIZE = 65'536 * 8;
constexpr int MIN_TRAIN_BATCH_SIZE = 10'000;
constexpr int BATCH_PER_FRAME = 4;
constexpr int TRAIN_LOSS_SCALE = 128;
constexpr float EPSILON = 1e-5f;

// NEURAL_GRID_DISCRETIZATION grid parameters
constexpr int DIRECTIONAL_DISCRETIZATION_RESOLUTION = 8;
constexpr int POSITIONAL_DISCRETIZATION_RESOLUTION = 32;

// ============================================================================
// FinalNeuralSampler Constants
// Simplified EpicNeuralSampler: mode 9 only, always-on exp depth falloff
// ============================================================================

constexpr uint32_t FINALNEURAL_NEURAL_HEIGHT = 0u;
constexpr uint32_t FINALNEURAL_FEATURE_DIM = 4u;
constexpr uint32_t FINALNEURAL_FEATURE_DIM_PADDED = padded_dim_compiletime<FINALNEURAL_FEATURE_DIM, 16>::value;
constexpr float ct_sqrt(float x) { float c = x; for (int i = 0; i < 20; ++i) c = 0.5f * (c + x / c); return c; }
constexpr float FINALNEURAL_INV_SQRT_FEATURE_DIM = 1.f / ct_sqrt((float)FINALNEURAL_FEATURE_DIM);
constexpr int FINALNEURAL_SH_ORDER = 1;
constexpr int FINALNEURAL_SH_COEFF_COUNT = (FINALNEURAL_SH_ORDER + 1) * (FINALNEURAL_SH_ORDER + 1);
#define FINALNEURAL_USE_REFLECTION 1
constexpr float FINALNEURAL_NODE_LR = 0.02f;
constexpr float FINALNEURAL_ADAM_BETA1 = 0.9f;
constexpr float FINALNEURAL_ADAM_BETA2 = 0.999f;
constexpr float FINALNEURAL_ADAM_EPS = 1e-10f;
// constexpr float FINALNEURAL_NODE_WEIGHT_DECAY = 0.0001f;
constexpr float FINALNEURAL_I_HAT_CLAMP = 1e30f;
#define FINALNEURAL_NORM_EPS_SQ 1e-12f
constexpr int FINALNEURAL_TRAIN_LOSS_SCALE = 128;
constexpr int FINALNEURAL_BATCH_PER_FRAME = 4;
constexpr int FINALNEURAL_MIN_TRAIN_BATCH_SIZE = 5000;
constexpr int FINALNEURAL_MAX_INFERENCE_NUM = 1920 * 1080;
#define FINALNEURAL_DISABLE_TRAINING 0
#define FINALNEURAL_USE_GUARDS 0  // 0 = remove all NaN/inf guards at compile-time; 1 = enable guards with stats
constexpr int FINALNEURAL_NODE_FEATURE_INITIALIZATION = 1; // 1->normal, 0->zero
constexpr float FINALNEURAL_ALPHA_DEPTH_EXP_FALLOFF_BETA = 0.90f;

#endif // LIGHTSAMPLERS_CONSTANTS_H