// lightsampler_finalneural.cpp
// FinalNeuralSampler: Simplified EpicNeuralSampler with only contribution mode 9
// and always-on exponential depth falloff.

#include <pbrt/lightsamplers.h>
#include <pbrt/lightsamplers_constants.h>

#include <pbrt/interaction.h>
#include <pbrt/lights.h>
#include <pbrt/util/check.h>
#include <pbrt/util/error.h>
#include <pbrt/util/log.h>
#include <pbrt/util/math.h>
#include <pbrt/util/memory.h>
#include <pbrt/util/sampling.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/sh.h>
#include <pbrt/wavefront/workitems.h>
#include <pbrt/wavefront/train.h>
#include <pbrt/gpu/util.h>
#include <pbrt/util/lightsampler_util.h>

#include <tiny-cuda-nn/gpu_matrix.h>
#include <tiny-cuda-nn/gpu_memory.h>
#include <tiny-cuda-nn/common.h>
#include <tiny-cuda-nn/network.h>
#include <tiny-cuda-nn/optimizer.h>
#include <tiny-cuda-nn/trainer.h>
#include <tiny-cuda-nn/network_with_input_encoding.h>

#include <thrust/reduce.h>
#include <thrust/execution_policy.h>

#include <cstdint>
#include <vector>
#include <fstream>
#include <iostream>
#include <filesystem>
#include <random>
#include <algorithm>

namespace pbrt {

    using nlohmann::json;
    using precision_t = tcnn::network_precision_t;
    using namespace tcnn;
    template <typename T>
    using GPUMatrix = tcnn::GPUMatrix<T, tcnn::MatrixLayout::ColumnMajor>;

    // ==================== Guard tracking ====================
#if FINALNEURAL_USE_GUARDS
    enum FinalNeuralGuard {
        GUARD_EVALORSAMPLE_EI_NAN = 0,   // EvalOrSample: e_i NaN/inf → zeroed
        GUARD_SAMPLE_EI_NAN,              // Sample: e_i NaN → heuristic fallback
        GUARD_SAMPLE_P_LEFT,              // Sample: APB invalid → H_left fallback
        GUARD_PMF_EI_NAN,                 // PMF: e_i NaN → heuristic fallback
        GUARD_PMF_P_LEFT,                 // PMF: APB invalid → H_left fallback
        GUARD_TRAIN_FP16_OVERFLOW,        // TrainStep: fp16 overflow → skip sample
        GUARD_TRAIN_APB_BREAK,            // TrainStep: APB invalid → break traversal
        GUARD_TRAIN_PTAKEN_BREAK,         // TrainStep: P_taken <= 0 → break traversal
        GUARD_TRAIN_LOSS_NAN,             // TrainStep: sampleLoss NaN → skip
        GUARD_TRAIN_GRAD_NAN,             // TrainStep: gradient NaN → zeroed
        GUARD_ADAM_NAN_SKIP,              // FrameEnd: Adam gradient NaN → skip
        GUARD_COUNT
    };
    static GPUMemory<uint32_t> FinalNeuralSampler_guardCountsBuffer;
    static uint64_t FinalNeuralSampler_guardCumulative[GUARD_COUNT] = {};
    static uint64_t FinalNeuralSampler_guardFrames = 0;
#endif

    // Static network state
    static std::shared_ptr<NetworkWithInputEncoding<precision_t>> FinalNeuralSampler_network;
    static std::shared_ptr<tcnn::Optimizer<precision_t>> FinalNeuralSampler_optimizer;
    static std::shared_ptr<tcnn::Loss<precision_t>> FinalNeuralSampler_loss;
    static std::shared_ptr<tcnn::Trainer<float, precision_t, precision_t>> FinalNeuralSampler_trainer;

    static GPUMemory<precision_t> FinalNeuralSampler_trainOutputBuffer;
    static GPUMemory<precision_t> FinalNeuralSampler_gradientOutputBuffer;
    static GPUMemory<float> FinalNeuralSampler_lossBuffer;
    static GPUMemory<float> FinalNeuralSampler_inferenceOutputBuffer;
#if FINALNEURAL_USE_GUARDS
    static GPUMemory<uint32_t> FinalNeuralSampler_corruptCountBuffer;
    static GPUMemory<uint32_t> FinalNeuralSampler_lossNaNCountBuffer;
#endif
    static GPUMemory<uint32_t> FinalNeuralSampler_pixelIndexToOutputIndexBuffer;

    // ==================== Constructor / Destructor ====================

    FinalNeuralSampler::FinalNeuralSampler(pstd::span<const Light> lights, int maxQueueSize,
        const Bounds3f& sceneBounds, Vector2i resolution, Allocator alloc,
        const std::string& importanceFunctionName)
    : lightTree(lights, alloc), sceneBounds(sceneBounds), maxQueueSize(maxQueueSize),
      trainPixelStride(1),
      nodeSHCoeffs(nullptr), nFeatureNodes(0),
      nodeSHCoeffsGrad(nullptr), nodeSHCoeffsM(nullptr), nodeSHCoeffsV(nullptr), adamStep(0),
      pixelIndexToOutputIndex(nullptr), inferenceOutputPtr(nullptr)
#if FINALNEURAL_USE_GUARDS
      , guardCountsPtr(nullptr)
#endif
    {
        importanceFunction = ImportanceFunction::Create(importanceFunctionName, alloc);

        const size_t nTotalNodes = lightTree.nodes.size();
        nFeatureNodes = nTotalNodes;

        // Allocate SH coefficient GPU memory
        const size_t shFloatsPerNode = FINALNEURAL_FEATURE_DIM * FINALNEURAL_SH_COEFF_COUNT;
        CUDA_CHECK(cudaMalloc(&nodeSHCoeffs, nFeatureNodes * shFloatsPerNode * sizeof(float)));

        // Initialize SH coefficients
        if constexpr (FINALNEURAL_NODE_FEATURE_INITIALIZATION == 0) {
            CUDA_CHECK(cudaMemset(nodeSHCoeffs, 0, nFeatureNodes * shFloatsPerNode * sizeof(float)));
        } else {
            std::vector<float> hostSHCoeffs(nFeatureNodes * shFloatsPerNode, 0.f);

            std::random_device rd;
            std::mt19937 gen(rd());
            const float initStd = 0.1f;
            std::normal_distribution<float> dist(0.f, initStd);

            for (int ni = 0; ni < nFeatureNodes; ni++) {
                if constexpr (FINALNEURAL_NODE_FEATURE_INITIALIZATION == 1) {
                    for (size_t j = 0; j < shFloatsPerNode; j++)
                        hostSHCoeffs[ni * shFloatsPerNode + j] = dist(gen);
                } else {
                    if (lightTree.nodes[ni].isLeaf) {
                        for (size_t j = 0; j < shFloatsPerNode; j++)
                            hostSHCoeffs[ni * shFloatsPerNode + j] = dist(gen);
                    }
                }
            }

            CUDA_CHECK(cudaMemcpy(nodeSHCoeffs, hostSHCoeffs.data(),
                                  nFeatureNodes * shFloatsPerNode * sizeof(float), cudaMemcpyHostToDevice));
        }

        // Adam optimizer buffers
        const size_t totalSHFloats = nFeatureNodes * shFloatsPerNode;
        CUDA_CHECK(cudaMalloc(&nodeSHCoeffsGrad, totalSHFloats * sizeof(float)));
        CUDA_CHECK(cudaMemset(nodeSHCoeffsGrad, 0, totalSHFloats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&nodeSHCoeffsM, totalSHFloats * sizeof(float)));
        CUDA_CHECK(cudaMemset(nodeSHCoeffsM, 0, totalSHFloats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&nodeSHCoeffsV, totalSHFloats * sizeof(float)));
        CUDA_CHECK(cudaMemset(nodeSHCoeffsV, 0, totalSHFloats * sizeof(float)));

        // Pixel index to output index buffer
        FinalNeuralSampler_pixelIndexToOutputIndexBuffer = GPUMemory<uint32_t>(FINALNEURAL_MAX_INFERENCE_NUM);
        pixelIndexToOutputIndex = FinalNeuralSampler_pixelIndexToOutputIndexBuffer.data();

        // Inference output buffer
        FinalNeuralSampler_inferenceOutputBuffer = GPUMemory<float>(FINALNEURAL_FEATURE_DIM * FINALNEURAL_MAX_INFERENCE_NUM);
        inferenceOutputPtr = FinalNeuralSampler_inferenceOutputBuffer.data();

        // Training buffers
        FinalNeuralSampler_trainOutputBuffer = GPUMemory<precision_t>(FINALNEURAL_FEATURE_DIM_PADDED * TRAIN_BATCH_SIZE);
        FinalNeuralSampler_gradientOutputBuffer = GPUMemory<precision_t>(FINALNEURAL_FEATURE_DIM_PADDED * TRAIN_BATCH_SIZE);
        FinalNeuralSampler_lossBuffer = GPUMemory<float>(TRAIN_BATCH_SIZE);
#if FINALNEURAL_USE_GUARDS
        FinalNeuralSampler_corruptCountBuffer = GPUMemory<uint32_t>(1);
        FinalNeuralSampler_lossNaNCountBuffer = GPUMemory<uint32_t>(1);
#endif

#if FINALNEURAL_USE_GUARDS
        FinalNeuralSampler_guardCountsBuffer = GPUMemory<uint32_t>(GUARD_COUNT);
        CUDA_CHECK(cudaMemset(FinalNeuralSampler_guardCountsBuffer.data(), 0, GUARD_COUNT * sizeof(uint32_t)));
        guardCountsPtr = FinalNeuralSampler_guardCountsBuffer.data();
#endif

        // Initialize tiny-cuda-nn network
        auto loadJson = [](const std::string& filepath) -> json {
            if (!std::filesystem::exists(filepath)) {
                LOG_FATAL("Cannot locate file at %s", filepath.c_str());
                return {};
            }
            std::ifstream f(filepath);
            if (f.fail()) {
                LOG_FATAL("Failed to read JSON file at %s", filepath.c_str());
                return {};
            }
            return json::parse(f, nullptr, true, true);
        };

        std::string configPath = "common/configs/finalneural.json";
        json fullConfig = loadJson(configPath);
        json config = fullConfig["nn"];
        LOG_VERBOSE("FinalNeuralSampler: Loaded config from %s", configPath.c_str());

        // Read runtime-configurable parameters from JSON "params" section
        json params = fullConfig.value("params", json::object());
        runtimeNodeLR = params.value("node_lr", (float)FINALNEURAL_NODE_LR);
        runtimeDepthExpBeta = params.value("depth_exp_beta", (float)FINALNEURAL_ALPHA_DEPTH_EXP_FALLOFF_BETA);
        LOG_VERBOSE("FinalNeuralSampler: params node_lr=%.4f, depth_exp_beta=%.3f",
                    runtimeNodeLR, runtimeDepthExpBeta);

        json& encoding_config = config["encoding"];
        json& optimizer_config = config["optimizer"];
        json& network_config = config["network"];
        json& loss_config = config["loss"];

        FinalNeuralSampler_loss.reset(create_loss<precision_t>(loss_config));
        FinalNeuralSampler_optimizer.reset(create_optimizer<precision_t>(optimizer_config));

        FinalNeuralSampler_network = std::make_shared<NetworkWithInputEncoding<precision_t>>(
            NEURAL_INPUT_DIM, FINALNEURAL_FEATURE_DIM, encoding_config, network_config);

        FinalNeuralSampler_trainer = std::make_shared<Trainer<float, precision_t, precision_t>>(
            FinalNeuralSampler_network, FinalNeuralSampler_optimizer, FinalNeuralSampler_loss, 7272);

        LOG_VERBOSE("FinalNeuralSampler: Network padded output width=%d, n_params=%d",
                    FinalNeuralSampler_network->padded_output_width(),
                    FinalNeuralSampler_network->n_params());

        FinalNeuralSampler_trainer->initialize_params();
        cudaDeviceSynchronize();

        LOG_VERBOSE("FinalNeuralSampler: Initialized with %d feature nodes (all depths), featureDim=%d, shOrder=%d, shCoeffs=%d, importance=%s",
                    nFeatureNodes, FINALNEURAL_FEATURE_DIM,
                    FINALNEURAL_SH_ORDER, FINALNEURAL_SH_COEFF_COUNT, importanceFunctionName.c_str());
    }

    FinalNeuralSampler::~FinalNeuralSampler() {
        if (nodeSHCoeffs) cudaFree(nodeSHCoeffs);
        if (nodeSHCoeffsGrad) cudaFree(nodeSHCoeffsGrad);
        if (nodeSHCoeffsM) cudaFree(nodeSHCoeffsM);
        if (nodeSHCoeffsV) cudaFree(nodeSHCoeffsV);
    }

    // ==================== SH helpers ====================

    PBRT_CPU_GPU inline void FinalNeuralSampler::evaluateNodeFeature(
        int fIdx, Vector3f dir, float* outFeature) const {
        constexpr int DC = FINALNEURAL_FEATURE_DIM / 4;
        float4* out4 = (float4*)outFeature;

        float basis[FINALNEURAL_SH_COEFF_COUNT];
        EvalSHBasisAll(FINALNEURAL_SH_ORDER, dir, basis);

        // [SH][dim] layout with float4 wrapping on dim
        const float4* W4 = (const float4*)nodeSHCoeffs + fIdx * FINALNEURAL_SH_COEFF_COUNT * DC;

        for (int dc = 0; dc < DC; dc++)
            out4[dc] = make_float4(0.f, 0.f, 0.f, 0.f);

        #pragma unroll
        for (int k = 0; k < FINALNEURAL_SH_COEFF_COUNT; k++) {
            float b = basis[k];
            const float4* Wk = W4 + k * DC;
            #pragma unroll
            for (int dc = 0; dc < DC; dc++) {
                out4[dc].x += Wk[dc].x * b;
                out4[dc].y += Wk[dc].y * b;
                out4[dc].z += Wk[dc].z * b;
                out4[dc].w += Wk[dc].w * b;
            }
        }
    }

    PBRT_CPU_GPU inline Vector3f FinalNeuralSampler::computeDirectionToNode(
        int childNodeIndex, Point3f p) const {
        const LightBVHNode* child = &lightTree.nodes[childNodeIndex];
        Bounds3f bounds = child->lightBounds.Bounds(lightTree.allLightBounds);
        Point3f centroid = (bounds.pMin + bounds.pMax) * 0.5f;
        Vector3f d = p - centroid;
        Float len = Length(d);
        if (len < 1e-10f) return Vector3f(0, 1, 0);
        return d / len;
    }

    // ==================== EvalOrSample ====================

    void FinalNeuralSampler::EvalOrSample(const float* inputBuffer, const int32_t* pixelIndexBuffer,
                                           const float* residualInfoBuffer, int size) {
        if (!FinalNeuralSampler_network) LOG_FATAL("FinalNeuralSampler network not initialized!");
        if (size == 0) return;

#if FINALNEURAL_USE_GUARDS
        CUDA_CHECK(cudaMemset(FinalNeuralSampler_guardCountsBuffer.data(), 0, GUARD_COUNT * sizeof(uint32_t)));
#endif

        constexpr uint16_t residualInfoDim = sizeof(LightSamplerResidualInfo) / sizeof(float);
        static_assert(residualInfoDim >= 9, "residualInfo must have at least 9 floats (p,n,wo)");

        GPUParallelFor("FinalNeuralSampler::EvalOrSample prepareInput", size, [=] PBRT_GPU(int index) {
            if (index >= size) return;
            const float* residualInfo = residualInfoBuffer + index * residualInfoDim;
            const Normal3f n(residualInfo[3], residualInfo[4], residualInfo[5]);
            Vector3f dir(residualInfo[6], residualInfo[7], residualInfo[8]);

            #if (FINALNEURAL_USE_REFLECTION == 1)
                Float cosTheta = Dot(dir, Vector3f(n));
                dir = 2.f * cosTheta * Vector3f(n) - dir;
            #endif
            dir = Normalize(dir);

            float* input = (float*)(inputBuffer + index * NEURAL_INPUT_DIM);
            input[5] = dir.x;
            input[6] = dir.y;
            input[7] = dir.z;
        });

        int paddedBatchSize = next_multiple(size, 128);
        GPUMatrix<float> networkInputs((float*)inputBuffer, NEURAL_INPUT_DIM, paddedBatchSize);
        GPUMatrix<float> networkOutputs(inferenceOutputPtr, FINALNEURAL_FEATURE_DIM, paddedBatchSize);

        {
            auto events = GetProfilerEvents("FinalNeuralSampler::EvalOrSample Inference");
            cudaEventRecord(events.first);
            FinalNeuralSampler_network->inference(networkInputs, networkOutputs);
            cudaEventRecord(events.second);
        }

        const uint32_t featureDim = FINALNEURAL_FEATURE_DIM;
        GPUParallelFor("FinalNeuralSampler::EvalOrSample postProcess", size, [=] PBRT_GPU(int index) {
            if (index >= size) return;
            const int32_t pixelIndex = pixelIndexBuffer[index];
            float* networkOutputsi = inferenceOutputPtr + index * FINALNEURAL_FEATURE_DIM;

            // GUARD: EvalOrSample e_i NaN/inf
#if FINALNEURAL_USE_GUARDS
            {
                float* e_i = networkOutputsi;
                bool e_i_corrupt = false;
                for (uint32_t d = 0; d < featureDim; d++) {
                    if (isnan(e_i[d]) || isinf(e_i[d])) { e_i_corrupt = true; break; }
                }
                if (e_i_corrupt) {
                    atomicAdd(&guardCountsPtr[GUARD_EVALORSAMPLE_EI_NAN], 1u);
                    for (uint32_t d = 0; d < featureDim; d++)
                        e_i[d] = 0.f;
                }
            }
#endif

            pixelIndexToOutputIndex[pixelIndex] = index;
        });
    }

    // ==================== Sample ====================

    PBRT_CPU_GPU
    pstd::optional<SampledLight> FinalNeuralSampler::Sample(const LightSampleContext &ctx, Float u) const {
        Float pInfinite = lightTree.pInfinite();

        if (u < pInfinite) {
            u /= pInfinite;
            int index = std::min<int>(u * lightTree.infiniteLights.size(), lightTree.infiniteLights.size() - 1);
            Float pmf = pInfinite / lightTree.infiniteLights.size();
            return SampledLight{lightTree.infiniteLights[index], pmf};
        }

        if (lightTree.nodes.empty())
            return {};

        u = std::min<Float>((u - pInfinite) / (1 - pInfinite), OneMinusEpsilon);

        Point3f p = ctx.p();
        Normal3f n = ctx.ns;
        const int32_t pixelIndex = ctx.pixelIndex;
        const uint32_t outputIndex = pixelIndexToOutputIndex[pixelIndex];
        const float* networkOutputsi = inferenceOutputPtr + outputIndex * FINALNEURAL_FEATURE_DIM;
        const float* e_i = networkOutputsi; // e_i is at the start (no top-level logits)

        // GUARD: Sample e_i NaN → heuristic fallback
#if FINALNEURAL_USE_GUARDS
        bool neuralNaN = false;
        for (uint32_t i = 0; i < FINALNEURAL_FEATURE_DIM; i++) {
            if (isnan(e_i[i]) || isinf(e_i[i])) {
                neuralNaN = true;
                break;
            }
        }

        if (neuralNaN) {
            #ifdef __CUDA_ARCH__
            atomicAdd(&guardCountsPtr[GUARD_SAMPLE_EI_NAN], 1u);
            #endif
            // Fallback: use pure heuristic traversal from root
            Float pmf_heuristic = 1 - pInfinite;
            int nodeIndex_fb = 0;
            while (true) {
                LightBVHNode fbnode = lightTree.nodes[nodeIndex_fb];
                if (!fbnode.isLeaf) {
                    const LightBVHNode* c0 = &lightTree.nodes[nodeIndex_fb + 1];
                    const LightBVHNode* c1 = &lightTree.nodes[fbnode.childOrLightIndex];
                    Float H_l;
                    if (!importanceFunction.compute(p, n, lightTree.allLightBounds,
                                                    c0->lightBounds, c1->lightBounds, H_l))
                        return {};
                    Float ci[2] = {H_l, 1.f - H_l};
                    Float nodePMF;
                    int child = SampleDiscrete(ci, u, &nodePMF, &u);
                    pmf_heuristic *= nodePMF;
                    nodeIndex_fb = (child == 0) ? (nodeIndex_fb + 1) : fbnode.childOrLightIndex;
                } else {
                    if (nodeIndex_fb > 0)
                        return SampledLight{lightTree.bvhLights[fbnode.childOrLightIndex], pmf_heuristic};
                    return {};
                }
            }
        }
#endif

        // Feature-driven traversal from root
        constexpr int DC = FINALNEURAL_FEATURE_DIM / 4;
        const float4* e4 = (const float4*)e_i;
        Float pmf = 1 - pInfinite;
        int nodeIndex = 0;
        float depthFalloff = 1.f;

        while (true) {
            LightBVHNode node = lightTree.nodes[nodeIndex];
            if (!node.isLeaf) {
                const LightBVHNode* child0 = &lightTree.nodes[nodeIndex + 1];
                const LightBVHNode* child1 = &lightTree.nodes[node.childOrLightIndex];

                Float H_left;
                if (!importanceFunction.compute(p, n, lightTree.allLightBounds,
                                                child0->lightBounds, child1->lightBounds, H_left))
                    return {};

                constexpr Float H_EPS = 1e-4f;
                H_left = Clamp(H_left, H_EPS, 1.f - H_EPS);

                // Compute SH-based features for both children (float4 layout)
                const int fIdxL = nodeIndex + 1;
                const int fIdxR = node.childOrLightIndex;

                Vector3f dirL = computeDirectionToNode(nodeIndex + 1, p);
                Vector3f dirR = computeDirectionToNode(node.childOrLightIndex, p);

                float4 d_L4[DC], d_R4[DC];
                evaluateNodeFeature(fIdxL, dirL, (float*)d_L4);
                evaluateNodeFeature(fIdxR, dirR, (float*)d_R4);

                // Float4 dot products with pixel feature and squared norms
                float dot_eL = 0.f, dot_eR = 0.f;
                float norm_L_sq = 0.f, norm_R_sq = 0.f;
                for (int dc = 0; dc < DC; dc++) {
                    dot_eL += d_L4[dc].x*e4[dc].x + d_L4[dc].y*e4[dc].y + d_L4[dc].z*e4[dc].z + d_L4[dc].w*e4[dc].w;
                    dot_eR += d_R4[dc].x*e4[dc].x + d_R4[dc].y*e4[dc].y + d_R4[dc].z*e4[dc].z + d_R4[dc].w*e4[dc].w;
                    norm_L_sq += d_L4[dc].x*d_L4[dc].x + d_L4[dc].y*d_L4[dc].y + d_L4[dc].z*d_L4[dc].z + d_L4[dc].w*d_L4[dc].w;
                    norm_R_sq += d_R4[dc].x*d_R4[dc].x + d_R4[dc].y*d_R4[dc].y + d_R4[dc].z*d_R4[dc].z + d_R4[dc].w*d_R4[dc].w;
                }
                const float norm_L = sqrtf(std::max(norm_L_sq, FINALNEURAL_NORM_EPS_SQ));
                const float norm_R = sqrtf(std::max(norm_R_sq, FINALNEURAL_NORM_EPS_SQ));
                const float hat_dot_eL = dot_eL / norm_L;
                const float hat_dot_eR = dot_eR / norm_R;

                // Inline contribution: P_left = A / (A + B)
                constexpr float inv_sqrt_D = FINALNEURAL_INV_SQRT_FEATURE_DIM;
                const float hp = (float)H_left;
                const float H_right = 1.f - hp;
                const float A = hp * expf(hat_dot_eL * inv_sqrt_D * depthFalloff);
                const float B = H_right * expf(hat_dot_eR * inv_sqrt_D * depthFalloff);
                const float APB = A + B;
                // GUARD: Sample P_left APB fallback
#if FINALNEURAL_USE_GUARDS
                float P_left;
                if (APB > 0.f && !isnan(APB)) {
                    P_left = A / APB;
                } else {
                    #ifdef __CUDA_ARCH__
                    atomicAdd(&guardCountsPtr[GUARD_SAMPLE_P_LEFT], 1u);
                    #endif
                    P_left = (float)H_left;
                }
#else
                const float P_left = A / APB;
#endif

                int child;
                Float nodePMF;
                if (u < P_left) {
                    child = 0;
                    nodePMF = P_left;
                    u /= P_left;
                } else {
                    child = 1;
                    nodePMF = 1.f - P_left;
                    u = (u - P_left) / (1.f - P_left);
                }
                pmf *= nodePMF;
                nodeIndex = (child == 0) ? (nodeIndex + 1) : node.childOrLightIndex;
                depthFalloff *= runtimeDepthExpBeta;
            } else {
                if (nodeIndex > 0)
                    return SampledLight{lightTree.bvhLights[node.childOrLightIndex], pmf};
                return {};
            }
        }
    }

    // ==================== PMF ====================

    PBRT_CPU_GPU
    Float FinalNeuralSampler::PMF(const LightSampleContext &ctx, Light light) const {
        if (!lightTree.lightToBitTrail.HasKey(light))
            return 1.f / (lightTree.infiniteLights.size() + (lightTree.nodes.empty() ? 0 : 1));

        const int32_t pixelIndex = ctx.pixelIndex;
        const uint32_t outputIndex = pixelIndexToOutputIndex[pixelIndex];
        const float* networkOutputsi = inferenceOutputPtr + outputIndex * FINALNEURAL_FEATURE_DIM;
        const float* e_i = networkOutputsi;

        // GUARD: PMF e_i NaN → heuristic fallback
#if FINALNEURAL_USE_GUARDS
        bool neuralNaN = false;
        for (uint32_t i = 0; i < FINALNEURAL_FEATURE_DIM; i++) {
            if (isnan(e_i[i]) || isinf(e_i[i])) {
                neuralNaN = true;
                break;
            }
        }

        if (neuralNaN) {
            #ifdef __CUDA_ARCH__
            atomicAdd(&guardCountsPtr[GUARD_PMF_EI_NAN], 1u);
            #endif
            // Fallback: compute heuristic-only PMF
            uint32_t bitTrail_fb = lightTree.lightToBitTrail[light];
            Point3f p = ctx.p();
            Normal3f n_fb = ctx.ns;
            Float pInfinite = Float(lightTree.infiniteLights.size()) /
                              Float(lightTree.infiniteLights.size() + (lightTree.nodes.empty() ? 0 : 1));
            Float pmf_fb = 1 - pInfinite;
            int nodeIndex_fb = 0;
            while (true) {
                const LightBVHNode* nd = &lightTree.nodes[nodeIndex_fb];
                if (nd->isLeaf) return pmf_fb;
                const LightBVHNode* c0 = &lightTree.nodes[nodeIndex_fb + 1];
                const LightBVHNode* c1 = &lightTree.nodes[nd->childOrLightIndex];
                Float prob0;
                if (!importanceFunction.compute(p, n_fb, lightTree.allLightBounds,
                                                c0->lightBounds, c1->lightBounds, prob0))
                    return 0.f;
                Float ci[2] = {prob0, 1 - prob0};
                pmf_fb *= ci[bitTrail_fb & 1] / (ci[0] + ci[1]);
                nodeIndex_fb = (bitTrail_fb & 1) ? nd->childOrLightIndex : (nodeIndex_fb + 1);
                bitTrail_fb >>= 1;
            }
        }
#endif

        uint32_t bitTrail = lightTree.lightToBitTrail[light];
        Point3f p = ctx.p();
        Normal3f n = ctx.ns;
        constexpr int DC = FINALNEURAL_FEATURE_DIM / 4;
        const float4* e4 = (const float4*)e_i;
        Float pmf = 1 - lightTree.pInfinite();
        int nodeIndex = 0;
        float depthFalloff = 1.f;

        while (true) {
            const LightBVHNode* node = &lightTree.nodes[nodeIndex];
            if (node->isLeaf) {
                DCHECK_EQ(light, lightTree.bvhLights[node->childOrLightIndex]);
                return pmf;
            }

            const LightBVHNode* child0 = &lightTree.nodes[nodeIndex + 1];
            const LightBVHNode* child1 = &lightTree.nodes[node->childOrLightIndex];

            Float H_left;
            if (!importanceFunction.compute(p, n, lightTree.allLightBounds,
                                            child0->lightBounds, child1->lightBounds, H_left))
                return 0.f;

            constexpr Float H_EPS = 1e-4f;
            H_left = Clamp(H_left, H_EPS, 1.f - H_EPS);

            const int fIdxL = nodeIndex + 1;
            const int fIdxR = node->childOrLightIndex;

            Vector3f dirL = computeDirectionToNode(nodeIndex + 1, p);
            Vector3f dirR = computeDirectionToNode(node->childOrLightIndex, p);

            float4 d_L4[DC], d_R4[DC];
            evaluateNodeFeature(fIdxL, dirL, (float*)d_L4);
            evaluateNodeFeature(fIdxR, dirR, (float*)d_R4);

            float dot_eL = 0.f, dot_eR = 0.f;
            float norm_L_sq = 0.f, norm_R_sq = 0.f;
            #pragma unroll
            for (int dc = 0; dc < DC; dc++) {
                dot_eL += d_L4[dc].x*e4[dc].x + d_L4[dc].y*e4[dc].y + d_L4[dc].z*e4[dc].z + d_L4[dc].w*e4[dc].w;
                dot_eR += d_R4[dc].x*e4[dc].x + d_R4[dc].y*e4[dc].y + d_R4[dc].z*e4[dc].z + d_R4[dc].w*e4[dc].w;
                norm_L_sq += d_L4[dc].x*d_L4[dc].x + d_L4[dc].y*d_L4[dc].y + d_L4[dc].z*d_L4[dc].z + d_L4[dc].w*d_L4[dc].w;
                norm_R_sq += d_R4[dc].x*d_R4[dc].x + d_R4[dc].y*d_R4[dc].y + d_R4[dc].z*d_R4[dc].z + d_R4[dc].w*d_R4[dc].w;
            }
            const float norm_L = sqrtf(std::max(norm_L_sq, FINALNEURAL_NORM_EPS_SQ));
            const float norm_R = sqrtf(std::max(norm_R_sq, FINALNEURAL_NORM_EPS_SQ));
            const float hat_dot_eL = dot_eL / norm_L;
            const float hat_dot_eR = dot_eR / norm_R;

            constexpr float inv_sqrt_D = FINALNEURAL_INV_SQRT_FEATURE_DIM;
            const float hp = (float)H_left;
            const float H_right = 1.f - hp;
            const float A = hp * expf(hat_dot_eL * inv_sqrt_D * depthFalloff);
            const float B = H_right * expf(hat_dot_eR * inv_sqrt_D * depthFalloff);
            const float APB = A + B;
            // GUARD: PMF P_left APB fallback
#if FINALNEURAL_USE_GUARDS
            float P_left;
            if (APB > 0.f && !isnan(APB)) {
                P_left = A / APB;
            } else {
                #ifdef __CUDA_ARCH__
                atomicAdd(&guardCountsPtr[GUARD_PMF_P_LEFT], 1u);
                #endif
                P_left = (float)H_left;
            }
#else
            const float P_left = A / APB;
#endif
            int taken = bitTrail & 1;
            if (taken == 0)
                pmf *= P_left;
            else
                pmf *= (1.f - P_left);

            nodeIndex = (taken == 0) ? (nodeIndex + 1) : node->childOrLightIndex;
            bitTrail >>= 1;
            depthFalloff *= runtimeDepthExpBeta;
        }
    }

    PBRT_CPU_GPU
    Float FinalNeuralSampler::HeuristicPMF(const LightSampleContext &ctx, Light light) const {
        return PMF(ctx, light);
    }

    // ==================== TrainStep ====================

    Float FinalNeuralSampler::TrainStep(const float* inputs, const RGB* radiances,
                                        const int32_t* lightIndices, const float* residualInfoBuffer,
                                        const float* radiancePDFs, const int32_t* pixelIndices,
                                        int size) {
        if (!FinalNeuralSampler_network) LOG_FATAL("FinalNeuralSampler network not initialized!");
        if (size == 0) return 0.f;

        #if (FINALNEURAL_DISABLE_TRAINING == 1)
            return 0.f;
        #endif

        constexpr uint16_t residualInfoDim = sizeof(LightSamplerResidualInfo) / sizeof(float);
        const int maxTrainBatches = size / TRAIN_BATCH_SIZE + 1;
        const int numTrainBatches = std::min(maxTrainBatches, FINALNEURAL_BATCH_PER_FRAME);
        const int iterOffset = (maxTrainBatches - numTrainBatches) > 0 ?
            (float)rand() / RAND_MAX * (maxTrainBatches - numTrainBatches) : 0;

        precision_t* networkOutputsPtr = FinalNeuralSampler_trainOutputBuffer.data();
        precision_t* gradientOutputsPtr = FinalNeuralSampler_gradientOutputBuffer.data();
        float* lossPtr = FinalNeuralSampler_lossBuffer.data();
#if FINALNEURAL_USE_GUARDS
        uint32_t* corruptCountPtr = FinalNeuralSampler_corruptCountBuffer.data();
#endif

        const int shCoeffCount = FINALNEURAL_SH_COEFF_COUNT;
        const int featureDim = FINALNEURAL_FEATURE_DIM;

        float loss = 0.f;

#if FINALNEURAL_USE_GUARDS
        CUDA_CHECK(cudaMemset(corruptCountPtr, 0, sizeof(uint32_t)));
        uint32_t* lossNaNCountPtr = FinalNeuralSampler_lossNaNCountBuffer.data();
        CUDA_CHECK(cudaMemset(lossNaNCountPtr, 0, sizeof(uint32_t)));
#endif

        for (int iter = iterOffset; iter < numTrainBatches + iterOffset; iter++) {
            int localBatchSize = std::min(size - iter * TRAIN_BATCH_SIZE, TRAIN_BATCH_SIZE);
            localBatchSize -= localBatchSize % 128;
            if (localBatchSize < FINALNEURAL_MIN_TRAIN_BATCH_SIZE) break;

            float* inputs_i = (float*)(inputs + iter * TRAIN_BATCH_SIZE * NEURAL_INPUT_DIM);
            RGB* radiances_i = (RGB*)(radiances + iter * TRAIN_BATCH_SIZE);
            float* radiancePDFs_i = (float*)(radiancePDFs + iter * TRAIN_BATCH_SIZE);
            int32_t* lightIndices_i = (int32_t*)(lightIndices + iter * TRAIN_BATCH_SIZE);
            const float* residualInfoBuffer_i = residualInfoBuffer + iter * TRAIN_BATCH_SIZE * residualInfoDim;
            int32_t* pixelIndices_i = (int32_t*)(pixelIndices + iter * TRAIN_BATCH_SIZE);

            // Prepare input direction
            GPUParallelFor("FinalNeuralSampler::TrainStep prepareInput", localBatchSize,
                [=] PBRT_GPU(int index) {
                    if (index >= localBatchSize) return;
                    const float* ri = residualInfoBuffer_i + index * residualInfoDim;
                    const Normal3f n(ri[3], ri[4], ri[5]);
                    Vector3f dir(ri[6], ri[7], ri[8]);

                    #if (FINALNEURAL_USE_REFLECTION == 1)
                        Float cosTheta = Dot(dir, Vector3f(n));
                        dir = 2.f * cosTheta * Vector3f(n) - dir;
                    #endif
                    dir = Normalize(dir);

                    float* input = inputs_i + index * NEURAL_INPUT_DIM;
                    input[5] = dir.x;
                    input[6] = dir.y;
                    input[7] = dir.z;
                }
            );

            GPUMatrix<float> networkInputs(inputs_i, NEURAL_INPUT_DIM, localBatchSize);
            GPUMatrix<precision_t> networkOutputs(networkOutputsPtr, FINALNEURAL_FEATURE_DIM_PADDED, localBatchSize);

            // Forward pass
            std::unique_ptr<tcnn::Context> ctx;
            {
                auto events = GetProfilerEvents("FinalNeuralSampler::TrainStep Forward");
                cudaEventRecord(events.first);
                ctx = FinalNeuralSampler_network->forward(networkInputs, &networkOutputs, false, false);
                cudaEventRecord(events.second);
            }

            if (!ctx) LOG_FATAL("FinalNeuralSampler: Context not initialized after forward pass!");

            // Compute gradients
            const float depthExpBeta = runtimeDepthExpBeta;
            GPUParallelFor("FinalNeuralSampler::TrainStep gradients", localBatchSize,
                [=] PBRT_GPU(int index) {
                    if (index >= localBatchSize) return;

                    precision_t* networkOutput = networkOutputsPtr + index * FINALNEURAL_FEATURE_DIM_PADDED;
                    precision_t* gradientData = gradientOutputsPtr + index * FINALNEURAL_FEATURE_DIM_PADDED;
                    float* lossi = lossPtr + index;

                    // Convert half to float (float4-aligned for vectorized dot products)
                    constexpr int DC = FINALNEURAL_FEATURE_DIM / 4;
                    float4 e_i4[DC];
                    float* e_i = (float*)e_i4;
                    const float4* e4 = e_i4;
                    #pragma unroll
                    for (uint32_t d = 0; d < featureDim; d++)
                        e_i[d] = (float)networkOutput[d];

                    // GUARD: TrainStep fp16 overflow
#if FINALNEURAL_USE_GUARDS
                    {
                        bool outputCorrupt = false;
                        for (uint32_t d = 0; d < featureDim; d++) {
                            if (isnan(e_i[d]) || isinf(e_i[d])) { outputCorrupt = true; break; }
                        }
                        if (outputCorrupt) {
                            atomicAdd(corruptCountPtr, 1u);
                            atomicAdd(&guardCountsPtr[GUARD_TRAIN_FP16_OVERFLOW], 1u);
                            lossi[0] = 0.f;
                            for (uint32_t i = 0; i < FINALNEURAL_FEATURE_DIM_PADDED; i++)
                                gradientData[i] = (precision_t)0;
                            return;
                        }
                    }
#endif


                    const float* ri = residualInfoBuffer_i + index * residualInfoDim;
                    Point3f p(ri[0], ri[1], ri[2]);
                    Normal3f n(ri[3], ri[4], ri[5]);

                    const Light light = lightTree.bvhLights[lightIndices_i[index]];

                    const float I_hat = Clamp(
                        (radiancePDFs_i[index] > 0.f) ?
                            radiances_i[index].Average() / radiancePDFs_i[index] : 0.f,
                        0.f, FINALNEURAL_I_HAT_CLAMP);

                    if (I_hat <= 0.f) {
                        lossi[0] = 0.f;
                        for (uint32_t i = 0; i < FINALNEURAL_FEATURE_DIM_PADDED; i++)
                            gradientData[i] = (precision_t)0;
                        return;
                    }

                    const float loss_scale = (float)FINALNEURAL_TRAIN_LOSS_SCALE / localBatchSize;
                    float sampleLoss = 0.f;

                    // SH-direction-dependent traversal from root
                    uint32_t bitTrail = lightTree.lightToBitTrail[light];
                    int nodeIndex = 0;
                    Float pInf = lightTree.pInfinite();

                    float depthFalloff = 1.f;

                    float4 grad_e4[DC];
                    for (int dc = 0; dc < DC; dc++)
                        grad_e4[dc] = make_float4(0.f, 0.f, 0.f, 0.f);

                    while (true) {
                        const LightBVHNode* node = &lightTree.nodes[nodeIndex];
                        if (node->isLeaf) break;

                        const LightBVHNode* child0 = &lightTree.nodes[nodeIndex + 1];
                        const LightBVHNode* child1 = &lightTree.nodes[node->childOrLightIndex];

                        Float H_left;
                        if (!importanceFunction.compute(p, n, lightTree.allLightBounds,
                                                        child0->lightBounds, child1->lightBounds, H_left))
                            break;

                        constexpr Float H_EPS = 1e-4f;
                        H_left = Clamp(H_left, H_EPS, 1.f - H_EPS);

                        const int fIdxL = nodeIndex + 1;
                        const int fIdxR = node->childOrLightIndex;

                        Vector3f dirL = computeDirectionToNode(nodeIndex + 1, p);
                        Vector3f dirR = computeDirectionToNode(node->childOrLightIndex, p);

                        float4 d_L4[DC], d_R4[DC];
                        evaluateNodeFeature(fIdxL, dirL, (float*)d_L4);
                        evaluateNodeFeature(fIdxR, dirR, (float*)d_R4);

                        float dot_eL = 0.f, dot_eR = 0.f;
                        float norm_L_sq = 0.f, norm_R_sq = 0.f;
                        #pragma unroll
                        for (int dc = 0; dc < DC; dc++) {
                            dot_eL += d_L4[dc].x*e4[dc].x + d_L4[dc].y*e4[dc].y + d_L4[dc].z*e4[dc].z + d_L4[dc].w*e4[dc].w;
                            dot_eR += d_R4[dc].x*e4[dc].x + d_R4[dc].y*e4[dc].y + d_R4[dc].z*e4[dc].z + d_R4[dc].w*e4[dc].w;
                            norm_L_sq += d_L4[dc].x*d_L4[dc].x + d_L4[dc].y*d_L4[dc].y + d_L4[dc].z*d_L4[dc].z + d_L4[dc].w*d_L4[dc].w;
                            norm_R_sq += d_R4[dc].x*d_R4[dc].x + d_R4[dc].y*d_R4[dc].y + d_R4[dc].z*d_R4[dc].z + d_R4[dc].w*d_R4[dc].w;
                        }
                        const float norm_L = sqrtf(std::max(norm_L_sq, FINALNEURAL_NORM_EPS_SQ));
                        const float norm_R = sqrtf(std::max(norm_R_sq, FINALNEURAL_NORM_EPS_SQ));
                        const float inv_norm_L = 1.f / norm_L;
                        const float inv_norm_R = 1.f / norm_R;

                        const float hat_dot_eL = dot_eL * inv_norm_L;
                        const float hat_dot_eR = dot_eR * inv_norm_R;

                        const float hp = (float)H_left;

                        // Inline contribution + reuse exp for gradients
                        const float H_right = 1.f - hp;
                        constexpr float inv_sqrt_D = FINALNEURAL_INV_SQRT_FEATURE_DIM;
                        const float expL = expf(hat_dot_eL * inv_sqrt_D * depthFalloff);
                        const float expR = expf(hat_dot_eR * inv_sqrt_D * depthFalloff);
                        const float A = hp * expL;
                        const float B = H_right * expR;
                        const float APB = A + B;
                        // GUARD: TrainStep APB break
#if FINALNEURAL_USE_GUARDS
                        if (!(APB > 0.f) || isnan(APB)) {
                            atomicAdd(&guardCountsPtr[GUARD_TRAIN_APB_BREAK], 1u);
                            break;
                        }
#else
                        if (!(APB > 0.f)) break;
#endif
                        const float P_left = A / APB;

                        const int taken = bitTrail & 1;
                        const float P_taken = (taken == 0) ? P_left : (1.f - P_left);

                        // GUARD: TrainStep P_taken break
#if FINALNEURAL_USE_GUARDS
                        if (!(P_taken > 0.f)) {
                            atomicAdd(&guardCountsPtr[GUARD_TRAIN_PTAKEN_BREAK], 1u);
                            break;
                        }
#else
                        if (!(P_taken > 0.f)) break;
#endif

                        sampleLoss += -I_hat * logf(P_taken);

                        const float sign = (taken == 0) ? 1.f : -1.f;

                        // Inline gradient: dP_left / d(hat_dot_eL), dP_left / d(hat_dot_eR)
                        const float APB2 = APB * APB;
                        const float dP_d_hat_dot_eL = hp * inv_sqrt_D * depthFalloff * expL * (B / APB2);
                        const float dP_d_hat_dot_eR = H_right * inv_sqrt_D * depthFalloff * expR * (-A / APB2);

                        // Unit vectors (float4)
                        float4 hat_dL4[DC], hat_dR4[DC];
                        #pragma unroll
                        for (int dc = 0; dc < DC; dc++) {
                            hat_dL4[dc] = make_float4(d_L4[dc].x * inv_norm_L, d_L4[dc].y * inv_norm_L,
                                                       d_L4[dc].z * inv_norm_L, d_L4[dc].w * inv_norm_L);
                            hat_dR4[dc] = make_float4(d_R4[dc].x * inv_norm_R, d_R4[dc].y * inv_norm_R,
                                                       d_R4[dc].z * inv_norm_R, d_R4[dc].w * inv_norm_R);
                        }

                        const float weight_k = I_hat;
                        const float grad_P = -sign * weight_k / P_taken;

                        // === Gradient for e_i (float4) ===
                        if (dP_d_hat_dot_eL != 0.f || dP_d_hat_dot_eR != 0.f) {
                            float LL = grad_P * dP_d_hat_dot_eL, RR = grad_P * dP_d_hat_dot_eR;
                            #pragma unroll
                            for (int dc = 0; dc < DC; dc++) {
                                grad_e4[dc].x += LL * hat_dL4[dc].x + RR * hat_dR4[dc].x;
                                grad_e4[dc].y += LL * hat_dL4[dc].y + RR * hat_dR4[dc].y;
                                grad_e4[dc].z += LL * hat_dL4[dc].z + RR * hat_dR4[dc].z;
                                grad_e4[dc].w += LL * hat_dL4[dc].w + RR * hat_dR4[dc].w;
                            }
                        }

                        // Evaluate SH basis and accumulate SH coefficient gradients (float4 [SH][dim] layout)
                        {
                            float basis[FINALNEURAL_SH_COEFF_COUNT];
                            float4* c_L_grad4 = (float4*)nodeSHCoeffsGrad + fIdxL * shCoeffCount * DC;
                            if (dP_d_hat_dot_eL != 0.f) {
                                EvalSHBasisAll(FINALNEURAL_SH_ORDER, dirL, basis);
                                const float scale_dL = grad_P * dP_d_hat_dot_eL * inv_norm_L;
                                #pragma unroll
                                for (int k = 0; k < shCoeffCount; k++) {
                                    float AA = basis[k] * scale_dL, BB = AA * hat_dot_eL;
                                    float4* gk = c_L_grad4 + k * DC;
                                    #pragma unroll
                                    for (int dc = 0; dc < DC; dc++) {
                                        float gx = AA * e_i[dc*4+0] - BB * hat_dL4[dc].x;
                                        float gy = AA * e_i[dc*4+1] - BB * hat_dL4[dc].y;
                                        float gz = AA * e_i[dc*4+2] - BB * hat_dL4[dc].z;
                                        float gw = AA * e_i[dc*4+3] - BB * hat_dL4[dc].w;
                                        atomicAdd(&gk[dc].x, gx);
                                        atomicAdd(&gk[dc].y, gy);
                                        atomicAdd(&gk[dc].z, gz);
                                        atomicAdd(&gk[dc].w, gw);
                                    }
                                }
                            }
                            float4* c_R_grad4 = (float4*)nodeSHCoeffsGrad + fIdxR * shCoeffCount * DC;
                            if (dP_d_hat_dot_eR != 0.f) {
                                EvalSHBasisAll(FINALNEURAL_SH_ORDER, dirR, basis);
                                const float scale_dR = grad_P * dP_d_hat_dot_eR * inv_norm_R;
                                #pragma unroll
                                for (int k = 0; k < shCoeffCount; k++) {
                                    float AA = basis[k] * scale_dR, BB = AA * hat_dot_eR;
                                    float4* gk = c_R_grad4 + k * DC;
                                    #pragma unroll
                                    for (int dc = 0; dc < DC; dc++) {
                                        float gx = AA * e_i[dc*4+0] - BB * hat_dR4[dc].x;
                                        float gy = AA * e_i[dc*4+1] - BB * hat_dR4[dc].y;
                                        float gz = AA * e_i[dc*4+2] - BB * hat_dR4[dc].z;
                                        float gw = AA * e_i[dc*4+3] - BB * hat_dR4[dc].w;
                                        atomicAdd(&gk[dc].x, gx);
                                        atomicAdd(&gk[dc].y, gy);
                                        atomicAdd(&gk[dc].z, gz);
                                        atomicAdd(&gk[dc].w, gw);
                                    }
                                }
                            }
                        }

                        nodeIndex = (taken == 0) ? (nodeIndex + 1) : node->childOrLightIndex;
                        bitTrail >>= 1;
                        depthFalloff *= depthExpBeta;
                    }

                    lossi[0] = sampleLoss;

                    // GUARD: TrainStep sampleLoss NaN/inf
#if FINALNEURAL_USE_GUARDS
                    if (!(sampleLoss == sampleLoss) || isinf(sampleLoss)) {
                        atomicAdd(lossNaNCountPtr, 1u);
                        atomicAdd(&guardCountsPtr[GUARD_TRAIN_LOSS_NAN], 1u);
                        lossi[0] = 0.f;
                        for (uint32_t i = 0; i < FINALNEURAL_FEATURE_DIM_PADDED; i++)
                            gradientData[i] = (precision_t)0;
                    }
#endif

                    // Write gradient for MLP backward pass (from float4 grad_e4)
                    {
                        const float* grad_e = (const float*)grad_e4;
                        #pragma unroll
                        for (uint32_t d = 0; d < featureDim; d++) {
                            float gradVal = grad_e[d] * loss_scale;
                            gradVal = Clamp(gradVal, -65504.f, 65504.f);
                            // GUARD: TrainStep gradient NaN/inf
#if FINALNEURAL_USE_GUARDS
                            if (isnan(gradVal) || isinf(gradVal)) {
                                atomicAdd(&guardCountsPtr[GUARD_TRAIN_GRAD_NAN], 1u);
                                gradVal = 0.f;
                            }
#else
                            if (isnan(gradVal) || isinf(gradVal)) gradVal = 0.f;
#endif
                            gradientData[d] = (precision_t)gradVal;
                        }
                    }
                    for (uint32_t d = FINALNEURAL_FEATURE_DIM; d < FINALNEURAL_FEATURE_DIM_PADDED; d++)
                        gradientData[d] = (precision_t)0;
                }
            );

            // Backward pass
            GPUMatrix<precision_t> dL_doutput(gradientOutputsPtr, FINALNEURAL_FEATURE_DIM_PADDED, localBatchSize);
            {
                auto events = GetProfilerEvents("FinalNeuralSampler::TrainStep Backward");
                cudaEventRecord(events.first);
                FinalNeuralSampler_network->backward(nullptr, *ctx, networkInputs, networkOutputs,
                                                       dL_doutput, nullptr, false, EGradientMode::Accumulate);
                cudaEventRecord(events.second);
            }

            // Loss reduction
            {
                auto events = GetProfilerEvents("FinalNeuralSampler::TrainStep LossReduction");
                cudaEventRecord(events.first);
                loss += thrust::reduce(thrust::device, lossPtr, lossPtr + localBatchSize, 0.f,
                                       thrust::plus<float>()) / localBatchSize;
                cudaEventRecord(events.second);
            }
        }

#if FINALNEURAL_USE_GUARDS
        uint32_t corruptCount = 0;
        CUDA_CHECK(cudaMemcpy(&corruptCount, FinalNeuralSampler_corruptCountBuffer.data(),
                              sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (corruptCount > 0)
            LOG_VERBOSE("FinalNeuralSampler::TrainStep: %u/%d samples skipped (fp16 overflow in network output)",
                        corruptCount, size);

        {
            uint32_t lossNaNCount = 0;
            CUDA_CHECK(cudaMemcpy(&lossNaNCount, FinalNeuralSampler_lossNaNCountBuffer.data(),
                                  sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (lossNaNCount > 0)
                LOG_VERBOSE("FinalNeuralSampler::TrainStep: %u/%d samples had NaN sampleLoss (skipped)",
                            lossNaNCount, size);
        }
#endif

        return numTrainBatches > 0 ? loss / numTrainBatches : 0.f;
    }

    // ==================== ZeroGradients ====================

    void FinalNeuralSampler::ZeroGradients() {
        if (!FinalNeuralSampler_network) return;

        #if (FINALNEURAL_DISABLE_TRAINING == 1)
            return;
        #endif

        const int featureDim = FINALNEURAL_FEATURE_DIM;
        const int shCoeffCount = FINALNEURAL_SH_COEFF_COUNT;

        CUDA_CHECK(cudaMemset(FinalNeuralSampler_trainer->param_gradients(), 0,
                    FinalNeuralSampler_network->n_params() * sizeof(precision_t)));
        CUDA_CHECK(cudaMemset(nodeSHCoeffsGrad, 0,
                    nFeatureNodes * featureDim * shCoeffCount * sizeof(float)));
    }

    // ==================== FrameEnd ====================

    void FinalNeuralSampler::FrameEnd() {
        if (!FinalNeuralSampler_network) return;

        #if (FINALNEURAL_DISABLE_TRAINING == 1)
            return;
        #endif

        // Apply optimizer step for pixel MLP
        {
            auto events = GetProfilerEvents("FinalNeuralSampler::FrameEnd OptimizerStep");
            cudaEventRecord(events.first);
            FinalNeuralSampler_trainer->optimizer_step(FINALNEURAL_TRAIN_LOSS_SCALE);
            cudaEventRecord(events.second);
        }

        // Apply Adam optimizer to SH coefficients
        adamStep++;
        {
            auto events = GetProfilerEvents("FinalNeuralSampler::FrameEnd AdamUpdate");
            cudaEventRecord(events.first);
            const int totalSHFloats = nFeatureNodes * FINALNEURAL_FEATURE_DIM * FINALNEURAL_SH_COEFF_COUNT; 
            const float beta1 = FINALNEURAL_ADAM_BETA1;
            const float beta2 = FINALNEURAL_ADAM_BETA2;
            const float eps = FINALNEURAL_ADAM_EPS;
            const float lr = runtimeNodeLR;
            const int t = adamStep;
            const float biasCorrection1 = 1.f - powf(beta1, (float)t);
            const float biasCorrection2 = 1.f - powf(beta2, (float)t);
            GPUParallelFor("FinalNeuralSampler::AdamUpdate", totalSHFloats,
                [=] PBRT_GPU(int index) {
                    float g = nodeSHCoeffsGrad[index];
                    // GUARD: Adam NaN/inf skip
#if FINALNEURAL_USE_GUARDS
                    if (isnan(g) || isinf(g)) {
                        atomicAdd(&guardCountsPtr[GUARD_ADAM_NAN_SKIP], 1u);
                        return;
                    }
#else
                    if (isnan(g) || isinf(g)) return;
#endif
                    float m = beta1 * nodeSHCoeffsM[index] + (1.f - beta1) * g;
                    nodeSHCoeffsM[index] = m;
                    float v = beta2 * nodeSHCoeffsV[index] + (1.f - beta2) * g * g;
                    nodeSHCoeffsV[index] = v;
                    float m_hat = m / biasCorrection1;
                    float v_hat = v / biasCorrection2;
                    float update = lr * m_hat / (sqrtf(v_hat) + eps);
                    nodeSHCoeffs[index] -= update;
                }
            );
            cudaEventRecord(events.second);
        }

        // Weight decay for SH coefficients
        // if constexpr (FINALNEURAL_NODE_WEIGHT_DECAY > 0.f) {
        //     const int totalSHFloats = nFeatureNodes * FINALNEURAL_FEATURE_DIM * FINALNEURAL_SH_COEFF_COUNT;
        //     const float decay = 1.f - FINALNEURAL_NODE_WEIGHT_DECAY;
        //     GPUParallelFor("FinalNeuralSampler::FrameEnd weightDecay", totalSHFloats,
        //         [=] PBRT_GPU(int index) {
        //             nodeSHCoeffs[index] *= decay;
        //         }
        //     );
        // }

#if FINALNEURAL_USE_GUARDS
        // Print guard statistics
        {
            FinalNeuralSampler_guardFrames++;
            uint32_t hostCounts[GUARD_COUNT];
            CUDA_CHECK(cudaMemcpy(hostCounts, FinalNeuralSampler_guardCountsBuffer.data(),
                                  GUARD_COUNT * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (int i = 0; i < GUARD_COUNT; i++)
                FinalNeuralSampler_guardCumulative[i] += hostCounts[i];

            LOG_VERBOSE("FinalNeuralSampler Guards frame=%llu: "
                "EvalEI=%u SampleEI=%u SamplePF=%u "
                "PMFEI=%u PMFPF=%u "
                "TrainFP16=%u TrainAPB=%u TrainPTaken=%u "
                "TrainLossNaN=%u TrainGradNaN=%u AdamNaN=%u | "
                "cumulative: EvalEI=%llu SampleEI=%llu SamplePF=%llu "
                "PMFEI=%llu PMFPF=%llu "
                "TrainFP16=%llu TrainAPB=%llu TrainPTaken=%llu "
                "TrainLossNaN=%llu TrainGradNaN=%llu AdamNaN=%llu",
                (unsigned long long)FinalNeuralSampler_guardFrames,
                hostCounts[GUARD_EVALORSAMPLE_EI_NAN], hostCounts[GUARD_SAMPLE_EI_NAN],
                hostCounts[GUARD_SAMPLE_P_LEFT], hostCounts[GUARD_PMF_EI_NAN],
                hostCounts[GUARD_PMF_P_LEFT], hostCounts[GUARD_TRAIN_FP16_OVERFLOW],
                hostCounts[GUARD_TRAIN_APB_BREAK], hostCounts[GUARD_TRAIN_PTAKEN_BREAK],
                hostCounts[GUARD_TRAIN_LOSS_NAN], hostCounts[GUARD_TRAIN_GRAD_NAN],
                hostCounts[GUARD_ADAM_NAN_SKIP],
                FinalNeuralSampler_guardCumulative[GUARD_EVALORSAMPLE_EI_NAN],
                FinalNeuralSampler_guardCumulative[GUARD_SAMPLE_EI_NAN],
                FinalNeuralSampler_guardCumulative[GUARD_SAMPLE_P_LEFT],
                FinalNeuralSampler_guardCumulative[GUARD_PMF_EI_NAN],
                FinalNeuralSampler_guardCumulative[GUARD_PMF_P_LEFT],
                FinalNeuralSampler_guardCumulative[GUARD_TRAIN_FP16_OVERFLOW],
                FinalNeuralSampler_guardCumulative[GUARD_TRAIN_APB_BREAK],
                FinalNeuralSampler_guardCumulative[GUARD_TRAIN_PTAKEN_BREAK],
                FinalNeuralSampler_guardCumulative[GUARD_TRAIN_LOSS_NAN],
                FinalNeuralSampler_guardCumulative[GUARD_TRAIN_GRAD_NAN],
                FinalNeuralSampler_guardCumulative[GUARD_ADAM_NAN_SKIP]);
        }
#endif
    }

    // ==================== SaveModelWeights ====================

    void FinalNeuralSampler::SaveModelWeights(const std::string &filename) const {
        if (!FinalNeuralSampler_network) LOG_FATAL("FinalNeuralSampler network not initialized!");
        if (!FinalNeuralSampler_trainer) LOG_FATAL("FinalNeuralSampler trainer not initialized!");

        std::ofstream file(filename, std::ios::binary);
        if (!file.good()) {
            LOG_ERROR("Failed to open file for saving network weights: %s", filename.c_str());
            return;
        }

        // Save MLP weights
        std::vector<float> host_weights(FinalNeuralSampler_network->n_params());
        CUDA_CHECK(cudaMemcpy(host_weights.data(), FinalNeuralSampler_trainer->params_full_precision(),
                              FinalNeuralSampler_network->n_params() * sizeof(float), cudaMemcpyDeviceToHost));
        file.write(reinterpret_cast<const char*>(host_weights.data()),
                   FinalNeuralSampler_network->n_params() * sizeof(float));

        // Save SH coefficients
        const size_t totalSHFloats = nFeatureNodes * FINALNEURAL_FEATURE_DIM * FINALNEURAL_SH_COEFF_COUNT;
        std::vector<float> host_sh_coeffs(totalSHFloats);
        CUDA_CHECK(cudaMemcpy(host_sh_coeffs.data(), nodeSHCoeffs,
                              totalSHFloats * sizeof(float), cudaMemcpyDeviceToHost));
        file.write(reinterpret_cast<const char*>(host_sh_coeffs.data()),
                   totalSHFloats * sizeof(float));

        file.close();
        LOG_VERBOSE("FinalNeuralSampler: Saved model weights to %s", filename.c_str());
    }

}  // namespace pbrt
