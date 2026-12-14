// Isolated parity probe for the native Protenix confidence head.
#include "af3/src/trunk.cuh"
#include "af3/src/diffusion.cuh"
#include "af3/src/sampler.cuh"
#include "cpp/af3/src/scores.cuh"
#include "af3/src/confidence.cuh"
#include "cpp/featurise/af3_weights.h"
#include "grad/af3conf.cuh"
#include <array>

namespace g = grad;

static g::af3::ConfidenceHead head;
static g::af3::ConfidenceSave saved;
static g::Params trainable;
static bool full_pae_training = false;

extern "C" void confidence_enable_pair_features() { head.pairFeaturesOnly = true; }

extern "C" void confidence_train_full_head(int enabled) {
  full_pae_training = enabled != 0;
}

extern "C" void confidence_set_evaluation(int enabled) {
  head.evaluationOnly = enabled != 0;
  g::setTf32(full_pae_training && !enabled);
  for (auto& block : head.blocks) {
    block.pairTrans.chunkElems = enabled || !full_pae_training ? 8 << 20 : 0;
  }
}

static std::array<g::Param*, 5> readout_params() {
  return {&head.distW, &head.distF, &head.paeLn.g, &head.paeLn.b, &head.pae.w};
}

static bool trains_pair_parameter(const std::string& name) {
  if (name == "confidence.leftTargetFeatProject" || name == "confidence.rightTargetFeatProject") return true;
  const std::string prefix = "confidence.blocks.";
  if (name.rfind(prefix, 0) != 0) return false;
  const int block = name.at(prefix.size()) - '0';
  const std::string layer = name.substr(prefix.size() + 2);
  if (layer.rfind("triangleMultiplication", 0) == 0) return block > 0;
  if (layer.rfind("pairAttention1.", 0) == 0) return block == 3;
  if (layer.rfind("pairTransition.", 0) == 0 || layer.rfind("pairTransitionNorm", 0) == 0) return block != 1;
  return false;
}

static void verify_zero_projection(const g::Linear& projection) {
  const auto verify = [](const g::Param& param) {
    std::vector<float> values(param.n);
    GK(cudaMemcpyAsync(values.data(), param.w, param.n * sizeof(float), cudaMemcpyDeviceToHost, g::STREAM));
    GK(cudaStreamSynchronize(g::STREAM));
    if (!std::all_of(values.begin(), values.end(), [](float v) { return std::abs(v) < 1e-30f; })) {
      fprintf(stderr, "%s has nonzero output weights and cannot be skipped\n", param.name.c_str());
      exit(1);
    }
  };
  verify(projection.w);
  if (projection.hasBias) verify(projection.b);
}

extern "C" void confidence_init(const char* bundle, cudaStream_t stream, int use_bf16) {
  STREAM = stream;
  g::STREAM = stream;
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  g::setBf16(use_bf16 != 0);
  g::setTf32(full_pae_training);
  g::init();
  M.loadBundle(bundle, "", [](const std::map<std::string, std::vector<long long>>& shapes) {
    lf::weights::Shapes source;
    source.shape = shapes;
    return lf::weights::af3WeightLines("protenix2", source);
  });

  const std::string prefix = "confidence";
  const std::string first = prefix + ".blocks.0";
  head.C = (int)M.meta(prefix + ".pairChannels");
  head.Cs = (int)M.meta(prefix + ".singleChannels");
  head.F = (int)M.meta(prefix + ".targetFeatWidth");
  head.bins = (int)(M.at(prefix + ".distogramFeatProject").length / head.C);
  head.dense = (int)(M.at(prefix + ".plddtLogits").length / (head.Cs * head.PB));
  head.preSym = M.flag("trunk.dialect.preSymmetrisedPde");
  head.paeOnly = true;
  head.keepPairActivations = full_pae_training;
  head.d = g::af3::Dialect{M.flag("trunk.dialect.swapTransposedBias"),
                           M.flag("trunk.dialect.triangleMulDivideByLength")};
  int blocks = 0;
  while (M.has(prefix + ".blocks." + std::to_string(blocks) + ".singleChannels")) ++blocks;
  const bool has_grid = M.has(first + ".pairAttention1.heads");
  const int pair_heads = has_grid ? (int)M.meta(first + ".pairAttention1.heads") : 0;
  const int pair_width = has_grid ? (int)M.meta(first + ".pairAttention1.dimension") : 0;
  const int single_heads = (int)M.meta(first + ".singleAttention.heads");
  const int single_width = (int)M.meta(first + ".singleAttention.dimension");
  const int pair_expansion = M.at(first + ".pairTransition.transition1").length / (2 * head.C * head.C);
  const int single_expansion = M.at(first + ".singleTransition.transition1").length / (2 * head.Cs * head.Cs);
  const bool grid_biases = M.has(first + ".pairAttention1.gatingQueryBias");
  const bool parallel = M.flag("trunk.dialect.parallelPairformer");
  if (blocks != 4 || !has_grid || parallel) {
    fprintf(stderr, "expected the four-block sequential Protenix confidence architecture\n");
    exit(1);
  }
  g::af3::forEachParam(head, blocks, pair_heads, pair_width, single_heads, single_width,
      pair_expansion, single_expansion, grid_biases, has_grid, parallel,
      [](const std::string& name) { return M.has(name); },
      [](const std::string& name, g::Param& param, size_t length) {
        if (M.at(name).length != length) {
          fprintf(stderr, "%s weight length differs from native head\n", name.c_str());
          exit(1);
        }
        const auto params = readout_params();
        const auto end = head.pairFeaturesOnly ? params.begin() + 2 : params.end();
        if (std::find(params.begin(), end, &param) != end ||
            (full_pae_training && trains_pair_parameter(name))) {
          g::allocParam(param, name, length);
          trainable.add(param);
        } else {
          g::allocParamFrozen(param, name, length);
        }
        GK(cudaMemcpyAsync(param.w, W(name), length * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
      });
  if ((!full_pae_training && trainable.all.size() != 5) || (full_pae_training && trainable.all.size() <= 5)) {
    fprintf(stderr, "unexpected number of trainable confidence tensors: %zu\n", trainable.all.size());
    exit(1);
  }
  if (head.split || !head.duals.empty() || !head.hasPaeLn) {
    fprintf(stderr, "unsupported confidence-head readout or attention layout\n");
    exit(1);
  }
  for (int index = 0; index < blocks; ++index) {
    auto& block = head.blocks[index];
    block.hasSingle = false;
    if (index == 0) {
      verify_zero_projection(block.triOut.out); block.skipTriOut = true;
      verify_zero_projection(block.triIn.out); block.skipTriIn = true;
    }
    if (index < 3) { verify_zero_projection(block.grid1.out); block.skipGrid1 = true; }
    verify_zero_projection(block.grid2.out); block.skipGrid2 = true;
    if (index == 1) { verify_zero_projection(block.pairTrans.t2); block.skipTransition = true; }
    block.pairTrans.chunkElems = full_pae_training ? 0 : 8 << 20;
  }
  g::ARENA.growable();
  GK(cudaStreamSynchronize(g::STREAM));
  printf("native PAE head: %d pair, %d single, %d input, %d blocks, %d bins; 10 zero residuals skipped\n",
         head.C, head.Cs, head.F, blocks, head.NB);
  if (full_pae_training) printf("Native training uses BF16/TF32, saves Pairformer activations, and disables transition recomputation.\n");
  fflush(stdout);
}

extern "C" size_t confidence_training_size() { return trainable.count(); }
extern "C" size_t confidence_training_tensors() { return trainable.all.size(); }
extern "C" size_t confidence_training_tensor_size(size_t index) { return trainable.all.at(index)->n; }
extern "C" const char* confidence_training_tensor_name(size_t index) { return trainable.all.at(index)->name.c_str(); }

extern "C" void confidence_bind_training(float* weights, float* gradient) {
  size_t offset = 0;
  for (auto* param : trainable.all) {
    GK(cudaMemcpyAsync(weights + offset, param->w, param->n * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
    GK(cudaFreeAsync(param->w, g::STREAM));
    GK(cudaFreeAsync(param->g, g::STREAM));
    param->w = weights + offset;
    param->g = gradient + offset;
    offset += param->n;
  }
}

extern "C" void confidence_train_backward(const float* pair, const float* single, const float* input,
                                         const float* seq_mask, const float* pair_mask, const float* pae_cotangent) {
  const g::af3::ConfidenceLogits cotangent{nullptr, const_cast<float*>(pae_cotangent), nullptr};
  g::af3::confidenceBackward(head, saved, pair, single, input, seq_mask, pair_mask, pair_mask,
                              cotangent, nullptr, nullptr, nullptr);
}

extern "C" void confidence_dimensions(int* dimensions) {
  dimensions[0] = head.C;
  dimensions[1] = head.Cs;
  dimensions[2] = head.F;
  dimensions[3] = head.NB;
}

extern "C" size_t confidence_param_size(int index) {
  return readout_params().at(index)->n;
}

extern "C" void confidence_set_pose_pae(const float* binned, const float* distance,
                                        const float* scale, const float* offset,
                                        const float* readout) {
  auto copy = [](g::Param& param, const float* source) {
    GK(cudaMemcpyAsync(param.w, source, param.n * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
  };
  copy(head.distW, binned);
  copy(head.distF, distance);
  copy(head.paeLn.g, scale);
  copy(head.paeLn.b, offset);
  copy(head.pae.w, readout);
}

extern "C" void confidence_pae(const float* pair, const float* single, const float* input,
                               const float* beta, const float* seq_mask, const float* pair_mask,
                               int tokens, float* output) {
  g::ARENA.reset();
  g::af3::ConfidenceLogits logits{};
  saved = g::af3::confidenceForward(head, pair, single, input, beta, seq_mask, pair_mask, pair_mask, tokens, logits);
  GK(cudaMemcpyAsync(output, logits.pae, (size_t)tokens * tokens * head.NB * sizeof(float),
                     cudaMemcpyDeviceToDevice, g::STREAM));
}

extern "C" void confidence_pae_backward(const float* pair, const float* single, const float* input,
                                        const float* seq_mask, const float* pair_mask, const float* pae_cotangent,
                                        float* binned, float* distance, float* scale, float* offset, float* projection) {
  trainable.zeroGrad();
  const g::af3::ConfidenceLogits cotangent{nullptr, const_cast<float*>(pae_cotangent), nullptr};
  g::af3::confidenceBackward(head, saved, pair, single, input, seq_mask, pair_mask, pair_mask,
                              cotangent, nullptr, nullptr, nullptr);
  const auto params = readout_params();
  const std::array<float*, 5> output{binned, distance, scale, offset, projection};
  for (size_t index = 0; index < params.size(); ++index) {
    const auto& param = *params[index];
    GK(cudaMemcpyAsync(output[index], param.g, param.n * sizeof(float), cudaMemcpyDeviceToDevice, g::STREAM));
  }
}

extern "C" void confidence_pair_features(const float* pair, const float* single, const float* input,
                                         const float* beta, const float* seq_mask, const float* pair_mask,
                                         int tokens, float* output) {
  g::ARENA.reset();
  g::af3::ConfidenceLogits readouts{};
  saved = g::af3::confidenceForward(head, pair, single, input, beta, seq_mask, pair_mask, pair_mask, tokens, readouts);
  GK(cudaMemcpyAsync(output, readouts.pairFeatures, (size_t)tokens * tokens * head.C * sizeof(float),
                     cudaMemcpyDeviceToDevice, g::STREAM));
}

extern "C" void confidence_pair_features_backward(const float* pair, const float* single, const float* input,
                                                  const float* seq_mask, const float* pair_mask,
                                                  const float* pair_cotangent) {
  g::af3::ConfidenceLogits cotangent{};
  cotangent.pairFeatures = const_cast<float*>(pair_cotangent);
  g::af3::confidenceBackward(head, saved, pair, single, input, seq_mask, pair_mask, pair_mask,
                             cotangent, nullptr, nullptr, nullptr);
}
