//
//  AnimalKart - OpenVINO Neural AI Subsystem
//
//  This program is free software; you can redistribute it and/or
//  modify it under the terms of the GNU General Public License
//  as published by the Free Software Foundation; either version 3
//  of the License, or (at your option) any later version.
//
//  This program is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with this program; if not, write to the Free Software
//  Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA  02111-1307, USA.

#ifndef HEADER_ANIMALKART_NEURAL_TYPES_HPP
#define HEADER_ANIMALKART_NEURAL_TYPES_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace AnimalKart
{
namespace NeuralAI
{

static constexpr int AK_FEATURE_SCHEMA_VERSION = 1;
static constexpr int AK_NUM_COMMON_FEATURES    = 16;
static constexpr int AK_NUM_MODE_FEATURES      = 16;
static constexpr int AK_NUM_CANDIDATES         = 4;
static constexpr int AK_CANDIDATE_STRIDE       = 4;
static constexpr int AK_NUM_CANDIDATE_FEATURES = AK_NUM_CANDIDATES * AK_CANDIDATE_STRIDE;
static constexpr int AK_NUM_FEATURES           = AK_NUM_COMMON_FEATURES + AK_NUM_MODE_FEATURES + AK_NUM_CANDIDATE_FEATURES;
static constexpr int AK_NUM_NAV_CLASSES        = AK_NUM_CANDIDATES + 1; // 0..3 candidates, 4 classical fallback
static constexpr int AK_CLASSICAL_FALLBACK_CLASS = AK_NUM_CANDIDATES;

enum class ExecutionMode : int
{
    CLASSICAL           = 0,
    CLASSICAL_SCHEDULED = 1,
    SHADOW              = 2,
    NEURAL_SYNCHRONOUS  = 3,
    HYBRID_ASYNCHRONOUS = 4
};

enum class PolicyId : int
{
    RACING = 0,
    SOCCER = 1,
    BATTLE = 2,
    COUNT  = 3
};

enum class PrecisionMode : int
{
    FP32 = 0,
    FP16 = 1,
    INT8 = 2
};

enum class FallbackReason : int
{
    NONE = 0,
    DISABLED_OR_CLASSICAL_MODE,
    MODEL_NOT_LOADED,
    BACKEND_UNAVAILABLE,
    INFERENCE_FAILED,
    NON_FINITE_OUTPUT,
    INVALID_TENSOR_SHAPE,
    SCHEMA_MISMATCH,
    KART_ID_MISMATCH,
    RACE_GENERATION_MISMATCH,
    STALE_PREDICTION,
    NO_VALID_CANDIDATES,
    INVALID_CANDIDATE_SELECTED,
    TARGET_UNREACHABLE,
    SPEED_OUT_OF_RANGE,
    SAFETY_OVERRIDE_ACTIVE,
    MODEL_SELECTED_CLASSICAL
};

struct NavigationCandidate
{
    float world_x;
    float world_y;
    float world_z;
    float local_x;
    float local_z;
    float cost_feature;
    int   graph_node;
    bool  valid;

    NavigationCandidate()
        : world_x(0.0f), world_y(0.0f), world_z(0.0f),
          local_x(0.0f), local_z(0.0f), cost_feature(1.0f),
          graph_node(-1), valid(false)
    {
    }
};

struct OpponentSnapshot
{
    uint32_t kart_id;
    uint64_t race_generation;
    int32_t  simulation_tick;
    uint64_t timestamp_ms;
    PolicyId policy_id;
    int32_t  minor_mode;
    int32_t  difficulty;
    int32_t  schema_version;

    std::array<float, AK_NUM_FEATURES> features;
    std::array<NavigationCandidate, AK_NUM_CANDIDATES> candidates;
    std::array<float, AK_NUM_CANDIDATES> candidate_mask;

    float kart_max_speed;
    float safe_turn_speed;
    bool  off_road;
    bool  has_crash_risk;
    bool  has_bomb_attached;
    bool  features_valid;

    OpponentSnapshot()
        : kart_id(0), race_generation(0), simulation_tick(0), timestamp_ms(0),
          policy_id(PolicyId::RACING), minor_mode(0), difficulty(0),
          schema_version(AK_FEATURE_SCHEMA_VERSION),
          kart_max_speed(25.0f), safe_turn_speed(25.0f),
          off_road(false), has_crash_risk(false), has_bomb_attached(false),
          features_valid(false)
    {
        features.fill(0.0f);
        candidate_mask.fill(0.0f);
    }
};

struct PolicyPrediction
{
    uint32_t kart_id;
    uint64_t race_generation;
    int32_t  simulation_tick;
    uint64_t submit_timestamp_ms;
    uint64_t complete_timestamp_ms;
    PolicyId policy_id;
    int32_t  schema_version;

    std::array<float, AK_NUM_NAV_CLASSES> nav_logits;
    int   selected_class;
    float selected_confidence;
    float normalized_target_speed;
    bool  has_valid_prediction;
    float inference_latency_ms;
    float queue_delay_ms;

    PolicyPrediction()
        : kart_id(0), race_generation(0), simulation_tick(0),
          submit_timestamp_ms(0), complete_timestamp_ms(0),
          policy_id(PolicyId::RACING), schema_version(AK_FEATURE_SCHEMA_VERSION),
          selected_class(AK_CLASSICAL_FALLBACK_CLASS),
          selected_confidence(0.0f), normalized_target_speed(1.0f),
          has_valid_prediction(false), inference_latency_ms(0.0f),
          queue_delay_ms(0.0f)
    {
        nav_logits.fill(0.0f);
    }
};

struct ValidatedDecision
{
    bool                 accepted;
    FallbackReason       fallback_reason;
    int                  selected_candidate_index;
    NavigationCandidate  target_candidate;
    bool                 apply_speed_recommendation;
    float                recommended_speed_ratio;
    double               prediction_age_ms;

    ValidatedDecision()
        : accepted(false),
          fallback_reason(FallbackReason::NONE),
          selected_candidate_index(AK_CLASSICAL_FALLBACK_CLASS),
          apply_speed_recommendation(false),
          recommended_speed_ratio(1.0f),
          prediction_age_ms(0.0)
    {
    }
};

struct ModelMetadata
{
    std::string model_id;
    std::string model_version;
    int         feature_schema_version;
    std::string input_tensor_name;
    std::string nav_output_tensor_name;
    std::string speed_output_tensor_name;
    int         input_feature_dim;
    int         nav_output_dim;
    int         speed_output_dim;
    std::string checksum_sha256;
    std::string precision;

    bool has_normalization;
    std::array<float, AK_NUM_FEATURES> feature_mean;
    std::array<float, AK_NUM_FEATURES> feature_std;
    bool valid;

    ModelMetadata()
        : feature_schema_version(0),
          input_tensor_name("features"),
          nav_output_tensor_name("nav_logits"),
          speed_output_tensor_name("speed_pred"),
          input_feature_dim(AK_NUM_FEATURES),
          nav_output_dim(AK_NUM_NAV_CLASSES),
          speed_output_dim(1),
          has_normalization(false),
          valid(false)
    {
        feature_mean.fill(0.0f);
        feature_std.fill(1.0f);
    }
};

struct TelemetryRecord
{
    std::string race_id;
    uint64_t    race_generation;
    int32_t     simulation_tick;
    uint32_t    kart_id;
    std::string track_id;
    std::string gameplay_mode;
    std::string policy_name;
    int32_t     difficulty;
    int32_t     schema_version;

    std::array<float, AK_NUM_FEATURES> features;
    std::array<NavigationCandidate, AK_NUM_CANDIDATES> candidates;
    std::array<float, AK_NUM_CANDIDATES> candidate_validity;

    int32_t expert_nav_label;
    float   expert_speed_target;
    bool    expert_speed_valid;
    bool    training_label_valid;

    TelemetryRecord()
        : race_generation(0), simulation_tick(0), kart_id(0),
          difficulty(0), schema_version(AK_FEATURE_SCHEMA_VERSION),
          expert_nav_label(AK_CLASSICAL_FALLBACK_CLASS),
          expert_speed_target(1.0f),
          expert_speed_valid(false),
          training_label_valid(false)
    {
        features.fill(0.0f);
        candidate_validity.fill(0.0f);
    }
};

inline const char* policyIdToString(PolicyId id)
{
    switch (id)
    {
        case PolicyId::RACING: return "racing";
        case PolicyId::SOCCER: return "soccer";
        case PolicyId::BATTLE: return "battle";
        default:               return "unknown";
    }
}

inline const char* executionModeToString(ExecutionMode mode)
{
    switch (mode)
    {
        case ExecutionMode::CLASSICAL:           return "classical";
        case ExecutionMode::CLASSICAL_SCHEDULED: return "classical_scheduled";
        case ExecutionMode::SHADOW:              return "shadow";
        case ExecutionMode::NEURAL_SYNCHRONOUS:  return "neural_synchronous";
        case ExecutionMode::HYBRID_ASYNCHRONOUS: return "hybrid_async";
        default:                                 return "classical";
    }
}

inline const char* fallbackReasonToString(FallbackReason r)
{
    switch (r)
    {
        case FallbackReason::NONE:                       return "none";
        case FallbackReason::DISABLED_OR_CLASSICAL_MODE: return "disabled_or_classical_mode";
        case FallbackReason::MODEL_NOT_LOADED:           return "model_not_loaded";
        case FallbackReason::BACKEND_UNAVAILABLE:        return "backend_unavailable";
        case FallbackReason::INFERENCE_FAILED:           return "inference_failed";
        case FallbackReason::NON_FINITE_OUTPUT:          return "non_finite_output";
        case FallbackReason::INVALID_TENSOR_SHAPE:       return "invalid_tensor_shape";
        case FallbackReason::SCHEMA_MISMATCH:            return "schema_mismatch";
        case FallbackReason::KART_ID_MISMATCH:           return "kart_id_mismatch";
        case FallbackReason::RACE_GENERATION_MISMATCH:   return "race_generation_mismatch";
        case FallbackReason::STALE_PREDICTION:           return "stale_prediction";
        case FallbackReason::NO_VALID_CANDIDATES:        return "no_valid_candidates";
        case FallbackReason::INVALID_CANDIDATE_SELECTED: return "invalid_candidate_selected";
        case FallbackReason::TARGET_UNREACHABLE:         return "target_unreachable";
        case FallbackReason::SPEED_OUT_OF_RANGE:         return "speed_out_of_range";
        case FallbackReason::SAFETY_OVERRIDE_ACTIVE:     return "safety_override_active";
        case FallbackReason::MODEL_SELECTED_CLASSICAL:   return "model_selected_classical";
        default:                                         return "unknown";
    }
}

} // namespace NeuralAI
} // namespace AnimalKart

#endif
