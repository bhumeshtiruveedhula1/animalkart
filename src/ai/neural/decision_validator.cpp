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

#include "ai/neural/decision_validator.hpp"

#include "utils/log.hpp"

#include <algorithm>
#include <cmath>

namespace AnimalKart
{
namespace NeuralAI
{

DecisionValidator::DecisionValidator()
    : m_maximum_prediction_age_ms(100)
{
    for (int i = 0; i < 18; ++i)
        m_last_log_ms[i] = 0;
}

void DecisionValidator::logFallbackRateLimited(FallbackReason reason,
                                               uint32_t kart_id,
                                               uint64_t now_ms)
{
    const int idx = static_cast<int>(reason);
    if (idx < 0 || idx >= 18)
        return;
    // Log at most once every 5 seconds per reason to avoid flooding per-tick logs
    if (m_last_log_ms[idx] == 0 || (now_ms >= m_last_log_ms[idx] + 5000))
    {
        m_last_log_ms[idx] = now_ms;
        Log::debug("NeuralDecisionValidator",
                   "Classical fallback for kart %u: %s",
                   kart_id, fallbackReasonToString(reason));
    }
}

ValidatedDecision DecisionValidator::validate(const OpponentSnapshot& snapshot,
                                              const PolicyPrediction& prediction,
                                              uint64_t active_race_generation,
                                              uint64_t now_ms)
{
    ValidatedDecision out;

    // Existing emergency logic always takes precedence over neural guidance.
    if (snapshot.off_road || snapshot.has_crash_risk || snapshot.has_bomb_attached)
    {
        out.fallback_reason = FallbackReason::SAFETY_OVERRIDE_ACTIVE;
        logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
        return out;
    }

    if (!prediction.has_valid_prediction)
    {
        out.fallback_reason = FallbackReason::INFERENCE_FAILED;
        return out;
    }

    if (prediction.schema_version != AK_FEATURE_SCHEMA_VERSION ||
        snapshot.schema_version != AK_FEATURE_SCHEMA_VERSION)
    {
        out.fallback_reason = FallbackReason::SCHEMA_MISMATCH;
        logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
        return out;
    }

    if (prediction.kart_id != snapshot.kart_id)
    {
        out.fallback_reason = FallbackReason::KART_ID_MISMATCH;
        logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
        return out;
    }

    if (prediction.race_generation != active_race_generation ||
        snapshot.race_generation != active_race_generation)
    {
        out.fallback_reason = FallbackReason::RACE_GENERATION_MISMATCH;
        return out;
    }

    for (int i = 0; i < AK_NUM_NAV_CLASSES; ++i)
    {
        if (!std::isfinite(prediction.nav_logits[i]))
        {
            out.fallback_reason = FallbackReason::NON_FINITE_OUTPUT;
            logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
            return out;
        }
    }
    if (!std::isfinite(prediction.normalized_target_speed))
    {
        out.fallback_reason = FallbackReason::NON_FINITE_OUTPUT;
        logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
        return out;
    }

    const uint64_t ref_ts = prediction.complete_timestamp_ms > 0
        ? prediction.complete_timestamp_ms
        : prediction.submit_timestamp_ms;
    const double age_ms = now_ms >= ref_ts ? static_cast<double>(now_ms - ref_ts) : 0.0;
    out.prediction_age_ms = age_ms;
    if (age_ms > static_cast<double>(m_maximum_prediction_age_ms))
    {
        out.fallback_reason = FallbackReason::STALE_PREDICTION;
        logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
        return out;
    }

    if (prediction.selected_class == AK_CLASSICAL_FALLBACK_CLASS)
    {
        out.fallback_reason = FallbackReason::MODEL_SELECTED_CLASSICAL;
        return out;
    }

    if (prediction.selected_class < 0 || prediction.selected_class >= AK_NUM_CANDIDATES)
    {
        out.fallback_reason = FallbackReason::INVALID_CANDIDATE_SELECTED;
        logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
        return out;
    }

    const NavigationCandidate& cand = snapshot.candidates[prediction.selected_class];
    if (!cand.valid || snapshot.candidate_mask[prediction.selected_class] <= 0.5f)
    {
        out.fallback_reason = FallbackReason::INVALID_CANDIDATE_SELECTED;
        logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
        return out;
    }

    if (!std::isfinite(cand.world_x) || !std::isfinite(cand.world_y) ||
        !std::isfinite(cand.world_z) || cand.graph_node < 0)
    {
        out.fallback_reason = FallbackReason::TARGET_UNREACHABLE;
        logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
        return out;
    }

    if (prediction.normalized_target_speed < 0.1f || prediction.normalized_target_speed > 1.5f)
    {
        out.fallback_reason = FallbackReason::SPEED_OUT_OF_RANGE;
        logFallbackRateLimited(out.fallback_reason, snapshot.kart_id, now_ms);
        return out;
    }

    out.accepted = true;
    out.fallback_reason = FallbackReason::NONE;
    out.selected_candidate_index = prediction.selected_class;
    out.target_candidate = cand;
    out.apply_speed_recommendation = (snapshot.policy_id == PolicyId::RACING);
    out.recommended_speed_ratio = std::max(0.35f, std::min(1.0f, prediction.normalized_target_speed));
    return out;
}

} // namespace NeuralAI
} // namespace AnimalKart
