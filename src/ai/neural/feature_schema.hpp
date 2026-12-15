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

#ifndef HEADER_ANIMALKART_FEATURE_SCHEMA_HPP
#define HEADER_ANIMALKART_FEATURE_SCHEMA_HPP

#include "ai/neural/neural_types.hpp"

#include <algorithm>
#include <cmath>

namespace AnimalKart
{
namespace NeuralAI
{
namespace FeatureSchema
{

// Common features: indices 0..15 (shared across all policies)
enum CommonIndex
{
    FEAT_LOCAL_VEL_FORWARD = 0,
    FEAT_LOCAL_VEL_LATERAL = 1,
    FEAT_SPEED_NORM        = 2,
    FEAT_HEADING_ERR_SIN   = 3,
    FEAT_HEADING_ERR_COS   = 4,
    FEAT_CURRENT_STEER     = 5,
    FEAT_ENERGY_NORM       = 6,
    FEAT_DIFFICULTY_NORM   = 7,
    FEAT_OPP1_REL_X        = 8,
    FEAT_OPP1_REL_Z        = 9,
    FEAT_OPP1_REL_SPEED    = 10,
    FEAT_OPP1_PRESENT      = 11,
    FEAT_OPP2_REL_X        = 12,
    FEAT_OPP2_REL_Z        = 13,
    FEAT_OPP2_REL_SPEED    = 14,
    FEAT_OPP2_PRESENT      = 15
};

// Racing mode-specific features: indices 16..31
enum RacingIndex
{
    FEAT_RACE_DIST_CENTER_NORM    = 16,
    FEAT_RACE_TRACK_WIDTH_NORM    = 17,
    FEAT_RACE_UPCOMING_CURVATURE  = 18,
    FEAT_RACE_SAFE_TURN_SPEED     = 19,
    FEAT_RACE_ROAD_COLLISION      = 20,
    FEAT_RACE_KART_COLLISION      = 21,
    FEAT_RACE_SLIPSTREAM_READY    = 22,
    FEAT_RACE_GOOD_ITEM_REL_X     = 23,
    FEAT_RACE_GOOD_ITEM_REL_Z     = 24,
    FEAT_RACE_BAD_ITEM_REL_X      = 25,
    FEAT_RACE_BAD_ITEM_REL_Z      = 26,
    FEAT_RACE_POSITION_NORM       = 27,
    FEAT_RACE_IS_FTL              = 28,
    FEAT_RACE_FTL_DIST_LEADER     = 29,
    FEAT_RACE_HAS_POWERUP         = 30,
    FEAT_RACE_IS_SKIDDING         = 31
};

// Soccer mode-specific features: indices 16..31
enum SoccerIndex
{
    FEAT_SOC_BALL_REL_X           = 16,
    FEAT_SOC_BALL_REL_Z           = 17,
    FEAT_SOC_BALL_VEL_X           = 18,
    FEAT_SOC_BALL_VEL_Z           = 19,
    FEAT_SOC_OWN_GOAL_SIN         = 20,
    FEAT_SOC_OWN_GOAL_COS         = 21,
    FEAT_SOC_OPP_GOAL_SIN         = 22,
    FEAT_SOC_OPP_GOAL_COS         = 23,
    FEAT_SOC_ROLE_CHASER          = 24,
    FEAT_SOC_ROLE_ATTACKER        = 25,
    FEAT_SOC_TEAMMATE_REL_X       = 26,
    FEAT_SOC_TEAMMATE_REL_Z       = 27,
    FEAT_SOC_TEAMMATE_PRESENT     = 28,
    FEAT_SOC_SCORE_DIFF_NORM      = 29,
    FEAT_SOC_BALL_THREAT_OWN_GOAL = 30,
    FEAT_SOC_TIME_CONTEXT_NORM    = 31
};

// Battle mode-specific features: indices 16..31
enum BattleIndex
{
    FEAT_BAT_TARGET_REL_X         = 16,
    FEAT_BAT_TARGET_REL_Z         = 17,
    FEAT_BAT_TARGET_REL_VX        = 18,
    FEAT_BAT_TARGET_REL_VZ        = 19,
    FEAT_BAT_TARGET_PRESENT       = 20,
    FEAT_BAT_PROJECTILE_CLOSE     = 21,
    FEAT_BAT_PROJECTILE_COUNT     = 22,
    FEAT_BAT_GOOD_ITEM_REL_X      = 23,
    FEAT_BAT_GOOD_ITEM_REL_Z      = 24,
    FEAT_BAT_BAD_ITEM_REL_X       = 25,
    FEAT_BAT_BAD_ITEM_REL_Z       = 26,
    FEAT_BAT_HAS_OFFENSIVE_ITEM   = 27,
    FEAT_BAT_IS_SHIELDED          = 28,
    FEAT_BAT_LIVES_OR_SCORE_NORM  = 29,
    FEAT_BAT_TIME_CONTEXT_NORM    = 30,
    FEAT_BAT_IS_THREE_STRIKES     = 31
};

// Navigation candidate block base: indices 32..47 (4 candidates * 4 floats)
static constexpr int FEAT_CANDIDATE_BASE = 32;
static constexpr float SPATIAL_NORM_RANGE_METERS = 60.0f;
static constexpr float REL_SPEED_NORM_MPS        = 30.0f;

inline float clampFloat(float v, float lo, float hi)
{
    if (!std::isfinite(v))
        return 0.0f;
    return std::max(lo, std::min(hi, v));
}

inline bool sanitizeFeatures(std::array<float, AK_NUM_FEATURES>& features)
{
    for (int i = 0; i < AK_NUM_FEATURES; ++i)
    {
        if (!std::isfinite(features[i]))
            return false;
        features[i] = std::max(-4.0f, std::min(4.0f, features[i]));
    }
    return true;
}

inline bool isFiniteSnapshot(const OpponentSnapshot& snap)
{
    for (int i = 0; i < AK_NUM_FEATURES; ++i)
    {
        if (!std::isfinite(snap.features[i]))
            return false;
    }
    for (int c = 0; c < AK_NUM_CANDIDATES; ++c)
    {
        if (!std::isfinite(snap.candidate_mask[c]))
            return false;
    }
    return true;
}

} // namespace FeatureSchema
} // namespace NeuralAI
} // namespace AnimalKart

#endif
