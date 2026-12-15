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

#ifndef HEADER_ANIMALKART_FEATURE_EXTRACTOR_HPP
#define HEADER_ANIMALKART_FEATURE_EXTRACTOR_HPP

#include "ai/neural/neural_types.hpp"

#include <vector>

class AbstractKart;
class ArenaGraph;
class ItemManager;
class LinearWorld;
class SoccerWorld;
class ThreeStrikesBattle;
class Vec3;
class World;

namespace AnimalKart
{
namespace NeuralAI
{

struct RacingFeatureContext
{
    const AbstractKart*              kart;
    const LinearWorld*               world;
    const ItemManager*               item_manager;
    const std::vector<int>*          next_node_index;
    const std::vector<int>*          successor_index;
    int                              track_node;
    int                              current_track_direction;
    float                            current_curve_radius;
    float                            safe_turn_speed;
    float                            distance_to_center;
    float                            distance_leader;
    bool                             road_crash;
    bool                             kart_crash;
    bool                             is_ftl_mode;
    uint64_t                         race_generation;
    int32_t                          simulation_tick;
};

struct SoccerFeatureContext
{
    const AbstractKart* kart;
    const SoccerWorld*  world;
    const ItemManager*  item_manager;
    const ArenaGraph*   graph;
    int                 current_node;
    int                 team;
    int                 opp_team;
    uint64_t            race_generation;
    int32_t             simulation_tick;
};

struct BattleFeatureContext
{
    const AbstractKart* kart;
    const World*        world;
    const ItemManager*  item_manager;
    const ArenaGraph*   graph;
    const AbstractKart* closest_kart;
    int                 current_node;
    int                 lives_or_score;
    bool                is_three_strikes;
    uint64_t            race_generation;
    int32_t             simulation_tick;
};

class FeatureExtractor
{
public:
    static bool extractRacingSnapshot(const RacingFeatureContext& ctx,
                                      OpponentSnapshot* out_snapshot);

    static bool extractSoccerSnapshot(const SoccerFeatureContext& ctx,
                                      OpponentSnapshot* out_snapshot);

    static bool extractBattleSnapshot(const BattleFeatureContext& ctx,
                                      OpponentSnapshot* out_snapshot);

    // Maps an expert classical target coordinate onto one of the 4 candidates (0..3)
    // or AK_CLASSICAL_FALLBACK_CLASS (4) when no candidate matches within angular/spatial bounds.
    static int matchExpertTargetToCandidate(
        const AbstractKart* kart,
        const Vec3& expert_target,
        const std::array<NavigationCandidate, AK_NUM_CANDIDATES>& candidates,
        float max_angle_diff_rad = 0.25f);
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
