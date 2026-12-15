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

#include "ai/neural/feature_extractor.hpp"
#include "ai/neural/feature_schema.hpp"

#include "graphics/slip_stream.hpp"
#include "items/attachment.hpp"
#include "items/item.hpp"
#include "items/item_manager.hpp"
#include "items/powerup.hpp"
#include "items/powerup_manager.hpp"
#include "items/projectile_manager.hpp"
#include "karts/abstract_kart.hpp"
#include "karts/controller/controller.hpp"
#include "karts/controller/kart_control.hpp"
#include "karts/controller/spare_tire_ai.hpp"
#include "karts/kart_properties.hpp"
#include "modes/free_for_all.hpp"
#include "modes/linear_world.hpp"
#include "modes/soccer_world.hpp"
#include "modes/three_strikes_battle.hpp"
#include "modes/world.hpp"
#include "race/race_manager.hpp"
#include "tracks/arena_graph.hpp"
#include "tracks/arena_node.hpp"
#include "tracks/drive_graph.hpp"
#include "tracks/drive_node.hpp"
#include "tracks/graph.hpp"
#include "tracks/track.hpp"
#include "utils/time.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace AnimalKart
{
namespace NeuralAI
{

namespace
{

void fillCommonFeatures(const AbstractKart* kart,
                        const World* world,
                        const Vec3& ref_dir_world,
                        OpponentSnapshot* out)
{
    auto& f = out->features;
    const btTransform& inv_t = kart->getTrans().inverse();
    const float max_spd = std::max(1.0f, kart->getCurrentMaxSpeed());
    const Vec3 vel_lc(kart->getVelocityLC());

    f[FeatureSchema::FEAT_LOCAL_VEL_FORWARD] =
        FeatureSchema::clampFloat(vel_lc.getZ() / max_spd, -1.0f, 2.0f);
    f[FeatureSchema::FEAT_LOCAL_VEL_LATERAL] =
        FeatureSchema::clampFloat(vel_lc.getX() / max_spd, -2.0f, 2.0f);
    f[FeatureSchema::FEAT_SPEED_NORM] =
        FeatureSchema::clampFloat(kart->getSpeed() / max_spd, 0.0f, 2.0f);

    float ref_heading = std::atan2(ref_dir_world.getX(), ref_dir_world.getZ());
    float heading_err = ref_heading - kart->getHeading();
    while (heading_err >  3.14159265f) heading_err -= 6.2831853f;
    while (heading_err < -3.14159265f) heading_err += 6.2831853f;
    f[FeatureSchema::FEAT_HEADING_ERR_SIN] = std::sin(heading_err);
    f[FeatureSchema::FEAT_HEADING_ERR_COS] = std::cos(heading_err);

    f[FeatureSchema::FEAT_CURRENT_STEER] =
        FeatureSchema::clampFloat(kart->getControls().getSteer(), -1.0f, 1.0f);

    const KartProperties* kp = kart->getKartProperties();
    const float nitro_max = kp ? std::max(1.0f, kp->getNitroMax()) : 20.0f;
    f[FeatureSchema::FEAT_ENERGY_NORM] =
        FeatureSchema::clampFloat(kart->getEnergy() / nitro_max, 0.0f, 1.0f);

    const int diff = static_cast<int>(RaceManager::get()->getDifficulty());
    out->difficulty = diff;
    f[FeatureSchema::FEAT_DIFFICULTY_NORM] =
        FeatureSchema::clampFloat(static_cast<float>(diff) / 3.0f, 0.0f, 1.0f);

    struct OppInfo { float d2; float x; float z; float dv; };
    OppInfo best[2];
    int found = 0;
    best[0] = { std::numeric_limits<float>::max(), 0.0f, 0.0f, 0.0f };
    best[1] = { std::numeric_limits<float>::max(), 0.0f, 0.0f, 0.0f };

    if (world)
    {
        const unsigned int n = world->getNumKarts();
        for (unsigned int i = 0; i < n; ++i)
        {
            const AbstractKart* other = world->getKart(i);
            if (!other || other == kart || other->isEliminated() || other->isGhostKart())
                continue;
            const Vec3 rel_lc = inv_t(other->getXYZ());
            const float d2 = rel_lc.getX() * rel_lc.getX() + rel_lc.getZ() * rel_lc.getZ();
            const float dv = other->getSpeed() - kart->getSpeed();
            if (d2 < best[0].d2)
            {
                best[1] = best[0];
                best[0] = { d2, rel_lc.getX(), rel_lc.getZ(), dv };
                found = std::min(2, found + 1);
            }
            else if (d2 < best[1].d2)
            {
                best[1] = { d2, rel_lc.getX(), rel_lc.getZ(), dv };
                found = std::max(found, 2);
            }
        }
    }

    if (found >= 1)
    {
        f[FeatureSchema::FEAT_OPP1_REL_X] =
            FeatureSchema::clampFloat(best[0].x / 50.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_OPP1_REL_Z] =
            FeatureSchema::clampFloat(best[0].z / 50.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_OPP1_REL_SPEED] =
            FeatureSchema::clampFloat(best[0].dv / FeatureSchema::REL_SPEED_NORM_MPS, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_OPP1_PRESENT] = 1.0f;
    }
    if (found >= 2)
    {
        f[FeatureSchema::FEAT_OPP2_REL_X] =
            FeatureSchema::clampFloat(best[1].x / 50.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_OPP2_REL_Z] =
            FeatureSchema::clampFloat(best[1].z / 50.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_OPP2_REL_SPEED] =
            FeatureSchema::clampFloat(best[1].dv / FeatureSchema::REL_SPEED_NORM_MPS, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_OPP2_PRESENT] = 1.0f;
    }
}

void writeCandidateToSnapshot(int cand_idx,
                              const AbstractKart* kart,
                              const Vec3& world_target,
                              float cost_feature,
                              int graph_node,
                              bool valid,
                              OpponentSnapshot* out)
{
    NavigationCandidate& c = out->candidates[cand_idx];
    const btTransform inv_t = kart->getTrans().inverse();
    Vec3 lc = inv_t(world_target);

    c.world_x      = world_target.getX();
    c.world_y      = world_target.getY();
    c.world_z      = world_target.getZ();
    c.local_x      = FeatureSchema::clampFloat(lc.getX() / FeatureSchema::SPATIAL_NORM_RANGE_METERS, -1.0f, 1.0f);
    c.local_z      = FeatureSchema::clampFloat(lc.getZ() / FeatureSchema::SPATIAL_NORM_RANGE_METERS, -1.0f, 1.0f);
    c.cost_feature = FeatureSchema::clampFloat(cost_feature, 0.0f, 1.0f);
    c.graph_node   = graph_node;
    c.valid        = valid && std::isfinite(world_target.getX()) &&
                     std::isfinite(world_target.getY()) &&
                     std::isfinite(world_target.getZ());

    out->candidate_mask[cand_idx] = c.valid ? 1.0f : 0.0f;

    const int base = FeatureSchema::FEAT_CANDIDATE_BASE + cand_idx * AK_CANDIDATE_STRIDE;
    out->features[base + 0] = c.valid ? c.local_x : 0.0f;
    out->features[base + 1] = c.valid ? c.local_z : 0.0f;
    out->features[base + 2] = c.valid ? c.cost_feature : 1.0f;
    out->features[base + 3] = c.valid ? 1.0f : 0.0f;
}

int advanceDriveNode(const std::vector<int>& next_nodes, int start_node, int hops)
{
    int cur = start_node;
    const int n_total = static_cast<int>(next_nodes.size());
    for (int i = 0; i < hops; ++i)
    {
        if (cur < 0 || cur >= n_total)
            return -1;
        int nxt = next_nodes[cur];
        if (nxt < 0 || nxt >= n_total)
            return cur;
        cur = nxt;
    }
    return cur;
}

} // anonymous namespace

bool FeatureExtractor::extractRacingSnapshot(const RacingFeatureContext& ctx,
                                             OpponentSnapshot* out_snapshot)
{
    if (!ctx.kart || !ctx.world || !out_snapshot || !ctx.next_node_index || !ctx.successor_index)
        return false;

    *out_snapshot = OpponentSnapshot();
    out_snapshot->kart_id         = ctx.kart->getWorldKartId();
    out_snapshot->race_generation = ctx.race_generation;
    out_snapshot->simulation_tick = ctx.simulation_tick;
    out_snapshot->timestamp_ms    = StkTime::getMonoTimeMs();
    out_snapshot->policy_id       = PolicyId::RACING;
    out_snapshot->minor_mode      = static_cast<int32_t>(RaceManager::get()->getMinorMode());
    out_snapshot->schema_version  = AK_FEATURE_SCHEMA_VERSION;
    out_snapshot->kart_max_speed  = ctx.kart->getCurrentMaxSpeed();
    out_snapshot->safe_turn_speed = ctx.safe_turn_speed;
    out_snapshot->has_crash_risk  = ctx.kart_crash || ctx.road_crash;
    out_snapshot->has_bomb_attached =
        (ctx.kart->getAttachment() &&
         ctx.kart->getAttachment()->getType() == Attachment::ATTACH_BOMB);

    const DriveGraph* dg = DriveGraph::get();
    if (!dg || ctx.track_node < 0 ||
        ctx.track_node >= static_cast<int>(dg->getNumNodes()) ||
        ctx.track_node >= static_cast<int>(ctx.next_node_index->size()))
    {
        return false;
    }

    const int next_node = (*ctx.next_node_index)[ctx.track_node];
    if (next_node < 0 || next_node >= static_cast<int>(dg->getNumNodes()))
        return false;

    const DriveNode* cur_dn  = dg->getNode(ctx.track_node);
    const DriveNode* next_dn = dg->getNode(next_node);
    if (!cur_dn || !next_dn)
        return false;

    Vec3 ref_dir = next_dn->getCenter() - cur_dn->getCenter();
    if (ref_dir.length2() < 1e-4f)
        ref_dir = next_dn->getCenter() - ctx.kart->getXYZ();

    fillCommonFeatures(ctx.kart, ctx.world, ref_dir, out_snapshot);

    auto& f = out_snapshot->features;
    const float width = std::max(1.0f, cur_dn->getPathWidth());
    const float half_w = 0.5f * width;
    out_snapshot->off_road = std::fabs(ctx.distance_to_center) > (half_w + 0.5f);

    f[FeatureSchema::FEAT_RACE_DIST_CENTER_NORM] =
        FeatureSchema::clampFloat(ctx.distance_to_center / half_w, -2.0f, 2.0f);
    f[FeatureSchema::FEAT_RACE_TRACK_WIDTH_NORM] =
        FeatureSchema::clampFloat(width / 40.0f, 0.0f, 2.0f);

    // Inexpensive upcoming curvature calculation over next 4 graph hops
    const int far_node = advanceDriveNode(*ctx.next_node_index, ctx.track_node, 4);
    float curvature_norm = 0.0f;
    if (far_node >= 0 && far_node != ctx.track_node &&
        (*ctx.successor_index)[far_node] >= 0)
    {
        float a0 = dg->getAngleToNext(ctx.track_node, (*ctx.successor_index)[ctx.track_node]);
        float a1 = dg->getAngleToNext(far_node, (*ctx.successor_index)[far_node]);
        float diff = a1 - a0;
        while (diff >  3.14159265f) diff -= 6.2831853f;
        while (diff < -3.14159265f) diff += 6.2831853f;
        curvature_norm = FeatureSchema::clampFloat(diff / 3.14159265f, -1.0f, 1.0f);
    }
    f[FeatureSchema::FEAT_RACE_UPCOMING_CURVATURE] = curvature_norm;

    f[FeatureSchema::FEAT_RACE_SAFE_TURN_SPEED] = FeatureSchema::clampFloat(
        ctx.safe_turn_speed / std::max(1.0f, ctx.kart->getCurrentMaxSpeed()), 0.0f, 2.0f);
    f[FeatureSchema::FEAT_RACE_ROAD_COLLISION] =
        (ctx.road_crash || out_snapshot->off_road) ? 1.0f : 0.0f;
    f[FeatureSchema::FEAT_RACE_KART_COLLISION] = ctx.kart_crash ? 1.0f : 0.0f;

    const SlipStream* slip = ctx.kart->getSlipstream();
    f[FeatureSchema::FEAT_RACE_SLIPSTREAM_READY] =
        (slip && slip->isSlipstreamReady()) ? 1.0f : 0.0f;

    // Nearest good and bad items across the next 5 nodes (O(1)-bounded check)
    if (ctx.item_manager)
    {
        const btTransform inv_t = ctx.kart->getTrans().inverse();
        float best_good_d2 = 900.0f; // 30m
        float best_bad_d2  = 900.0f;
        Vec3 best_good_lc(0, 0, 0);
        Vec3 best_bad_lc(0, 0, 0);
        int scan_node = ctx.track_node;
        for (int h = 0; h < 6 && scan_node >= 0; ++h)
        {
            const int quad_idx = dg->getNode(scan_node)->getIndex();
            const auto& items = ctx.item_manager->getItemsInQuads(quad_idx);
            for (const ItemState* st : items)
            {
                if (!st || !st->isAvailable())
                    continue;
                Vec3 lc = inv_t(st->getXYZ());
                if (lc.getZ() < -1.0f)
                    continue;
                float d2 = lc.getX() * lc.getX() + lc.getZ() * lc.getZ();
                if (st->isNegativeItem())
                {
                    if (d2 < best_bad_d2) { best_bad_d2 = d2; best_bad_lc = lc; }
                }
                else
                {
                    if (d2 < best_good_d2) { best_good_d2 = d2; best_good_lc = lc; }
                }
            }
            scan_node = (*ctx.next_node_index)[scan_node];
        }
        f[FeatureSchema::FEAT_RACE_GOOD_ITEM_REL_X] =
            FeatureSchema::clampFloat(best_good_lc.getX() / 30.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_RACE_GOOD_ITEM_REL_Z] =
            FeatureSchema::clampFloat(best_good_lc.getZ() / 30.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_RACE_BAD_ITEM_REL_X] =
            FeatureSchema::clampFloat(best_bad_lc.getX() / 30.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_RACE_BAD_ITEM_REL_Z] =
            FeatureSchema::clampFloat(best_bad_lc.getZ() / 30.0f, -1.0f, 1.0f);
    }

    const float denom_karts = std::max(1.0f, static_cast<float>(ctx.world->getCurrentNumKarts() - 1));
    f[FeatureSchema::FEAT_RACE_POSITION_NORM] = FeatureSchema::clampFloat(
        static_cast<float>(ctx.kart->getPosition() - 1) / denom_karts, 0.0f, 1.0f);
    f[FeatureSchema::FEAT_RACE_IS_FTL] = ctx.is_ftl_mode ? 1.0f : 0.0f;
    f[FeatureSchema::FEAT_RACE_FTL_DIST_LEADER] =
        ctx.is_ftl_mode ? FeatureSchema::clampFloat(ctx.distance_leader / 100.0f, -1.0f, 1.0f) : 0.0f;
    f[FeatureSchema::FEAT_RACE_HAS_POWERUP] =
        (ctx.kart->getPowerup() &&
         ctx.kart->getPowerup()->getType() != PowerupManager::POWERUP_NOTHING) ? 1.0f : 0.0f;
    f[FeatureSchema::FEAT_RACE_IS_SKIDDING] =
        (ctx.kart->getControls().getSkidControl() != KartControl::SC_NONE) ? 1.0f : 0.0f;

    // 4 Bounded, inexpensive racing candidates derived directly from O(1) graph hops:
    // Cand 0: Near center (+2 nodes), Cand 1: Far lookahead center (+6 nodes),
    // Cand 2: Left lane (+3 nodes shifted left), Cand 3: Right lane (+3 nodes shifted right).
    const int n0 = advanceDriveNode(*ctx.next_node_index, ctx.track_node, 2);
    const int n1 = advanceDriveNode(*ctx.next_node_index, ctx.track_node, 6);
    const int n2 = advanceDriveNode(*ctx.next_node_index, ctx.track_node, 3);

    const DriveNode* dn0 = (n0 >= 0) ? dg->getNode(n0) : next_dn;
    const DriveNode* dn1 = (n1 >= 0) ? dg->getNode(n1) : dn0;
    const DriveNode* dn2 = (n2 >= 0) ? dg->getNode(n2) : dn0;

    auto computeCost = [&](const Vec3& target, float base_bias) -> float {
        Vec3 lc = ctx.kart->getTrans().inverse()(target);
        float ang = std::fabs(std::atan2(lc.getX(), std::max(0.5f, lc.getZ())));
        return FeatureSchema::clampFloat(ang / 3.14159265f + base_bias, 0.0f, 1.0f);
    };

    const Vec3 c0_pt = dn0->getCenter();
    const Vec3 c1_pt = dn1->getCenter();
    const float lane_offset = std::min(4.0f, 0.35f * dn2->getPathWidth());
    const bool lane_ok = dn2->getPathWidth() >= ctx.kart->getKartWidth() * 1.8f;
    const Vec3 c2_pt = dn2->getCenter() - dn2->getRightUnitVector() * lane_offset;
    const Vec3 c3_pt = dn2->getCenter() + dn2->getRightUnitVector() * lane_offset;

    writeCandidateToSnapshot(0, ctx.kart, c0_pt, computeCost(c0_pt, 0.05f), n0, dn0 != nullptr, out_snapshot);
    writeCandidateToSnapshot(1, ctx.kart, c1_pt, computeCost(c1_pt, 0.10f), n1, dn1 != nullptr, out_snapshot);
    writeCandidateToSnapshot(2, ctx.kart, c2_pt, computeCost(c2_pt, 0.15f), n2, lane_ok, out_snapshot);
    writeCandidateToSnapshot(3, ctx.kart, c3_pt, computeCost(c3_pt, 0.15f), n2, lane_ok, out_snapshot);

    out_snapshot->features_valid = FeatureSchema::sanitizeFeatures(out_snapshot->features);
    return out_snapshot->features_valid;
}

bool FeatureExtractor::extractSoccerSnapshot(const SoccerFeatureContext& ctx,
                                             OpponentSnapshot* out_snapshot)
{
    if (!ctx.kart || !ctx.world || !out_snapshot)
        return false;

    *out_snapshot = OpponentSnapshot();
    out_snapshot->kart_id         = ctx.kart->getWorldKartId();
    out_snapshot->race_generation = ctx.race_generation;
    out_snapshot->simulation_tick = ctx.simulation_tick;
    out_snapshot->timestamp_ms    = StkTime::getMonoTimeMs();
    out_snapshot->policy_id       = PolicyId::SOCCER;
    out_snapshot->minor_mode      = static_cast<int32_t>(RaceManager::get()->getMinorMode());
    out_snapshot->schema_version  = AK_FEATURE_SCHEMA_VERSION;
    out_snapshot->kart_max_speed  = ctx.kart->getCurrentMaxSpeed();
    out_snapshot->safe_turn_speed = out_snapshot->kart_max_speed;
    out_snapshot->off_road        = !ctx.world->isOnRoad(ctx.kart->getWorldKartId());

    const Vec3& ball_pos = ctx.world->getBallPosition();
    Vec3 to_ball = ball_pos - ctx.kart->getXYZ();
    fillCommonFeatures(ctx.kart, ctx.world, to_ball, out_snapshot);

    auto& f = out_snapshot->features;
    const btTransform inv_t = ctx.kart->getTrans().inverse();
    const Vec3 ball_lc = inv_t(ball_pos);

    f[FeatureSchema::FEAT_SOC_BALL_REL_X] =
        FeatureSchema::clampFloat(ball_lc.getX() / 60.0f, -1.0f, 1.0f);
    f[FeatureSchema::FEAT_SOC_BALL_REL_Z] =
        FeatureSchema::clampFloat(ball_lc.getZ() / 60.0f, -1.0f, 1.0f);

    float bheading = ctx.world->getBallHeading();
    f[FeatureSchema::FEAT_SOC_BALL_VEL_X] = std::sin(bheading) * (ctx.world->ballNotMoving() ? 0.0f : 0.5f);
    f[FeatureSchema::FEAT_SOC_BALL_VEL_Z] = std::cos(bheading) * (ctx.world->ballNotMoving() ? 0.0f : 0.5f);

    const Vec3 own_aim = ctx.world->getBallAimPosition(static_cast<KartTeam>(ctx.team));
    const Vec3 opp_aim = ctx.world->getBallAimPosition(static_cast<KartTeam>(ctx.opp_team));
    const Vec3 own_lc = inv_t(own_aim);
    const Vec3 opp_lc = inv_t(opp_aim);

    float own_ang = std::atan2(own_lc.getX(), own_lc.getZ());
    float opp_ang = std::atan2(opp_lc.getX(), opp_lc.getZ());
    f[FeatureSchema::FEAT_SOC_OWN_GOAL_SIN] = std::sin(own_ang);
    f[FeatureSchema::FEAT_SOC_OWN_GOAL_COS] = std::cos(own_ang);
    f[FeatureSchema::FEAT_SOC_OPP_GOAL_SIN] = std::sin(opp_ang);
    f[FeatureSchema::FEAT_SOC_OPP_GOAL_COS] = std::cos(opp_ang);

    const int chaser_id   = ctx.world->getBallChaser(static_cast<KartTeam>(ctx.team));
    const int attacker_id = ctx.world->getAttacker(static_cast<KartTeam>(ctx.team));
    f[FeatureSchema::FEAT_SOC_ROLE_CHASER]   = (chaser_id == static_cast<int>(ctx.kart->getWorldKartId())) ? 1.0f : 0.0f;
    f[FeatureSchema::FEAT_SOC_ROLE_ATTACKER] = (attacker_id == static_cast<int>(ctx.kart->getWorldKartId())) ? 1.0f : 0.0f;

    // Closest teammate
    Vec3 tm_lc(0, 0, 0);
    float tm_d2 = std::numeric_limits<float>::max();
    bool has_tm = false;
    for (unsigned int i = 0; i < ctx.world->getNumKarts(); ++i)
    {
        const AbstractKart* k = ctx.world->getKart(i);
        if (!k || k == ctx.kart || k->isEliminated())
            continue;
        if (static_cast<int>(ctx.world->getKartTeam(i)) == ctx.team)
        {
            Vec3 lc = inv_t(k->getXYZ());
            float d2 = lc.getX() * lc.getX() + lc.getZ() * lc.getZ();
            if (d2 < tm_d2)
            {
                tm_d2 = d2;
                tm_lc = lc;
                has_tm = true;
            }
        }
    }
    f[FeatureSchema::FEAT_SOC_TEAMMATE_REL_X]   = FeatureSchema::clampFloat(tm_lc.getX() / 60.0f, -1.0f, 1.0f);
    f[FeatureSchema::FEAT_SOC_TEAMMATE_REL_Z]   = FeatureSchema::clampFloat(tm_lc.getZ() / 60.0f, -1.0f, 1.0f);
    f[FeatureSchema::FEAT_SOC_TEAMMATE_PRESENT] = has_tm ? 1.0f : 0.0f;

    const int own_score = ctx.world->getScore(static_cast<KartTeam>(ctx.team));
    const int opp_score = ctx.world->getScore(static_cast<KartTeam>(ctx.opp_team));
    f[FeatureSchema::FEAT_SOC_SCORE_DIFF_NORM] =
        FeatureSchema::clampFloat(static_cast<float>(own_score - opp_score) / 5.0f, -1.0f, 1.0f);
    f[FeatureSchema::FEAT_SOC_BALL_THREAT_OWN_GOAL] =
        ctx.world->ballApproachingGoal(static_cast<KartTeam>(ctx.team)) ? 1.0f : 0.0f;
    f[FeatureSchema::FEAT_SOC_TIME_CONTEXT_NORM] =
        FeatureSchema::clampFloat(ctx.world->getTime() / 180.0f, 0.0f, 1.0f);

    // 4 Tactical candidates for SoccerAI:
    // 0: Offensive ball aim, 1: Intercept opponent ball chaser, 2: Nearest good item, 3: Guard own-goal side
    const int ball_node = ctx.world->getBallNode();
    writeCandidateToSnapshot(0, ctx.kart, opp_aim,
                             FeatureSchema::clampFloat(to_ball.length_2d() / 100.0f, 0.0f, 1.0f),
                             ball_node, ball_node != Graph::UNKNOWN_SECTOR, out_snapshot);

    int opp_chaser_id = ctx.world->getBallChaser(static_cast<KartTeam>(ctx.opp_team));
    if (opp_chaser_id >= 0 && opp_chaser_id < static_cast<int>(ctx.world->getNumKarts()))
    {
        const AbstractKart* oc = ctx.world->getKart(opp_chaser_id);
        int oc_node = ctx.world->getSectorForKart(oc);
        float d = (oc->getXYZ() - ctx.kart->getXYZ()).length_2d();
        writeCandidateToSnapshot(1, ctx.kart, oc->getXYZ(),
                                 FeatureSchema::clampFloat(d / 100.0f, 0.0f, 1.0f),
                                 oc_node, oc_node != Graph::UNKNOWN_SECTOR, out_snapshot);
    }
    else
    {
        writeCandidateToSnapshot(1, ctx.kart, Vec3(0, 0, 0), 1.0f, -1, false, out_snapshot);
    }

    // Nearest available good arena item
    Vec3 item_pt(0, 0, 0);
    int item_node = -1;
    float best_item_dist = 99999.0f;
    if (ctx.item_manager && ctx.graph)
    {
        for (unsigned int i = 0; i < ctx.graph->getNumNodes(); ++i)
        {
            const Item* it = ctx.item_manager->getFirstItemInQuad(i);
            if (!it || !it->isAvailable() || it->isNegativeItem())
                continue;
            const float d = ctx.graph->getDistance(it->getGraphNode(), ctx.current_node);
            if (d < best_item_dist)
            {
                best_item_dist = d;
                item_pt = it->getXYZ();
                item_node = it->getGraphNode();
            }
        }
    }
    writeCandidateToSnapshot(2, ctx.kart, item_pt,
                             FeatureSchema::clampFloat(best_item_dist / 100.0f, 0.0f, 1.0f),
                             item_node, item_node >= 0, out_snapshot);

    // Guard / defensive pivot (midpoint between ball and own goal rescue transform)
    const Vec3 guard_pt = (ball_pos + own_aim) * 0.5f;
    int guard_node = ctx.graph ? ctx.current_node : -1;
    if (ctx.graph)
        ctx.graph->findRoadSector(guard_pt, &guard_node);
    writeCandidateToSnapshot(3, ctx.kart, guard_pt, 0.3f,
                             guard_node, guard_node != Graph::UNKNOWN_SECTOR, out_snapshot);

    out_snapshot->features_valid = FeatureSchema::sanitizeFeatures(out_snapshot->features);
    return out_snapshot->features_valid;
}

bool FeatureExtractor::extractBattleSnapshot(const BattleFeatureContext& ctx,
                                             OpponentSnapshot* out_snapshot)
{
    if (!ctx.kart || !ctx.world || !out_snapshot)
        return false;

    *out_snapshot = OpponentSnapshot();
    out_snapshot->kart_id         = ctx.kart->getWorldKartId();
    out_snapshot->race_generation = ctx.race_generation;
    out_snapshot->simulation_tick = ctx.simulation_tick;
    out_snapshot->timestamp_ms    = StkTime::getMonoTimeMs();
    out_snapshot->policy_id       = PolicyId::BATTLE;
    out_snapshot->minor_mode      = static_cast<int32_t>(RaceManager::get()->getMinorMode());
    out_snapshot->schema_version  = AK_FEATURE_SCHEMA_VERSION;
    out_snapshot->kart_max_speed  = ctx.kart->getCurrentMaxSpeed();
    out_snapshot->safe_turn_speed = out_snapshot->kart_max_speed;

    const WorldWithRank* wr = dynamic_cast<const WorldWithRank*>(ctx.world);
    if (wr)
        out_snapshot->off_road = !wr->isOnRoad(ctx.kart->getWorldKartId());

    Vec3 ref_dir(0, 0, 1);
    if (ctx.closest_kart)
        ref_dir = ctx.closest_kart->getXYZ() - ctx.kart->getXYZ();
    fillCommonFeatures(ctx.kart, ctx.world, ref_dir, out_snapshot);

    auto& f = out_snapshot->features;
    const btTransform inv_t = ctx.kart->getTrans().inverse();

    if (ctx.closest_kart)
    {
        Vec3 tgt_lc = inv_t(ctx.closest_kart->getXYZ());
        Vec3 tgt_vel_lc = quatRotate(inv_t.getRotation(), ctx.closest_kart->getVelocity());
        f[FeatureSchema::FEAT_BAT_TARGET_REL_X]   = FeatureSchema::clampFloat(tgt_lc.getX() / 60.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_BAT_TARGET_REL_Z]   = FeatureSchema::clampFloat(tgt_lc.getZ() / 60.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_BAT_TARGET_REL_VX]  = FeatureSchema::clampFloat(tgt_vel_lc.getX() / 30.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_BAT_TARGET_REL_VZ]  = FeatureSchema::clampFloat(tgt_vel_lc.getZ() / 30.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_BAT_TARGET_PRESENT] = 1.0f;
    }

    if (ProjectileManager::get())
    {
        const bool pclose = ProjectileManager::get()->projectileIsClose(ctx.kart, 15.0f);
        f[FeatureSchema::FEAT_BAT_PROJECTILE_CLOSE] = pclose ? 1.0f : 0.0f;
        int pcnt = ProjectileManager::get()->getNearbyProjectileCount(
            ctx.kart, 25.0f, PowerupManager::POWERUP_CAKE, true) +
                   ProjectileManager::get()->getNearbyProjectileCount(
            ctx.kart, 25.0f, PowerupManager::POWERUP_BOWLING, true);
        f[FeatureSchema::FEAT_BAT_PROJECTILE_COUNT] =
            FeatureSchema::clampFloat(static_cast<float>(pcnt) / 5.0f, 0.0f, 1.0f);
    }

    Vec3 good_pt(0, 0, 0), bad_pt(0, 0, 0);
    int good_node = -1;
    float best_good = 99999.0f;
    float best_bad  = 99999.0f;
    if (ctx.item_manager && ctx.graph)
    {
        for (unsigned int i = 0; i < ctx.graph->getNumNodes(); ++i)
        {
            const Item* it = ctx.item_manager->getFirstItemInQuad(i);
            if (!it || !it->isAvailable())
                continue;
            const float d = ctx.graph->getDistance(it->getGraphNode(), ctx.current_node);
            if (it->isNegativeItem())
            {
                if (d < best_bad) { best_bad = d; bad_pt = it->getXYZ(); }
            }
            else
            {
                if (d < best_good) { best_good = d; good_pt = it->getXYZ(); good_node = it->getGraphNode(); }
            }
        }
    }
    if (good_node >= 0)
    {
        Vec3 g_lc = inv_t(good_pt);
        f[FeatureSchema::FEAT_BAT_GOOD_ITEM_REL_X] = FeatureSchema::clampFloat(g_lc.getX() / 50.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_BAT_GOOD_ITEM_REL_Z] = FeatureSchema::clampFloat(g_lc.getZ() / 50.0f, -1.0f, 1.0f);
    }
    if (best_bad < 90000.0f)
    {
        Vec3 b_lc = inv_t(bad_pt);
        f[FeatureSchema::FEAT_BAT_BAD_ITEM_REL_X] = FeatureSchema::clampFloat(b_lc.getX() / 50.0f, -1.0f, 1.0f);
        f[FeatureSchema::FEAT_BAT_BAD_ITEM_REL_Z] = FeatureSchema::clampFloat(b_lc.getZ() / 50.0f, -1.0f, 1.0f);
    }

    const bool has_off = (ctx.kart->getPowerup() &&
                          ctx.kart->getPowerup()->getType() != PowerupManager::POWERUP_NOTHING) ||
                         (ctx.kart->getAttachment() &&
                          ctx.kart->getAttachment()->getType() == Attachment::ATTACH_SWATTER);
    f[FeatureSchema::FEAT_BAT_HAS_OFFENSIVE_ITEM] = has_off ? 1.0f : 0.0f;
    f[FeatureSchema::FEAT_BAT_IS_SHIELDED]        = ctx.kart->isShielded() ? 1.0f : 0.0f;
    f[FeatureSchema::FEAT_BAT_LIVES_OR_SCORE_NORM] = ctx.is_three_strikes
        ? FeatureSchema::clampFloat(static_cast<float>(ctx.lives_or_score) / 3.0f, 0.0f, 1.0f)
        : FeatureSchema::clampFloat(static_cast<float>(ctx.lives_or_score) / 10.0f, 0.0f, 1.0f);
    f[FeatureSchema::FEAT_BAT_TIME_CONTEXT_NORM] =
        FeatureSchema::clampFloat(ctx.world->getTime() / 180.0f, 0.0f, 1.0f);
    f[FeatureSchema::FEAT_BAT_IS_THREE_STRIKES] = ctx.is_three_strikes ? 1.0f : 0.0f;

    // 4 Tactical Battle candidates:
    // 0: Attack closest target kart, 1: Nearest powerup/item,
    // 2: Nearest active SpareTire (if spawned), 3: Evasive flank node away from threat
    if (ctx.closest_kart && wr)
    {
        int tgt_node = wr->getSectorForKart(ctx.closest_kart);
        float d = (ctx.closest_kart->getXYZ() - ctx.kart->getXYZ()).length_2d();
        writeCandidateToSnapshot(0, ctx.kart, ctx.closest_kart->getXYZ(),
                                 FeatureSchema::clampFloat(d / 100.0f, 0.0f, 1.0f),
                                 tgt_node, tgt_node != Graph::UNKNOWN_SECTOR, out_snapshot);
    }
    else
    {
        writeCandidateToSnapshot(0, ctx.kart, Vec3(0, 0, 0), 1.0f, -1, false, out_snapshot);
    }

    writeCandidateToSnapshot(1, ctx.kart, good_pt,
                             FeatureSchema::clampFloat(best_good / 100.0f, 0.0f, 1.0f),
                             good_node, good_node >= 0, out_snapshot);

    // Candidate 2: moving SpareTireAI if present
    Vec3 sta_pt(0, 0, 0);
    int sta_node = -1;
    float sta_dist = 99999.0f;
    if (wr)
    {
        for (unsigned int i = 0; i < ctx.world->getNumKarts(); ++i)
        {
            const AbstractKart* k = ctx.world->getKart(i);
            const SpareTireAI* sta = k ? dynamic_cast<const SpareTireAI*>(k->getController()) : nullptr;
            if (sta && sta->isMoving())
            {
                float d = (k->getXYZ() - ctx.kart->getXYZ()).length_2d();
                if (d < sta_dist)
                {
                    sta_dist = d;
                    sta_pt = k->getXYZ();
                    sta_node = wr->getSectorForKart(k);
                }
            }
        }
    }
    writeCandidateToSnapshot(2, ctx.kart, sta_pt,
                             FeatureSchema::clampFloat(sta_dist / 100.0f, 0.0f, 1.0f),
                             sta_node, sta_node >= 0, out_snapshot);

    // Candidate 3: Evasive adjacent ArenaNode maximizing distance from closest opponent
    Vec3 evade_pt(0, 0, 0);
    int evade_node = -1;
    if (ctx.graph && ctx.current_node != Graph::UNKNOWN_SECTOR)
    {
        ArenaNode* cur = ctx.graph->getNode(ctx.current_node);
        if (cur)
        {
            float best_clear = -1.0f;
            for (int adj : cur->getAdjacentNodes())
            {
                const ArenaNode* an = ctx.graph->getNode(adj);
                if (!an) continue;
                float clear = ctx.closest_kart
                    ? (an->getCenter() - ctx.closest_kart->getXYZ()).length_2d()
                    : 10.0f;
                if (clear > best_clear)
                {
                    best_clear = clear;
                    evade_node = adj;
                    evade_pt = an->getCenter();
                }
            }
        }
    }
    writeCandidateToSnapshot(3, ctx.kart, evade_pt, 0.25f,
                             evade_node, evade_node >= 0, out_snapshot);

    out_snapshot->features_valid = FeatureSchema::sanitizeFeatures(out_snapshot->features);
    return out_snapshot->features_valid;
}

int FeatureExtractor::matchExpertTargetToCandidate(
    const AbstractKart* kart,
    const Vec3& expert_target,
    const std::array<NavigationCandidate, AK_NUM_CANDIDATES>& candidates,
    float max_angle_diff_rad)
{
    if (!kart)
        return AK_CLASSICAL_FALLBACK_CLASS;

    const btTransform inv_t = kart->getTrans().inverse();
    const Vec3 exp_lc = inv_t(expert_target);
    const float exp_len = std::sqrt(exp_lc.getX() * exp_lc.getX() + exp_lc.getZ() * exp_lc.getZ());
    if (exp_len < 1e-3f || !std::isfinite(exp_len))
        return AK_CLASSICAL_FALLBACK_CLASS;

    const float exp_ang = std::atan2(exp_lc.getX(), exp_lc.getZ());

    int best_idx = AK_CLASSICAL_FALLBACK_CLASS;
    float best_score = std::numeric_limits<float>::max();

    for (int i = 0; i < AK_NUM_CANDIDATES; ++i)
    {
        if (!candidates[i].valid)
            continue;
        Vec3 c_vec(candidates[i].world_x, candidates[i].world_y, candidates[i].world_z);
        Vec3 c_lc = inv_t(c_vec);
        const float c_len = std::sqrt(c_lc.getX() * c_lc.getX() + c_lc.getZ() * c_lc.getZ());
        if (c_len < 1e-3f)
            continue;
        const float c_ang = std::atan2(c_lc.getX(), c_lc.getZ());
        float adiff = std::fabs(c_ang - exp_ang);
        if (adiff > 3.14159265f)
            adiff = 6.2831853f - adiff;

        // Require close heading alignment AND consistent spatial side/range
        const float dist_delta = (c_vec - expert_target).length_2d();
        if (adiff <= max_angle_diff_rad && dist_delta <= std::max(8.0f, 0.5f * exp_len))
        {
            const float score = adiff + 0.02f * dist_delta;
            if (score < best_score)
            {
                best_score = score;
                best_idx = i;
            }
        }
    }
    return best_idx;
}

} // namespace NeuralAI
} // namespace AnimalKart
