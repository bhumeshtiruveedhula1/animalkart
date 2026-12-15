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

#ifndef HEADER_ANIMALKART_DECISION_VALIDATOR_HPP
#define HEADER_ANIMALKART_DECISION_VALIDATOR_HPP

#include "ai/neural/neural_types.hpp"

#include <cstdint>

namespace AnimalKart
{
namespace NeuralAI
{

class DecisionValidator
{
private:
    int      m_maximum_prediction_age_ms;
    uint64_t m_last_log_ms[18];

    void logFallbackRateLimited(FallbackReason reason, uint32_t kart_id, uint64_t now_ms);

public:
    DecisionValidator();

    void setMaxPredictionAgeMs(int max_age_ms) { m_maximum_prediction_age_ms = max_age_ms; }

    ValidatedDecision validate(const OpponentSnapshot& snapshot,
                               const PolicyPrediction& prediction,
                               uint64_t active_race_generation,
                               uint64_t now_ms);
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
