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

#ifndef HEADER_ANIMALKART_BATTLE_POLICY_HPP
#define HEADER_ANIMALKART_BATTLE_POLICY_HPP

#include "ai/neural/neural_types.hpp"

#include <string>

namespace AnimalKart
{
namespace NeuralAI
{

class InferenceBackend;

class BattlePolicy
{
private:
    ModelMetadata m_metadata;
    bool          m_model_loaded;
    std::string   m_model_xml_path;
    std::string   m_selected_device;

public:
    BattlePolicy();

    bool load(const std::string& model_xml_path, InferenceBackend* backend);
    void unload();

    void normalizeFeatures(const std::array<float, AK_NUM_FEATURES>& raw,
                           float* out_normalized) const;

    static void decodePrediction(const OpponentSnapshot& snap,
                                 const float* nav_logits,
                                 float speed_pred,
                                 PolicyPrediction* out_pred);

    bool                 isLoaded() const          { return m_model_loaded; }
    const ModelMetadata& getMetadata() const       { return m_metadata; }
    const std::string&   getSelectedDevice() const { return m_selected_device; }
};

} // namespace NeuralAI
} // namespace AnimalKart

#endif
