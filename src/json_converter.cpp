#include <coursework/json_converter.hpp>

#include <cstddef>
#include <string>
#include <ml/core/vector.hpp>
#include <stdexcept>

#include <nlohmann/json.hpp>
#include <ml/tensor/tensor.hpp>

namespace coursework {

using json = nlohmann::json;

PredictionRequest JsonConverter::parsePredictionRequest(const std::string& json_text) const {
    json j = json::parse(json_text);

    std::string model_id = j.at("model_id").get<std::string>();

    if (model_id.empty()) {
        throw std::invalid_argument("Model ID cannot be empty");
    }

    Vector<float> raw_input;

    if (!j.at("input").is_array()) {
        throw std::invalid_argument("Input must be an array");
    }

    for (const auto& value : j.at("input")) {
        if (!value.is_number()) {
            throw std::invalid_argument("Input values must be numeric");
        }

        raw_input.push_back(value.get<float>());
    }

    if (raw_input.empty()) {
        throw std::invalid_argument("Input cannot be empty");
    }

    ml::Tensor<float> input({1, raw_input.size()});

    for (std::size_t i = 0; i < raw_input.size(); ++i) {
        input(0, i) = raw_input[i];
    }

    return {model_id, input};
}

std::string JsonConverter::serializePredictionResponse(const PredictionResponse& response) const {
    if (response.output.ndim() != 2 || response.output.shape()[0] != 1) {
        throw std::invalid_argument("Invalid output shape");
    }

    json output = json::array();

    for (std::size_t i = 0; i < response.output.size(); ++i) {
        auto value = response.output.data()[i];

        output.push_back(value);
    }

    json j;

    j["output"] = output;

    return j.dump();
}

}  // namespace coursework