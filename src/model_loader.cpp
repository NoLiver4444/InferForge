
#include <coursework/model_loader.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#include <ml/layers/linear.hpp>
#include <ml/layers/relu.hpp>
#include <ml/layers/sigmoid.hpp>
#include <ml/models/sequential.hpp>
#include <ml/tensor/tensor.hpp>

namespace coursework {

namespace {

using json = nlohmann::json;

std::size_t readPositiveSize(
    const json& object,
    const std::string& field
) {
    const auto& value = object.at(field);

    if (!value.is_number_integer()) {
        throw std::invalid_argument(
            field + " must be a positive integer"
        );
    }

    std::uint64_t number = 0;

    if (value.is_number_unsigned()) {
        number = value.get<std::uint64_t>();
    } else {
        const auto signed_number = value.get<std::int64_t>();

        if (signed_number <= 0) {
            throw std::invalid_argument(
                field + " must be positive"
            );
        }

        number = static_cast<std::uint64_t>(signed_number);
    }

    if (number == 0 ||
        number > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument(
            field + " is out of range"
        );
    }

    return static_cast<std::size_t>(number);
}

float readFloat(const json& value) {
    if (!value.is_number()) {
        throw std::invalid_argument(
            "Model parameters must be numeric"
        );
    }

    const double number = value.get<double>();

    if (!std::isfinite(number) ||
        std::abs(number) > static_cast<double>(std::numeric_limits<float>::max())) {
        throw std::invalid_argument(
            "Model parameter must be a finite float"
        );
    }

    const float result = static_cast<float>(number);

    if (!std::isfinite(result)) {
        throw std::invalid_argument(
            "Model parameter must be finite"
        );
    }

    return result;
}

}  // namespace

std::shared_ptr<ml::Model> ModelLoader::loadFromFile(
    const std::string& path
) const {
    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Cannot open model file: " + path
        );
    }

    json j;
    file >> j;

    if (!j.is_object()) {
        throw std::invalid_argument(
            "Model configuration must be an object"
        );
    }

    std::string model_id =
        j.at("model_id").get<std::string>();

    if (model_id.empty()) {
        throw std::invalid_argument(
            "Model ID cannot be empty"
        );
    }

    const auto& layers = j.at("layers");

    if (!layers.is_array()) {
        throw std::invalid_argument(
            "Layers must be an array"
        );
    }

    if (layers.empty()) {
        throw std::invalid_argument(
            "Layers cannot be empty"
        );
    }

    ml::Sequential<float> network;

    std::size_t previous_out_features = 0;
    bool has_previous_linear = false;

    for (const auto& layer_json : layers) {
        if (!layer_json.is_object()) {
            throw std::invalid_argument(
                "Layer must be an object"
            );
        }

        std::string type =
            layer_json.at("type").get<std::string>();

        if (type == "linear") {
            const std::size_t in_features =
                readPositiveSize(layer_json, "in_features");

            const std::size_t out_features =
                readPositiveSize(layer_json, "out_features");

            if (has_previous_linear &&
                in_features != previous_out_features) {
                throw std::invalid_argument(
                    "Incompatible layer dimensions"
                );
            }

            const auto& weights_json =
                layer_json.at("weights");

            const auto& bias_json =
                layer_json.at("bias");

            if (!weights_json.is_array() ||
                weights_json.size() != in_features) {
                throw std::invalid_argument(
                    "Invalid weights shape"
                );
            }

            if (!bias_json.is_array() ||
                bias_json.size() != out_features) {
                throw std::invalid_argument(
                    "Invalid bias shape"
                );
            }

            ml::Tensor<float> weights({
                in_features,
                out_features
            });

            ml::Tensor<float> bias({out_features});

            for (std::size_t i = 0; i < in_features; ++i) {
                const auto& row = weights_json.at(i);

                if (!row.is_array() ||
                    row.size() != out_features) {
                    throw std::invalid_argument(
                        "Invalid weights row shape"
                    );
                }

                for (std::size_t k = 0; k < out_features; ++k) {
                    weights(i, k) = readFloat(row.at(k));
                }
            }

            for (std::size_t i = 0; i < out_features; ++i) {
                bias(i) = readFloat(bias_json.at(i));
            }

            network.add(
                std::make_unique<ml::Linear<float>>(
                    std::move(weights),
                    std::move(bias)
                )
            );

            previous_out_features = out_features;
            has_previous_linear = true;

        } else if (type == "relu") {
            network.add(
                std::make_unique<ml::ReLU<float>>()
            );

        } else if (type == "sigmoid") {
            network.add(
                std::make_unique<ml::Sigmoid<float>>()
            );

        } else {
            throw std::invalid_argument(
                "Unsupported layer type: " + type
            );
        }
    }

    return std::make_shared<ml::Model>(
        model_id,
        std::move(network)
    );
}

}  // namespace coursework
