
#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

#include <coursework/inference_engine.hpp>
#include <coursework/json_converter.hpp>
#include <coursework/model_manager.hpp>
#include <coursework/prediction_service.hpp>
#include <coursework/request_handler.hpp>

#include <ml/layers/linear.hpp>
#include <ml/models/model.hpp>
#include <ml/models/sequential.hpp>
#include <ml/tensor/tensor.hpp>

namespace coursework {

using json = nlohmann::json;

namespace {

std::shared_ptr<ml::Model> makeLinearModel(const std::string& id, float weight1, float weight2,
                                           float bias_value) {
    ml::Tensor<float> weights({2, 1});
    weights(0, 0) = weight1;
    weights(1, 0) = weight2;

    ml::Tensor<float> bias({1});
    bias(0) = bias_value;

    ml::Sequential<float> network;

    network.add(std::make_unique<ml::Linear<float>>(weights, bias));

    return std::make_shared<ml::Model>(id, std::move(network));
}

}  // namespace

// ============================================================
// Full prediction pipeline
// ============================================================

TEST(InferenceIntegrationTest, FullPredictionPipeline) {
    ModelManager manager;
    InferenceEngine engine;

    manager.add(makeLinearModel("linear_model", 2.0f, 3.0f, -1.0f));

    PredictionService service(manager, engine);
    RequestHandler handler(service);
    JsonConverter converter;

    const std::string request_json = R"({
        "model_id": "linear_model",
        "input": [2.0, 1.0]
    })";

    // JSON -> PredictionRequest
    PredictionRequest request = converter.parsePredictionRequest(request_json);

    // PredictionRequest -> PredictionResponse
    PredictionResponse response = handler.handle(request);

    // PredictionResponse -> JSON
    std::string response_json = converter.serializePredictionResponse(response);

    json result = json::parse(response_json);

    ASSERT_TRUE(result.is_object());
    ASSERT_TRUE(result.contains("output"));
    ASSERT_TRUE(result["output"].is_array());
    ASSERT_EQ(result["output"].size(), 1u);

    // y = 2*2 + 3*1 - 1 = 6
    EXPECT_FLOAT_EQ(result["output"][0].get<float>(), 6.0f);
}

// ============================================================
// Model selection
// ============================================================

TEST(InferenceIntegrationTest, SelectsCorrectModelById) {
    ModelManager manager;
    InferenceEngine engine;

    manager.add(makeLinearModel("model_a", 2.0f, 3.0f, -1.0f));

    manager.add(makeLinearModel("model_b", 4.0f, 5.0f, 2.0f));

    PredictionService service(manager, engine);
    RequestHandler handler(service);
    JsonConverter converter;

    const std::string request_json = R"({
        "model_id": "model_b",
        "input": [2.0, 1.0]
    })";

    PredictionRequest request = converter.parsePredictionRequest(request_json);

    PredictionResponse response = handler.handle(request);

    const json result = json::parse(converter.serializePredictionResponse(response));

    ASSERT_TRUE(result.contains("output"));
    ASSERT_EQ(result["output"].size(), 1u);

    // model_b: y = 4*2 + 5*1 + 2 = 15
    EXPECT_FLOAT_EQ(result["output"][0].get<float>(), 15.0f);
}

// ============================================================
// Unknown model
// ============================================================

TEST(InferenceIntegrationTest, UnknownModelThrows) {
    ModelManager manager;
    InferenceEngine engine;

    manager.add(makeLinearModel("existing_model", 2.0f, 3.0f, -1.0f));

    PredictionService service(manager, engine);
    RequestHandler handler(service);
    JsonConverter converter;

    const std::string request_json = R"({
        "model_id": "missing_model",
        "input": [2.0, 1.0]
    })";

    PredictionRequest request = converter.parsePredictionRequest(request_json);

    EXPECT_THROW(handler.handle(request), std::out_of_range);
}

}  // namespace coursework
