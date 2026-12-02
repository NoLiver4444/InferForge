
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>

#include <boost/beast/http.hpp>
#include <nlohmann/json.hpp>

#include <coursework/inference_engine.hpp>
#include <coursework/json_converter.hpp>
#include <coursework/model_manager.hpp>
#include <coursework/prediction_service.hpp>
#include <coursework/request_handler.hpp>
#include <coursework/server.hpp>

#include <ml/layers/linear.hpp>
#include <ml/models/model.hpp>
#include <ml/models/sequential.hpp>
#include <ml/tensor/tensor.hpp>

namespace coursework {

namespace http = boost::beast::http;
using json = nlohmann::json;

class HttpServerTest : public ::testing::Test {
protected:
    ModelManager manager;
    InferenceEngine engine;
    PredictionService service;
    RequestHandler handler;
    JsonConverter converter;
    HttpServer server;

    HttpServerTest()
        : service(manager, engine),
          handler(service),
          server(handler, converter, 0) {}

    void registerLinearModel() {
        ml::Tensor<float> weights({2, 1});
        weights(0, 0) = 2.0f;
        weights(1, 0) = 3.0f;

        ml::Tensor<float> bias({1});
        bias(0) = -1.0f;

        ml::Sequential<float> network;

        network.add(
            std::make_unique<ml::Linear<float>>(
                weights, bias
            )
        );

        auto model = std::make_shared<ml::Model>(
            "linear_model",
            std::move(network)
        );

        manager.add(model);
    }

    http::request<http::string_body> makeRequest(
        http::verb method,
        const std::string& target,
        const std::string& body = ""
    ) {
        http::request<http::string_body> request{
            method,
            target,
            11
        };

        request.set(
            http::field::content_type,
            "application/json"
        );

        request.body() = body;
        request.prepare_payload();

        return request;
    }
};

// ============================================================
// Health endpoint
// ============================================================

TEST_F(HttpServerTest, HealthReturns200) {
    auto request = makeRequest(
        http::verb::get,
        "/health"
    );

    auto response = server.handleRequest(request);

    EXPECT_EQ(response.result(), http::status::ok);

    const json body = json::parse(response.body());

    EXPECT_EQ(body.at("status"), "ok");
}

TEST_F(HttpServerTest, HealthRejectsPost) {
    auto request = makeRequest(
        http::verb::post,
        "/health"
    );

    auto response = server.handleRequest(request);

    EXPECT_EQ(
        response.result(),
        http::status::method_not_allowed
    );

    EXPECT_EQ(
        response[http::field::allow],
        "GET"
    );
}

// ============================================================
// Routing
// ============================================================

TEST_F(HttpServerTest, UnknownRouteReturns404) {
    auto request = makeRequest(
        http::verb::get,
        "/unknown"
    );

    auto response = server.handleRequest(request);

    EXPECT_EQ(
        response.result(),
        http::status::not_found
    );

    const json body = json::parse(response.body());

    EXPECT_EQ(body.at("error"), "Not Found");
}

TEST_F(HttpServerTest, PredictRejectsGet) {
    auto request = makeRequest(
        http::verb::get,
        "/predict"
    );

    auto response = server.handleRequest(request);

    EXPECT_EQ(
        response.result(),
        http::status::method_not_allowed
    );

    EXPECT_EQ(
        response[http::field::allow],
        "POST"
    );
}

// ============================================================
// Prediction
// ============================================================

TEST_F(HttpServerTest, PredictReturnsModelOutput) {
    registerLinearModel();

    auto request = makeRequest(
        http::verb::post,
        "/predict",
        R"({
            "model_id": "linear_model",
            "input": [2.0, 1.0]
        })"
    );

    auto response = server.handleRequest(request);

    ASSERT_EQ(response.result(), http::status::ok);

    const json body = json::parse(response.body());

    ASSERT_TRUE(body.contains("output"));
    ASSERT_TRUE(body["output"].is_array());
    ASSERT_EQ(body["output"].size(), 1u);

    // y = 2*2 + 3*1 - 1 = 6
    EXPECT_FLOAT_EQ(
        body["output"][0].get<float>(),
        6.0f
    );
}

TEST_F(HttpServerTest, UnknownModelReturns404) {
    auto request = makeRequest(
        http::verb::post,
        "/predict",
        R"({
            "model_id": "missing_model",
            "input": [2.0, 1.0]
        })"
    );

    auto response = server.handleRequest(request);

    EXPECT_EQ(
        response.result(),
        http::status::not_found
    );

    const json body = json::parse(response.body());

    EXPECT_EQ(body.at("error"), "Model Not Found");
}

// ============================================================
// Bad requests
// ============================================================

TEST_F(HttpServerTest, InvalidJsonReturns400) {
    auto request = makeRequest(
        http::verb::post,
        "/predict",
        "{invalid json}"
    );

    auto response = server.handleRequest(request);

    EXPECT_EQ(
        response.result(),
        http::status::bad_request
    );

    const json body = json::parse(response.body());

    EXPECT_EQ(body.at("error"), "Bad Request");
}

TEST_F(HttpServerTest, NonNumericInputReturns400) {
    auto request = makeRequest(
        http::verb::post,
        "/predict",
        R"({
            "model_id": "linear_model",
            "input": ["hello", 2.0]
        })"
    );

    auto response = server.handleRequest(request);

    EXPECT_EQ(
        response.result(),
        http::status::bad_request
    );
}

TEST_F(HttpServerTest, MissingModelIdReturns400) {
    auto request = makeRequest(
        http::verb::post,
        "/predict",
        R"({
            "input": [2.0, 1.0]
        })"
    );

    auto response = server.handleRequest(request);

    EXPECT_EQ(
        response.result(),
        http::status::bad_request
    );
}

// ============================================================
// Reliability
// ============================================================

TEST_F(HttpServerTest, ValidRequestWorksAfterBadRequest) {
    registerLinearModel();

    auto invalid_request = makeRequest(
        http::verb::post,
        "/predict",
        R"({
            "model_id": "",
            "input": [2.0, 1.0]
        })"
    );

    auto invalid_response =
        server.handleRequest(invalid_request);

    ASSERT_EQ(
        invalid_response.result(),
        http::status::bad_request
    );

    auto valid_request = makeRequest(
        http::verb::post,
        "/predict",
        R"({
            "model_id": "linear_model",
            "input": [2.0, 1.0]
        })"
    );

    auto valid_response =
        server.handleRequest(valid_request);

    ASSERT_EQ(
        valid_response.result(),
        http::status::ok
    );

    const json body = json::parse(valid_response.body());

    ASSERT_EQ(body["output"].size(), 1u);

    EXPECT_FLOAT_EQ(
        body["output"][0].get<float>(),
        6.0f
    );
}

}  // namespace coursework
