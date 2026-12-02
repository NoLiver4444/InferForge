#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include <coursework/json_converter.hpp>
#include <ml/tensor/tensor.hpp>
#include <nlohmann/json.hpp>

namespace coursework {

using json = nlohmann::json;

// ============================================================
// Deserialization
// ============================================================

TEST(JsonConverterTest, ParsesValidRequest) {
    JsonConverter converter;

    const std::string json_text = R"({
        "model_id": "model_1",
        "input": [2.0, 1.0]
    })";

    auto request = converter.parsePredictionRequest(json_text);

    EXPECT_EQ(request.model_id, "model_1");
    EXPECT_EQ(request.input.size(), 2u);
}

TEST(JsonConverterTest, PreservesInputValues) {
    JsonConverter converter;

    auto request = converter.parsePredictionRequest(R"({
        "model_id": "model_1",
        "input": [2.5, -3.0, 0.0, 7.25]
    })");

    ASSERT_EQ(request.input.size(), 4u);

    EXPECT_FLOAT_EQ(request.input(0, 0), 2.5f);
    EXPECT_FLOAT_EQ(request.input(0, 1), -3.0f);
    EXPECT_FLOAT_EQ(request.input(0, 2), 0.0f);
    EXPECT_FLOAT_EQ(request.input(0, 3), 7.25f);
}

TEST(JsonConverterTest, CreatesCorrectTensorShape) {
    JsonConverter converter;

    auto request = converter.parsePredictionRequest(R"({
        "model_id": "model_1",
        "input": [1.0, 2.0, 3.0]
    })");

    ASSERT_EQ(request.input.ndim(), 2u);

    EXPECT_EQ(request.input.shape()[0], 1u);
    EXPECT_EQ(request.input.shape()[1], 3u);
    EXPECT_EQ(request.input.size(), 3u);
}

TEST(JsonConverterTest, ParsesSingleInputValue) {
    JsonConverter converter;

    auto request = converter.parsePredictionRequest(R"({
        "model_id": "model_1",
        "input": [5.0]
    })");

    ASSERT_EQ(request.input.ndim(), 2u);

    EXPECT_EQ(request.input.shape()[0], 1u);
    EXPECT_EQ(request.input.shape()[1], 1u);
    EXPECT_FLOAT_EQ(request.input(0, 0), 5.0f);
}

TEST(JsonConverterTest, AcceptsIntegerValues) {
    JsonConverter converter;

    auto request = converter.parsePredictionRequest(R"({
        "model_id": "model_1",
        "input": [1, -2, 3]
    })");

    ASSERT_EQ(request.input.size(), 3u);

    EXPECT_FLOAT_EQ(request.input(0, 0), 1.0f);
    EXPECT_FLOAT_EQ(request.input(0, 1), -2.0f);
    EXPECT_FLOAT_EQ(request.input(0, 2), 3.0f);
}

// ============================================================
// Request validation
// ============================================================

TEST(JsonConverterTest, InvalidJsonThrows) {
    JsonConverter converter;

    EXPECT_THROW(converter.parsePredictionRequest("{invalid json}"), json::parse_error);
}

TEST(JsonConverterTest, MissingModelIdThrows) {
    JsonConverter converter;

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "input": [1.0, 2.0]
        })"),
                 json::out_of_range);
}

TEST(JsonConverterTest, EmptyModelIdThrows) {
    JsonConverter converter;

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": "",
            "input": [1.0, 2.0]
        })"),
                 std::invalid_argument);
}

TEST(JsonConverterTest, InvalidModelIdTypeThrows) {
    JsonConverter converter;

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": 123,
            "input": [1.0, 2.0]
        })"),
                 json::type_error);
}

TEST(JsonConverterTest, MissingInputThrows) {
    JsonConverter converter;

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": "model_1"
        })"),
                 json::out_of_range);
}

TEST(JsonConverterTest, EmptyInputThrows) {
    JsonConverter converter;

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": "model_1",
            "input": []
        })"),
                 std::invalid_argument);
}

TEST(JsonConverterTest, NonArrayInputThrows) {
    JsonConverter converter;

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": "model_1",
            "input": 42.0
        })"),
                 std::invalid_argument);

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": "model_1",
            "input": {"value": 42.0}
        })"),
                 std::invalid_argument);
}

TEST(JsonConverterTest, NonNumericInputThrows) {
    JsonConverter converter;

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": "model_1",
            "input": [1.0, "hello", 3.0]
        })"),
                 std::invalid_argument);

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": "model_1",
            "input": [1.0, true]
        })"),
                 std::invalid_argument);

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": "model_1",
            "input": [null]
        })"),
                 std::invalid_argument);

    EXPECT_THROW(converter.parsePredictionRequest(R"({
            "model_id": "model_1",
            "input": [[1.0, 2.0]]
        })"),
                 std::invalid_argument);
}

// ============================================================
// Serialization
// ============================================================

TEST(JsonConverterTest, SerializesResponse) {
    JsonConverter converter;

    PredictionResponse response;

    response.output = ml::Tensor<float>({1, 1});
    response.output(0, 0) = 6.0f;

    const std::string result = converter.serializePredictionResponse(response);

    const json parsed = json::parse(result);

    ASSERT_TRUE(parsed.is_object());
    ASSERT_TRUE(parsed.contains("output"));
    ASSERT_TRUE(parsed["output"].is_array());
    ASSERT_EQ(parsed["output"].size(), 1u);

    EXPECT_FLOAT_EQ(parsed["output"][0].get<float>(), 6.0f);
}

TEST(JsonConverterTest, SerializesMultipleOutputValues) {
    JsonConverter converter;

    PredictionResponse response;

    response.output = ml::Tensor<float>({1, 4});

    response.output(0, 0) = 0.25f;
    response.output(0, 1) = -2.5f;
    response.output(0, 2) = 0.0f;
    response.output(0, 3) = 10.0f;

    const json parsed = json::parse(converter.serializePredictionResponse(response));

    ASSERT_TRUE(parsed.contains("output"));
    ASSERT_TRUE(parsed["output"].is_array());
    ASSERT_EQ(parsed["output"].size(), 4u);

    EXPECT_FLOAT_EQ(parsed["output"][0].get<float>(), 0.25f);
    EXPECT_FLOAT_EQ(parsed["output"][1].get<float>(), -2.5f);
    EXPECT_FLOAT_EQ(parsed["output"][2].get<float>(), 0.0f);
    EXPECT_FLOAT_EQ(parsed["output"][3].get<float>(), 10.0f);
}

TEST(JsonConverterTest, DoesNotModifyResponse) {
    JsonConverter converter;

    PredictionResponse response;

    response.output = ml::Tensor<float>({1, 2});

    response.output(0, 0) = 2.0f;
    response.output(0, 1) = -3.0f;

    converter.serializePredictionResponse(response);

    ASSERT_EQ(response.output.ndim(), 2u);

    EXPECT_EQ(response.output.shape()[0], 1u);
    EXPECT_EQ(response.output.shape()[1], 2u);

    EXPECT_FLOAT_EQ(response.output(0, 0), 2.0f);
    EXPECT_FLOAT_EQ(response.output(0, 1), -3.0f);
}

TEST(JsonConverterTest, InvalidOutputShapeThrows) {
    JsonConverter converter;

    PredictionResponse response;

    // Rank-1 tensor
    response.output = ml::Tensor<float>({3});

    EXPECT_THROW(converter.serializePredictionResponse(response), std::invalid_argument);

    // Multiple samples in one batch
    response.output = ml::Tensor<float>({2, 3});

    EXPECT_THROW(converter.serializePredictionResponse(response), std::invalid_argument);

    // Rank-3 tensor
    response.output = ml::Tensor<float>({1, 2, 3});

    EXPECT_THROW(converter.serializePredictionResponse(response), std::invalid_argument);

    // Default empty tensor
    response.output = ml::Tensor<float>();

    EXPECT_THROW(converter.serializePredictionResponse(response), std::invalid_argument);
}

}  // namespace coursework