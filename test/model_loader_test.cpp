
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include <coursework/model_loader.hpp>
#include <ml/tensor/tensor.hpp>

namespace coursework {

namespace fs = std::filesystem;
using json = nlohmann::json;

class ModelLoaderTest : public ::testing::Test {
protected:
    ModelLoader loader;
    fs::path test_dir;

    void SetUp() override {
        static std::atomic<unsigned long long> counter{0};

        const auto timestamp =
            std::chrono::steady_clock::now()
                .time_since_epoch()
                .count();

        test_dir = fs::temp_directory_path() /
            ("inferforge_model_loader_" +
             std::to_string(timestamp) + "_" +
             std::to_string(counter.fetch_add(1)));

        fs::create_directories(test_dir);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(test_dir, ec);
    }

    fs::path writeText(const std::string& content) {
        const fs::path path = test_dir / "model.json";

        std::ofstream file(path);

        if (!file) {
            throw std::runtime_error(
                "Cannot create temporary test file"
            );
        }

        file << content;
        file.close();

        if (!file) {
            throw std::runtime_error(
                "Cannot write temporary test file"
            );
        }

        return path;
    }

    fs::path writeJson(const json& config) {
        return writeText(config.dump(2));
    }

    static json linearConfig() {
        return json::parse(R"({
            "model_id": "linear_model",
            "layers": [
                {
                    "type": "linear",
                    "in_features": 2,
                    "out_features": 1,
                    "weights": [[2.0], [3.0]],
                    "bias": [-1.0]
                }
            ]
        })");
    }

    static ml::Tensor<float> makeInput(
        float x1,
        float x2
    ) {
        ml::Tensor<float> input({1, 2});

        input(0, 0) = x1;
        input(0, 1) = x2;

        return input;
    }
};

// ============================================================
// Valid model loading
// ============================================================

TEST_F(ModelLoaderTest, LoadsLinearModelAndRunsInference) {
    const auto path = writeJson(linearConfig());

    auto model = loader.loadFromFile(path.string());

    ASSERT_NE(model, nullptr);
    EXPECT_EQ(model->id(), "linear_model");

    auto output = model->forward(makeInput(2.0f, 1.0f));

    ASSERT_EQ(output.ndim(), 2u);
    ASSERT_EQ(output.shape()[0], 1u);
    ASSERT_EQ(output.shape()[1], 1u);

    // y = 2*2 + 3*1 - 1 = 6
    EXPECT_FLOAT_EQ(output(0, 0), 6.0f);
}

TEST_F(ModelLoaderTest, PreservesLoadedWeightsAndBias) {
    const auto path = writeJson(linearConfig());

    auto model = loader.loadFromFile(path.string());

    auto output1 = model->forward(makeInput(1.0f, 0.0f));
    auto output2 = model->forward(makeInput(0.0f, 1.0f));
    auto output3 = model->forward(makeInput(0.0f, 0.0f));

    // 2*1 + 3*0 - 1 = 1
    EXPECT_FLOAT_EQ(output1(0, 0), 1.0f);

    // 2*0 + 3*1 - 1 = 2
    EXPECT_FLOAT_EQ(output2(0, 0), 2.0f);

    // Bias only
    EXPECT_FLOAT_EQ(output3(0, 0), -1.0f);
}

TEST_F(ModelLoaderTest, LoadsReLUAndSigmoid) {
    const json config = json::parse(R"({
        "model_id": "activation_model",
        "layers": [
            {"type": "relu"},
            {"type": "sigmoid"}
        ]
    })");

    const auto path = writeJson(config);

    auto model = loader.loadFromFile(path.string());

    auto output = model->forward(
        makeInput(-2.0f, 2.0f)
    );

    ASSERT_EQ(output.ndim(), 2u);
    ASSERT_EQ(output.shape()[0], 1u);
    ASSERT_EQ(output.shape()[1], 2u);

    // ReLU(-2) = 0 -> sigmoid(0) = 0.5
    EXPECT_NEAR(output(0, 0), 0.5f, 1e-6f);

    // ReLU(2) = 2 -> sigmoid(2)
    EXPECT_NEAR(
        output(0, 1),
        1.0f / (1.0f + std::exp(-2.0f)),
        1e-6f
    );
}

TEST_F(ModelLoaderTest, LoadsMultipleLinearLayers) {
    const json config = json::parse(R"({
        "model_id": "two_layer_model",
        "layers": [
            {
                "type": "linear",
                "in_features": 2,
                "out_features": 2,
                "weights": [
                    [1.0, 2.0],
                    [3.0, 4.0]
                ],
                "bias": [0.0, 0.0]
            },
            {
                "type": "relu"
            },
            {
                "type": "linear",
                "in_features": 2,
                "out_features": 1,
                "weights": [
                    [2.0],
                    [1.0]
                ],
                "bias": [-1.0]
            }
        ]
    })");

    auto model = loader.loadFromFile(
        writeJson(config).string()
    );

    auto output = model->forward(makeInput(1.0f, 1.0f));

    ASSERT_EQ(output.shape()[0], 1u);
    ASSERT_EQ(output.shape()[1], 1u);

    // First Linear: [4, 6]
    // ReLU: [4, 6]
    // Second Linear: 4*2 + 6*1 - 1 = 13
    EXPECT_FLOAT_EQ(output(0, 0), 13.0f);
}

// ============================================================
// File and JSON validation
// ============================================================

TEST_F(ModelLoaderTest, MissingFileThrows) {
    const auto path = test_dir / "missing.json";

    EXPECT_THROW(
        loader.loadFromFile(path.string()),
        std::runtime_error
    );
}

TEST_F(ModelLoaderTest, InvalidJsonThrows) {
    const auto path = writeText("{invalid json}");

    EXPECT_THROW(
        loader.loadFromFile(path.string()),
        json::parse_error
    );
}

TEST_F(ModelLoaderTest, RootMustBeObject) {
    const auto path = writeText("[1, 2, 3]");

    EXPECT_THROW(
        loader.loadFromFile(path.string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, MissingModelIdThrows) {
    json config = linearConfig();

    config.erase("model_id");

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        json::out_of_range
    );
}

TEST_F(ModelLoaderTest, EmptyModelIdThrows) {
    json config = linearConfig();

    config["model_id"] = "";

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, MissingLayersThrows) {
    json config = linearConfig();

    config.erase("layers");

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        json::out_of_range
    );
}

TEST_F(ModelLoaderTest, LayersMustBeArray) {
    json config = linearConfig();

    config["layers"] = "linear";

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, EmptyLayersThrows) {
    json config = linearConfig();

    config["layers"] = json::array();

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

// ============================================================
// Layer validation
// ============================================================

TEST_F(ModelLoaderTest, UnsupportedLayerThrows) {
    json config = linearConfig();

    config["layers"][0]["type"] = "transformer";

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, ZeroFeaturesThrows) {
    json config = linearConfig();

    config["layers"][0]["in_features"] = 0;

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, NegativeFeaturesThrows) {
    json config = linearConfig();

    config["layers"][0]["out_features"] = -1;

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, FractionalFeaturesThrows) {
    json config = linearConfig();

    config["layers"][0]["in_features"] = 2.5;

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, InvalidWeightsShapeThrows) {
    json config = linearConfig();

    // Expected 2 rows, but only 1 provided.
    config["layers"][0]["weights"] = json::parse(
        "[[2.0]]"
    );

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );

    // Expected 1 column, but 2 provided.
    config = linearConfig();

    config["layers"][0]["weights"] = json::parse(
        "[[2.0, 4.0], [3.0, 5.0]]"
    );

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, InvalidBiasShapeThrows) {
    json config = linearConfig();

    config["layers"][0]["bias"] = json::parse(
        "[-1.0, 2.0]"
    );

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, NonNumericWeightsThrows) {
    json config = linearConfig();

    config["layers"][0]["weights"][0][0] = "hello";

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, NonFiniteWeightsThrows) {
    json config = linearConfig();

    // Valid JSON number, too large for float.
    config["layers"][0]["weights"][0][0] = 1e100;

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, NonNumericBiasThrows) {
    json config = linearConfig();

    config["layers"][0]["bias"][0] = true;

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

TEST_F(ModelLoaderTest, IncompatibleLinearDimensionsThrows) {
    json config = linearConfig();

    // First Linear produces 1 feature.
    // Second Linear expects 2 features.
    config["layers"].push_back(json::parse(R"({
        "type": "linear",
        "in_features": 2,
        "out_features": 1,
        "weights": [[1.0], [1.0]],
        "bias": [0.0]
    })"));

    EXPECT_THROW(
        loader.loadFromFile(writeJson(config).string()),
        std::invalid_argument
    );
}

}  // namespace coursework
