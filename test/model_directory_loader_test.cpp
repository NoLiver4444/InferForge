
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include <coursework/model_directory_loader.hpp>
#include <coursework/model_loader.hpp>
#include <coursework/model_manager.hpp>

#include <ml/tensor/tensor.hpp>

namespace coursework {

namespace fs = std::filesystem;
using json = nlohmann::json;

class ModelDirectoryLoaderTest : public ::testing::Test {
protected:
    ModelLoader loader;
    ModelDirectoryLoader directory_loader{loader};
    ModelManager manager;

    fs::path test_dir;

    void SetUp() override {
        static std::atomic<unsigned long long> counter{0};

        const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();

        test_dir =
            fs::temp_directory_path() / ("inferforge_directory_test_" + std::to_string(timestamp) +
                                         "_" + std::to_string(counter.fetch_add(1)));

        fs::create_directories(test_dir);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(test_dir, ec);
    }

    static json makeLinearModel(const std::string& id, float weight1 = 2.0f, float weight2 = 3.0f,
                                float bias = -1.0f) {
        return {{"model_id", id},
                {"layers",
                 json::array(
                     {{{"type", "linear"},
                       {"in_features", 2},
                       {"out_features", 1},
                       {"weights", json::array({json::array({weight1}), json::array({weight2})})},
                       {"bias", json::array({bias})}}})}};
    }

    fs::path writeText(const std::string& filename, const std::string& content) {
        const fs::path path = test_dir / filename;

        fs::create_directories(path.parent_path());

        std::ofstream file(path);

        if (!file) {
            throw std::runtime_error("Cannot create test file: " + path.string());
        }

        file << content;
        file.close();

        if (!file) {
            throw std::runtime_error("Cannot write test file: " + path.string());
        }

        return path;
    }

    fs::path writeModel(const std::string& filename, const json& config) {
        return writeText(filename, config.dump(2));
    }

    static ml::Tensor<float> makeInput(float x1, float x2) {
        ml::Tensor<float> input({1, 2});

        input(0, 0) = x1;
        input(0, 1) = x2;

        return input;
    }
};

// ============================================================
// 1. Loading valid models
// ============================================================

TEST_F(ModelDirectoryLoaderTest, LoadsMultipleValidModels) {
    writeModel("linear_a.json", makeLinearModel("linear_a"));

    writeModel("linear_b.json", makeLinearModel("linear_b"));

    writeModel("linear_c.json", makeLinearModel("linear_c"));

    const std::size_t count = directory_loader.loadDirectory(test_dir, manager);

    EXPECT_EQ(count, 3u);
    EXPECT_EQ(manager.size(), 3u);

    EXPECT_NE(manager.get("linear_a"), nullptr);
    EXPECT_NE(manager.get("linear_b"), nullptr);
    EXPECT_NE(manager.get("linear_c"), nullptr);
}

// ============================================================
// 2. File filtering
// ============================================================

TEST_F(ModelDirectoryLoaderTest, SkipsNonJsonFiles) {
    writeModel("valid.json", makeLinearModel("valid"));

    writeText("readme.txt", "Not a model");
    writeText("notes.md", "# Notes");
    writeText("config.yaml", "model: test");

    const std::size_t count = directory_loader.loadDirectory(test_dir, manager);

    EXPECT_EQ(count, 1u);
    EXPECT_EQ(manager.size(), 1u);

    EXPECT_NE(manager.get("valid"), nullptr);
}

TEST_F(ModelDirectoryLoaderTest, DoesNotLoadNestedDirectories) {
    writeModel("root_model.json", makeLinearModel("root_model"));

    writeModel("nested/nested_model.json", makeLinearModel("nested_model"));

    const std::size_t count = directory_loader.loadDirectory(test_dir, manager);

    EXPECT_EQ(count, 1u);
    EXPECT_EQ(manager.size(), 1u);

    EXPECT_NE(manager.get("root_model"), nullptr);

    EXPECT_THROW(manager.get("nested_model"), std::out_of_range);
}

// ============================================================
// 3. Error handling
// ============================================================

TEST_F(ModelDirectoryLoaderTest, SkipsBrokenJsonAndLoadsValidModel) {
    writeText("broken.json", "{this is not valid json}");

    writeModel("valid.json", makeLinearModel("valid"));

    const std::size_t count = directory_loader.loadDirectory(test_dir, manager);

    EXPECT_EQ(count, 1u);
    EXPECT_EQ(manager.size(), 1u);

    EXPECT_NE(manager.get("valid"), nullptr);
}

TEST_F(ModelDirectoryLoaderTest, SkipsInvalidModelConfiguration) {
    json invalid = makeLinearModel("invalid");

    invalid["layers"][0]["in_features"] = -5;

    writeModel("invalid.json", invalid);

    writeModel("valid.json", makeLinearModel("valid"));

    const std::size_t count = directory_loader.loadDirectory(test_dir, manager);

    EXPECT_EQ(count, 1u);
    EXPECT_EQ(manager.size(), 1u);

    EXPECT_NE(manager.get("valid"), nullptr);
}

TEST_F(ModelDirectoryLoaderTest, MissingDirectoryThrows) {
    const fs::path missing = test_dir / "does_not_exist";

    EXPECT_THROW(directory_loader.loadDirectory(missing, manager), std::runtime_error);

    EXPECT_EQ(manager.size(), 0u);
}

TEST_F(ModelDirectoryLoaderTest, FileInsteadOfDirectoryThrows) {
    const fs::path path = writeText("not_a_directory.txt", "Hello");

    EXPECT_THROW(directory_loader.loadDirectory(path, manager), std::invalid_argument);

    EXPECT_EQ(manager.size(), 0u);
}

TEST_F(ModelDirectoryLoaderTest, EmptyDirectoryThrowsWhenManagerIsEmpty) {
    EXPECT_TRUE(fs::is_empty(test_dir));

    EXPECT_THROW(directory_loader.loadDirectory(test_dir, manager), std::runtime_error);

    EXPECT_EQ(manager.size(), 0u);
}

TEST_F(ModelDirectoryLoaderTest, AllInvalidFilesThrowWhenManagerIsEmpty) {
    writeText("broken.json", "{invalid json}");

    json invalid = makeLinearModel("bad");
    invalid["layers"] = json::array();

    writeModel("invalid.json", invalid);

    EXPECT_THROW(directory_loader.loadDirectory(test_dir, manager), std::runtime_error);

    EXPECT_EQ(manager.size(), 0u);
}

// ============================================================
// 4. Duplicate model IDs
// ============================================================

TEST_F(ModelDirectoryLoaderTest, DuplicateModelIdsAreNotRegisteredTwice) {
    writeModel("model_a.json", makeLinearModel("same_id", 2.0f, 3.0f, -1.0f));

    writeModel("model_b.json", makeLinearModel("same_id", 4.0f, 5.0f, 2.0f));

    const std::size_t count = directory_loader.loadDirectory(test_dir, manager);

    EXPECT_EQ(count, 1u);
    EXPECT_EQ(manager.size(), 1u);

    EXPECT_NE(manager.get("same_id"), nullptr);
}

// ============================================================
// 5. Loading into an existing manager
// ============================================================

TEST_F(ModelDirectoryLoaderTest, ReturnsOnlyNewlyLoadedModelCount) {
    const fs::path existing_path = writeModel("existing_model.json", makeLinearModel("existing"));

    manager.add(loader.loadFromFile(existing_path.string()));

    EXPECT_EQ(manager.size(), 1u);

    fs::remove(existing_path);

    writeModel("new_a.json", makeLinearModel("new_a"));

    writeModel("new_b.json", makeLinearModel("new_b"));

    const std::size_t count = directory_loader.loadDirectory(test_dir, manager);

    EXPECT_EQ(count, 2u);
    EXPECT_EQ(manager.size(), 3u);

    EXPECT_NE(manager.get("existing"), nullptr);
    EXPECT_NE(manager.get("new_a"), nullptr);
    EXPECT_NE(manager.get("new_b"), nullptr);
}

TEST_F(ModelDirectoryLoaderTest, EmptyDirectoryReturnsZeroIfManagerHasModels) {
    const fs::path existing_path = writeModel("existing.json", makeLinearModel("existing"));

    manager.add(loader.loadFromFile(existing_path.string()));

    fs::remove(existing_path);

    ASSERT_TRUE(fs::is_empty(test_dir));

    const std::size_t count = directory_loader.loadDirectory(test_dir, manager);

    EXPECT_EQ(count, 0u);
    EXPECT_EQ(manager.size(), 1u);
}

// ============================================================
// 6. End-to-end inference
// ============================================================

TEST_F(ModelDirectoryLoaderTest, LoadedModelsProduceCorrectPredictions) {
    writeModel("first.json", makeLinearModel("first", 2.0f, 3.0f, -1.0f));

    writeModel("second.json", makeLinearModel("second", 4.0f, 5.0f, 2.0f));

    const std::size_t count = directory_loader.loadDirectory(test_dir, manager);

    ASSERT_EQ(count, 2u);

    auto first = manager.get("first");
    auto second = manager.get("second");

    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);

    auto input = makeInput(2.0f, 1.0f);

    auto output1 = first->forward(input);
    auto output2 = second->forward(input);

    ASSERT_EQ(output1.shape()[0], 1u);
    ASSERT_EQ(output1.shape()[1], 1u);

    ASSERT_EQ(output2.shape()[0], 1u);
    ASSERT_EQ(output2.shape()[1], 1u);

    // First: 2*2 + 3*1 - 1 = 6
    EXPECT_FLOAT_EQ(output1(0, 0), 6.0f);

    // Second: 4*2 + 5*1 + 2 = 15
    EXPECT_FLOAT_EQ(output2(0, 0), 15.0f);
}

}  // namespace coursework
