
#pragma once

#include <cstddef>
#include <filesystem>

#include <coursework/model_loader.hpp>
#include <coursework/model_manager.hpp>

namespace coursework {

class ModelDirectoryLoader {
private:
    const ModelLoader& loader_;

public:
    explicit ModelDirectoryLoader(const ModelLoader& loader);

    std::size_t loadDirectory(const std::filesystem::path& directory, ModelManager& manager) const;
};

}  // namespace coursework
