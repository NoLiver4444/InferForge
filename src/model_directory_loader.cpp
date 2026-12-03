
#include <coursework/model_directory_loader.hpp>

#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace coursework {

ModelDirectoryLoader::ModelDirectoryLoader(const ModelLoader& loader) : loader_(loader) {}

std::size_t ModelDirectoryLoader::loadDirectory(const std::filesystem::path& directory,
                                                ModelManager& manager) const {
    if (!std::filesystem::exists(directory)) {
        throw std::runtime_error("Model directory does not exist: " + directory.string());
    }

    if (!std::filesystem::is_directory(directory)) {
        throw std::invalid_argument("Model path is not a directory: " + directory.string());
    }

    std::size_t loaded_count = 0;

    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (!entry.is_regular_file()) {
            continue;
        }

        if (entry.path().extension() != ".json") {
            continue;
        }

        try {
            auto model = loader_.loadFromFile(entry.path().string());

            manager.add(std::move(model));
            ++loaded_count;

        } catch (const std::exception& e) {
            std::cerr << "Failed to load model from " << entry.path().string() << ": " << e.what()
                      << '\n';
        }
    }

    if (manager.size() == 0) {
        throw std::runtime_error("No models are available after loading directory");
    }

    return loaded_count;
}

}  // namespace coursework
