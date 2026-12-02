#pragma once

#include <memory>
#include <string>

#include <ml/models/model.hpp>

namespace coursework {

class ModelLoader {
public:
    std::shared_ptr<ml::Model> loadFromFile(
        const std::string& path
    ) const;
};

}  // namespace coursework