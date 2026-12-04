#pragma once

#include <cstdint>

namespace coursework {

inline constexpr std::uint64_t max_http_body_size =
    256 * 1024;

inline constexpr std::uint32_t max_http_header_size =
    8 * 1024;

}  // namespace coursework
