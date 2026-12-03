#pragma once

#include <boost/beast/http.hpp>

#include <coursework/json_converter.hpp>
#include <coursework/request_handler.hpp>

#include <coursework/metrics_collector.hpp>

#include <cstddef>

namespace coursework {

namespace http = boost::beast::http;

class HttpServer {
private:
    RequestHandler& handler_;
    JsonConverter& converter_;
    unsigned short port_;

    mutable MetricsCollector metrics_;

    std::size_t thread_count_;

public:
    HttpServer(RequestHandler& handler, JsonConverter& converter, unsigned short port,
               std::size_t thread_count = 4);

    void run();

    http::response<http::string_body> handleRequest(
        const http::request<http::string_body>& request) const;
};

}  // namespace coursework
