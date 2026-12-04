
#include <coursework/http_session.hpp>
#include <coursework/server.hpp>

#include <chrono>
#include <exception>
#include <iostream>
#include <memory>
#include <utility>

#include <thread>
#include <mutex>

#include <boost/beast/core/bind_handler.hpp>

#include <cstdint>

#include <coursework/http_limits.hpp>

namespace coursework {

HttpSession::HttpSession(tcp::socket socket, HttpServer& server)
    : stream_(std::move(socket)), server_(server) {}

void HttpSession::run() {
    doRead();
}


void HttpSession::doRead() {
    parser_.body_limit(max_http_body_size);
    parser_.header_limit(max_http_header_size);

    // Таймаут чтения.
    stream_.expires_after(std::chrono::seconds(10));

    http::async_read(
        stream_,
        buffer_,
        parser_,
        beast::bind_front_handler(
            &HttpSession::onRead,
            shared_from_this()
        )
    );
}



void HttpSession::onRead(
    beast::error_code ec,
    std::size_t bytes_transferred
) {
    (void)bytes_transferred;

    if (ec == http::error::end_of_stream) {
        doClose();
        return;
    }

    // Запрос превышает разрешённый размер.
    if (ec == http::error::body_limit) {
        unsigned version = parser_.get().version();

        if (version != 10 && version != 11) {
            version = 11;
        }

        response_ = {
            http::status::payload_too_large,
            version
        };

        response_.set(
            http::field::content_type,
            "application/json"
        );

        response_.body() =
            R"({"error":"Payload Too Large"})";

        response_.keep_alive(false);
        response_.prepare_payload();

        doWrite();
        return;
    }

    if (ec) {
        std::cerr
            << "HTTP read error: "
            << ec.message() << '\n';

        doClose();
        return;
    }

    // HTTP-запрос успешно прочитан.
    auto request = parser_.release();

    try {
        response_ = server_.handleRequest(request);

    } catch (const std::exception& e) {
        std::cerr
            << "HTTP handler error: "
            << e.what() << '\n';

        response_ = {
            http::status::internal_server_error,
            request.version()
        };

        response_.set(
            http::field::content_type,
            "application/json"
        );

        response_.body() =
            R"({"error":"Internal Server Error"})";

        response_.keep_alive(false);
        response_.prepare_payload();
    }

    doWrite();
}


void HttpSession::doWrite() {
    stream_.expires_after(std::chrono::seconds(10));

    http::async_write(stream_, response_,
                      beast::bind_front_handler(&HttpSession::onWrite, shared_from_this()));
}

void HttpSession::onWrite(beast::error_code ec, std::size_t bytes_transferred) {
    (void)bytes_transferred;

    if (ec) {
        std::cerr << "HTTP write error: " << ec.message() << '\n';
    }

    doClose();
}

void HttpSession::doClose() {
    beast::error_code ec;

    stream_.socket().shutdown(tcp::socket::shutdown_both, ec);

    stream_.socket().close(ec);
}

}  // namespace coursework
