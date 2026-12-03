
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

namespace coursework {

HttpSession::HttpSession(tcp::socket socket, HttpServer& server)
    : stream_(std::move(socket)), server_(server) {}

void HttpSession::run() {
    doRead();
}

void HttpSession::doRead() {
    // Limit asynchronous read duration.
    stream_.expires_after(std::chrono::seconds(10));

    http::async_read(stream_, buffer_, request_,
                     beast::bind_front_handler(&HttpSession::onRead, shared_from_this()));
}

void HttpSession::onRead(beast::error_code ec, std::size_t bytes_transferred) {
    (void)bytes_transferred;

    if (ec == http::error::end_of_stream) {
        doClose();
        return;
    }

    if (ec) {
        std::cerr << "HTTP read error: " << ec.message() << '\n';

        doClose();
        return;
    }

    try {
        static std::mutex log_mutex;

        {
            std::lock_guard<std::mutex> lock(log_mutex);

            std::cout << "Processing request on thread: " << std::this_thread::get_id() << '\n';
        }

        response_ = server_.handleRequest(request_);
    } catch (const std::exception& e) {
        std::cerr << "HTTP handler error: " << e.what() << '\n';

        response_ = {http::status::internal_server_error, request_.version()};

        response_.set(http::field::content_type, "application/json");

        response_.body() = R"({"error":"Internal Server Error"})";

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
