
#include <coursework/http_listener.hpp>
#include <coursework/http_session.hpp>
#include <coursework/server.hpp>

#include <iostream>
#include <memory>
#include <utility>

#include <boost/asio/bind_executor.hpp>
#include <boost/beast/core/bind_handler.hpp>

namespace coursework {

HttpListener::HttpListener(
    asio::io_context& ioc,
    tcp::endpoint endpoint,
    HttpServer& server
)
    : acceptor_(asio::make_strand(ioc), endpoint),
      ioc_(ioc),
      server_(server) {}

tcp::acceptor::executor_type
HttpListener::getExecutor() {
    return acceptor_.get_executor();
}

void HttpListener::run() {
    doAccept();
}

void HttpListener::stop() {
    // Вызывается из обработчика, привязанного
    // к executor acceptor.
    if (stopping_) {
        return;
    }

    stopping_ = true;

    boost::beast::error_code ec;
    acceptor_.close(ec);

    if (ec) {
        std::cerr
            << "Acceptor close error: "
            << ec.message()
            << '\n';
    }
}

void HttpListener::doAccept() {
    if (stopping_) {
        return;
    }

    acceptor_.async_accept(
        asio::make_strand(ioc_),
        asio::bind_executor(
            acceptor_.get_executor(),
            boost::beast::bind_front_handler(
                &HttpListener::onAccept,
                shared_from_this()
            )
        )
    );
}

void HttpListener::onAccept(
    boost::beast::error_code ec,
    tcp::socket socket
) {
    if (stopping_) {
        return;
    }

    if (ec) {
        if (ec != asio::error::operation_aborted) {
            std::cerr
                << "Accept error: "
                << ec.message()
                << '\n';
        }
    } else {
        std::make_shared<HttpSession>(
            std::move(socket),
            server_
        )->run();
    }

    if (!stopping_) {
        doAccept();
    }
}

tcp::endpoint HttpListener::localEndpoint() const {
    return acceptor_.local_endpoint();
}

}  // namespace coursework
