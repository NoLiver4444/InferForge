
#pragma once

#include <memory>
#include <cstddef>

#include <boost/asio.hpp>
#include <boost/beast/core/error.hpp>

namespace coursework {

class HttpServer;

namespace asio = boost::asio;
using tcp = asio::ip::tcp;

class HttpListener
    : public std::enable_shared_from_this<HttpListener> {

public:
    HttpListener(
        asio::io_context& ioc,
        tcp::endpoint endpoint,
        HttpServer& server
    );

    void run();
    void stop();

    // Используем для сериализации сигнала остановки
    // и операций над acceptor.
    tcp::acceptor::executor_type getExecutor();

    tcp::endpoint localEndpoint() const;

private:
    void doAccept();

    void onAccept(
        boost::beast::error_code ec,
        tcp::socket socket
    );

    tcp::acceptor acceptor_;
    asio::io_context& ioc_;
    HttpServer& server_;

    bool stopping_ = false;
};

}  // namespace coursework
