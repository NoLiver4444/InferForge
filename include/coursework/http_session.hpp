
#pragma once

#include <cstddef>
#include <memory>

#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <boost/beast/http.hpp>

namespace coursework {

class HttpServer;

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;

using tcp = asio::ip::tcp;

class HttpSession : public std::enable_shared_from_this<HttpSession> {
public:
    HttpSession(tcp::socket socket, HttpServer& server);

    void run();

private:
    void doRead();

    void onRead(beast::error_code ec, std::size_t bytes_transferred);

    void doWrite();

    void onWrite(beast::error_code ec, std::size_t bytes_transferred);

    void doClose();

    beast::tcp_stream stream_;

    beast::flat_buffer buffer_;

    http::request_parser<http::string_body> parser_;

    http::response<http::string_body> response_;

    HttpServer& server_;
};

}  // namespace coursework
