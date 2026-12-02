#include <coursework/server.hpp>

#include <exception>
#include <stdexcept>

#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <nlohmann/json.hpp>

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;

using tcp = asio::ip::tcp;

namespace coursework {

HttpServer::HttpServer(RequestHandler& handler, JsonConverter& converter, unsigned short port)
    : handler_(handler), converter_(converter), port_(port) {}

void HttpServer::run() {
    asio::io_context ioc;

    tcp::endpoint endpoint(
        asio::ip::make_address("127.0.0.1"),
        port_
    );

    tcp::acceptor acceptor(ioc, endpoint);

    while (true) {
        tcp::socket socket(ioc);
        acceptor.accept(socket);

        beast::flat_buffer buffer;
        http::request<http::string_body> request;

        http::read(socket, buffer, request);

        auto response = handleRequest(request);

        http::write(socket, response);
    }
}


http::response<http::string_body> HttpServer::handleRequest(
    const http::request<http::string_body>& request
) const {
    http::response<http::string_body> response{
        http::status::ok,
        request.version()
    };

    response.set(
        http::field::content_type,
        "application/json"
    );

    if (request.target() == "/health") {
        if (request.method() == http::verb::get) {
            response.result(http::status::ok);
            response.body() = R"({"status":"ok"})";
        } else {
            response.result(http::status::method_not_allowed);
            response.set(http::field::allow, "GET");
            response.body() = R"({"error":"Method Not Allowed"})";
        }

    } else if (request.target() == "/predict") {
        if (request.method() != http::verb::post) {
            response.result(http::status::method_not_allowed);
            response.set(http::field::allow, "POST");
            response.body() = R"({"error":"Method Not Allowed"})";
        } else {
            try {
                auto prediction_request =
                    converter_.parsePredictionRequest(request.body());

                auto prediction_response =
                    handler_.handle(prediction_request);

                response.result(http::status::ok);
                response.body() =
                    converter_.serializePredictionResponse(
                        prediction_response
                    );

            } catch (const nlohmann::json::exception&) {
                response.result(http::status::bad_request);
                response.body() = R"({"error":"Bad Request"})";

            } catch (const std::invalid_argument&) {
                response.result(http::status::bad_request);
                response.body() = R"({"error":"Bad Request"})";

            } catch (const std::out_of_range&) {
                response.result(http::status::not_found);
                response.body() = R"({"error":"Model Not Found"})";

            } catch (const std::exception&) {
                response.result(http::status::internal_server_error);
                response.body() = R"({"error":"Internal Server Error"})";
            }
        }

    } else {
        response.result(http::status::not_found);
        response.body() = R"({"error":"Not Found"})";
    }

    response.keep_alive(false);
    response.prepare_payload();

    return response;
}


}  // namespace coursework