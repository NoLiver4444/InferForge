#include <coursework/server.hpp>

#include <exception>
#include <stdexcept>

#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <nlohmann/json.hpp>

#include <boost/beast/core/tcp_stream.hpp>
#include <chrono>

#include <coursework/http_session.hpp>

#include <functional>
#include <memory>
#include <utility>

#include <thread>
#include <vector>
#include <iostream>

#include <mutex>

#include <boost/asio/bind_executor.hpp>
#include <boost/asio/signal_set.hpp>
#include <boost/asio/strand.hpp>
#include <csignal>

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;

using tcp = asio::ip::tcp;

namespace coursework {

HttpServer::HttpServer(RequestHandler& handler, JsonConverter& converter, unsigned short port,
                       std::size_t thread_count)
    : handler_(handler), converter_(converter), port_(port), thread_count_(thread_count) {
    if (thread_count_ == 0 || thread_count_ > 32) {
        throw std::invalid_argument("Thread count must be between 1 and 32");
    }
}

void HttpServer::run() {
    std::cout << "HTTP worker threads: "
          << thread_count_ << '\n';
        
    asio::io_context ioc{
        static_cast<int>(thread_count_)
    };

    // Сериализует управление acceptor и остановкой.
    auto control_strand = asio::make_strand(ioc);

    tcp::endpoint endpoint(asio::ip::make_address("127.0.0.1"), port_);

    tcp::acceptor acceptor(ioc, endpoint);

    bool stopping = false;

    // Регистрируем системные сигналы.
    asio::signal_set signals(ioc, SIGINT, SIGTERM);

    // Обработчик завершения сервера.
    signals.async_wait(asio::bind_executor(
        control_strand, [&](const boost::system::error_code& ec, int signal_number) {
            if (ec) {
                return;
            }

            stopping = true;

            std::cout << "\nShutdown signal received: " << signal_number << '\n';

            // Новые подключения больше не принимаем.
            boost::system::error_code close_ec;
            acceptor.close(close_ec);

            if (close_ec) {
                std::cerr << "Acceptor close error: " << close_ec.message() << '\n';
            }

            std::cout << "Waiting for active sessions...\n";
        }));

    std::function<void()> doAccept;

    doAccept = [&]() {
        if (stopping) {
            return;
        }

        // Для каждой новой сессии создаём свой strand.
        acceptor.async_accept(
            asio::make_strand(ioc),
            asio::bind_executor(
                control_strand, [&](boost::system::error_code ec, tcp::socket socket) {
                    if (stopping) {
                        return;
                    }

                    if (ec) {
                        if (ec != asio::error::operation_aborted) {
                            std::cerr << "Accept error: " << ec.message() << '\n';
                        }
                    } else {
                        std::make_shared<HttpSession>(std::move(socket), *this)->run();
                    }

                    if (!stopping) {
                        doAccept();
                    }
                }));
    };

    // Сначала регистрируем приём подключений.
    doAccept();

    std::vector<std::thread> threads;
    threads.reserve(thread_count_ - 1);

    for (std::size_t i = 1; i < thread_count_; ++i) {
        threads.emplace_back([&ioc]() {
            ioc.run();
        });
    }

    // Основной поток тоже выполняет задачи.
    ioc.run();

    for (auto& thread : threads) {
        thread.join();
    }
}

http::response<http::string_body> HttpServer::handleRequest(
    const http::request<http::string_body>& request) const {
    http::response<http::string_body> response{http::status::ok, request.version()};

    response.set(http::field::content_type, "application/json");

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
                auto prediction_request = converter_.parsePredictionRequest(request.body());

                const auto start = std::chrono::steady_clock::now();

                auto prediction_response = handler_.handle(prediction_request);

                const auto finish = std::chrono::steady_clock::now();

                metrics_.recordInference(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(finish - start));

                response.result(http::status::ok);
                response.body() = converter_.serializePredictionResponse(prediction_response);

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

    } else if (request.target() == "/models") {
        if (request.method() != http::verb::get) {
            response.result(http::status::method_not_allowed);
            response.set(http::field::allow, "GET");
            response.body() = R"({"error":"Method Not Allowed"})";
        } else {
            const auto models = handler_.listModels();

            nlohmann::json result;
            result["models"] = models;

            response.result(http::status::ok);
            response.body() = result.dump();
        }
    } else if (request.target() == "/metrics") {
        if (request.method() != http::verb::get) {
            response.result(http::status::method_not_allowed);
            response.set(http::field::allow, "GET");
            response.body() = R"({"error":"Method Not Allowed"})";
        } else {
            const auto snapshot = metrics_.snapshot();

            nlohmann::json result = {
                {"total_requests", snapshot.total_requests},
                {"successful_requests", snapshot.successful_requests},
                {"failed_requests", snapshot.failed_requests},
                {"inference_count", snapshot.inference_count},
                {"average_inference_time_ms", snapshot.average_inference_time_ms}};

            response.result(http::status::ok);
            response.body() = result.dump();
        }
    } else {
        response.result(http::status::not_found);
        response.body() = R"({"error":"Not Found"})";
    }

    if (request.target() != "/metrics") {
        const auto status = response.result_int();

        metrics_.recordRequest(status >= 200 && status < 300);
    }

    response.keep_alive(false);
    response.prepare_payload();

    return response;
}

}  // namespace coursework