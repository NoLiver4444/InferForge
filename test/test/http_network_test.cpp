
#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include <boost/asio.hpp>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <nlohmann/json.hpp>

#include <coursework/http_listener.hpp>
#include <coursework/inference_engine.hpp>
#include <coursework/json_converter.hpp>
#include <coursework/model_manager.hpp>
#include <coursework/prediction_service.hpp>
#include <coursework/request_handler.hpp>
#include <coursework/server.hpp>

#include <ml/layers/linear.hpp>
#include <ml/models/model.hpp>
#include <ml/models/sequential.hpp>
#include <ml/tensor/tensor.hpp>

namespace coursework {

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;

using tcp = asio::ip::tcp;
using json = nlohmann::json;

using namespace std::chrono_literals;

class HttpNetworkTest : public ::testing::Test {
protected:
    ModelManager manager_;
    InferenceEngine engine_;
    PredictionService service_;
    RequestHandler handler_;
    JsonConverter converter_;
    HttpServer server_;

    asio::io_context server_ioc_;
    std::shared_ptr<HttpListener> listener_;
    std::thread worker_;

    HttpNetworkTest()
        : service_(manager_, engine_),
          handler_(service_),
          server_(handler_, converter_, 0, 2),
          server_ioc_(2) {}

    void SetUp() override {
        tcp::endpoint endpoint(
            asio::ip::make_address("127.0.0.1"),
            0
        );

        listener_ = std::make_shared<HttpListener>(
            server_ioc_,
            endpoint,
            server_
        );

        listener_->run();

        worker_ = std::thread([this]() {
            server_ioc_.run();
        });
    }

    void TearDown() override {
        if (listener_) {
            auto listener = listener_;

            asio::post(
                listener->getExecutor(),
                [listener]() {
                    listener->stop();
                }
            );
        }

        if (worker_.joinable()) {
            worker_.join();
        }

        listener_.reset();
    }

    tcp::endpoint endpoint() const {
        return listener_->localEndpoint();
    }

    void registerLinearModel() {
        ml::Tensor<float> weights({2, 1});
        weights(0, 0) = 2.0f;
        weights(1, 0) = 3.0f;

        ml::Tensor<float> bias({1});
        bias(0) = -1.0f;

        ml::Sequential<float> network;

        network.add(
            std::make_unique<ml::Linear<float>>(
                weights, bias
            )
        );

        manager_.add(
            std::make_shared<ml::Model>(
                "linear_model",
                std::move(network)
            )
        );
    }

    http::response<http::string_body> sendRequest(
        http::verb method,
        const std::string& target,
        const std::string& body = ""
    ) {
        asio::io_context client_ioc;

        beast::tcp_stream stream(client_ioc);

        stream.expires_after(3s);
        stream.connect(endpoint());

        http::request<http::string_body> request{
            method, target, 11
        };

        request.set(
            http::field::host,
            "127.0.0.1"
        );

        request.set(
            http::field::content_type,
            "application/json"
        );

        request.body() = body;
        request.prepare_payload();

        stream.expires_after(3s);
        http::write(stream, request);

        beast::flat_buffer buffer;
        http::response<http::string_body> response;

        stream.expires_after(3s);
        http::read(stream, buffer, response);

        return response;
    }

    http::response<http::string_body>
    sendOversizedRequest() {
        asio::io_context client_ioc;

        beast::tcp_stream stream(client_ioc);

        stream.expires_after(3s);
        stream.connect(endpoint());

        // Объявляем большой Content-Length,
        // не передавая само тело.
        //
        // Это проверяет ранний отказ парсера.
        const std::string request =
            "POST /predict HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 307200\r\n"
            "Connection: close\r\n"
            "\r\n";

        stream.expires_after(3s);

        asio::write(
            stream.socket(),
            asio::buffer(request)
        );

        beast::flat_buffer buffer;
        http::response<http::string_body> response;

        stream.expires_after(3s);
        http::read(stream, buffer, response);

        return response;
    }
};

// ============================================================
// Real HTTP network tests
// ============================================================

TEST_F(HttpNetworkTest, HealthReturns200) {
    auto response = sendRequest(
        http::verb::get,
        "/health"
    );

    ASSERT_EQ(response.result(), http::status::ok);

    const auto body = json::parse(response.body());

    EXPECT_EQ(body.at("status"), "ok");
}

TEST_F(HttpNetworkTest, PredictReturnsModelOutput) {
    registerLinearModel();

    auto response = sendRequest(
        http::verb::post,
        "/predict",
        R"({"model_id":"linear_model","input":[2.0,1.0]})"
    );

    ASSERT_EQ(response.result(), http::status::ok);

    const auto body = json::parse(response.body());

    ASSERT_TRUE(body.at("output").is_array());
    ASSERT_EQ(body.at("output").size(), 1u);

    // y = 2*2 + 3*1 - 1 = 6
    EXPECT_FLOAT_EQ(
        body.at("output")[0].get<float>(),
        6.0f
    );
}

TEST_F(HttpNetworkTest, OversizedBodyReturns413) {
    auto response = sendOversizedRequest();

    EXPECT_EQ(
        response.result(),
        http::status::payload_too_large
    );

    const auto body = json::parse(response.body());

    EXPECT_EQ(
        body.at("error"),
        "Payload Too Large"
    );
}

TEST_F(HttpNetworkTest, WorksAfterOversizedRequest) {
    auto oversized = sendOversizedRequest();

    ASSERT_EQ(
        oversized.result(),
        http::status::payload_too_large
    );

    // Новый клиент подключается после HTTP 413.
    auto response = sendRequest(
        http::verb::get,
        "/health"
    );

    ASSERT_EQ(response.result(), http::status::ok);

    const auto body = json::parse(response.body());

    EXPECT_EQ(body.at("status"), "ok");
}

}  // namespace coursework
