
#include <exception>
#include <iostream>

#include <coursework/inference_engine.hpp>
#include <coursework/json_converter.hpp>
#include <coursework/model_loader.hpp>
#include <coursework/model_manager.hpp>
#include <coursework/prediction_service.hpp>
#include <coursework/request_handler.hpp>
#include <coursework/server.hpp>

int main() {
    try {
        coursework::ModelManager manager;
        coursework::InferenceEngine engine;
        coursework::ModelLoader loader;

        manager.add(
            loader.loadFromFile("models/linear_model.json")
        );

        coursework::PredictionService service(manager, engine);
        coursework::RequestHandler handler(service);
        coursework::JsonConverter converter;

        constexpr unsigned short port = 8080;

        coursework::HttpServer server(handler, converter, port);

        std::cout << "InferForge HTTP server started on "
                  << "http://127.0.0.1:" << port << '\n';

        server.run();

    } catch (const std::exception& e) {
        std::cerr << "Server error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
