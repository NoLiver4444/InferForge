#include <exception>
#include <iostream>

#include <coursework/inference_engine.hpp>
#include <coursework/json_converter.hpp>
#include <coursework/model_directory_loader.hpp>
#include <coursework/model_loader.hpp>
#include <coursework/model_manager.hpp>
#include <coursework/prediction_service.hpp>
#include <coursework/request_handler.hpp>
#include <coursework/server.hpp>

#include <charconv>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <system_error>


namespace {

std::size_t parseThreadCount(int argc, char* argv[]) {
    constexpr std::size_t default_thread_count = 4;

    if (argc == 1) {
        return default_thread_count;
    }

    if (argc != 3 ||
        std::string_view(argv[1]) != "--threads") {
        throw std::invalid_argument(
            "Usage: coursework [--threads N]"
        );
    }

    const std::string_view text(argv[2]);

    std::size_t count = 0;

    const auto [ptr, ec] = std::from_chars(
        text.data(),
        text.data() + text.size(),
        count
    );

    if (ec != std::errc{} ||
        ptr != text.data() + text.size() ||
        count < 1 ||
        count > 32) {
        throw std::invalid_argument(
            "Thread count must be between 1 and 32"
        );
    }

    return count;
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const auto thread_count = parseThreadCount(argc, argv);

        coursework::ModelManager manager;
        coursework::InferenceEngine engine;

        coursework::ModelLoader loader;
        coursework::ModelDirectoryLoader directory_loader(loader);

        const std::size_t loaded_count = directory_loader.loadDirectory("models", manager);

        std::cout << "Loaded models: " << loaded_count << '\n';

        coursework::PredictionService service(manager, engine);
        coursework::RequestHandler handler(service);
        coursework::JsonConverter converter;

        constexpr unsigned short port = 8080;

        coursework::HttpServer server(
            handler,
            converter,
            8080,
            thread_count
        );

        std::cout << "InferForge started on "
                  << "http://127.0.0.1:" << port << '\n';

        server.run();

    } catch (const std::exception& e) {
        std::cerr << "Server error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
