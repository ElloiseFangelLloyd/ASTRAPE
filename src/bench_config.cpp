#include "../include/bench_config.hpp"

#include <fstream>
#include <unordered_map>
#include <iostream>
#include <algorithm> // For std::remove_if

GPU_MANAGED bool BENCHMARKING = false;
GPU_MANAGED bool IKUTA = false;
GPU_MANAGED bool LUCAS = false;
GPU_MANAGED bool NESS = false;
GPU_MANAGED int MODE = 0;

std::unordered_map<std::string, std::string> readConfig(const std::string& filename) {
    std::unordered_map<std::string, std::string> config;
    std::ifstream file(filename);
    std::string line;

    if (!file.is_open()) {
        std::cerr << "Error: Could not open the file " << filename << std::endl;
        return config;
    }

    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue; // Skip empty lines and comments
        auto delimiterPos = line.find('=');
        if (delimiterPos == std::string::npos) continue; // Skip lines without '='
        auto name = line.substr(0, delimiterPos);
        auto value = line.substr(delimiterPos + 1);

        // Trim spaces
        name.erase(std::remove_if(name.begin(), name.end(), ::isspace), name.end());
        value.erase(std::remove_if(value.begin(), value.end(), ::isspace), value.end());

        config[name] = value;
    }

    return config;
}

void loadConfig(const std::string& filename) {
    auto config = readConfig(filename);

    if (config.find("BENCHMARKING") != config.end()) {
        BENCHMARKING = config["BENCHMARKING"] == "true";
    }
    if (config.find("IKUTA") != config.end()) {
        IKUTA = config["IKUTA"] == "true";
    }
    if (config.find("LUCAS") != config.end()) {
        LUCAS = config["LUCAS"] == "true";
    }
    if (config.find("NESS") != config.end()) {
        NESS = config["NESS"] == "true";
    }
    if (config.find("MODE") != config.end()) {
        MODE = std::stoi(config["MODE"]);
    }
}

void printBenchmarkConfig() {
    if (BENCHMARKING) {
        std::cout << "Swarm benchmarking is enabled." << std::endl;
        if (IKUTA) {
            std::cout << "Benchmarking type: Ikuta-Sugai" << std::endl;
        } else if (LUCAS) {
            std::cout << "Benchmarking type: Lucas-Saelee" << std::endl;
            std::cout << "Mode: ";
            switch (MODE) {
                case 1:
                    std::cout << "F = 0" << std::endl;
                    break;
                case 2:
                    std::cout << "F = 0.5" << std::endl;
                    break;
                case 3:
                    std::cout << "F = 1" << std::endl;
                    break;
                default:
                    std::cout << "Unknown" << std::endl;
                    break;
            }
        } else if (NESS) {
            std::cout << "Benchmarking type: Ness-Robson" << std::endl;
            std::cout << "Mode: ";
            switch (MODE) {
                case 1:
                    std::cout << "MZ1" << std::endl;
                    break;
                case 2:
                    std::cout << "MZ2" << std::endl;
                    break;
                case 3:
                    std::cout << "MZ3" << std::endl;
                    break;
                default:
                    std::cout << "Unknown" << std::endl;
                    break;
            }
        } else {
            std::cout << "Benchmarking type: Unknown" << std::endl;
        }
    } else {
        std::cout << "Benchmarking is disabled." << std::endl;
    }
}


GPU_HOST GPU_DEVICE double getMassRatio() {
    double mass_ratio;

    if (IKUTA) {
        mass_ratio = 0.01;
    } else if (LUCAS || NESS) {
        mass_ratio = 0.001;
    }

    return mass_ratio;
}
