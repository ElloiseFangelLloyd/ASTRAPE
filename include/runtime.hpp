#pragma once

#include <iostream>
#include <string>
#include <stdexcept>

struct RuntimeOptions {
    bool leader;
    bool resample;
    bool chatty;
    int output_interval;    // how often (in iterations) to do binary output
    std::string atmosphere_file;

    RuntimeOptions()
        : leader(false),
          resample(false),
          chatty(false),
          output_interval(10),
          atmosphere_file("generated/atmosphere.ini")   // relative to build/, where the job runs
    {}
};

inline bool read_bool_arg(const std::string& value) {
    if (value == "true" || value == "1" || value == "yes" || value == "on") {
        return true;
    }

    if (value == "false" || value == "0" || value == "no" || value == "off") {
        return false;
    }

    throw std::runtime_error("Invalid boolean value: " + value);
}

inline std::string require_value(int argc, char** argv, int& i, const std::string& name) {
    if (i + 1 >= argc) {
        throw std::runtime_error("Missing value after " + name);
    }

    i++;
    return std::string(argv[i]);
}

inline RuntimeOptions parse_runtime_options(int argc, char** argv) {
    RuntimeOptions options;

    for (int i = 1; i < argc; i++) {
        std::string arg(argv[i]);

        if (arg == "--leader") {
            std::string value = require_value(argc, argv, i, arg);
            options.leader = read_bool_arg(value);
        }
        else if (arg == "--resample") {
            std::string value = require_value(argc, argv, i, arg);
            options.resample = read_bool_arg(value);
        }
        else if (arg == "--chatty") {
            std::string value = require_value(argc, argv, i, arg);
            options.chatty = read_bool_arg(value);
        }
        else if (arg == "--output-interval") {
            std::string value = require_value(argc, argv, i, arg);
            std::size_t pos = 0;
            int interval = 0;
            try {
                interval = std::stoi(value, &pos);
            } catch (const std::exception&) {
                throw std::runtime_error("Invalid integer value for --output-interval: " + value);
            }
            if (pos != value.size() || interval <= 0) {
                throw std::runtime_error("--output-interval must be a positive integer, got: " + value);
            }
            options.output_interval = interval;
        }
        else if (arg == "--atmosphere") {
            options.atmosphere_file = require_value(argc, argv, i, arg);
        }
        else {
            throw std::runtime_error("Unknown command-line argument: " + arg);
        }
    }

    return options;
}