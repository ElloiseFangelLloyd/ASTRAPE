#pragma once

#include <iostream>
#include <fstream>
#include "gas_type.hpp"

// A host-only construct that manages the physical
// atmosphere in which we simulate.
// used fore readin, initialisation, etc.

struct Atmosphere {

    int n;
    float* ratios;
    GasType* gases;

    Atmosphere(int num_gases) : n(num_gases) {
        ratios = new float[n];
        gases = new GasType[n];
    }

    ~Atmosphere() {
        delete[] ratios;
    }

    void Print(){
        printf("------------------- \n");
        printf("ATMOSPHERE CONSISTS OF %d GASES \n", n);

        for (int i = 0; i < n; i++){
            printf("%d %% ", int(ratios[i]*100));
            PrintGas(gases[i]);
        } 

        printf("------------------- \n");
    }

    float getRatio(GasType type) {

        int index;

        for (int i = 0; i < n; i++) {
            if (type == gases[i]) {
                index = i;
                break;
            }
        }

        float ratio = ratios[index];

        return ratio;
    }

};

Atmosphere makeAtmosphere(const std::string& atmosphere_file) {
    std::ifstream file(atmosphere_file);
    if (!file.is_open()) {
        std::cerr << "Failed to open atmosphere file: " << atmosphere_file << std::endl;
        exit(1); // Exit the function if the file cannot be opened
    }

    std::string line;
    int num_gases = 0;
    std::vector<float> ratios;
    std::vector<std::string> gases;

    while (std::getline(file, line)) {
        if (line.find("-- total number of gases --") != std::string::npos) {
            std::getline(file, line);
            num_gases = std::stoi(line);
        } else if (line.find("-- name of gases --") != std::string::npos) {
            for (int i = 0; i < num_gases; i++) {
                std::getline(file, line);
                gases.push_back(line);
            }
        } else if (line.find("-- ratio --") != std::string::npos) {
            for (int i = 0; i < num_gases; ++i) {
                std::getline(file, line);
                ratios.push_back(std::stof(line));
            }
        }
    }

    file.close();

    // Create an Atmosphere object and set the values
    Atmosphere atm(num_gases);

    float ratio = 0.0;

    for (int g = 0; g < num_gases; g++) {
        atm.ratios[g] = ratios[g];
        atm.gases[g] = GetGasType(gases[g]);
        ratio += ratios[g];
    }

    return atm;

}

