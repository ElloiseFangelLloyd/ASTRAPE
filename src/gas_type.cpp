#include "../include/gas_type.hpp"
#include <stdexcept>

void PrintGas(GasType type) {
    if (type == GasType::N2) printf("N2\n");
    if (type == GasType::O2) printf("O2\n");
    if (type == GasType::Ar) printf("Ar\n");
    if (type == GasType::H2) printf("H2\n");
    if (type == GasType::CO2) printf("CO2\n");
    if (type == GasType::H2O) printf("H2O\n");
    if (type == GasType::CH4) printf("CH4\n");
    if (type == GasType::CO) printf("CO\n");
    if (type == GasType::NH3) printf("NH3\n");
}

std::string GetGasTypeString(GasType type) {
    switch (type) {
        case GasType::N2: return "N2";
        case GasType::O2: return "O2";
        case GasType::Ar: return "Ar";
        case GasType::H2: return "H2";
        case GasType::CO2: return "CO2";
        case GasType::H2O: return "H2O";
        case GasType::CH4: return "CH4";
        case GasType::CO: return "CO";
        case GasType::NH3: return "NH3";
        default: throw std::invalid_argument("Unknown gas type");
    }
}

GasType GetGasType(const std::string& gas_type_str) {
    static std::unordered_map<std::string, GasType> gas_type_map = {
        {"N2", GasType::N2},
        {"O2", GasType::O2},
        {"Ar", GasType::Ar},
        {"H2", GasType::H2},
        {"CO2", GasType::CO2},
        {"H2O", GasType::H2O},
        {"CH4", GasType::CH4},
        {"CO", GasType::CO},
        {"NH3", GasType::NH3},
    };

    auto it = gas_type_map.find(gas_type_str);
    if (it != gas_type_map.end()) {
        return it->second;
    } else {
        throw std::invalid_argument("Unknown gas type: " + gas_type_str);
    }
}
