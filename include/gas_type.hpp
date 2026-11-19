#pragma once
#include <iostream>
#include <unordered_map>
#include <string>

enum class GasType {
    N2 = 0,
    O2 = 1,
    Ar = 2,
    H2 = 3,
    CO2 = 4,
    H2O = 5,
    CH4 = 6,
    CO = 7,
    NH3 = 8,
};

void PrintGas(GasType type);
std::string GetGasTypeString(GasType type);
GasType GetGasType(const std::string& gas_type_str);
