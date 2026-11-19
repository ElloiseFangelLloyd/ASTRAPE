#pragma once
#include "backend.hpp"

extern GPU_MANAGED bool BENCHMARKING;
extern GPU_MANAGED bool IKUTA;
extern GPU_MANAGED bool LUCAS;
extern GPU_MANAGED bool NESS;
extern GPU_MANAGED int MODE;

void loadConfig(const std::string& filename);
void printBenchmarkConfig();
GPU_HOST GPU_DEVICE double getMassRatio();