#pragma once
#include "electron.hpp"
#include "init_conditions.hpp"
#include "backend.hpp"
#include <cassert>
#include <iostream>
#include <cstdio>


GPU_DEVICE void lorentz(Electron* particle, double collision_time);
GPU_DEVICE void leapfrogRelativistic(Electron* electron, double collision_time);
GPU_DEVICE void leapfrogClassical(Electron* electron, double collision_time);
GPU_DEVICE void move(Electron* particle, double collision_time);