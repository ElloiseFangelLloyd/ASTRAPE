#pragma once

#include <random>
#include <cmath>
#include <cassert>
#include <iostream>
#include "constants.hpp"
#include "init_conditions.hpp"
#include "backend.hpp"

template<class T>
inline GPU_HOST GPU_DEVICE void discreteDownscaling(T &particle, float ratio) {
    float R = random_from_state(particle.state);
    if (R > ratio) {
        particle.live = 0;
        particle.remaining_time = 0;
    }
}

inline GPU_HOST GPU_DEVICE double magnitude(double x, double y, double z) {
    return sqrt(pow(x, 2) + pow(y, 2) + pow(z, 2));
}

inline GPU_HOST GPU_DEVICE double en2velocity(double energy) {
    double v = constants::speed_of_light * sqrt(1 - 1 / pow(((energy) / (constants::electron_mass * constants::speed_of_light2) + 1), 2));
    return v;
}

inline GPU_HOST GPU_DEVICE double v2en(double vx, double vy, double vz) {

    double v_mag = magnitude(vx, vy, vz);
    double mcsquared = constants::electron_mass * constants::speed_of_light2;
    double en = (mcsquared / sqrt(1 - (pow(v_mag, 2) / constants::speed_of_light2))) - mcsquared;

    return en;

}

inline GPU_HOST GPU_DEVICE double linearInterpolation(double x1, double y1, double x2, double y2, double x) {
    double y_interp = y1 + (x - x1) * ((y2 - y1) / (x2 - x1));
    return y_interp;
}

template<class T>
inline GPU_HOST GPU_DEVICE T weightedMean(T x1, T x2, uint64_t w1, uint64_t w2) {

    double total_weight = static_cast<double>(w1) + static_cast<double>(w2);
    double x_weighted = (static_cast<double>(w1) * x1 + static_cast<double>(w2) * x2) / total_weight;

    return static_cast<T>(x_weighted);
}

inline double getPoissonStep(double v_mean) {

    double alpha = 0.01;    // some small number

    // need the absolute value of v_mean, on the off-chance that it is < 0
    double t_p = alpha * InitConditions::grid_delta * (1./sqrt(v_mean*v_mean));

    if (t_p < 0) {
        printf("Got negative Poisson time! Vmean is: %f and 1/ is %f.\n", 
        v_mean, 1./v_mean);
    }
    assert(t_p > 0 && !isnan(t_p) && "Got unphysical poisson time!");
    
    return t_p;
}
