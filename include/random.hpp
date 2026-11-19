#pragma once

#include "backend.hpp"

// A wrapper for whatever rng the backend is set to use
namespace Random {
    
    using rng_state_t = gpu::rng::state_t;

    GPU_DEVICE inline float rand_float(rng_state_t& s) {
        return gpu::rng::uniform_open01(s);
    }

    GPU_DEVICE inline double rand_double(rng_state_t& s) {
        return gpu::rng::uniform_open01_double(s);
    }

    GPU_DEVICE inline uint64_t rand_uint64(rng_state_t& s) {
        return gpu::rng::u64(s);
    }

    GPU_HOST GPU_DEVICE inline unsigned int hash(unsigned int a) {
        return gpu::rng::hash(a);
    }
}