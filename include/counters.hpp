#pragma once

#include "backend.hpp"

struct CollisionCounters {

    // Counts events within some timestep (for data output)
    // Reset at end of timestep

    // Macro-particle event counts (one per simulated event, weight ignored)
    size_t generated;   // impact ionisation + photoionisation
    size_t attached;

    // Physical event counts (each event counted with the incident
    // electron's statistical weight). Used for transport data.
    size_t ionised_w;       // impact ionisation
    size_t photoionised_w;  // photoionisation
    size_t attached_w;      // attachment

    GPU_HOST GPU_DEVICE CollisionCounters() : generated(0), attached(0),
        ionised_w(0), photoionised_w(0), attached_w(0) {}
};
