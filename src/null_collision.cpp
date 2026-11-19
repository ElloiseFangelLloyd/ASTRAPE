#include "../include/null_collision.hpp"

namespace NullCollision { 

GPU_HOST GPU_DEVICE int search(double arr[], int size, double target) {
    // A binary search to use in cross-sections
    // Returns the floor!
    
    int left = 0;
    int right = size - 1;
    int index = 0; // Initialize to 0 for cases where no floor value is found

    //printf("Searching array with size %d for target %f!\n", size, target);

    while (left <= right) {
        int mid = left + (right - left) / 2;

        if (arr[mid] == target) {
            return mid;
        }

        if (arr[mid] < target) {
            index = mid; // Update floorIndex
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    return index;
}

// Determine if a collision occurs based on a random number
GPU_DEVICE bool doesCollisionOccur(Random::rng_state_t &state) {
    // Calculate the probability of a collision occurring.
    double pCollision = 1 - exp(-constants::delta);
    // Retrieve a random value from the array.
    float R = Random::rand_float(state);
    // Check if the random value is less than the collision probability.
    return R < pCollision;
    
}

// Determine if a collision is a null collision based on cross-sections, velocity, and random numbers
GPU_DEVICE bool isNullCollision(double sumCS, double vMag, double nuMax, Random::rng_state_t &state) {
    // Calculate the total collision frequency.
    double nuTotal = sumCS * vMag * InitConditions::n_amb;
    // Calculate the probability of a real collision.
    double pReal = nuTotal / nuMax;

    float R = Random::rand_float(state);
    // Check if the random number indicates a null collision.
    return R > pReal;
}

// Calculate the collision process based on cross-sections and random numbers.
GPU_DEVICE int calculateCollisionProcess(double sumCS, Random::rng_state_t &state,
    CSContainer *cs, double energyIn) {
    // Initialize frequency ratio to 0.0.
    double freqRatio = 0.0;  
    // Initialize collision process to -1 to check later if it gets modified.
    int collisionProcess = -1;

    // Retrieve a random number from the array.
    float R = Random::rand_float(state);

    int e = 0;

    // Loop through each cross-section in the container.
    for (int i = 1; i <= cs->size(); i++) {
        // Get the cross-section values at the current and next energy levels.
        CSData& currentCS = cs->get_cs(i-1);
        e = search(currentCS.energy(), currentCS.size(), energyIn);
        double CS = 0;

        if (e == currentCS.size()-1){
            CS = currentCS[e];
        } else {
            double CS1 = currentCS[e];
            double CS2 = currentCS[e+1];

            // Perform linear interpolation to get the cross-section at the input energy.
            CS = linearInterpolation(currentCS.energy()[e], CS1, currentCS.energy()[e+1], CS2, energyIn);
        }

        // Update the frequency ratio.
        freqRatio += (CS / sumCS);

        // Check if the random number falls within the current frequency ratio.
        if (R <= freqRatio) {
            // Set the collision process to the current index.
            collisionProcess = i;
            break; // Exit the loop as the collision process is determined.
        }
    }

    // Ensure that a valid collision process is chosen.
    assert(collisionProcess > 0);

    // Return the determined collision process.
    return collisionProcess;
}

GPU_DEVICE double calculateSumCS(double energy, CSContainer* cs) {
    int e = 0;
    double sumCS = 0;

    // Loop through each cross-section in the container.
    for (int i = 1; i <= cs->size(); i++) {
        // Get the cross-section values at the current and next energy levels.
        e = search(cs->get_cs(i-1).energy(), cs->get_cs(i-1).size(), energy);

        double CS = 0;

        if (e == cs->get_cs(i-1).size()-1) {
            CS = cs->get_cs(i-1)[e];
        } else {
            CS = linearInterpolation(cs->get_cs(i-1).energy()[e], cs->get_cs(i-1)[e], 
            cs->get_cs(i-1).energy()[e+1], cs->get_cs(i-1)[e+1], energy);
        }

        sumCS += CS;
    }

    return sumCS;
}

// Determine the collision process based on particle velocity, cross-sections, and random numbers
GPU_DEVICE int getCollisionProcess(double vx, double vy, double vz, double nuMax, Random::rng_state_t &state, 
    CSContainer *cs) {
    // Calculate the magnitude of the velocity vector
    double vMag = magnitude(vx, vy, vz); 

    // Calculate the input energy in eV
    double energyIn = v2en(vx, vy, vz) / constants::electron_volt; 

    // Check if a collision occurs based on the random number drawn
    if (!doesCollisionOccur(state)) return 9999;

    // Calculate the summed CS for this energy
    double sumCS = calculateSumCS(energyIn, cs);
    
    // Check if the collision is a null collision based on the sum of cross-sections, velocity magnitude, and random numbers
    if (isNullCollision(sumCS, vMag, nuMax, state)) return 9999;

    // Calculate the specific collision process
    int collisionProcess = calculateCollisionProcess(sumCS, state, cs, energyIn);

    // Return the determined collision process.
    return collisionProcess;
}

// Get the collision index based on the collision process.
GPU_DEVICE int getCollisionIndex(int collisionProcess, CSContainer *cs) {
    int collisionIndex = 0;
    // If the collision process is 9999, set the collision index to 9999.
    if (collisionProcess == 9999) {
        collisionIndex = 9999; // A null collision
    } else {
        // Otherwise, get the collision type from the cross-sections 
        collisionIndex = cs->element_[collisionProcess-1].collision_type();
    }

    return collisionIndex;
}

// Get the maximum collision frequency from the cross-sections.
GPU_DEVICE double getMaxCollisionFreq(CSContainer *cs) {
    double nuMax = 0;
    double nuTot = 0;

    const int num = 1001;
    double energy[num];

    double start = 0.0;
    double end = 1000.0;
    double step = (end - start) / (num - 1);

    for (int i = 0; i < num; i++) {
        energy[i] = start + i * step;
    }

    int nCS = cs->size();

    for (int j = 0; j < num; j++) {

        for (int k = 1; k <= nCS; k++) {

            int n = cs->get_cs(k-1).size();
            int e = search(cs->get_cs(k-1).energy(), n, energy[j]);

            // Clamp e into [0, n-2]
            if (e < 0)      e = 0;
            if (e >= n - 1) e = n - 2;

            // Now safe:
            double val = linearInterpolation(
                cs->get_cs(k-1).energy()[e],
                cs->get_cs(k-1)[e],
                cs->get_cs(k-1).energy()[e+1],
                cs->get_cs(k-1)[e+1],
                energy[j]
            );

            double velocity = sqrt((2 * constants::electron_volt * energy[j]) / constants::electron_mass);
            nuTot += InitConditions::n_amb * val * velocity;


        }

        assert(!isnan(nuTot) && "Found a NaN value in collision frequency!");
        if (nuTot > nuMax) nuMax = nuTot;
        nuTot = 0;
    }

    return nuMax;
}



// Tiny kernel: For computing nu_max on the host
GPU_KERNEL void compute_nu_max(CSContainer* cs, double* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double v = getMaxCollisionFreq(cs);
        out[0] = v;
    }
}

GPU_KERNEL void read_container_size(const CSContainer* cs, int* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = (cs ? (int)cs->size() : 0);
}


// Get the threshold energy for a given collision process.
GPU_DEVICE float getThresholdEnergy(double collisionProcess, CSContainer* cs) {
    float thresholdEnergy = 0;

    // Check it is not a null collision
    if (collisionProcess < 9999) {
        CSData& element = cs->get_cs(collisionProcess-1);
        thresholdEnergy = element.threshold_energy();
    }

    return thresholdEnergy;
}

// Get the molecular weight (used for elastic collisions)
GPU_DEVICE double getMolWeight(double collisionProcess, CSContainer* cs) {
    double molWeight = 0;

    // Check it is not a null collision
    if (collisionProcess < 9999) {
        CSData& element = cs->get_cs(collisionProcess-1);
        molWeight = element.molecular_weight();
    }

    return molWeight;
}

// Get the shape parameter for Opal's ionisation scheme
GPU_DEVICE double getShapeParam(double collisionProcess, CSContainer* cs) {

    double shape = 0;

    // Check it is not a null collision
    if (collisionProcess < 9999) {
        CSData& element = cs->get_cs(collisionProcess-1);
        shape = element.shape_parameter();
    }

    return shape;
}

} // namespace NullCollision
