#pragma once
#include "gas_type.hpp"
#include "backend.hpp"
#include <cstdint>

// No allocator here; manage allocations manually
// See cs_utils.hpp


// Track who owns the pointed memory so we never delete device allocations on host.
enum class CSOwner : std::uint8_t { None = 0, Host = 1, Device = 2 };

// Stores a single cross-section table
// Data members are private to prevent accidental modifications 
class CSData {
public:
    GPU_HOST GPU_DEVICE CSData(void);
    GPU_HOST GPU_DEVICE CSData(double *content, double *energy, int length,
                               float threshold_energy, int collision_type, GasType gas_type);

    CSData(const CSData&) = delete;
    CSData& operator=(CSData&) = delete;

    GPU_HOST GPU_DEVICE CSData(CSData &&other) noexcept;
    GPU_HOST GPU_DEVICE CSData& operator=(CSData &&other) noexcept;

    // Host-only destructor, because this data is on the device
    GPU_HOST ~CSData(void);

    // Host-only: only frees if owner_ == Host
    GPU_HOST void try_free();

    GPU_DEVICE inline double* content(void) const { return content_; }
    GPU_DEVICE inline double* energy(void)  const { return energy_; }
    GPU_DEVICE inline unsigned int size(void) const { return length_; }
    GPU_DEVICE inline float threshold_energy(void) const { return threshold_energy_; }
    GPU_DEVICE inline int collision_type(void) const { return collision_type_; }
    GPU_DEVICE inline GasType gas_type(void) const { return gas_type_; }

    GPU_HOST GPU_DEVICE double molecular_weight();
    GPU_HOST GPU_DEVICE double shape_parameter();

    // Index operator
    GPU_HOST GPU_DEVICE double& operator[](unsigned int i);

    // Ownership helpers (host-side)
    GPU_HOST inline void set_owner_host()   { owner_ = CSOwner::Host; }
    GPU_HOST inline void set_owner_device() { owner_ = CSOwner::Device; }
    GPU_HOST inline void set_owner_none()   { owner_ = CSOwner::None;  }
    GPU_HOST inline CSOwner owner() const   { return owner_; }

private:
    double *content_;       // the actual cross-section array
    double *energy_;        // the corresponding energy array
    unsigned int length_;   // number of elements in the array
    float threshold_energy_;
    int collision_type_;    // elastic, excitation, ionisation, attachment
    GasType gas_type_;      // species

    CSOwner owner_;         // who owns content_/energy_? (Host/Device/None)
};
