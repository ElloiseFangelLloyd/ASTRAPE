#include "../include/cs_data.hpp"

GPU_HOST GPU_DEVICE CSData::CSData(void)
    : content_(nullptr), energy_(nullptr), length_(0),
      threshold_energy_(0.0f), collision_type_(0), gas_type_(GasType::N2),
      owner_(CSOwner::None) {}

GPU_HOST GPU_DEVICE
CSData::CSData(double *content, double *energy, int length,
               float threshold_energy, int collision_type, GasType gas_type)
    : content_(content), energy_(energy), length_(static_cast<unsigned int>(length)),
      threshold_energy_(threshold_energy), collision_type_(collision_type), gas_type_(gas_type),
      owner_(CSOwner::None) // caller sets owner to Host or Device explicitly
{}

GPU_HOST CSData::~CSData(void) {
    try_free();
}

GPU_HOST void CSData::try_free() {
    // Only free host-owned buffers; never free device memory here.
    if (owner_ == CSOwner::Host) {
        if (content_ != nullptr) { 
            delete[] content_;
            content_ = nullptr; 
        }
        
        if (energy_ != nullptr) { 
            delete[] energy_;  
            energy_  = nullptr; 
        }

        owner_ = CSOwner::None;
    }
}

GPU_HOST GPU_DEVICE CSData::CSData(CSData &&other) noexcept
    : content_(other.content_), energy_(other.energy_), length_(other.length_),
      threshold_energy_(other.threshold_energy_), collision_type_(other.collision_type_),
      gas_type_(other.gas_type_), owner_(other.owner_) {
    other.content_ = nullptr;
    other.energy_  = nullptr;
    other.length_  = 0;
    other.threshold_energy_ = 0.0f;
    other.collision_type_ = 0;
    other.gas_type_ = GasType::N2;
    other.owner_ = CSOwner::None;
}

GPU_HOST GPU_DEVICE CSData& CSData::operator=(CSData &&other) noexcept {
    if (this != &other) {

        // Free mem only if on host
        GPU_IF_HOST(try_free(););

        content_ = other.content_;
        energy_  = other.energy_;
        length_  = other.length_;
        threshold_energy_ = other.threshold_energy_;
        collision_type_   = other.collision_type_;
        gas_type_         = other.gas_type_;
        owner_            = other.owner_;

        other.content_ = nullptr;
        other.energy_  = nullptr;
        other.length_  = 0;
        other.threshold_energy_ = 0.0f;
        other.collision_type_ = 0;
        other.gas_type_ = GasType::N2;
        other.owner_ = CSOwner::None;
    }
    return *this;
}

GPU_HOST GPU_DEVICE double& CSData::operator[](unsigned int i) {
    if (i > length_) printf("Error: accessing an out-of-range CSData element!");
    return content_[i];
}

GPU_HOST GPU_DEVICE double CSData::molecular_weight() {
    switch (gas_type_) {
        case GasType::N2:  return 28.014;
        case GasType::O2:  return 31.9988;
        case GasType::Ar:  return 39.948;
        case GasType::H2:  return 2.016;
        case GasType::CO2: return 44.009;
        case GasType::H2O: return 18.015;
        case GasType::CH4: return 16.043;
        case GasType::CO:  return 28.010;
        case GasType::NH3: return 17.031;
    }
    return 0.0;
}

GPU_HOST GPU_DEVICE double CSData::shape_parameter() {
    switch (gas_type_) {
        case GasType::N2:  return 15.6;
        case GasType::O2:  return 12.2;
    }
    return 0.0;
}
