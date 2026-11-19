#include "../include/cs_container.hpp"
#include <cassert>

GPU_HOST GPU_DEVICE CSContainer::CSContainer(void) : element_(nullptr), vsize_(0), capacity_(0) {}

// ONLY delete memory from the host
GPU_HOST CSContainer::~CSContainer(void) {
    try_free();
}

GPU_HOST void CSContainer::try_free() {
    if (element_) {
        gpu::GPU_FREE(element_);
        element_ = nullptr;
    }
    vsize_ = 0;
    capacity_ = 0;
}

GPU_HOST GPU_DEVICE CSContainer::CSContainer(CSContainer&& other) noexcept 
    : element_(other.element_), vsize_(other.vsize_), capacity_(other.capacity_) {
    other.element_ = nullptr;
    other.vsize_ = 0;
    other.capacity_ = 0;
}

GPU_HOST CSContainer& CSContainer::operator=(CSContainer&& other) noexcept {
    if (this != &other) {
        try_free();
        element_ = other.element_;
        vsize_ = other.vsize_;
        capacity_ = other.capacity_;
        other.element_ = nullptr;
        other.vsize_ = 0;
        other.capacity_ = 0;
    }
    return *this;
}

// Return CSData obj
GPU_DEVICE CSData& CSContainer::get_cs(int i) {

    if (i >= vsize_) printf("Error: accessing an out-of-range CSData element!"); 
    return element_[i];

}

// Return ptr to energy array
GPU_DEVICE double* CSContainer::get_energy(int i) {
    
    if (i >= vsize_) printf("Error: accessing an out-of-range CSData element!"); 
    return element_[i].energy();

}

// Return CSData obj
// Can also use get_cs; this is just for vector-like functionality
GPU_DEVICE CSData& CSContainer::operator[](unsigned int i) {
    if (i >= vsize_) printf("Error: accessing an out-of-range CSData element!"); 
    return element_[i];

}

