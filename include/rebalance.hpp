#pragma once

#include <mpi.h>
#include <vector>
#include <algorithm>
#include <iostream>
#include <cstdlib> // for abs
#include "../include/electron.hpp"
#include "backend.hpp"

using namespace std;

// Tiny helper
struct Transfer { int sender; int receiver; size_t count; };

// Debugger print func
GPU_KERNEL void tinyPrint(ElectronDataPtrs data, size_t n, int rank);

// Make vector of ranks and population
GPU_HOST void popArr(vector<int>& ranks, vector<size_t>& pops, int rank, size_t local_pop);

// Sort vector of ranks and population in order
GPU_HOST void sortPops(vector<int>& ranks, vector<size_t>& pops);

// Makes array of pairs based on population
GPU_HOST vector<Transfer>
buildPairArray(vector<int>& ranks, vector<size_t>& pops);

// Does the actual transfer
GPU_HOST void transferParticles(ElectronDataPtrs& local_data,
                                size_t& local_count, size_t num_to_transfer,
                                int partner_rank, int rank,
                                bool is_sender, size_t local_max);
// Gets correct ranks and calls transfer func
GPU_HOST void performTransfers(vector<Transfer>& pairs, int rank,
                               ElectronDataPtrs& local_data, size_t& local_count,
                               size_t local_max); 

// Driver func
// Calls the rebalance iteratively
GPU_HOST void rebalance(size_t& local_pop, 
    ElectronDataPtrs& local_data, size_t max, bool verbose = false);
