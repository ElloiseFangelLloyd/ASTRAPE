#include "../include/rebalance.hpp"

using namespace std;

// Debugger printing func
GPU_KERNEL void tinyPrint(ElectronDataPtrs data, size_t n, int rank) {

    printf("Element %zu on rank %d has pos [%f %f %f] and vel [%f %f %f] and field [%f %f %f] and time %g and weight %lu and live %d \n", 
        n, rank, data.x[n-1], data.y[n-1], data.z[n-1], data.vx[n-1], data.vy[n-1], data.vz[n-1], data.Ex[n-1], data.Ey[n-1], data.Ez[n-1], 
        data.remaining_time[n-1], data.weight[n-1], data.alive[n-1]);

}


// just gathering info on population
GPU_HOST void popArr(vector<int>& ranks, vector<size_t>& pops,
                     int rank, size_t local_pop) {

    int world_size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    ranks.resize(world_size);
    pops.resize(world_size);

    MPI_Datatype MPI_SIZE_T = mpiSize_t();

    MPI_Allgather(&rank, 1, MPI_INT, ranks.data(), 1, MPI_INT, MPI_COMM_WORLD);

    MPI_Allgather(&local_pop, 1, MPI_SIZE_T, pops.data(), 1, MPI_SIZE_T, MPI_COMM_WORLD);

}

// DETERMINISTIC sorting
GPU_HOST void sortPops(vector<int>& ranks, vector<size_t>& pops) {
    
    vector<pair<size_t,int>> combined;
    combined.reserve(pops.size());
    for (size_t i = 0; i < pops.size(); i++)
        combined.emplace_back(pops[i], ranks[i]);

    stable_sort(combined.begin(), combined.end(),
        [](auto a, auto b){
            if (a.first != b.first) return a.first < b.first; // by pop
            return a.second < b.second;                       // then by rank
        });

    for (size_t i = 0; i < combined.size(); ++i) {
        pops[i]  = combined[i].first;
        ranks[i] = combined[i].second;
    }
}


GPU_HOST vector<Transfer>
buildPairArray(vector<int>& ranks, vector<size_t>& pops) {

    const size_t n = ranks.size();
    std::vector<Transfer> result;
    result.reserve(n/2);

    for (size_t i = 0; i < n/2; ++i) {
        const int lo_rank = ranks[i];
        const int hi_rank = ranks[n-1-i];
        const size_t lo_pop = pops[i];
        const size_t hi_pop = pops[n-1-i];

        if (hi_pop <= lo_pop) continue; // if equal, or wrong-way-round, then skip
        const size_t diff = (hi_pop - lo_pop)/2;
        if (diff == 0) continue;

        result.push_back({hi_rank, lo_rank, diff});
    }
    return result;

}



GPU_HOST void transferParticles(ElectronDataPtrs& local_data,
                                size_t& local_count, size_t num_to_transfer,
                                int partner_rank, int rank,
                                bool is_sender, size_t local_max) {
    MPI_Datatype MPI_SIZE_T = mpiSize_t();

    // Get agreed count
    size_t my_prop = num_to_transfer;

    // Safety check
    if (is_sender && my_prop > local_count) {
        fprintf(stderr, "Rank %d: requested %zu but only have %zu. Clamping.\n",
                rank, my_prop, local_count);
        my_prop = local_count;
    }

    // safety on receiver 
    if (!is_sender && local_count + my_prop > local_max) {
        fprintf(stderr, "Rank %d: recv overflow (%zu + %zu > %zu). Clamping.\n",
                rank, local_count, my_prop, local_max);
        my_prop = (local_count < local_max) ? (local_max - local_count) : 0;
    }

    // get ready to send
    size_t partner_prop = 0;
    MPI_Sendrecv(&my_prop, 1, MPI_SIZE_T, partner_rank, 101,
                 &partner_prop, 1, MPI_SIZE_T, partner_rank, 101,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    size_t to_transfer = std::min(my_prop, partner_prop);

    if (to_transfer == 0) return;

    // Sync for safety
    GPU_DEVICE_SYNCHRONIZE();

    if (!is_sender) {
        // Receiver: append at [local_count, local_count + to_transfer)

        MPI_Recv(&local_data.x[local_count], to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.y[local_count], to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.z[local_count], to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.vx[local_count],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.vy[local_count],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.vz[local_count],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.Ex[local_count],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.Ey[local_count],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.Ez[local_count],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.remaining_time[local_count], to_transfer, MPI_DOUBLE, partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.weight[local_count],         to_transfer, MPI_UINT64_T, partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&local_data.alive[local_count],          to_transfer, MPI_C_BOOL,   partner_rank, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        local_count += to_transfer;

    } else {
        // Sender: send the last to_transfer particles: [local_count - to_transfer, local_count)
        size_t start = local_count - to_transfer;
        MPI_Send(&local_data.x[start], to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.y[start], to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.z[start], to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.vx[start],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.vy[start],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.vz[start],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.Ex[start],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.Ey[start],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.Ez[start],to_transfer, MPI_DOUBLE,    partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.remaining_time[start], to_transfer, MPI_DOUBLE, partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.weight[start],         to_transfer, MPI_UINT64_T, partner_rank, 0, MPI_COMM_WORLD);
        MPI_Send(&local_data.alive[start],          to_transfer, MPI_C_BOOL,   partner_rank, 0, MPI_COMM_WORLD);

        // Kill sent particles on device
        if (to_transfer > 0) {
            killChunk(local_data, to_transfer, start, local_max);
        }
        local_count -= to_transfer;
    }

    // Sync after transfer
    GPU_DEVICE_SYNCHRONIZE();
}

GPU_HOST void performTransfers(vector<Transfer>& pairs, int rank,
                               ElectronDataPtrs& local_data, size_t& local_count,
                               size_t local_max) {
    for (const auto& t : pairs) {
        if (t.count == 0) continue;

        const bool is_sender = (rank == t.sender);
        const int partner = is_sender ? t.receiver : t.sender;

        if (rank == t.sender || rank == t.receiver) {
            // Ensure device sync before touching device mem
            // Probably overkill, but safe
            GPU_DEVICE_SYNCHRONIZE();
            transferParticles(local_data, local_count, t.count, partner, rank, is_sender, local_max);
            GPU_DEVICE_SYNCHRONIZE();
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
}



// Driver function to do all the shuffling
GPU_HOST void rebalance(size_t& local_pop, 
    ElectronDataPtrs& local_data, size_t max, bool verbose) {

    int size; int rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // No rebalancing for a single device
    if (size < 2) return;

    int nr = log2(size)/log2(2);
    nr--;   // It will never require the max. number of rebalances
    if (verbose) printf("For %d ranks I will rebalance %d times! \n", 
        size, nr);

    // Brute force here for safety, TODO: Remove
    nr = 6;

    for (int r = 0; r < nr; r++) {
        
        vector<int> ranks;
        vector<size_t> pops;

        ranks.resize(size);
        pops.resize(size);

        GPU_DEVICE_SYNCHRONIZE();

        // make array of ranks with their populations
        popArr(ranks, pops, rank, local_pop);
        // sort so we know how to pair
        sortPops(ranks, pops);

        // pair the arrays by population
        vector<Transfer> pair_array = buildPairArray(ranks, pops);

        // send contiguous chunks
        performTransfers(pair_array, rank, local_data, local_pop, max);

        MPI_Barrier(MPI_COMM_WORLD);

    }



}


