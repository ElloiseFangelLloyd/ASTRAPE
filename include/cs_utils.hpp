#pragma once

#include <cassert>
#include "cs_data.hpp"
#include "cs_container.hpp"
#include "atmosphere.hpp"
#include "bench_config.hpp"
#include "cs_data.hpp"
#include "backend.hpp"
#include <cassert>
#include <vector>
#include <new>               // for placement new

using namespace std;
namespace CSUtils {

    // for Belgrade or Biagi cross-sections
    GPU_HOST int getBGColType(int coltype_bg) {
        int coltype_our = 0;

        switch (coltype_bg)
        {
        case 10:
            coltype_our = 1;
            break;
        case 0:
            coltype_our = 2;
            break;
        case 1:
            coltype_our = 3;
            break;
        case -1:
            coltype_our = 4;
            break;
        default:
            assert(!"Reached default in case switch: GetBGColType!!");
        }

        return coltype_our;
    }

    // For printout function
    GPU_KERNEL void count_collisions(CSContainer *cross_sections, int *elastic_counter, int *excitation_counter, 
                                    int *ionisation_counter, int *attachment_counter, int *gas_counters, int *n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < cross_sections->size()) {
            CSData &element = cross_sections->get_cs(i);
            int type = element.collision_type();
            if (type == 1) atomicAdd(elastic_counter, 1);
            if (type == 2) atomicAdd(excitation_counter, 1);
            if (type == 3) atomicAdd(ionisation_counter, 1);
            if (type == 4) atomicAdd(attachment_counter, 1);

            GasType gas = element.gas_type();
            atomicAdd(&gas_counters[static_cast<int>(gas)], 1);
        }
        if (i == 0) {
            *n = cross_sections->size();
        }
    }

    // For the printout function
    GPU_KERNEL void fetch_size(CSContainer* cross_sections, int* nCS) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;

        if (i == 0) *nCS = cross_sections->size();

    }

    // Prints overview of loaded in CS data
    void writeCSInfo(CSContainer* cross_sections) {
        int elastic_counter = 0;
        int excitation_counter = 0;
        int ionisation_counter = 0;
        int attachment_counter = 0;
        int n = 0;
        int gas_counters[11] = {0};

        int* d_elastic_counter = static_cast<int*>(GPU_MALLOC(sizeof(int)));
        GPU_MEMSET(d_elastic_counter, 0, sizeof(int));
        int* d_excitation_counter = static_cast<int*>(GPU_MALLOC(sizeof(int)));
        GPU_MEMSET(d_excitation_counter, 0, sizeof(int));
        int* d_ionisation_counter = static_cast<int*>(GPU_MALLOC(sizeof(int)));
        GPU_MEMSET(d_ionisation_counter, 0, sizeof(int));
        int* d_attachment_counter = static_cast<int*>(GPU_MALLOC(sizeof(int)));
        GPU_MEMSET(d_attachment_counter, 0, sizeof(int));
        int* d_n = static_cast<int*>(GPU_MALLOC(sizeof(int))); 
        GPU_MEMSET(d_n, 0, sizeof(int));
        int* d_gas_counters = static_cast<int*>(GPU_MALLOC(11 * sizeof(int)));
        GPU_MEMSET(d_gas_counters, 0, 11 * sizeof(int));


        int nCS = 0;
        int* d_nCS = static_cast<int*>(GPU_MALLOC(sizeof(int)));
        GPU_LAUNCH_KERNEL(fetch_size, 1, 1, 0, 0, cross_sections, d_nCS);
        GPU_MEMCPY_D2H_ASYNC(&nCS, d_nCS, sizeof(int));
        GPU_DEVICE_SYNCHRONIZE();

        if (nCS <= 0) {
            printf("Got an invalid cross-section count! nCS is: %d .\n", nCS);
            return;
        }

        auto cfg = make_launch_1d(nCS);
        GPU_LAUNCH_KERNEL(count_collisions, cfg.grid, cfg.block, cfg.shmem, 0, cross_sections, 
            d_elastic_counter, d_excitation_counter, d_ionisation_counter, d_attachment_counter, 
            d_gas_counters, d_n);
        
        GPU_MEMCPY_D2H_ASYNC(&elastic_counter, d_elastic_counter, sizeof(int));
        GPU_MEMCPY_D2H_ASYNC(&excitation_counter, d_excitation_counter, sizeof(int));
        GPU_MEMCPY_D2H_ASYNC(&ionisation_counter, d_ionisation_counter, sizeof(int));
        GPU_MEMCPY_D2H_ASYNC(&attachment_counter, d_attachment_counter, sizeof(int));
        GPU_MEMCPY_D2H_ASYNC(&n, d_n, sizeof(int));
        GPU_MEMCPY_D2H_ASYNC(&gas_counters, d_gas_counters, 11 * sizeof(int));

        GPU_DEVICE_SYNCHRONIZE();

        GPU_FREE(d_elastic_counter);
        GPU_FREE(d_excitation_counter);
        GPU_FREE(d_ionisation_counter);
        GPU_FREE(d_attachment_counter);
        GPU_FREE(d_n);
        GPU_FREE(d_gas_counters);

        std::ofstream outfile("../cs_info.txt");
        if (!outfile.is_open()) std::cerr << "Error opening cs info file " << std::endl;

        outfile << "CROSS SECTION INFORMATION FILE" << std::endl;
        outfile << "---------------------------------------------" << std::endl;
        outfile << "I have read in a total of " << n << " cross-sections" << std::endl;
        outfile << std::endl;
        outfile << elastic_counter << " elastic collisions " << std::endl;
        outfile << excitation_counter << " excitation collisions " << std::endl;
        outfile << ionisation_counter << " ionisation collisions " << std::endl;
        outfile << attachment_counter << " attachment collisions " << std::endl;
        outfile << std::endl;
        outfile << "---------------------------------------------" << std::endl;
        outfile << "SPECIES OVERVIEW  " << std::endl;
        outfile << "---------------------------------------------" << std::endl;
        outfile << "I am storing: " << std::endl;
        outfile << gas_counters[0] << " N2 cross-sections" << std::endl;
        outfile << gas_counters[1] << " O2 cross-sections" << std::endl;
        outfile << gas_counters[2] << " Ar cross-sections" << std::endl;
        outfile << gas_counters[3] << " H2 cross-sections" << std::endl;
        outfile << gas_counters[4] << " CO2 cross-sections" << std::endl;
        outfile << gas_counters[5] << " H2O cross-sections" << std::endl;
        outfile << gas_counters[6] << " CH4 cross-sections" << std::endl;
        outfile << gas_counters[7] << " CO cross-sections" << std::endl;
        outfile << gas_counters[8] << " NH3 cross-sections" << std::endl;
        outfile << gas_counters[9] << " HCN cross-sections" << std::endl;
        outfile << gas_counters[10] << " ARTIFICIAL cross-sections" << std::endl;
        outfile << std::endl;
        outfile << "---------------------------------------------" << std::endl;

        outfile.close();
    }

    // Checks details of a given cs
    GPU_KERNEL void sanity_checker(const CSContainer* c, int cs_index, 
            double* out_doubles, int* out_ints) { 

        if (blockIdx.x != 0 || threadIdx.x != 0) return;

        // out_ints layout:
        //  [0] = container.vsize_
        //  [1] = selected length
        //  [2] = collision_type
        //  [3] = gas_type (as int)
        //  [4] = cs_index actually used (after clamping)
        //
        // out_doubles layout:
        //  [0] = energy[0] (or sentinel)
        //  [1] = content[0] (or sentinel)
        //  [2] = threshold_energy (cast to double for output)
        //  [3] = energy[1] (or sentinel)  // optional extra sample

        unsigned int n = c ? c->vsize_ : 0u;
        out_ints[0] = static_cast<int>(n);

        if (!c || n == 0) {
            out_ints[1] = out_ints[2] = out_ints[3] = -1;
            out_ints[4] = -1;
            out_doubles[0] = out_doubles[1] = out_doubles[2] = out_doubles[3] = -999.0;
            printf("sanity: container null or empty\n");
            return;
        }

        int k = cs_index;
        if (k < 0) k = 0;
        if (k >= static_cast<int>(n)) k = static_cast<int>(n) - 1;
        out_ints[4] = k;

        const CSData& cs = c->element_[k];
        unsigned int len = cs.size();
        out_ints[1] = static_cast<int>(len);
        out_ints[2] = cs.collision_type();
        out_ints[3] = static_cast<int>(cs.gas_type());

        double* E  = cs.energy();
        double* XS = cs.content();

        double thr = static_cast<double>(cs.threshold_energy());
        out_doubles[2] = thr;

        double e0 = (E  && len > 0) ? E[0] : -111.0;
        double x0 = (XS && len > 0) ? XS[0] : -222.0;
        double e1 = (E  && len > 1) ? E[1] : -333.0;

        out_doubles[0] = e0;
        out_doubles[1] = x0;
        out_doubles[3] = e1;

        printf("sanity: vsize=%u, k=%d, len=%u, thr=%g, coll=%d, gas=%d, E0=%g, E1=%g, CS0=%g\n",
            n, k, len, thr, cs.collision_type(), (int)cs.gas_type(), e0, e1, x0);
    }




    // Construct CSData[k] in place on device using device-side constructor
    GPU_KERNEL void build_csdata(CSData* d_data, double** d_contents,
                            double** d_energies, int* d_lengths,
                            float* d_thresholds, int* d_colltypes,
                            GasType* d_species, int nCS) {
        int k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k >= nCS) return;

        // In-place construct CSData in device memory
        new (&d_data[k]) CSData(d_contents[k], d_energies[k],
                                d_lengths[k], d_thresholds[k],
                                d_colltypes[k], d_species[k]);
    }

    // Initialize CSContainer fields on device
    GPU_KERNEL void init_container(CSContainer* d_container, CSData* d_elements, 
        int nCS) {
        
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            
            d_container->element_ = d_elements;
            d_container->vsize_ = nCS;
            d_container->capacity_ = nCS;

        }
    }

    // Place data onto the GPU and return a ptr
    GPU_HOST CSContainer* processToGPU(int nCS, float* threshold_energy, int* collision_type,
                            int* length, GasType* species, 
                            double** all_CS, double** all_energy) {

        assert(nCS > 0 && "Number of cross-sections to read must be positive!");
        
        // Allocate device CSContainer and device CSData array
        CSContainer* d_container = static_cast<CSContainer*>(GPU_MALLOC(sizeof(CSContainer)));
        CSData* d_data = static_cast<CSData*>(GPU_MALLOC(nCS * sizeof(CSData)));        

        // For each CS, allocate device arrays for CS and energy
        std::vector<double*> h_d_contents(static_cast<size_t>(nCS), nullptr);
        std::vector<double*> h_d_energies(static_cast<size_t>(nCS), nullptr);

        for (int k = 0; k < nCS; k++) {
            const int len = length[k];
            size_t bytes = len * sizeof(double);

            // Energy
            double* d_energy = static_cast<double*>(GPU_MALLOC(bytes));
            GPU_MEMCPY_H2D_ASYNC(d_energy, all_energy[k], bytes);
            h_d_energies[static_cast<size_t>(k)] = d_energy;

            // Content
            double* d_content = static_cast<double*>(GPU_MALLOC(bytes));
            GPU_MEMCPY_H2D_ASYNC(d_content, all_CS[k], bytes);
            h_d_contents[static_cast<size_t>(k)] = d_content;
        }

        // Build device-side arrays for the constructor kernel
        double** d_contents_arr = static_cast<double**>(GPU_MALLOC(nCS * sizeof(double*)));
        GPU_MEMCPY_H2D_ASYNC(d_contents_arr, h_d_contents.data(), nCS * sizeof(double*));

        double** d_energies_arr = static_cast<double**>(GPU_MALLOC(nCS * sizeof(double*)));
        GPU_MEMCPY_H2D_ASYNC(d_energies_arr, h_d_energies.data(), nCS * sizeof(double*));

        int* d_lengths = static_cast<int*>(GPU_MALLOC(nCS * sizeof(int)));
        GPU_MEMCPY_H2D_ASYNC(d_lengths, length, nCS * sizeof(int));

        float* d_thresholds = static_cast<float*>(GPU_MALLOC(nCS * sizeof(float)));
        GPU_MEMCPY_H2D_ASYNC(d_thresholds, threshold_energy, nCS * sizeof(float));

        int* d_colltypes = static_cast<int*>(GPU_MALLOC(nCS * sizeof(int)));
        GPU_MEMCPY_H2D_ASYNC(d_colltypes, collision_type, nCS * sizeof(int));

        GasType* d_species = static_cast<GasType*>(GPU_MALLOC(nCS * sizeof(GasType)));
        GPU_MEMCPY_H2D_ASYNC(d_species, species, nCS * sizeof(GasType));

        // Device-side construction of CSData entries
        auto cfg = make_launch_1d(nCS);
        GPU_LAUNCH_KERNEL(build_csdata, cfg.grid, cfg.block, cfg.shmem, 0, d_data, 
            d_contents_arr, d_energies_arr, d_lengths, d_thresholds, d_colltypes, 
            d_species, nCS);
        GPU_DEVICE_SYNCHRONIZE();
        

        // Initialize the device CSContainer
        GPU_LAUNCH_KERNEL(init_container, 1, 1, 0, 0, d_container, d_data, nCS);
        GPU_DEVICE_SYNCHRONIZE();

        // Free temporary device arrays 
        GPU_FREE(d_contents_arr);
        GPU_FREE(d_energies_arr);
        GPU_FREE(d_lengths);
        GPU_FREE(d_thresholds);
        GPU_FREE(d_colltypes);
        GPU_FREE(d_species);

        // Clean up host memory 
        delete[] threshold_energy;
        delete[] collision_type;
        delete[] length;
        delete[] species;

        for (int i = 0; i < nCS; i++) {
            delete[] all_CS[i];
            delete[] all_energy[i];
        }
        delete[] all_CS;
        delete[] all_energy;

        //  Return the device container ptr
        return d_container;

    }

    // Run over one file and make big data arrays
    GPU_HOST void runOver(ifstream& file, int& c, float ratio, GasType gas, float* threshold_energy, 
            int* collision_type, int* length, GasType* species, double** all_CS, double** all_energy ) {

        string line;

        while (getline(file, line)) {
            if (line.find("No") != string::npos) {
                getline(file, line); // Skip the next descriptive line
                getline(file, line); // Read the header line and skip it
                
                // Read the line containing the numbers
                getline(file, line);
                istringstream headerStream(line);
                double energyLoss;
                int numPoints;
                double scale, col, masaH2;
                headerStream >> energyLoss >> numPoints >> scale >> col >> masaH2;
                int colType = getBGColType(col);

                // Check if extraction was successful
                if (headerStream.fail()) {
                    cerr << "Failed to parse header line: " << line << endl;
                    continue;
                }

                // Create new cross-section in the 2D array
                all_CS[c] = new double[numPoints];
                all_energy[c] = new double[numPoints];

                double energy;
                double CS;
                getline(file, line);

                // Run over each cross-section
                // numPoints is VARIABLE: not all the same

                for (int i = 0; i < numPoints; i++){
                    file >> energy;
                    file >> CS;
                    all_CS[c][i] = CS * 1e-20 * ratio;
                    all_energy[c][i] = energy;
                    
                }

                // Add values into array
                collision_type[c] = colType;
                threshold_energy[c] = energyLoss;
                length[c] = numPoints;
                species[c] = gas;

                // Count num cs
                c++;
                
            }
        }

        file.close();
    }


    GPU_HOST CSContainer* multiFile(const string& atmosphere_file, bool sanity_check = false) {
        
        /*

        This function reads Belgrade format cross-sections from multiple files
        with file paths specified by atmosphere.ini
        Data is placed on the device.

        */

       Atmosphere atm = makeAtmosphere(atmosphere_file);
       int ngas = atm.n;

       string* paths = new string[ngas];

        ifstream file(atmosphere_file);
        if (!file.is_open()) {
            cerr << "Failed to open atmosphere file: " << atmosphere_file << endl;
            exit(1); // Exit the function if the file cannot be opened
        }

        string line;

        while (getline(file, line)) {
            if (line.find("-- files --") != string::npos) {
                for (int g = 0; g < ngas; g++){
                    getline(file, line);
                    paths[g] = line;
                }

            } 
        }

        file.close();

        int nCS = 0;    // total number of cross-sections

        string cs_folder = "../input/BG/";

        ifstream* files = new ifstream[ngas];
        for (int f = 0; f < ngas; f++) {
            string current_file = cs_folder + paths[f];
            files[f] = ifstream(current_file);
            if (!files[f].is_open()) {
                cerr << "Failed to open CS file: " << current_file << endl;
                exit(1); // Exit the function if the file cannot be opened
            }

            getline(files[f], line);

            // If ratio is zero, do not include
            // these CS, as we don't want them
            if (atm.ratios[f] == 0.0){
                nCS += 0;
            } else {
                nCS += stoi(line);
            }

        }

        // Host arrays to hold info for ALL cross-sections
        float* threshold_energy = new float[nCS];
        int* collision_type = new int[nCS];
        int* length = new int[nCS];
        GasType* species = new GasType[nCS];
        double** all_CS = new double*[nCS];
        double** all_energy = new double*[nCS];

        // Reset file to beginning
        file.clear();
        file.seekg(0, ios::beg);

        int c = 0;  // cs counter

        for (int g = 0; g < ngas; g++) {
            
            file = ifstream(cs_folder + paths[g]);
            float ratio = atm.ratios[g];
            GasType gas = atm.gases[g];

            // If ratio is zero, skip over this file
            if (ratio == 0.0) {
                file.close();
            } else {
                runOver(file, c, ratio, gas, threshold_energy, 
            collision_type, length, species, all_CS, all_energy);

            }

        }

        CSContainer* cross_sections = processToGPU(nCS, threshold_energy, 
            collision_type, length, species, all_CS, all_energy);

        if (sanity_check) {

            double* d_out_d = static_cast<double*>(GPU_MALLOC(4 * sizeof(double))); 
            GPU_MEMSET(d_out_d, 0, 4 * sizeof(double));

            int* d_out_i = static_cast<int*>(GPU_MALLOC(5 * sizeof(int)));
            GPU_MEMSET(d_out_i, 0, 5 * sizeof(int));

            // Which cross-section to inspect
            int cs_idx = 1;

            GPU_LAUNCH_KERNEL(sanity_checker, 1, 1, 0, 0, cross_sections, cs_idx, d_out_d, d_out_i);
            GPU_DEVICE_SYNCHRONIZE();

            double h_out_d[4];
            int h_out_i[5];

            GPU_MEMCPY_D2H_ASYNC(h_out_d, d_out_d, sizeof(h_out_d));
            GPU_MEMCPY_D2H_ASYNC(h_out_i, d_out_i, sizeof(h_out_i));

            printf("[host] vsize=%d, k=%d, len=%d, thr=%g, coll=%d, gas=%d, E0=%g, E1=%g, CS0=%g\n",
                h_out_i[0], h_out_i[4], h_out_i[1],
                h_out_d[2], h_out_i[2], h_out_i[3],
                h_out_d[0], h_out_d[3], h_out_d[1]);

            GPU_FREE(d_out_d);
            GPU_FREE(d_out_i);
            

        }

        return cross_sections;
    }


    GPU_HOST CSContainer* benchmarkCS() {

        cout << "Loading in benchmark cross-sections, assuming artificial gas mixture..." << endl;

        string cs_folder = "../input/bench/";
        ifstream file(cs_folder+"ikuta.txt");   // dummy definition gets overwritten later

        int nCS = 0;

        if (IKUTA) nCS = 1;
        if (LUCAS) nCS = 3;
        if (NESS) nCS = 3;

        // Host arrays to hold info for ALL cross-sections
        float* threshold_energy = new float[nCS];
        int* collision_type = new int[nCS];
        int* length = new int[nCS];
        GasType* species = new GasType[nCS];
        double** all_CS = new double*[nCS];
        double** all_energy = new double*[nCS];

        int c = 0;
        float ratio = 1.0; 
        GasType gas = GasType::N2;  // TODO:: Remove!!!!!!!!
            
        if (IKUTA) {

            file = ifstream(cs_folder + "ikuta.txt");
            printf("Called the ifstream...\n");

        } else if (LUCAS) { 

            if (MODE == 1) {
                file = ifstream(cs_folder + "Lucas_F_0.txt");
            } else if (MODE == 2) {
                file = ifstream(cs_folder + "Lucas_F_0.5.txt");
            } else if (MODE == 3) {
                file = ifstream(cs_folder + "Lucas_F_1.txt");
            } else {
                printf("Unrecognised benchmarking mode! Must be 1, 2, or 3 for Lucas-Saelee benchmarking.\n");
            }
            
        } else if (NESS) {

            if (MODE == 1) {
                file = ifstream(cs_folder + "ness_MZ1.txt");
            } else if (MODE == 2) {
                file = ifstream(cs_folder + "ness_MZ2.txt");
            } else if (MODE == 3) {
                file = ifstream(cs_folder + "ness_MZ3.txt");
            } else {
                printf("Unrecognised benchmarking mode! Must be 1, 2, or 3 for Ness-Robson benchmarking.\n");
            }

        }

        runOver(file, c, ratio, gas, threshold_energy, 
            collision_type, length, species, all_CS, all_energy);
        
        CSContainer* cross_sections = processToGPU(nCS, threshold_energy, 
        collision_type, length, species, all_CS, all_energy);

        return cross_sections;
        
        
        
        

    }

    GPU_HOST CSContainer* readCS(bool is_master, const string& atmosphere_file, bool sanity_check = false) {

        CSContainer* cross_sections;

        if (BENCHMARKING) {
            cross_sections = benchmarkCS();
        } else {
            cross_sections = multiFile(atmosphere_file, sanity_check);
        }

        Atmosphere atm = makeAtmosphere(atmosphere_file);

        if (is_master) {
            writeCSInfo(cross_sections);
            atm.Print();
        }

        return cross_sections;
    }

} // end namespace CSUtils 