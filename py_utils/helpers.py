import re
import struct
import numpy as np

def extract_float_from_filename(pattern, prefix):
    def extract(filename):
        match = re.search(rf'{prefix}_(.*).bin', filename)
        return float(match.group(1)) if match else float('inf')
    return extract

def select(files, firstlast):
    if not firstlast:
        return files

    if len(files) <= 2:
        return files

    return [files[0], files[-1]]

# Define the structure of each particle: 10 doubles + 1 uint64_t
particle_dtype = np.dtype([
    ('x', 'f8'), ('y', 'f8'), ('z', 'f8'),
    ('vx', 'f8'), ('vy', 'f8'), ('vz', 'f8'),
    ('Ex', 'f8'), ('Ey', 'f8'), ('Ez', 'f8'),
    ('weight', 'u8')
])

def read_particle_file(filename):
    with open(filename, 'rb') as f:
        # Read simulation time (double) and number of particles (size_t)
        sim_time = struct.unpack('d', f.read(8))[0]
        num_particles = struct.unpack('Q', f.read(8))[0]  # assuming size_t is 8 bytes
        data = np.fromfile(f, dtype=particle_dtype, count=num_particles)
    return sim_time, data

def read_field_file(filename):
    with open(filename, 'rb') as f:
        # Read simulation time (double)
        sim_time = struct.unpack('d', f.read(8))[0]
        # Read grid dimensions (3 ints)
        nx = struct.unpack('i', f.read(4))[0]
        ny = struct.unpack('i', f.read(4))[0]
        nz = struct.unpack('i', f.read(4))[0]
        total_cells = nx * ny * nz
        # Read field data
        data = np.fromfile(f, dtype=np.float64, count=total_cells)
    
    return sim_time, data.reshape((nz, ny, nx))

def read_density_file(filename):
    with open(filename, 'rb') as f:
        # Read simulation time (double)
        sim_time = struct.unpack('d', f.read(8))[0]
        # Read grid dimensions (3 ints)
        nx = struct.unpack('i', f.read(4))[0]
        ny = struct.unpack('i', f.read(4))[0]
        nz = struct.unpack('i', f.read(4))[0]
        total_cells = nx * ny * nz
        # Read field data
        data = np.fromfile(f, dtype=np.float64, count=total_cells)
    return sim_time, data.reshape((nz, ny, nx))


