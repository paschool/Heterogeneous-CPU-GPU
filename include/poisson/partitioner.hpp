#pragma once

#include "poisson/mesh.hpp"
#include "poisson/types.hpp"
#include <vector>

namespace poisson {

struct PartitionPlan {
    // 0 = CPU, 1 = GPU
    std::vector<uint8_t> cell_domain;
    std::vector<Index> global_to_local;

    // Ordered with interior cells first [0, *_interior_count), then interface cells
    std::vector<Index> cpu_local_to_global;
    std::vector<Index> gpu_local_to_global;

    Index cpu_interior_count{0};
    Index gpu_interior_count{0};

    // Halo lists:
    // cpu_halo_gpu_local[k] is the GPU-local index of the k-th halo cell needed by CPU
    std::vector<Index> cpu_halo_global_cells;
    std::vector<Index> cpu_halo_gpu_local;

    // gpu_halo_cpu_local[k] is the CPU-local index of the k-th halo cell needed by GPU
    std::vector<Index> gpu_halo_global_cells;
    std::vector<Index> gpu_halo_cpu_local;

    PartitionMetrics metrics;
};

class MeshPartitioner {
public:
    // Partitions mesh cells between CPU (domain 0) and GPU (domain 1) according
    // to gpu_fraction in [0.0, 1.0]. Orders local indices so interior cells come
    // before cut-interface cells, enabling asynchronous compute/halo overlap.
    static PartitionPlan partition(
        const UnstructuredMesh& mesh,
        double gpu_fraction,
        PartitionStrategy strategy = PartitionStrategy::BFS);
};

} // namespace poisson
