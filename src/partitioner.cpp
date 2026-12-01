#include "poisson/partitioner.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace poisson {

PartitionPlan MeshPartitioner::partition(
    const UnstructuredMesh& mesh,
    double gpu_fraction,
    PartitionStrategy strategy) {
    const Index n_cells = mesh.num_cells();
    if (n_cells == 0) {
        throw std::invalid_argument("Cannot partition an empty mesh");
    }

    const double clamped_frac = std::clamp(gpu_fraction, 0.0, 1.0);
    const Index target_gpu = static_cast<Index>(std::llround(clamped_frac * static_cast<double>(n_cells)));

    PartitionPlan plan;
    plan.cell_domain.assign(static_cast<size_t>(n_cells), 0);

    if (target_gpu >= n_cells) {
        std::fill(plan.cell_domain.begin(), plan.cell_domain.end(), 1);
    } else if (target_gpu > 0) {
        if (strategy == PartitionStrategy::BFS) {
            std::vector<std::vector<Index>> adj(static_cast<size_t>(n_cells));
            for (const auto& f : mesh.faces) {
                if (!f.is_boundary()) {
                    adj[static_cast<size_t>(f.owner)].push_back(f.neighbor);
                    adj[static_cast<size_t>(f.neighbor)].push_back(f.owner);
                }
            }

            Index seed_cell = 0;
            Real best_score = 1e300;
            for (Index c = 0; c < n_cells; ++c) {
                const Vec3& p = mesh.cells[static_cast<size_t>(c)].centroid;
                const Real score = p.x + p.y + p.z;
                if (score < best_score) {
                    best_score = score;
                    seed_cell = c;
                }
            }

            std::queue<Index> q;
            std::vector<uint8_t> visited(static_cast<size_t>(n_cells), 0);
            Index assigned_gpu = 0;
            visited[static_cast<size_t>(seed_cell)] = 1;
            q.push(seed_cell);

            Index scan_idx = 0;
            while (assigned_gpu < target_gpu) {
                if (q.empty()) {
                    while (scan_idx < n_cells && visited[static_cast<size_t>(scan_idx)]) {
                        ++scan_idx;
                    }
                    if (scan_idx >= n_cells) {
                        break;
                    }
                    visited[static_cast<size_t>(scan_idx)] = 1;
                    q.push(scan_idx);
                }
                const Index cur = q.front();
                q.pop();
                plan.cell_domain[static_cast<size_t>(cur)] = 1;
                ++assigned_gpu;
                for (Index nb : adj[static_cast<size_t>(cur)]) {
                    if (!visited[static_cast<size_t>(nb)]) {
                        visited[static_cast<size_t>(nb)] = 1;
                        q.push(nb);
                    }
                }
            }
        } else {
            Vec3 min_c{1e300, 1e300, 1e300};
            Vec3 max_c{-1e300, -1e300, -1e300};
            for (const auto& cell : mesh.cells) {
                min_c.x = std::min(min_c.x, cell.centroid.x);
                min_c.y = std::min(min_c.y, cell.centroid.y);
                min_c.z = std::min(min_c.z, cell.centroid.z);
                max_c.x = std::max(max_c.x, cell.centroid.x);
                max_c.y = std::max(max_c.y, cell.centroid.y);
                max_c.z = std::max(max_c.z, cell.centroid.z);
            }
            const Real span_x = max_c.x - min_c.x;
            const Real span_y = max_c.y - min_c.y;
            const Real span_z = max_c.z - min_c.z;
            int axis = 0;
            if (span_y >= span_x && span_y >= span_z) {
                axis = 1;
            } else if (span_z >= span_x && span_z >= span_y) {
                axis = 2;
            }

            std::vector<Index> order(static_cast<size_t>(n_cells));
            std::iota(order.begin(), order.end(), 0);
            std::nth_element(order.begin(), order.begin() + target_gpu, order.end(), [&](Index a, Index b) {
                const Vec3& ca = mesh.cells[static_cast<size_t>(a)].centroid;
                const Vec3& cb = mesh.cells[static_cast<size_t>(b)].centroid;
                const Real va = (axis == 0) ? ca.x : (axis == 1 ? ca.y : ca.z);
                const Real vb = (axis == 0) ? cb.x : (axis == 1 ? cb.y : cb.z);
                return va < vb;
            });
            for (Index i = 0; i < target_gpu; ++i) {
                plan.cell_domain[static_cast<size_t>(order[static_cast<size_t>(i)])] = 1;
            }
        }
    }

    // Identify interface cells (cells adjacent to a cut face)
    std::vector<uint8_t> is_interface(static_cast<size_t>(n_cells), 0);
    Index cut_faces = 0;
    for (const auto& f : mesh.faces) {
        if (f.is_boundary()) {
            continue;
        }
        if (plan.cell_domain[static_cast<size_t>(f.owner)] != plan.cell_domain[static_cast<size_t>(f.neighbor)]) {
            is_interface[static_cast<size_t>(f.owner)] = 1;
            is_interface[static_cast<size_t>(f.neighbor)] = 1;
            ++cut_faces;
        }
    }

    // Reorder local indices: interior cells first, interface cells second
    std::vector<Index> cpu_iface;
    std::vector<Index> gpu_iface;
    for (Index c = 0; c < n_cells; ++c) {
        const bool on_gpu = (plan.cell_domain[static_cast<size_t>(c)] == 1);
        const bool iface = (is_interface[static_cast<size_t>(c)] == 1);
        if (!on_gpu) {
            if (!iface) {
                plan.cpu_local_to_global.push_back(c);
            } else {
                cpu_iface.push_back(c);
            }
        } else {
            if (!iface) {
                plan.gpu_local_to_global.push_back(c);
            } else {
                gpu_iface.push_back(c);
            }
        }
    }

    plan.cpu_interior_count = static_cast<Index>(plan.cpu_local_to_global.size());
    plan.gpu_interior_count = static_cast<Index>(plan.gpu_local_to_global.size());

    plan.cpu_local_to_global.insert(plan.cpu_local_to_global.end(), cpu_iface.begin(), cpu_iface.end());
    plan.gpu_local_to_global.insert(plan.gpu_local_to_global.end(), gpu_iface.begin(), gpu_iface.end());

    plan.global_to_local.assign(static_cast<size_t>(n_cells), -1);
    for (Index l = 0; l < static_cast<Index>(plan.cpu_local_to_global.size()); ++l) {
        plan.global_to_local[static_cast<size_t>(plan.cpu_local_to_global[static_cast<size_t>(l)])] = l;
    }
    for (Index l = 0; l < static_cast<Index>(plan.gpu_local_to_global.size()); ++l) {
        plan.global_to_local[static_cast<size_t>(plan.gpu_local_to_global[static_cast<size_t>(l)])] = l;
    }

    // Build deduplicated halo exchange lists
    std::unordered_map<Index, Index> cpu_halo_map;
    std::unordered_map<Index, Index> gpu_halo_map;
    for (const auto& f : mesh.faces) {
        if (f.is_boundary()) {
            continue;
        }
        const uint8_t d0 = plan.cell_domain[static_cast<size_t>(f.owner)];
        const uint8_t d1 = plan.cell_domain[static_cast<size_t>(f.neighbor)];
        if (d0 == d1) {
            continue;
        }
        const Index cpu_cell = (d0 == 0) ? f.owner : f.neighbor;
        const Index gpu_cell = (d0 == 1) ? f.owner : f.neighbor;
        if (cpu_halo_map.find(gpu_cell) == cpu_halo_map.end()) {
            cpu_halo_map.emplace(gpu_cell, static_cast<Index>(plan.cpu_halo_global_cells.size()));
            plan.cpu_halo_global_cells.push_back(gpu_cell);
            plan.cpu_halo_gpu_local.push_back(plan.global_to_local[static_cast<size_t>(gpu_cell)]);
        }
        if (gpu_halo_map.find(cpu_cell) == gpu_halo_map.end()) {
            gpu_halo_map.emplace(cpu_cell, static_cast<Index>(plan.gpu_halo_global_cells.size()));
            plan.gpu_halo_global_cells.push_back(cpu_cell);
            plan.gpu_halo_cpu_local.push_back(plan.global_to_local[static_cast<size_t>(cpu_cell)]);
        }
    }

    plan.metrics.total_cells = n_cells;
    plan.metrics.cpu_cells = static_cast<Index>(plan.cpu_local_to_global.size());
    plan.metrics.gpu_cells = static_cast<Index>(plan.gpu_local_to_global.size());
    plan.metrics.cpu_interior_cells = plan.cpu_interior_count;
    plan.metrics.cpu_interface_cells = static_cast<Index>(cpu_iface.size());
    plan.metrics.gpu_interior_cells = plan.gpu_interior_count;
    plan.metrics.gpu_interface_cells = static_cast<Index>(gpu_iface.size());
    plan.metrics.cut_faces = cut_faces;
    plan.metrics.cpu_halo_cells = static_cast<Index>(plan.cpu_halo_global_cells.size());
    plan.metrics.gpu_halo_cells = static_cast<Index>(plan.gpu_halo_global_cells.size());

    return plan;
}

} // namespace poisson
