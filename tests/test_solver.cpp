#include "poisson/hetero_solver.hpp"
#include "poisson/mesh_generator.hpp"
#include "poisson/partitioner.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

void test_mesh_geometry_2d_3d() {
    auto m2 = poisson::MeshGenerator::make_unstructured_2d(10, 8, 2.0, 1.5, 0.25);
    std::string err;
    require(m2.validate(&err), "2D unstructured mesh failed validation");
    require(std::abs(m2.total_volume() - 3.0) < 1e-11, "2D mesh total area mismatch");

    auto m3 = poisson::MeshGenerator::make_unstructured_3d(4, 4, 4, 1.0, 1.0, 1.0, 0.20);
    require(m3.validate(&err), "3D unstructured mesh failed validation");
    require(std::abs(m3.total_volume() - 1.0) < 1e-11, "3D mesh total volume mismatch");
}

void test_partitioner_conservation() {
    auto mesh = poisson::MeshGenerator::make_unstructured_2d(16, 16, 1.0, 1.0, 0.2);
    for (auto strat : {poisson::PartitionStrategy::BFS, poisson::PartitionStrategy::RCB}) {
        auto plan = poisson::MeshPartitioner::partition(mesh, 0.7, strat);
        require(plan.metrics.cpu_cells + plan.metrics.gpu_cells == plan.metrics.total_cells,
                "Partition cell count does not sum to total");
        require(plan.metrics.cut_faces > 0, "Expected non-zero cut faces for 70/30 split");
        require(plan.cpu_halo_gpu_local.size() == plan.cpu_halo_global_cells.size(),
                "CPU halo mapping size mismatch");
        require(plan.gpu_halo_cpu_local.size() == plan.gpu_halo_global_cells.size(),
                "GPU halo mapping size mismatch");
    }
}

void test_linear_exactness_skewed_2d() {
    // Linear field phi(x,y) = 2x + 3y + 1 satisfies -laplacian(phi) = 0
    auto mesh = poisson::MeshGenerator::make_unstructured_2d(12, 12, 1.0, 1.0, 0.30);
    for (auto& c : mesh.cells) {
        c.source = 0.0;
    }
    mesh.boundary_evaluator = [](poisson::Index, const poisson::Vec3& x) {
        return poisson::BoundaryCondition{poisson::BoundaryType::Dirichlet,
                                          2.0 * x.x + 3.0 * x.y + 1.0, 0.0};
    };

    poisson::SolverConfig cfg;
    cfg.gpu_fraction = 0.65;
    cfg.non_orthogonal_correctors = 6;
    cfg.tolerance = 1e-12;

    std::vector<poisson::Real> phi;
    poisson::HeterogeneousPoissonSolver solver;
    const auto stats = solver.solve(mesh, cfg, phi);
    require(stats.converged, "Linear exactness solver did not converge");

    double max_err = 0.0;
    for (size_t i = 0; i < mesh.cells.size(); ++i) {
        const auto& c = mesh.cells[i].centroid;
        const double exact = 2.0 * c.x + 3.0 * c.y + 1.0;
        max_err = std::max(max_err, std::abs(phi[i] - exact));
    }
    require(max_err < 1e-4, "Linear field error exceeded tolerance on skewed mesh");
}

void test_heterogeneous_split_invariance() {
    auto mesh = poisson::MeshGenerator::make_unstructured_2d(20, 20, 1.0, 1.0, 0.25);
    for (size_t i = 0; i < mesh.cells.size(); ++i) {
        const auto& c = mesh.cells[i].centroid;
        mesh.cells[i].source = 2.0 * kPi * kPi * std::sin(kPi * c.x) * std::sin(kPi * c.y);
    }
    for (poisson::Index tag = 1; tag <= 4; ++tag) {
        mesh.boundary_conditions[tag] = {poisson::BoundaryType::Dirichlet, 0.0, 0.0};
    }

    poisson::HeterogeneousPoissonSolver solver;
    poisson::SolverConfig cfg_cpu;
    cfg_cpu.gpu_fraction = 0.0;
    cfg_cpu.non_orthogonal_correctors = 2;
    std::vector<poisson::Real> phi_cpu;
    const auto s_cpu = solver.solve(mesh, cfg_cpu, phi_cpu);
    require(s_cpu.converged, "CPU-only solve failed");

    poisson::SolverConfig cfg_het = cfg_cpu;
    cfg_het.gpu_fraction = 0.75;
    cfg_het.partitioner = poisson::PartitionStrategy::RCB;
    std::vector<poisson::Real> phi_het;
    const auto s_het = solver.solve(mesh, cfg_het, phi_het);
    require(s_het.converged, "Heterogeneous 25/75 solve failed");

    double max_diff = 0.0;
    for (size_t i = 0; i < phi_cpu.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(phi_cpu[i] - phi_het[i]));
    }
    require(max_diff < 1e-8, "Heterogeneous solution diverged from CPU-only reference");
}

void test_3d_mixed_bc_poisson() {
    auto mesh = poisson::MeshGenerator::make_unstructured_3d(6, 6, 6, 1.0, 1.0, 1.0, 0.15);
    for (size_t i = 0; i < mesh.cells.size(); ++i) {
        const auto& c = mesh.cells[i].centroid;
        mesh.cells[i].source = 3.0 * kPi * kPi * std::sin(kPi * c.x) * std::sin(kPi * c.y) * std::sin(kPi * c.z);
    }
    for (poisson::Index tag = 1; tag <= 6; ++tag) {
        mesh.boundary_conditions[tag] = {poisson::BoundaryType::Dirichlet, 0.0, 0.0};
    }
    poisson::SolverConfig cfg;
    cfg.gpu_fraction = 0.8;
    cfg.non_orthogonal_correctors = 2;
    std::vector<poisson::Real> phi;
    poisson::HeterogeneousPoissonSolver solver;
    const auto stats = solver.solve(mesh, cfg, phi);
    require(stats.converged, "3D heterogeneous Poisson solve failed");
}

} // namespace

int main() {
    test_mesh_geometry_2d_3d();
    test_partitioner_conservation();
    test_linear_exactness_skewed_2d();
    test_heterogeneous_split_invariance();
    test_3d_mixed_bc_poisson();
    std::cout << "All unit tests passed.\n";
    return 0;
}
