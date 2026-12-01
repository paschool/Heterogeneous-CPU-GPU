#include "poisson/hetero_solver.hpp"
#include "poisson/mesh_generator.hpp"
#include "poisson/partitioner.hpp"
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct CliOptions {
    int dim{2};
    int nx{48};
    int ny{48};
    int nz{16};
    double skewness{0.25};
    double gpu_fraction{0.75};
    poisson::PartitionStrategy partitioner{poisson::PartitionStrategy::BFS};
    double tolerance{1e-10};
    int max_iterations{5000};
    int non_ortho_iters{2};
    bool overlap{true};
    bool verify{true};
    std::string msh_path;
    std::string vtk_path;
};

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --dim <2|3>              Spatial dimension (default: 2)\n"
              << "  --nx <N>                 Grid divisions in X (default: 48)\n"
              << "  --ny <N>                 Grid divisions in Y (default: 48)\n"
              << "  --nz <N>                 Grid divisions in Z for 3D (default: 16)\n"
              << "  --skew <0..0.45>         Vertex perturbation skewness (default: 0.25)\n"
              << "  --gpu-fraction <0..1>    Fraction of cells assigned to GPU (default: 0.75)\n"
              << "  --partitioner <bfs|rcb>  Mesh partitioning strategy (default: bfs)\n"
              << "  --tol <val>              PCG relative tolerance (default: 1e-10)\n"
              << "  --max-iter <N>           Maximum PCG iterations (default: 5000)\n"
              << "  --non-ortho <N>          Non-orthogonal deferred correctors (default: 2)\n"
              << "  --no-overlap             Disable async halo/compute stream overlap\n"
              << "  --msh <file>             Load Gmsh v2.2 ASCII mesh instead of generated mesh\n"
              << "  --vtk <file>             Write solution and partition IDs to VTK file\n"
              << "  --help                   Show this help message\n";
}

CliOptions parse_args(int argc, char** argv) {
    CliOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing argument for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--dim") opt.dim = std::stoi(need_val(arg));
        else if (arg == "--nx") opt.nx = std::stoi(need_val(arg));
        else if (arg == "--ny") opt.ny = std::stoi(need_val(arg));
        else if (arg == "--nz") opt.nz = std::stoi(need_val(arg));
        else if (arg == "--skew") opt.skewness = std::stod(need_val(arg));
        else if (arg == "--gpu-fraction") opt.gpu_fraction = std::stod(need_val(arg));
        else if (arg == "--partitioner") {
            const std::string p = need_val(arg);
            opt.partitioner = (p == "rcb") ? poisson::PartitionStrategy::RCB : poisson::PartitionStrategy::BFS;
        } else if (arg == "--tol") opt.tolerance = std::stod(need_val(arg));
        else if (arg == "--max-iter") opt.max_iterations = std::stoi(need_val(arg));
        else if (arg == "--non-ortho") opt.non_ortho_iters = std::stoi(need_val(arg));
        else if (arg == "--no-overlap") opt.overlap = false;
        else if (arg == "--msh") { opt.msh_path = need_val(arg); opt.verify = false; }
        else if (arg == "--vtk") opt.vtk_path = need_val(arg);
        else if (arg == "--help") { print_usage(argv[0]); std::exit(0); }
    }
    return opt;
}

} // namespace

int main(int argc, char** argv) {
    const CliOptions opt = parse_args(argc, argv);
    poisson::UnstructuredMesh mesh;
    if (!opt.msh_path.empty()) {
        mesh = poisson::MeshGenerator::load_gmsh_v2(opt.msh_path);
    } else if (opt.dim == 3) {
        mesh = poisson::MeshGenerator::make_unstructured_3d(opt.nx, opt.ny, opt.nz, 1.0, 1.0, 1.0, opt.skewness);
    } else {
        mesh = poisson::MeshGenerator::make_unstructured_2d(opt.nx, opt.ny, 1.0, 1.0, opt.skewness);
    }

    std::vector<poisson::Real> exact_phi;
    if (opt.verify) {
        exact_phi.resize(mesh.cells.size());
        for (size_t i = 0; i < mesh.cells.size(); ++i) {
            const auto& c = mesh.cells[i].centroid;
            if (mesh.dimension == 2) {
                exact_phi[i] = std::sin(kPi * c.x) * std::sin(kPi * c.y);
                mesh.cells[i].source = 2.0 * kPi * kPi * exact_phi[i];
            } else {
                exact_phi[i] = std::sin(kPi * c.x) * std::sin(kPi * c.y) * std::sin(kPi * c.z);
                mesh.cells[i].source = 3.0 * kPi * kPi * exact_phi[i];
            }
        }
        for (poisson::Index tag = 1; tag <= 6; ++tag) {
            mesh.boundary_conditions[tag] = {poisson::BoundaryType::Dirichlet, 0.0, 0.0};
        }
    }

    poisson::SolverConfig cfg;
    cfg.gpu_fraction = opt.gpu_fraction;
    cfg.partitioner = opt.partitioner;
    cfg.tolerance = opt.tolerance;
    cfg.max_iterations = opt.max_iterations;
    cfg.non_orthogonal_correctors = opt.non_ortho_iters;
    cfg.overlap_halo_communication = opt.overlap;

    std::vector<poisson::Real> phi;
    poisson::HeterogeneousPoissonSolver solver;
    const poisson::SolverStats stats = solver.solve(mesh, cfg, phi);

    std::cout << "=== Heterogeneous CPU+GPU Unstructured FVM Poisson Solver ===\n"
              << "Backend          : " << stats.backend_name << "\n"
              << "Dimension        : " << mesh.dimension << "D\n"
              << "Cells (CPU/GPU)  : " << stats.partition.total_cells << " ("
              << stats.partition.cpu_cells << " / " << stats.partition.gpu_cells << ")\n"
              << "Cut Faces        : " << stats.partition.cut_faces
              << " | Halos (CPU/GPU): " << stats.partition.cpu_halo_cells
              << " / " << stats.partition.gpu_halo_cells << "\n"
              << "Converged        : " << (stats.converged ? "YES" : "NO")
              << " | Linear iters: " << stats.linear_iterations
              << " | Non-ortho: " << stats.non_orthogonal_iterations << "\n"
              << std::scientific << std::setprecision(4)
              << "Residual (rel)   : " << stats.relative_residual << "\n"
              << std::fixed << std::setprecision(2)
              << "Time (ms)        : part=" << stats.partition_time_ms
              << " asm=" << stats.assembly_time_ms
              << " solve=" << stats.solve_time_ms << "\n";

    if (opt.verify) {
        double l2_num = 0.0, l2_den = 0.0, linf = 0.0;
        for (size_t i = 0; i < mesh.cells.size(); ++i) {
            const double e = std::abs(phi[i] - exact_phi[i]);
            linf = std::max(linf, e);
            l2_num += mesh.cells[i].volume * e * e;
            l2_den += mesh.cells[i].volume * exact_phi[i] * exact_phi[i];
        }
        std::cout << std::scientific << std::setprecision(4)
                  << "L2 Relative Err  : " << std::sqrt(l2_num / l2_den) << "\n"
                  << "Linf Error       : " << linf << "\n";
    }

    if (!opt.vtk_path.empty()) {
        const auto plan = poisson::MeshPartitioner::partition(mesh, cfg.gpu_fraction, cfg.partitioner);
        std::vector<poisson::Index> pids(mesh.cells.size());
        for (size_t i = 0; i < mesh.cells.size(); ++i) {
            pids[i] = static_cast<poisson::Index>(plan.cell_domain[i]);
        }
        poisson::MeshGenerator::write_vtk(opt.vtk_path, mesh, phi, &pids, opt.verify ? &exact_phi : nullptr);
    }
    return stats.converged ? 0 : 1;
}
