#include "poisson/fvm_discretizer.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#if POISSON_HAS_OPENMP
#include <omp.h>
#endif

namespace poisson {
namespace {

Real harmonic_diffusivity(Real k0, Real k1, Real w) {
    const Real denom = w * k1 + (1.0 - w) * k0;
    return (denom > 0.0) ? (k0 * k1 / denom) : 0.5 * (k0 + k1);
}

} // namespace

std::vector<Vec3> FvmDiscretizer::compute_cell_gradients(
    const UnstructuredMesh& mesh,
    const std::vector<Real>& phi) {
    const Index n_cells = mesh.num_cells();
    if (static_cast<Index>(phi.size()) != n_cells) {
        throw std::invalid_argument("compute_cell_gradients: phi size mismatch");
    }

    std::vector<Vec3> grad(static_cast<size_t>(n_cells), Vec3{});

    // Accumulate Green-Gauss surface integrals over faces
    for (const auto& f : mesh.faces) {
        const Index p = f.owner;
        if (!f.is_boundary()) {
            const Index n = f.neighbor;
            const Real d_p = (f.centroid - mesh.cells[static_cast<size_t>(p)].centroid).norm();
            const Real d_n = (mesh.cells[static_cast<size_t>(n)].centroid - f.centroid).norm();
            const Real denom = d_p + d_n;
            const Real w = (denom > 1e-30) ? (d_n / denom) : 0.5;
            const Real phi_f = w * phi[static_cast<size_t>(p)] + (1.0 - w) * phi[static_cast<size_t>(n)];
            const Vec3 flux = phi_f * f.area_vector;
            grad[static_cast<size_t>(p)] += flux;
            grad[static_cast<size_t>(n)] -= flux;
        } else {
            const BoundaryCondition bc = mesh.get_boundary_condition(f.boundary_tag, f.centroid);
            Real phi_f = phi[static_cast<size_t>(p)];
            if (bc.type == BoundaryType::Dirichlet) {
                phi_f = bc.value;
            } else {
                const Vec3 d = f.centroid - mesh.cells[static_cast<size_t>(p)].centroid;
                const Real d_n = std::max(d.dot(f.normal), 1e-12);
                const Real k = mesh.cells[static_cast<size_t>(p)].diffusivity;
                if (bc.type == BoundaryType::Neumann) {
                    phi_f = phi[static_cast<size_t>(p)] + (bc.value / k) * d_n;
                } else {
                    const Real c_f = k / d_n;
                    phi_f = (bc.value + c_f * phi[static_cast<size_t>(p)]) / (bc.robin_alpha + c_f);
                }
            }
            grad[static_cast<size_t>(p)] += phi_f * f.area_vector;
        }
    }

#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index c = 0; c < n_cells; ++c) {
        grad[static_cast<size_t>(c)] = grad[static_cast<size_t>(c)] / mesh.cells[static_cast<size_t>(c)].volume;
    }

    return grad;
}

namespace {

struct TripletBuilder {
    Index rows{0};
    Index cols{0};
    std::vector<std::vector<std::pair<Index, Real>>> adj;

    void init(Index r, Index c) {
        rows = r;
        cols = c;
        adj.assign(static_cast<size_t>(r), {});
    }

    void add(Index r, Index c, Real val) {
        adj[static_cast<size_t>(r)].emplace_back(c, val);
    }

    CsrMatrix finalize() const {
        CsrMatrix m;
        m.num_rows = rows;
        m.num_cols = cols;
        m.row_ptr.assign(static_cast<size_t>(rows + 1), 0);
        for (Index r = 0; r < rows; ++r) {
            auto entries = adj[static_cast<size_t>(r)];
            std::sort(entries.begin(), entries.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            Index unique_count = 0;
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i == 0 || entries[i].first != entries[i - 1].first) {
                    ++unique_count;
                }
            }
            m.row_ptr[static_cast<size_t>(r + 1)] = m.row_ptr[static_cast<size_t>(r)] + unique_count;
        }
        m.col_idx.resize(static_cast<size_t>(m.row_ptr.back()));
        m.values.resize(static_cast<size_t>(m.row_ptr.back()));
        for (Index r = 0; r < rows; ++r) {
            auto entries = adj[static_cast<size_t>(r)];
            std::sort(entries.begin(), entries.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            Index write_pos = m.row_ptr[static_cast<size_t>(r)];
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i == 0 || entries[i].first != entries[i - 1].first) {
                    m.col_idx[static_cast<size_t>(write_pos)] = entries[i].first;
                    m.values[static_cast<size_t>(write_pos)] = entries[i].second;
                    ++write_pos;
                } else {
                    m.values[static_cast<size_t>(write_pos - 1)] += entries[i].second;
                }
            }
        }
        return m;
    }
};

} // namespace

CoupledLinearSystem FvmDiscretizer::assemble(
    const UnstructuredMesh& mesh,
    const PartitionPlan& plan,
    const std::vector<Real>& phi_prev) {
    const Index n_cells = mesh.num_cells();
    const bool use_non_ortho = (static_cast<Index>(phi_prev.size()) == n_cells);
    std::vector<Vec3> grad;
    if (use_non_ortho) {
        grad = compute_cell_gradients(mesh, phi_prev);
    }

    const Index n_cpu = plan.metrics.cpu_cells;
    const Index n_gpu = plan.metrics.gpu_cells;
    const Index n_cpu_halo = plan.metrics.cpu_halo_cells;
    const Index n_gpu_halo = plan.metrics.gpu_halo_cells;

    std::unordered_map<Index, Index> cpu_halo_idx;
    for (Index i = 0; i < n_cpu_halo; ++i) {
        cpu_halo_idx[plan.cpu_halo_global_cells[static_cast<size_t>(i)]] = i;
    }
    std::unordered_map<Index, Index> gpu_halo_idx;
    for (Index i = 0; i < n_gpu_halo; ++i) {
        gpu_halo_idx[plan.gpu_halo_global_cells[static_cast<size_t>(i)]] = i;
    }

    TripletBuilder cpu_loc, cpu_hal, gpu_loc, gpu_hal;
    cpu_loc.init(n_cpu, n_cpu);
    cpu_hal.init(n_cpu, n_cpu_halo);
    gpu_loc.init(n_gpu, n_gpu);
    gpu_hal.init(n_gpu, n_gpu_halo);

    CoupledLinearSystem sys;
    sys.cpu.rhs.assign(static_cast<size_t>(n_cpu), 0.0);
    sys.gpu.rhs.assign(static_cast<size_t>(n_gpu), 0.0);

    for (Index c = 0; c < n_cells; ++c) {
        const Index loc = plan.global_to_local[static_cast<size_t>(c)];
        const Real src = mesh.cells[static_cast<size_t>(c)].source * mesh.cells[static_cast<size_t>(c)].volume;
        if (plan.cell_domain[static_cast<size_t>(c)] == 0) {
            sys.cpu.rhs[static_cast<size_t>(loc)] = src;
        } else {
            sys.gpu.rhs[static_cast<size_t>(loc)] = src;
        }
    }

    auto add_diag = [&](Index cell_g, Real val) {
        const Index loc = plan.global_to_local[static_cast<size_t>(cell_g)];
        if (plan.cell_domain[static_cast<size_t>(cell_g)] == 0) cpu_loc.add(loc, loc, val); else gpu_loc.add(loc, loc, val);
    };
    auto add_rhs = [&](Index cell_g, Real val) {
        const Index loc = plan.global_to_local[static_cast<size_t>(cell_g)];
        if (plan.cell_domain[static_cast<size_t>(cell_g)] == 0) sys.cpu.rhs[static_cast<size_t>(loc)] += val; else sys.gpu.rhs[static_cast<size_t>(loc)] += val;
    };
    auto add_coupling = [&](Index row_g, Index col_g, Real val) {
        const uint8_t dr = plan.cell_domain[static_cast<size_t>(row_g)];
        const uint8_t dc = plan.cell_domain[static_cast<size_t>(col_g)];
        const Index lr = plan.global_to_local[static_cast<size_t>(row_g)];
        if (dr == dc) {
            const Index lc = plan.global_to_local[static_cast<size_t>(col_g)];
            if (dr == 0) cpu_loc.add(lr, lc, val); else gpu_loc.add(lr, lc, val);
        } else if (dr == 0) {
            cpu_hal.add(lr, cpu_halo_idx.at(col_g), val);
        } else {
            gpu_hal.add(lr, gpu_halo_idx.at(col_g), val);
        }
    };

    for (const auto& f : mesh.faces) {
        const Index p = f.owner;
        const Real kp = mesh.cells[static_cast<size_t>(p)].diffusivity;
        if (!f.is_boundary()) {
            const Index n = f.neighbor;
            const Real kn = mesh.cells[static_cast<size_t>(n)].diffusivity;
            const Vec3 d = mesh.cells[static_cast<size_t>(n)].centroid - mesh.cells[static_cast<size_t>(p)].centroid;
            const Real dp = (f.centroid - mesh.cells[static_cast<size_t>(p)].centroid).norm();
            const Real dn = (mesh.cells[static_cast<size_t>(n)].centroid - f.centroid).norm();
            const Real w = (dp + dn > 1e-30) ? (dn / (dp + dn)) : 0.5;
            const Real kf = harmonic_diffusivity(kp, kn, w);
            const Real d_dot_s = std::max(d.dot(f.area_vector), 1e-16 * f.area * d.norm());
            const Real t_orth = kf * (f.area * f.area) / d_dot_s;

            add_diag(p, t_orth);
            add_diag(n, t_orth);
            add_coupling(p, n, -t_orth);
            add_coupling(n, p, -t_orth);

            if (use_non_ortho) {
                const Vec3 e_vec = ((f.area * f.area) / d_dot_s) * d;
                const Vec3 t_vec = f.area_vector - e_vec;
                const Vec3 grad_f = w * grad[static_cast<size_t>(p)] + (1.0 - w) * grad[static_cast<size_t>(n)];
                const Real skew_flux = kf * grad_f.dot(t_vec);
                add_rhs(p, skew_flux);
                add_rhs(n, -skew_flux);
            }
        } else {
            const BoundaryCondition bc = mesh.get_boundary_condition(f.boundary_tag, f.centroid);
            const Vec3 d = f.centroid - mesh.cells[static_cast<size_t>(p)].centroid;
            const Real d_dot_s = std::max(d.dot(f.area_vector), 1e-16 * f.area * d.norm());
            if (bc.type == BoundaryType::Dirichlet) {
                const Real t_b = kp * (f.area * f.area) / d_dot_s;
                add_diag(p, t_b);
                add_rhs(p, t_b * bc.value);
                if (use_non_ortho) {
                    const Vec3 e_vec = ((f.area * f.area) / d_dot_s) * d;
                    const Vec3 t_vec = f.area_vector - e_vec;
                    add_rhs(p, kp * grad[static_cast<size_t>(p)].dot(t_vec));
                }
            } else if (bc.type == BoundaryType::Neumann) {
                add_rhs(p, bc.value * f.area);
            } else {
                const Real d_n = std::max(d.dot(f.normal), 1e-12);
                const Real c_f = kp / d_n;
                const Real denom = bc.robin_alpha + c_f;
                if (denom > 1e-30) {
                    add_diag(p, (bc.robin_alpha * c_f / denom) * f.area);
                    add_rhs(p, (c_f / denom) * bc.value * f.area);
                }
            }
        }
    }

    sys.cpu.A_local = cpu_loc.finalize();
    sys.cpu.A_halo = cpu_hal.finalize();
    sys.gpu.A_local = gpu_loc.finalize();
    sys.gpu.A_halo = gpu_hal.finalize();
    auto build_diag_inv = [](const CsrMatrix& m) {
        std::vector<Real> d = m.extract_diagonal();
        for (Real& v : d) { v = (std::abs(v) > 1e-30) ? (1.0 / v) : 1.0; }
        return d;
    };
    sys.cpu.diag_inv = build_diag_inv(sys.cpu.A_local);
    sys.gpu.diag_inv = build_diag_inv(sys.gpu.A_local);
    return sys;
}

} // namespace poisson
