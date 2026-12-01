#include "poisson/hetero_solver.hpp"
#include "poisson/fvm_discretizer.hpp"
#include "poisson/gpu_backend.hpp"
#include "poisson/partitioner.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#if POISSON_HAS_OPENMP
#include <omp.h>
#endif

namespace poisson {
namespace {

double elapsed_ms(std::chrono::steady_clock::time_point t0,
                  std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void gather_cpu_halo(
    const std::vector<Real>& src,
    const std::vector<Index>& indices,
    std::vector<Real>& dst) {
    const Index n = static_cast<Index>(indices.size());
    dst.resize(static_cast<size_t>(n));
    for (Index i = 0; i < n; ++i) {
        dst[static_cast<size_t>(i)] = src[static_cast<size_t>(indices[static_cast<size_t>(i)])];
    }
}

} // namespace

SolverStats HeterogeneousPoissonSolver::solve(
    const UnstructuredMesh& mesh,
    const SolverConfig& config,
    std::vector<Real>& phi_out) const {
    std::string err;
    if (!mesh.validate(&err)) {
        throw std::runtime_error("Invalid mesh: " + err);
    }

    const Index n_cells = mesh.num_cells();
    if (static_cast<Index>(phi_out.size()) != n_cells) {
        phi_out.assign(static_cast<size_t>(n_cells), 0.0);
    }

    const auto t_part0 = std::chrono::steady_clock::now();
    PartitionPlan plan = MeshPartitioner::partition(mesh, config.gpu_fraction, config.partitioner);
    const auto t_part1 = std::chrono::steady_clock::now();

    SolverStats stats;
    stats.partition = plan.metrics;
    stats.partition_time_ms = elapsed_ms(t_part0, t_part1);

    const int outer_iters = std::max(1, 1 + config.non_orthogonal_correctors);
    GpuSubdomainContext gpu_ctx;
    stats.backend_name = gpu_ctx.backend_name();

    for (int outer = 0; outer < outer_iters; ++outer) {
        const auto t_asm0 = std::chrono::steady_clock::now();
        const std::vector<Real> phi_prev = (outer == 0) ? std::vector<Real>{} : phi_out;
        CoupledLinearSystem sys = FvmDiscretizer::assemble(mesh, plan, phi_prev);
        if (!config.use_jacobi_preconditioner) {
            std::fill(sys.cpu.diag_inv.begin(), sys.cpu.diag_inv.end(), 1.0);
            std::fill(sys.gpu.diag_inv.begin(), sys.gpu.diag_inv.end(), 1.0);
        }
        const auto t_asm1 = std::chrono::steady_clock::now();
        stats.assembly_time_ms += elapsed_ms(t_asm0, t_asm1);

        const auto t_sol0 = std::chrono::steady_clock::now();
        const Index n_cpu = plan.metrics.cpu_cells;
        const Index n_gpu = plan.metrics.gpu_cells;

        std::vector<Real> x_cpu(static_cast<size_t>(n_cpu), 0.0);
        std::vector<Real> x_gpu(static_cast<size_t>(n_gpu), 0.0);
        for (Index i = 0; i < n_cpu; ++i) {
            x_cpu[static_cast<size_t>(i)] = phi_out[static_cast<size_t>(plan.cpu_local_to_global[static_cast<size_t>(i)])];
        }
        for (Index i = 0; i < n_gpu; ++i) {
            x_gpu[static_cast<size_t>(i)] = phi_out[static_cast<size_t>(plan.gpu_local_to_global[static_cast<size_t>(i)])];
        }

        gpu_ctx.initialize(sys.gpu, plan.cpu_halo_gpu_local, plan.gpu_interior_count, x_gpu);

        std::vector<Real> r_cpu(static_cast<size_t>(n_cpu), 0.0);
        std::vector<Real> z_cpu(static_cast<size_t>(n_cpu), 0.0);
        std::vector<Real> p_cpu(static_cast<size_t>(n_cpu), 0.0);
        std::vector<Real> Ap_cpu(static_cast<size_t>(n_cpu), 0.0);
        std::vector<Real> cpu_send_halo;

        gather_cpu_halo(x_cpu, plan.gpu_halo_cpu_local, cpu_send_halo);
        Real gpu_rz = 0.0, gpu_rr = 0.0;
        gpu_ctx.compute_initial_residual(
            cpu_send_halo.empty() ? nullptr : cpu_send_halo.data(),
            static_cast<Index>(cpu_send_halo.size()), gpu_rz, gpu_rr);

        gpu_ctx.download_solution(x_gpu);
        std::vector<Real> cpu_recv_halo(plan.cpu_halo_gpu_local.size(), 0.0);
        for (size_t i = 0; i < plan.cpu_halo_gpu_local.size(); ++i) {
            cpu_recv_halo[i] = x_gpu[static_cast<size_t>(plan.cpu_halo_gpu_local[i])];
        }
        sys.cpu.A_local.spmv(x_cpu, Ap_cpu);
        if (!cpu_recv_halo.empty()) {
            sys.cpu.A_halo.spmv_add(cpu_recv_halo, Ap_cpu, 1.0);
        }

        Real cpu_rz = 0.0, cpu_rr = 0.0;
#if POISSON_HAS_OPENMP
#pragma omp parallel for reduction(+:cpu_rz, cpu_rr) schedule(static)
#endif
        for (Index i = 0; i < n_cpu; ++i) {
            const size_t idx = static_cast<size_t>(i);
            r_cpu[idx] = sys.cpu.rhs[idx] - Ap_cpu[idx];
            z_cpu[idx] = sys.cpu.diag_inv[idx] * r_cpu[idx];
            p_cpu[idx] = z_cpu[idx];
            cpu_rz += r_cpu[idx] * z_cpu[idx];
            cpu_rr += r_cpu[idx] * r_cpu[idx];
        }

        Real rz_old = cpu_rz + gpu_rz;
        Real rr = cpu_rr + gpu_rr;
        const Real r0 = std::sqrt(rr);
        if (outer == 0) {
            stats.initial_residual = r0;
        }
        if (r0 <= 1e-30) {
            stats.converged = true;
            stats.final_residual = r0;
            stats.relative_residual = 0.0;
            stats.non_orthogonal_iterations = outer + 1;
            stats.solve_time_ms += elapsed_ms(t_sol0, std::chrono::steady_clock::now());
            break;
        }

        bool converged_inner = false;
        int iter = 0;
        for (; iter < config.max_iterations; ++iter) {
            // Phase 1: Overlap GPU interior SpMV + halo gather with CPU interior SpMV + halo gather
            gpu_ctx.begin_spmv_and_halo_gather(config.overlap_halo_communication);
            gather_cpu_halo(p_cpu, plan.gpu_halo_cpu_local, cpu_send_halo);

            const auto& A_cpu = sys.cpu.A_local;
#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (Index row = 0; row < plan.cpu_interior_count; ++row) {
                Real sum = 0.0;
                for (Index k = A_cpu.row_ptr[static_cast<size_t>(row)]; k < A_cpu.row_ptr[static_cast<size_t>(row + 1)]; ++k) {
                    sum += A_cpu.values[static_cast<size_t>(k)] * p_cpu[static_cast<size_t>(A_cpu.col_idx[static_cast<size_t>(k)])];
                }
                Ap_cpu[static_cast<size_t>(row)] = sum;
            }

            // Phase 2: Exchange halos & compute interface rows on both CPU and GPU
            gpu_ctx.wait_halo_gather();
            const Real* gpu_halo_ptr = gpu_ctx.outgoing_halo_host_ptr();
            const Index gpu_halo_cnt = gpu_ctx.outgoing_halo_count();
            if (gpu_halo_cnt > 0 && gpu_halo_ptr) {
                std::copy(gpu_halo_ptr, gpu_halo_ptr + gpu_halo_cnt, cpu_recv_halo.begin());
            }

            gpu_ctx.upload_incoming_halo_and_finish_spmv(
                cpu_send_halo.empty() ? nullptr : cpu_send_halo.data(),
                static_cast<Index>(cpu_send_halo.size()),
                config.overlap_halo_communication);

            const auto& H_cpu = sys.cpu.A_halo;
#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (Index row = plan.cpu_interior_count; row < n_cpu; ++row) {
                Real sum = 0.0;
                for (Index k = A_cpu.row_ptr[static_cast<size_t>(row)]; k < A_cpu.row_ptr[static_cast<size_t>(row + 1)]; ++k) {
                    sum += A_cpu.values[static_cast<size_t>(k)] * p_cpu[static_cast<size_t>(A_cpu.col_idx[static_cast<size_t>(k)])];
                }
                for (Index k = H_cpu.row_ptr[static_cast<size_t>(row)]; k < H_cpu.row_ptr[static_cast<size_t>(row + 1)]; ++k) {
                    sum += H_cpu.values[static_cast<size_t>(k)] * cpu_recv_halo[static_cast<size_t>(H_cpu.col_idx[static_cast<size_t>(k)])];
                }
                Ap_cpu[static_cast<size_t>(row)] = sum;
            }

            // Global inner product (p, Ap)
            Real cpu_pAp = 0.0;
#if POISSON_HAS_OPENMP
#pragma omp parallel for reduction(+:cpu_pAp) schedule(static)
#endif
            for (Index i = 0; i < n_cpu; ++i) {
                cpu_pAp += p_cpu[static_cast<size_t>(i)] * Ap_cpu[static_cast<size_t>(i)];
            }
            const Real pAp = cpu_pAp + gpu_ctx.dot_p_Ap();
            if (pAp <= 1e-30) {
                break;
            }
            const Real alpha = rz_old / pAp;

            // Update x, r, z and compute new norms
            Real upd_cpu_rz = 0.0, upd_cpu_rr = 0.0;
#if POISSON_HAS_OPENMP
#pragma omp parallel for reduction(+:upd_cpu_rz, upd_cpu_rr) schedule(static)
#endif
            for (Index i = 0; i < n_cpu; ++i) {
                const size_t idx = static_cast<size_t>(i);
                x_cpu[idx] += alpha * p_cpu[idx];
                r_cpu[idx] -= alpha * Ap_cpu[idx];
                z_cpu[idx] = sys.cpu.diag_inv[idx] * r_cpu[idx];
                upd_cpu_rz += r_cpu[idx] * z_cpu[idx];
                upd_cpu_rr += r_cpu[idx] * r_cpu[idx];
            }
            Real upd_gpu_rz = 0.0, upd_gpu_rr = 0.0;
            gpu_ctx.update_x_r_z_and_norms(alpha, upd_gpu_rz, upd_gpu_rr);

            const Real rz_new = upd_cpu_rz + upd_gpu_rz;
            rr = upd_cpu_rr + upd_gpu_rr;
            const Real rnorm = std::sqrt(rr);
            stats.residual_history.push_back(rnorm);

            if (rnorm <= config.tolerance * r0 || rnorm <= 1e-14) {
                ++iter;
                converged_inner = true;
                break;
            }

            const Real beta = rz_new / rz_old;
#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (Index i = 0; i < n_cpu; ++i) {
                const size_t idx = static_cast<size_t>(i);
                p_cpu[idx] = z_cpu[idx] + beta * p_cpu[idx];
            }
            gpu_ctx.update_search_direction(beta);
            rz_old = rz_new;
        }

        gpu_ctx.download_solution(x_gpu);
        for (Index i = 0; i < n_cpu; ++i) {
            phi_out[static_cast<size_t>(plan.cpu_local_to_global[static_cast<size_t>(i)])] = x_cpu[static_cast<size_t>(i)];
        }
        for (Index i = 0; i < n_gpu; ++i) {
            phi_out[static_cast<size_t>(plan.gpu_local_to_global[static_cast<size_t>(i)])] = x_gpu[static_cast<size_t>(i)];
        }

        stats.linear_iterations += iter;
        stats.non_orthogonal_iterations = outer + 1;
        stats.final_residual = std::sqrt(rr);
        stats.relative_residual = (stats.initial_residual > 0.0) ? (stats.final_residual / stats.initial_residual) : 0.0;
        stats.converged = converged_inner;
        stats.solve_time_ms += elapsed_ms(t_sol0, std::chrono::steady_clock::now());
    }
    return stats;
}

} // namespace poisson
