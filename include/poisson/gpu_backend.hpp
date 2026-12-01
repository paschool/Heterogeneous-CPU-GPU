#pragma once

#include "poisson/csr_matrix.hpp"
#include "poisson/fvm_discretizer.hpp"
#include "poisson/types.hpp"
#include <memory>
#include <string>
#include <vector>

namespace poisson {

// Encapsulates GPU-resident subdomain matrices, CG vectors, pinned halo staging
// buffers, and dual CUDA streams (compute + halo communication).
// Compiled with CUDA device kernels when POISSON_HAS_CUDA=1, or with an OpenMP
// CPU-emulation backend when POISSON_HAS_CUDA=0.
class GpuSubdomainContext {
public:
    GpuSubdomainContext();
    ~GpuSubdomainContext();

    GpuSubdomainContext(const GpuSubdomainContext&) = delete;
    GpuSubdomainContext& operator=(const GpuSubdomainContext&) = delete;
    GpuSubdomainContext(GpuSubdomainContext&&) noexcept;
    GpuSubdomainContext& operator=(GpuSubdomainContext&&) noexcept;

    std::string backend_name() const;
    bool is_cuda_enabled() const;

    // Allocates device & pinned staging memory and uploads GPU subdomain system + initial guess.
    void initialize(
        const SubdomainSystem& gpu_sys,
        const std::vector<Index>& gpu_send_to_cpu_indices,
        Index interior_count,
        const std::vector<Real>& initial_x);

    // Asynchronous CG step phase 1: gather outgoing GPU boundary p values to pinned host buffer
    // on comm stream while computing interior SpMV on compute stream.
    void begin_spmv_and_halo_gather(bool overlap_comm);
    void wait_halo_gather();
    const Real* outgoing_halo_host_ptr() const;
    Index outgoing_halo_count() const;

    // Asynchronous CG step phase 2: upload incoming CPU->GPU halo p values and complete
    // interface rows + halo coupling SpMV (Ap_gpu = A_local * p_gpu + A_halo * p_halo_from_cpu).
    void upload_incoming_halo_and_finish_spmv(const Real* incoming_cpu_halo, Index count, bool overlap_comm);

    // Computes partial GPU dot products: (p_gpu, Ap_gpu) and (r_gpu, z_gpu).
    Real dot_p_Ap();

    // Updates x_gpu += alpha * p_gpu; r_gpu -= alpha * Ap_gpu; z_gpu = D_inv * r_gpu;
    // Returns local (r_gpu, z_gpu) and (r_gpu, r_gpu).
    void update_x_r_z_and_norms(Real alpha, Real& out_rz, Real& out_rr);

    // Updates p_gpu = z_gpu + beta * p_gpu.
    void update_search_direction(Real beta);

    // Computes initial r_gpu = b_gpu - (A_local * x_gpu + A_halo * x_halo), z_gpu = D_inv * r_gpu,
    // p_gpu = z_gpu, and returns (r_gpu, z_gpu) and (r_gpu, r_gpu).
    void compute_initial_residual(
        const Real* incoming_cpu_halo_x,
        Index count,
        Real& out_rz,
        Real& out_rr);

    // Downloads final GPU solution vector x_gpu to host.
    void download_solution(std::vector<Real>& out_x) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace poisson
