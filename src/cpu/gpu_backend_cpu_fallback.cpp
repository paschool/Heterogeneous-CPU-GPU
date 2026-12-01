#include "poisson/gpu_backend.hpp"
#include <algorithm>

#if POISSON_HAS_OPENMP
#include <omp.h>
#endif

namespace poisson {

struct GpuSubdomainContext::Impl {
    SubdomainSystem sys;
    std::vector<Index> send_indices;
    Index interior_count{0};

    std::vector<Real> x;
    std::vector<Real> r;
    std::vector<Real> z;
    std::vector<Real> p;
    std::vector<Real> Ap;
    std::vector<Real> outgoing_halo;
    std::vector<Real> incoming_halo;
};

GpuSubdomainContext::GpuSubdomainContext() : impl_(std::make_unique<Impl>()) {}
GpuSubdomainContext::~GpuSubdomainContext() = default;
GpuSubdomainContext::GpuSubdomainContext(GpuSubdomainContext&&) noexcept = default;
GpuSubdomainContext& GpuSubdomainContext::operator=(GpuSubdomainContext&&) noexcept = default;

std::string GpuSubdomainContext::backend_name() const {
    return "CPU/OpenMP Fallback (GPU Subdomain Emulation)";
}

bool GpuSubdomainContext::is_cuda_enabled() const {
    return false;
}

void GpuSubdomainContext::initialize(
    const SubdomainSystem& gpu_sys,
    const std::vector<Index>& gpu_send_to_cpu_indices,
    Index interior_count,
    const std::vector<Real>& initial_x) {
    impl_->sys = gpu_sys;
    impl_->send_indices = gpu_send_to_cpu_indices;
    impl_->interior_count = interior_count;
    const size_t n = static_cast<size_t>(gpu_sys.A_local.num_rows);
    impl_->x = (initial_x.size() == n) ? initial_x : std::vector<Real>(n, 0.0);
    impl_->r.assign(n, 0.0);
    impl_->z.assign(n, 0.0);
    impl_->p.assign(n, 0.0);
    impl_->Ap.assign(n, 0.0);
    impl_->outgoing_halo.assign(gpu_send_to_cpu_indices.size(), 0.0);
    impl_->incoming_halo.assign(static_cast<size_t>(gpu_sys.A_halo.num_cols), 0.0);
}

void GpuSubdomainContext::begin_spmv_and_halo_gather(bool /*overlap_comm*/) {
    const Index n_send = static_cast<Index>(impl_->send_indices.size());
#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static) if(n_send > 1024)
#endif
    for (Index i = 0; i < n_send; ++i) {
        impl_->outgoing_halo[static_cast<size_t>(i)] =
            impl_->p[static_cast<size_t>(impl_->send_indices[static_cast<size_t>(i)])];
    }

    const auto& A = impl_->sys.A_local;
#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index row = 0; row < impl_->interior_count; ++row) {
        Real sum = 0.0;
        for (Index k = A.row_ptr[static_cast<size_t>(row)]; k < A.row_ptr[static_cast<size_t>(row + 1)]; ++k) {
            sum += A.values[static_cast<size_t>(k)] * impl_->p[static_cast<size_t>(A.col_idx[static_cast<size_t>(k)])];
        }
        impl_->Ap[static_cast<size_t>(row)] = sum;
    }
}

void GpuSubdomainContext::wait_halo_gather() {}

const Real* GpuSubdomainContext::outgoing_halo_host_ptr() const {
    return impl_->outgoing_halo.empty() ? nullptr : impl_->outgoing_halo.data();
}

Index GpuSubdomainContext::outgoing_halo_count() const {
    return static_cast<Index>(impl_->outgoing_halo.size());
}

void GpuSubdomainContext::upload_incoming_halo_and_finish_spmv(
    const Real* incoming_cpu_halo, Index count, bool /*overlap_comm*/) {
    if (count > 0 && incoming_cpu_halo) {
        std::copy(incoming_cpu_halo, incoming_cpu_halo + count, impl_->incoming_halo.begin());
    }

    const auto& A = impl_->sys.A_local;
    const auto& H = impl_->sys.A_halo;
    const Index n_rows = A.num_rows;
#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index row = impl_->interior_count; row < n_rows; ++row) {
        Real sum = 0.0;
        for (Index k = A.row_ptr[static_cast<size_t>(row)]; k < A.row_ptr[static_cast<size_t>(row + 1)]; ++k) {
            sum += A.values[static_cast<size_t>(k)] * impl_->p[static_cast<size_t>(A.col_idx[static_cast<size_t>(k)])];
        }
        for (Index k = H.row_ptr[static_cast<size_t>(row)]; k < H.row_ptr[static_cast<size_t>(row + 1)]; ++k) {
            sum += H.values[static_cast<size_t>(k)] * impl_->incoming_halo[static_cast<size_t>(H.col_idx[static_cast<size_t>(k)])];
        }
        impl_->Ap[static_cast<size_t>(row)] = sum;
    }
}

Real GpuSubdomainContext::dot_p_Ap() {
    const Index n = impl_->sys.A_local.num_rows;
    Real sum = 0.0;
#if POISSON_HAS_OPENMP
#pragma omp parallel for reduction(+:sum) schedule(static)
#endif
    for (Index i = 0; i < n; ++i) {
        sum += impl_->p[static_cast<size_t>(i)] * impl_->Ap[static_cast<size_t>(i)];
    }
    return sum;
}

void GpuSubdomainContext::update_x_r_z_and_norms(Real alpha, Real& out_rz, Real& out_rr) {
    const Index n = impl_->sys.A_local.num_rows;
    Real rz = 0.0;
    Real rr = 0.0;
#if POISSON_HAS_OPENMP
#pragma omp parallel for reduction(+:rz, rr) schedule(static)
#endif
    for (Index i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        impl_->x[idx] += alpha * impl_->p[idx];
        impl_->r[idx] -= alpha * impl_->Ap[idx];
        impl_->z[idx] = impl_->sys.diag_inv[idx] * impl_->r[idx];
        rz += impl_->r[idx] * impl_->z[idx];
        rr += impl_->r[idx] * impl_->r[idx];
    }
    out_rz = rz;
    out_rr = rr;
}

void GpuSubdomainContext::update_search_direction(Real beta) {
    const Index n = impl_->sys.A_local.num_rows;
#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        impl_->p[idx] = impl_->z[idx] + beta * impl_->p[idx];
    }
}

void GpuSubdomainContext::compute_initial_residual(
    const Real* incoming_cpu_halo_x, Index count, Real& out_rz, Real& out_rr) {
    if (count > 0 && incoming_cpu_halo_x) {
        std::copy(incoming_cpu_halo_x, incoming_cpu_halo_x + count, impl_->incoming_halo.begin());
    }
    impl_->sys.A_local.spmv(impl_->x, impl_->Ap);
    if (count > 0) {
        impl_->sys.A_halo.spmv_add(impl_->incoming_halo, impl_->Ap, 1.0);
    }

    const Index n = impl_->sys.A_local.num_rows;
    Real rz = 0.0;
    Real rr = 0.0;
#if POISSON_HAS_OPENMP
#pragma omp parallel for reduction(+:rz, rr) schedule(static)
#endif
    for (Index i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const Real r_val = impl_->sys.rhs[idx] - impl_->Ap[idx];
        const Real z_val = impl_->sys.diag_inv[idx] * r_val;
        impl_->r[idx] = r_val;
        impl_->z[idx] = z_val;
        impl_->p[idx] = z_val;
        rz += r_val * z_val;
        rr += r_val * r_val;
    }
    out_rz = rz;
    out_rr = rr;
}

void GpuSubdomainContext::download_solution(std::vector<Real>& out_x) const {
    out_x = impl_->x;
}

} // namespace poisson
