#include "poisson/cuda_kernels.cuh"
#include "poisson/gpu_backend.hpp"
#include <algorithm>
#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::ostringstream oss__;                                        \
            oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": " \
                  << cudaGetErrorString(err__);                              \
            throw std::runtime_error(oss__.str());                           \
        }                                                                    \
    } while (0)

namespace poisson::cuda_kernels {

namespace {
constexpr int kBlockSize = 256;

__inline__ __device__ Real warp_reduce_sum(Real val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__inline__ __device__ Real block_reduce_sum(Real val) {
    __shared__ Real shared[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}
} // namespace

__global__ void csr_spmv_range_kernel(
    Index row_begin, Index row_end,
    const Index* __restrict__ row_ptr, const Index* __restrict__ col_idx,
    const Real* __restrict__ values, const Real* __restrict__ x, Real* __restrict__ y) {
    const Index row = row_begin + static_cast<Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= row_end) return;
    Real sum = 0.0;
    const Index start = row_ptr[row];
    const Index end = row_ptr[row + 1];
    for (Index k = start; k < end; ++k) {
        sum += values[k] * x[col_idx[k]];
    }
    y[row] = sum;
}

__global__ void csr_spmv_add_range_kernel(
    Index row_begin, Index row_end, Real alpha,
    const Index* __restrict__ row_ptr, const Index* __restrict__ col_idx,
    const Real* __restrict__ values, const Real* __restrict__ x, Real* __restrict__ y) {
    const Index row = row_begin + static_cast<Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= row_end) return;
    Real sum = 0.0;
    const Index start = row_ptr[row];
    const Index end = row_ptr[row + 1];
    for (Index k = start; k < end; ++k) {
        sum += values[k] * x[col_idx[k]];
    }
    y[row] += alpha * sum;
}

__global__ void gather_halo_kernel(
    Index count, const Index* __restrict__ gather_indices,
    const Real* __restrict__ src, Real* __restrict__ dst) {
    const Index i = static_cast<Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) {
        dst[i] = src[gather_indices[i]];
    }
}

__global__ void pcg_update_xrz_reduce_kernel(
    Index n, Real alpha, const Real* __restrict__ p, const Real* __restrict__ Ap,
    const Real* __restrict__ diag_inv, Real* __restrict__ x, Real* __restrict__ r,
    Real* __restrict__ z, Real* __restrict__ block_rz, Real* __restrict__ block_rr) {
    const Index i = static_cast<Index>(blockIdx.x * blockDim.x + threadIdx.x);
    Real local_rz = 0.0, local_rr = 0.0;
    if (i < n) {
        const Real x_new = x[i] + alpha * p[i];
        const Real r_new = r[i] - alpha * Ap[i];
        const Real z_new = diag_inv[i] * r_new;
        x[i] = x_new;
        r[i] = r_new;
        z[i] = z_new;
        local_rz = r_new * z_new;
        local_rr = r_new * r_new;
    }
    const Real sum_rz = block_reduce_sum(local_rz);
    const Real sum_rr = block_reduce_sum(local_rr);
    if (threadIdx.x == 0) {
        block_rz[blockIdx.x] = sum_rz;
        block_rr[blockIdx.x] = sum_rr;
    }
}

__global__ void dot_product_reduce_kernel(
    Index n, const Real* __restrict__ a, const Real* __restrict__ b, Real* __restrict__ block_sums) {
    const Index i = static_cast<Index>(blockIdx.x * blockDim.x + threadIdx.x);
    const Real val = (i < n) ? (a[i] * b[i]) : 0.0;
    const Real sum = block_reduce_sum(val);
    if (threadIdx.x == 0) block_sums[blockIdx.x] = sum;
}

__global__ void update_p_kernel(
    Index n, Real beta, const Real* __restrict__ z, Real* __restrict__ p) {
    const Index i = static_cast<Index>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) p[i] = z[i] + beta * p[i];
}

__global__ void init_residual_reduce_kernel(
    Index n, const Real* __restrict__ b, const Real* __restrict__ Ap,
    const Real* __restrict__ diag_inv, Real* __restrict__ r, Real* __restrict__ z,
    Real* __restrict__ p, Real* __restrict__ block_rz, Real* __restrict__ block_rr) {
    const Index i = static_cast<Index>(blockIdx.x * blockDim.x + threadIdx.x);
    Real local_rz = 0.0, local_rr = 0.0;
    if (i < n) {
        const Real r_val = b[i] - Ap[i];
        const Real z_val = diag_inv[i] * r_val;
        r[i] = r_val; z[i] = z_val; p[i] = z_val;
        local_rz = r_val * z_val;
        local_rr = r_val * r_val;
    }
    const Real sum_rz = block_reduce_sum(local_rz);
    const Real sum_rr = block_reduce_sum(local_rr);
    if (threadIdx.x == 0) {
        block_rz[blockIdx.x] = sum_rz;
        block_rr[blockIdx.x] = sum_rr;
    }
}

} // namespace poisson::cuda_kernels

namespace poisson {

struct DeviceCsr {
    Index rows{0};
    Index cols{0};
    Index nnz{0};
    Index* d_row_ptr{nullptr};
    Index* d_col_idx{nullptr};
    Real* d_values{nullptr};

    void upload(const CsrMatrix& m) {
        free();
        rows = m.num_rows;
        cols = m.num_cols;
        nnz = m.nnz();
        if (rows > 0) {
            CUDA_CHECK(cudaMalloc(&d_row_ptr, sizeof(Index) * static_cast<size_t>(rows + 1)));
            CUDA_CHECK(cudaMemcpy(d_row_ptr, m.row_ptr.data(), sizeof(Index) * static_cast<size_t>(rows + 1), cudaMemcpyHostToDevice));
        }
        if (nnz > 0) {
            CUDA_CHECK(cudaMalloc(&d_col_idx, sizeof(Index) * static_cast<size_t>(nnz)));
            CUDA_CHECK(cudaMalloc(&d_values, sizeof(Real) * static_cast<size_t>(nnz)));
            CUDA_CHECK(cudaMemcpy(d_col_idx, m.col_idx.data(), sizeof(Index) * static_cast<size_t>(nnz), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_values, m.values.data(), sizeof(Real) * static_cast<size_t>(nnz), cudaMemcpyHostToDevice));
        }
    }

    void free() {
        if (d_row_ptr) cudaFree(d_row_ptr);
        if (d_col_idx) cudaFree(d_col_idx);
        if (d_values) cudaFree(d_values);
        d_row_ptr = nullptr; d_col_idx = nullptr; d_values = nullptr;
        rows = cols = nnz = 0;
    }
};

struct GpuSubdomainContext::Impl {
    Index n{0};
    Index interior_count{0};
    Index send_count{0};
    Index recv_count{0};
    Index max_blocks{0};

    DeviceCsr A_local;
    DeviceCsr A_halo;
    Real *d_rhs{nullptr}, *d_diag_inv{nullptr};
    Real *d_x{nullptr}, *d_r{nullptr}, *d_z{nullptr}, *d_p{nullptr}, *d_Ap{nullptr};
    Index* d_send_indices{nullptr};
    Real *d_send_halo{nullptr}, *d_recv_halo{nullptr};
    Real *d_block_a{nullptr}, *d_block_b{nullptr};

    Real *h_send_pinned{nullptr}, *h_recv_pinned{nullptr};
    Real *h_red_a{nullptr}, *h_red_b{nullptr};

    cudaStream_t stream_compute{nullptr};
    cudaStream_t stream_comm{nullptr};
    cudaEvent_t ev_p_ready{nullptr};
    cudaEvent_t ev_halo_recv{nullptr};
    cudaEvent_t ev_interior_done{nullptr};

    void release() {
        A_local.free();
        A_halo.free();
        auto dfree = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
        auto hfree = [](auto*& ptr) { if (ptr) { cudaFreeHost(ptr); ptr = nullptr; } };
        dfree(d_rhs); dfree(d_diag_inv); dfree(d_x); dfree(d_r);
        dfree(d_z); dfree(d_p); dfree(d_Ap); dfree(d_send_indices);
        dfree(d_send_halo); dfree(d_recv_halo); dfree(d_block_a); dfree(d_block_b);
        hfree(h_send_pinned); hfree(h_recv_pinned); hfree(h_red_a); hfree(h_red_b);
        if (stream_compute) { cudaStreamDestroy(stream_compute); stream_compute = nullptr; }
        if (stream_comm) { cudaStreamDestroy(stream_comm); stream_comm = nullptr; }
        if (ev_p_ready) { cudaEventDestroy(ev_p_ready); ev_p_ready = nullptr; }
        if (ev_halo_recv) { cudaEventDestroy(ev_halo_recv); ev_halo_recv = nullptr; }
        if (ev_interior_done) { cudaEventDestroy(ev_interior_done); ev_interior_done = nullptr; }
    }

    ~Impl() { release(); }
};

GpuSubdomainContext::GpuSubdomainContext() : impl_(std::make_unique<Impl>()) {}
GpuSubdomainContext::~GpuSubdomainContext() = default;
GpuSubdomainContext::GpuSubdomainContext(GpuSubdomainContext&&) noexcept = default;
GpuSubdomainContext& GpuSubdomainContext::operator=(GpuSubdomainContext&&) noexcept = default;

std::string GpuSubdomainContext::backend_name() const {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        return std::string("CUDA (") + prop.name + ")";
    }
    return "CUDA";
}

bool GpuSubdomainContext::is_cuda_enabled() const { return true; }

void GpuSubdomainContext::initialize(
    const SubdomainSystem& gpu_sys,
    const std::vector<Index>& gpu_send_to_cpu_indices,
    Index interior_count,
    const std::vector<Real>& initial_x) {
    impl_->release();
    impl_->n = gpu_sys.A_local.num_rows;
    impl_->interior_count = interior_count;
    impl_->send_count = static_cast<Index>(gpu_send_to_cpu_indices.size());
    impl_->recv_count = gpu_sys.A_halo.num_cols;
    if (impl_->n == 0) return;

    CUDA_CHECK(cudaStreamCreateWithFlags(&impl_->stream_compute, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&impl_->stream_comm, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&impl_->ev_p_ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&impl_->ev_halo_recv, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&impl_->ev_interior_done, cudaEventDisableTiming));

    impl_->A_local.upload(gpu_sys.A_local);
    impl_->A_halo.upload(gpu_sys.A_halo);

    const size_t nbytes = sizeof(Real) * static_cast<size_t>(impl_->n);
    CUDA_CHECK(cudaMalloc(&impl_->d_rhs, nbytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_diag_inv, nbytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_x, nbytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_r, nbytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_z, nbytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_p, nbytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_Ap, nbytes));

    CUDA_CHECK(cudaMemcpy(impl_->d_rhs, gpu_sys.rhs.data(), nbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(impl_->d_diag_inv, gpu_sys.diag_inv.data(), nbytes, cudaMemcpyHostToDevice));
    if (static_cast<Index>(initial_x.size()) == impl_->n) {
        CUDA_CHECK(cudaMemcpy(impl_->d_x, initial_x.data(), nbytes, cudaMemcpyHostToDevice));
    } else {
        CUDA_CHECK(cudaMemset(impl_->d_x, 0, nbytes));
    }

    impl_->max_blocks = std::max<Index>(1, (impl_->n + 255) / 256);
    const size_t rbytes = sizeof(Real) * static_cast<size_t>(impl_->max_blocks);
    CUDA_CHECK(cudaMalloc(&impl_->d_block_a, rbytes));
    CUDA_CHECK(cudaMalloc(&impl_->d_block_b, rbytes));
    CUDA_CHECK(cudaMallocHost(&impl_->h_red_a, rbytes));
    CUDA_CHECK(cudaMallocHost(&impl_->h_red_b, rbytes));

    if (impl_->send_count > 0) {
        const size_t sb_idx = sizeof(Index) * static_cast<size_t>(impl_->send_count);
        const size_t sb_val = sizeof(Real) * static_cast<size_t>(impl_->send_count);
        CUDA_CHECK(cudaMalloc(&impl_->d_send_indices, sb_idx));
        CUDA_CHECK(cudaMalloc(&impl_->d_send_halo, sb_val));
        CUDA_CHECK(cudaMallocHost(&impl_->h_send_pinned, sb_val));
        CUDA_CHECK(cudaMemcpy(impl_->d_send_indices, gpu_send_to_cpu_indices.data(), sb_idx, cudaMemcpyHostToDevice));
    }
    if (impl_->recv_count > 0) {
        const size_t rb_val = sizeof(Real) * static_cast<size_t>(impl_->recv_count);
        CUDA_CHECK(cudaMalloc(&impl_->d_recv_halo, rb_val));
        CUDA_CHECK(cudaMallocHost(&impl_->h_recv_pinned, rb_val));
    }
}

void GpuSubdomainContext::begin_spmv_and_halo_gather(bool overlap_comm) {
    if (impl_->n == 0) return;
    if (impl_->send_count > 0) {
        CUDA_CHECK(cudaEventRecord(impl_->ev_p_ready, impl_->stream_compute));
        if (overlap_comm) {
            CUDA_CHECK(cudaStreamWaitEvent(impl_->stream_comm, impl_->ev_p_ready, 0));
        }
        cudaStream_t comm_s = overlap_comm ? impl_->stream_comm : impl_->stream_compute;
        const int blocks = (impl_->send_count + 255) / 256;
        cuda_kernels::gather_halo_kernel<<<blocks, 256, 0, comm_s>>>(
            impl_->send_count, impl_->d_send_indices, impl_->d_p, impl_->d_send_halo);
        CUDA_CHECK(cudaMemcpyAsync(
            impl_->h_send_pinned, impl_->d_send_halo,
            sizeof(Real) * static_cast<size_t>(impl_->send_count),
            cudaMemcpyDeviceToHost, comm_s));
    }
    if (impl_->interior_count > 0) {
        const int blocks = (impl_->interior_count + 255) / 256;
        cuda_kernels::csr_spmv_range_kernel<<<blocks, 256, 0, impl_->stream_compute>>>(
            0, impl_->interior_count, impl_->A_local.d_row_ptr, impl_->A_local.d_col_idx,
            impl_->A_local.d_values, impl_->d_p, impl_->d_Ap);
    }
}

void GpuSubdomainContext::wait_halo_gather() {
    if (impl_->n == 0 || impl_->send_count == 0) return;
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream_comm));
}

const Real* GpuSubdomainContext::outgoing_halo_host_ptr() const {
    return impl_->h_send_pinned;
}

Index GpuSubdomainContext::outgoing_halo_count() const {
    return impl_->send_count;
}

void GpuSubdomainContext::upload_incoming_halo_and_finish_spmv(
    const Real* incoming_cpu_halo, Index count, bool overlap_comm) {
    if (impl_->n == 0) return;
    if (count > 0 && incoming_cpu_halo) {
        std::copy(incoming_cpu_halo, incoming_cpu_halo + count, impl_->h_recv_pinned);
        cudaStream_t comm_s = overlap_comm ? impl_->stream_comm : impl_->stream_compute;
        CUDA_CHECK(cudaMemcpyAsync(
            impl_->d_recv_halo, impl_->h_recv_pinned,
            sizeof(Real) * static_cast<size_t>(count), cudaMemcpyHostToDevice, comm_s));
        if (overlap_comm) {
            CUDA_CHECK(cudaEventRecord(impl_->ev_halo_recv, impl_->stream_comm));
            CUDA_CHECK(cudaStreamWaitEvent(impl_->stream_compute, impl_->ev_halo_recv, 0));
        }
    }
    const Index iface_count = impl_->n - impl_->interior_count;
    if (iface_count > 0) {
        const int blocks = (iface_count + 255) / 256;
        cuda_kernels::csr_spmv_range_kernel<<<blocks, 256, 0, impl_->stream_compute>>>(
            impl_->interior_count, impl_->n, impl_->A_local.d_row_ptr, impl_->A_local.d_col_idx,
            impl_->A_local.d_values, impl_->d_p, impl_->d_Ap);
        if (count > 0) {
            cuda_kernels::csr_spmv_add_range_kernel<<<blocks, 256, 0, impl_->stream_compute>>>(
                impl_->interior_count, impl_->n, 1.0, impl_->A_halo.d_row_ptr, impl_->A_halo.d_col_idx,
                impl_->A_halo.d_values, impl_->d_recv_halo, impl_->d_Ap);
        }
    }
}

Real GpuSubdomainContext::dot_p_Ap() {
    if (impl_->n == 0) return 0.0;
    const int blocks = (impl_->n + 255) / 256;
    cuda_kernels::dot_product_reduce_kernel<<<blocks, 256, 0, impl_->stream_compute>>>(
        impl_->n, impl_->d_p, impl_->d_Ap, impl_->d_block_a);
    CUDA_CHECK(cudaMemcpyAsync(impl_->h_red_a, impl_->d_block_a, sizeof(Real) * static_cast<size_t>(blocks),
                               cudaMemcpyDeviceToHost, impl_->stream_compute));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream_compute));
    Real sum = 0.0;
    for (int i = 0; i < blocks; ++i) sum += impl_->h_red_a[i];
    return sum;
}

void GpuSubdomainContext::update_x_r_z_and_norms(Real alpha, Real& out_rz, Real& out_rr) {
    if (impl_->n == 0) { out_rz = 0.0; out_rr = 0.0; return; }
    const int blocks = (impl_->n + 255) / 256;
    cuda_kernels::pcg_update_xrz_reduce_kernel<<<blocks, 256, 0, impl_->stream_compute>>>(
        impl_->n, alpha, impl_->d_p, impl_->d_Ap, impl_->d_diag_inv,
        impl_->d_x, impl_->d_r, impl_->d_z, impl_->d_block_a, impl_->d_block_b);
    CUDA_CHECK(cudaMemcpyAsync(impl_->h_red_a, impl_->d_block_a, sizeof(Real) * static_cast<size_t>(blocks),
                               cudaMemcpyDeviceToHost, impl_->stream_compute));
    CUDA_CHECK(cudaMemcpyAsync(impl_->h_red_b, impl_->d_block_b, sizeof(Real) * static_cast<size_t>(blocks),
                               cudaMemcpyDeviceToHost, impl_->stream_compute));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream_compute));
    Real rz = 0.0, rr = 0.0;
    for (int i = 0; i < blocks; ++i) { rz += impl_->h_red_a[i]; rr += impl_->h_red_b[i]; }
    out_rz = rz;
    out_rr = rr;
}

void GpuSubdomainContext::update_search_direction(Real beta) {
    if (impl_->n == 0) return;
    const int blocks = (impl_->n + 255) / 256;
    cuda_kernels::update_p_kernel<<<blocks, 256, 0, impl_->stream_compute>>>(
        impl_->n, beta, impl_->d_z, impl_->d_p);
}

void GpuSubdomainContext::compute_initial_residual(
    const Real* incoming_cpu_halo_x, Index count, Real& out_rz, Real& out_rr) {
    if (impl_->n == 0) { out_rz = 0.0; out_rr = 0.0; return; }
    const int blocks = (impl_->n + 255) / 256;
    cuda_kernels::csr_spmv_range_kernel<<<blocks, 256, 0, impl_->stream_compute>>>(
        0, impl_->n, impl_->A_local.d_row_ptr, impl_->A_local.d_col_idx,
        impl_->A_local.d_values, impl_->d_x, impl_->d_Ap);
    if (count > 0 && incoming_cpu_halo_x) {
        std::copy(incoming_cpu_halo_x, incoming_cpu_halo_x + count, impl_->h_recv_pinned);
        CUDA_CHECK(cudaMemcpyAsync(impl_->d_recv_halo, impl_->h_recv_pinned,
                                   sizeof(Real) * static_cast<size_t>(count),
                                   cudaMemcpyHostToDevice, impl_->stream_compute));
        cuda_kernels::csr_spmv_add_range_kernel<<<blocks, 256, 0, impl_->stream_compute>>>(
            0, impl_->n, 1.0, impl_->A_halo.d_row_ptr, impl_->A_halo.d_col_idx,
            impl_->A_halo.d_values, impl_->d_recv_halo, impl_->d_Ap);
    }
    cuda_kernels::init_residual_reduce_kernel<<<blocks, 256, 0, impl_->stream_compute>>>(
        impl_->n, impl_->d_rhs, impl_->d_Ap, impl_->d_diag_inv,
        impl_->d_r, impl_->d_z, impl_->d_p, impl_->d_block_a, impl_->d_block_b);
    CUDA_CHECK(cudaMemcpyAsync(impl_->h_red_a, impl_->d_block_a, sizeof(Real) * static_cast<size_t>(blocks),
                               cudaMemcpyDeviceToHost, impl_->stream_compute));
    CUDA_CHECK(cudaMemcpyAsync(impl_->h_red_b, impl_->d_block_b, sizeof(Real) * static_cast<size_t>(blocks),
                               cudaMemcpyDeviceToHost, impl_->stream_compute));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream_compute));
    Real rz = 0.0, rr = 0.0;
    for (int i = 0; i < blocks; ++i) { rz += impl_->h_red_a[i]; rr += impl_->h_red_b[i]; }
    out_rz = rz;
    out_rr = rr;
}

void GpuSubdomainContext::download_solution(std::vector<Real>& out_x) const {
    out_x.resize(static_cast<size_t>(impl_->n));
    if (impl_->n == 0) return;
    CUDA_CHECK(cudaMemcpyAsync(out_x.data(), impl_->d_x, sizeof(Real) * static_cast<size_t>(impl_->n),
                               cudaMemcpyDeviceToHost, impl_->stream_compute));
    CUDA_CHECK(cudaStreamSynchronize(impl_->stream_compute));
}

} // namespace poisson
