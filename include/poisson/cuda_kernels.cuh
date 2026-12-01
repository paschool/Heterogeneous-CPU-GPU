#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace poisson::cuda_kernels {

using Real = double;
using Index = int32_t;

// Scalar CSR SpMV over row range [row_begin, row_end): y[r] = sum_j A[r,j] * x[j]
__global__ void csr_spmv_range_kernel(
    Index row_begin,
    Index row_end,
    const Index* __restrict__ row_ptr,
    const Index* __restrict__ col_idx,
    const Real* __restrict__ values,
    const Real* __restrict__ x,
    Real* __restrict__ y);

// Accumulating CSR SpMV: y[r] += alpha * (sum_j A[r,j] * x[j]) over [row_begin, row_end)
__global__ void csr_spmv_add_range_kernel(
    Index row_begin,
    Index row_end,
    Real alpha,
    const Index* __restrict__ row_ptr,
    const Index* __restrict__ col_idx,
    const Real* __restrict__ values,
    const Real* __restrict__ x,
    Real* __restrict__ y);

// Gathers GPU boundary cells required by CPU subdomain into contiguous send buffer.
__global__ void gather_halo_kernel(
    Index count,
    const Index* __restrict__ gather_indices,
    const Real* __restrict__ src,
    Real* __restrict__ dst);

// Fused PCG update: x += alpha * p; r -= alpha * Ap; z = diag_inv * r;
// and block-level partial reductions for (r, z) and (r, r).
__global__ void pcg_update_xrz_reduce_kernel(
    Index n,
    Real alpha,
    const Real* __restrict__ p,
    const Real* __restrict__ Ap,
    const Real* __restrict__ diag_inv,
    Real* __restrict__ x,
    Real* __restrict__ r,
    Real* __restrict__ z,
    Real* __restrict__ block_rz,
    Real* __restrict__ block_rr);

// Dot product kernel with warp-shuffle + shared memory block reduction.
__global__ void dot_product_reduce_kernel(
    Index n,
    const Real* __restrict__ a,
    const Real* __restrict__ b,
    Real* __restrict__ block_sums);

// Search direction update: p = z + beta * p
__global__ void update_p_kernel(
    Index n,
    Real beta,
    const Real* __restrict__ z,
    Real* __restrict__ p);

// Residual initialization: r = b - Ap; z = diag_inv * r; p = z; plus block reductions.
__global__ void init_residual_reduce_kernel(
    Index n,
    const Real* __restrict__ b,
    const Real* __restrict__ Ap,
    const Real* __restrict__ diag_inv,
    Real* __restrict__ r,
    Real* __restrict__ z,
    Real* __restrict__ p,
    Real* __restrict__ block_rz,
    Real* __restrict__ block_rr);

} // namespace poisson::cuda_kernels
