#include "poisson/csr_matrix.hpp"
#include <algorithm>
#include <stdexcept>

#if POISSON_HAS_OPENMP
#include <omp.h>
#endif

namespace poisson {

void CsrMatrix::spmv(const std::vector<Real>& x, std::vector<Real>& y) const {
    if (static_cast<Index>(x.size()) != num_cols) {
        throw std::invalid_argument("CsrMatrix::spmv: input vector size mismatch");
    }
    y.assign(static_cast<size_t>(num_rows), 0.0);

#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index r = 0; r < num_rows; ++r) {
        Real sum = 0.0;
        const Index start = row_ptr[static_cast<size_t>(r)];
        const Index end = row_ptr[static_cast<size_t>(r + 1)];
        for (Index idx = start; idx < end; ++idx) {
            sum += values[static_cast<size_t>(idx)] * x[static_cast<size_t>(col_idx[static_cast<size_t>(idx)])];
        }
        y[static_cast<size_t>(r)] = sum;
    }
}

void CsrMatrix::spmv_add(const std::vector<Real>& x, std::vector<Real>& y, Real alpha) const {
    if (static_cast<Index>(x.size()) != num_cols || static_cast<Index>(y.size()) != num_rows) {
        throw std::invalid_argument("CsrMatrix::spmv_add: vector size mismatch");
    }

#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index r = 0; r < num_rows; ++r) {
        Real sum = 0.0;
        const Index start = row_ptr[static_cast<size_t>(r)];
        const Index end = row_ptr[static_cast<size_t>(r + 1)];
        for (Index idx = start; idx < end; ++idx) {
            sum += values[static_cast<size_t>(idx)] * x[static_cast<size_t>(col_idx[static_cast<size_t>(idx)])];
        }
        y[static_cast<size_t>(r)] += alpha * sum;
    }
}

std::vector<Real> CsrMatrix::extract_diagonal() const {
    std::vector<Real> diag(static_cast<size_t>(num_rows), 1.0);
#if POISSON_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (Index r = 0; r < num_rows; ++r) {
        const Index start = row_ptr[static_cast<size_t>(r)];
        const Index end = row_ptr[static_cast<size_t>(r + 1)];
        for (Index idx = start; idx < end; ++idx) {
            if (col_idx[static_cast<size_t>(idx)] == r) {
                diag[static_cast<size_t>(r)] = values[static_cast<size_t>(idx)];
                break;
            }
        }
    }
    return diag;
}

} // namespace poisson
