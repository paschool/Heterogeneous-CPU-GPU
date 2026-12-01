#pragma once

#include "poisson/types.hpp"
#include <vector>

namespace poisson {

struct CsrMatrix {
    Index num_rows{0};
    Index num_cols{0};
    std::vector<Index> row_ptr;
    std::vector<Index> col_idx;
    std::vector<Real> values;

    Index nnz() const { return static_cast<Index>(values.size()); }
    bool empty() const { return num_rows == 0; }

    // y = A * x (OpenMP parallelized)
    void spmv(const std::vector<Real>& x, std::vector<Real>& y) const;

    // y += alpha * (A * x) (OpenMP parallelized)
    void spmv_add(const std::vector<Real>& x, std::vector<Real>& y, Real alpha = 1.0) const;

    // Extracts diagonal entries (only valid for square matrices or diagonal-aligned blocks)
    std::vector<Real> extract_diagonal() const;
};

} // namespace poisson
