#pragma once

#include "poisson/types.hpp"
#include <functional>
#include <unordered_map>
#include <vector>

namespace poisson {

struct Face {
    std::vector<Index> vertex_indices;
    Index owner{-1};
    Index neighbor{-1}; // -1 for boundary faces
    Index boundary_tag{0};

    // Precomputed geometry
    Vec3 centroid{};
    Vec3 area_vector{}; // Points from owner to neighbor (or outward on boundary)
    Real area{0.0};
    Vec3 normal{};

    bool is_boundary() const { return neighbor < 0; }
};

struct Cell {
    std::vector<Index> face_indices;
    std::vector<Index> vertex_indices;
    Real diffusivity{1.0};
    Real source{0.0};

    // Precomputed geometry
    Vec3 centroid{};
    Real volume{0.0};
};

class UnstructuredMesh {
public:
    int dimension{2};
    std::vector<Vec3> vertices;
    std::vector<Face> faces;
    std::vector<Cell> cells;
    std::unordered_map<Index, BoundaryCondition> boundary_conditions;

    // Optional spatially varying boundary evaluator (if set, overrides constant value)
    using BoundaryEvaluator = std::function<BoundaryCondition(Index tag, const Vec3& face_centroid)>;
    BoundaryEvaluator boundary_evaluator;

    Index num_vertices() const { return static_cast<Index>(vertices.size()); }
    Index num_faces() const { return static_cast<Index>(faces.size()); }
    Index num_cells() const { return static_cast<Index>(cells.size()); }

    // Computes face centroids, outward area vectors, cell centroids, and cell volumes.
    // Ensures face area vectors point from owner to neighbor (or outward on boundaries).
    void compute_geometry();

    // Validates mesh topology and positive volumes.
    bool validate(std::string* error_message = nullptr) const;

    Real total_volume() const;
    Index interior_face_count() const;
    Index boundary_face_count() const;

    BoundaryCondition get_boundary_condition(Index tag, const Vec3& face_centroid) const;
};

} // namespace poisson
