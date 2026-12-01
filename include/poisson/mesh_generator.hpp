#pragma once

#include "poisson/mesh.hpp"
#include <string>
#include <vector>

namespace poisson {

class MeshGenerator {
public:
    // Generates an unstructured 2D triangular mesh on [0, lx] x [0, ly]
    // by splitting structured quads into triangles and optionally perturbing
    // interior vertices to create non-orthogonal, skewed unstructured faces.
    static UnstructuredMesh make_unstructured_2d(
        Index nx,
        Index ny,
        Real lx = 1.0,
        Real ly = 1.0,
        Real skewness = 0.25,
        uint32_t seed = 42);

    // Generates an unstructured 3D tetrahedral mesh on [0, lx] x [0, ly] x [0, lz]
    // by decomposing each hexahedron into 5 or 6 tetrahedra with optional
    // interior vertex perturbation.
    static UnstructuredMesh make_unstructured_3d(
        Index nx,
        Index ny,
        Index nz,
        Real lx = 1.0,
        Real ly = 1.0,
        Real lz = 1.0,
        Real skewness = 0.20,
        uint32_t seed = 42);

    // Imports Gmsh ASCII v2.2 (.msh) unstructured 2D (triangles/quads) or 3D (tets/hexes) mesh.
    static UnstructuredMesh load_gmsh_v2(const std::string& filepath);

    // Exports unstructured mesh and cell-centered scalar solution (plus optional analytical
    // reference and error fields) to legacy ASCII VTK (.vtk) format for ParaView.
    static bool write_vtk(
        const std::string& filepath,
        const UnstructuredMesh& mesh,
        const std::vector<Real>& phi,
        const std::vector<Index>* partition_ids = nullptr,
        const std::vector<Real>* exact_phi = nullptr);
};

} // namespace poisson
