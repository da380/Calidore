// ============================================================================
// field_map.hpp
//
// Pictures of fields on a two-dimensional mesh for the examples: every
// element is cut into small triangles, and each triangle is written with
// the fields' values (and, if wanted, a displacement) at its corners.
// The fields are given by a function of the point, so that one picture
// can be made of fields that live on different meshes of the same
// region (the ball and a SubMesh of it), and of quantities that are not
// finite-element fields at all (a stress, a density by level).
//
// The table is CSV, one row a triangle; each rank writes its own
// (<file>, or <file>.<rank> on more than one rank). Draw it with
//     python3 plot_field_map.py <file> [--field name ...] [--exaggerate x]
// which the build copies beside the examples.
// ============================================================================

#pragma once

#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "mfem.hpp"

namespace examples {

class FieldMap {
 public:
  // `fields` name the values the functions given to Add() return, in
  // order; `refine` is the number of pieces along an element's edge.
  FieldMap(std::string file, std::vector<std::string> fields, int refine = 4)
      : file_(std::move(file)), fields_(std::move(fields)), refine_(refine) {}
  ~FieldMap() { Write(); }

  // The elements of `mesh` with one of `attributes` (all of them if it
  // is empty). f(T, ip, values) fills the fields at a point, a value
  // that is not defined there left as NaN; displacement(T, ip, u), if
  // given, fills the displacement of the point, which the plot can add
  // to the position.
  template <typename F>
  void Add(mfem::Mesh& mesh, const mfem::Array<int>& attributes, F&& f) {
    Add(mesh, attributes, f,
        [](mfem::ElementTransformation&, const mfem::IntegrationPoint&,
           mfem::Vector& u) { u = 0.0; });
  }

  template <typename F, typename D>
  void Add(mfem::Mesh& mesh, const mfem::Array<int>& attributes, F&& f,
           D&& displacement) {
    MFEM_VERIFY(mesh.SpaceDimension() == 2, "FieldMap: two dimensions.");
    const int n = static_cast<int>(fields_.size());
    mfem::Vector x(2), u(2), values(n);
    for (int e = 0; e < mesh.GetNE(); e++) {
      if (attributes.Size() > 0 && attributes.Find(mesh.GetAttribute(e)) < 0) {
        continue;
      }
      auto* T = mesh.GetElementTransformation(e);
      auto* refined = mfem::GlobGeometryRefiner.Refine(T->GetGeometryType(),
                                                       refine_, 1);
      const auto& points = refined->RefPts;
      const auto& pieces = refined->RefGeoms;
      // Corners of each piece: 3 for a triangle, 4 for a quadrilateral,
      // which is written as two triangles.
      const int corners = T->GetGeometryType() == mfem::Geometry::TRIANGLE ? 3 : 4;
      std::vector<std::string> at(points.GetNPoints());
      for (int i = 0; i < points.GetNPoints(); i++) {
        const auto& ip = points.IntPoint(i);
        T->SetIntPoint(&ip);
        T->Transform(ip, x);
        values = std::numeric_limits<mfem::real_t>::quiet_NaN();
        f(*T, ip, values);
        T->SetIntPoint(&ip);
        u = 0.0;
        displacement(*T, ip, u);
        std::ostringstream os;
        os << std::setprecision(9) << x(0) << "," << x(1) << "," << u(0) << ","
           << u(1);
        for (int k = 0; k < n; k++) {
          os << "," << values(k);
        }
        at[i] = os.str();
      }
      for (int p = 0; p < pieces.Size() / corners; p++) {
        const int* c = &pieces[p * corners];
        rows_.push_back(at[c[0]] + "," + at[c[1]] + "," + at[c[2]]);
        if (corners == 4) {
          rows_.push_back(at[c[0]] + "," + at[c[2]] + "," + at[c[3]]);
        }
      }
    }
  }

  // A triangle given outright: its corners' positions in the picture's
  // plane and the fields at them (a section of a three-dimensional
  // model, sampled by the caller).
  void AddTriangle(const mfem::Vector corners[3], const mfem::Vector values[3]) {
    std::string row;
    for (int c = 0; c < 3; c++) {
      std::ostringstream os;
      os << std::setprecision(9) << corners[c](0) << "," << corners[c](1)
         << ",0,0";
      for (std::size_t k = 0; k < fields_.size(); k++) {
        os << "," << values[c](static_cast<int>(k));
      }
      row += (c ? "," : "") + os.str();
    }
    rows_.push_back(row);
  }

  void Write() {
    if (written_ || file_.empty()) {
      return;
    }
    written_ = true;
    std::string name = file_;
    bool root = true;
#ifdef MFEM_USE_MPI
    if (mfem::Mpi::IsInitialized() && mfem::Mpi::WorldSize() > 1) {
      name += "." + std::to_string(mfem::Mpi::WorldRank());
      root = mfem::Mpi::Root();
    }
#endif
    std::ofstream os(name);
    os << "# fields: ";
    for (std::size_t k = 0; k < fields_.size(); k++) {
      os << (k ? "," : "") << fields_[k];
    }
    os << "\n# each row a triangle: for each corner x, y, ux, uy and the "
          "fields\n";
    for (const auto& row : rows_) {
      os << row << "\n";
    }
    if (root) {
      std::cout << "Wrote " << file_
                << " (plot: python3 plot_field_map.py " << file_ << ")\n";
    }
  }

 private:
  std::string file_;
  std::vector<std::string> fields_;
  int refine_;
  std::vector<std::string> rows_;
  bool written_ = false;
};

}  // namespace examples
