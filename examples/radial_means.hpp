// ============================================================================
// radial_means.hpp
//
// Means of fields over spherical shells, for the tables of the examples
// whose models are nearly spherical: a field against the radius, from a
// field on a mesh, in serial or parallel.
// ============================================================================

#pragma once

#include <algorithm>
#include <limits>
#include <vector>

#include "mfem.hpp"

namespace examples {

// Means over spherical shells: for each of the values a function gives
// at a point, the integral over the elements of the given attributes,
// binned by the radius, over the binned volume.
struct RadialMeans {
  int bins, values;
  mfem::real_t r_max;
  std::vector<mfem::real_t> weight, sum;

  RadialMeans(int bins_, int values_, mfem::real_t r_max_)
      : bins(bins_),
        values(values_),
        r_max(r_max_),
        weight(bins_ * values_, 0.0),
        sum(bins_ * values_, 0.0) {}

  // f(T, ip, out) fills `out`; `which` are the columns it fills.
  template <typename F>
  void Add(mfem::Mesh& mesh, const mfem::Array<int>& attributes,
           const std::vector<int>& which,
           F&& f) {
    mfem::Vector x(mesh.SpaceDimension()),
        out(static_cast<int>(which.size()));
    for (int e = 0; e < mesh.GetNE(); e++) {
      if (attributes.Find(mesh.GetAttribute(e)) < 0) {
        continue;
      }
      auto* T = mesh.GetElementTransformation(e);
      const auto& rule = mfem::IntRules.Get(T->GetGeometryType(), 6);
      for (int q = 0; q < rule.GetNPoints(); q++) {
        const auto& ip = rule.IntPoint(q);
        T->SetIntPoint(&ip);
        T->Transform(ip, x);
        const int bin = std::min(
            bins - 1, static_cast<int>(x.Norml2() / r_max * bins));
        const mfem::real_t w = ip.weight * T->Weight();
        f(*T, ip, out);
        for (std::size_t k = 0; k < which.size(); k++) {
          weight[bin * values + which[k]] += w;
          sum[bin * values + which[k]] += w * out(static_cast<int>(k));
        }
      }
    }
  }

  void Reduce() {
#ifdef MFEM_USE_MPI
    MPI_Allreduce(MPI_IN_PLACE, weight.data(), bins * values,
                  mfem::MPITypeMap<mfem::real_t>::mpi_type, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, sum.data(), bins * values,
                  mfem::MPITypeMap<mfem::real_t>::mpi_type, MPI_SUM, MPI_COMM_WORLD);
#endif
  }

  mfem::real_t Mean(int bin, int value) const {
    const mfem::real_t w = weight[bin * values + value];
    return w > 0.0 ? sum[bin * values + value] / w
                   : std::numeric_limits<mfem::real_t>::quiet_NaN();
  }
};

}  // namespace examples
