#pragma once

// A geography in closed form: an ocean with three smooth continents, a
// polar ice dome, and an ice sheet at a middle latitude that is the load.
//
// The forms are those of pyslfp's AnalyticalIceModel (its tests'
// geography): bumps h exp(-(d / w)^p / 2) in the angular distance d from
// a centre, with p = 2 a dome and a larger p a plateau with steep sides.
// The continents and the polar dome are pyslfp's. The sheet is not: it
// is put on the low southern continent, at 45 degrees south, where it is
// on land, where the land about it is low and floods as the sea rises,
// and where a mass moves the axis of rotation most. As in pyslfp the
// polar dome is multiplied by a smooth mask of the land; the sheet is
// not (it lies within its continent, whose 50 m of height the mask's
// 100 m would take for a shore).
//
// Heights in metres; directions as unit vectors.

#include <cmath>

namespace analytic_geography {

inline double Bump(const double* n, double colatitude, double longitude,
                   double width, double power, double peak) {
  const double c[3] = {std::sin(colatitude) * std::cos(longitude),
                       std::sin(colatitude) * std::sin(longitude),
                       std::cos(colatitude)};
  const double cosine = n[0] * c[0] + n[1] * c[1] + n[2] * c[2];
  const double d = std::acos(std::min(1.0, std::max(-1.0, cosine)));
  return peak * std::exp(-0.5 * std::pow(d / width, power));
}

// The depth of the sea floor below the reference's sea level (negative on
// land): 4000 m of ocean, less a polar plateau, a low-latitude continent
// and a wide, low southern one.
inline double SeaFloorDepth(const double* n) {
  return 4000.0 - Bump(n, 0.0, 0.0, 0.35, 6.0, 6000.0) -
         Bump(n, 0.5 * M_PI, 0.5 * M_PI, 0.45, 4.0, 5000.0) -
         Bump(n, 0.75 * M_PI, 1.5 * M_PI, 1.5, 4.0, 4050.0);
}

inline double LandMask(const double* n) {
  return 1.0 / (1.0 + std::exp(SeaFloorDepth(n) / 100.0));
}

// The polar dome's thickness.
inline double PolarIce(const double* n) {
  return LandMask(n) * Bump(n, 0.0, 0.0, 0.2, 2.0, 3000.0);
}

// The southern sheet's thickness, of a given height at its centre. With
// 2500 m it holds 31 m of sea level.
inline double SouthernIce(const double* n, double height = 2500.0) {
  return Bump(n, 0.75 * M_PI, 1.5 * M_PI, 0.15, 2.0, height);
}

}  // namespace analytic_geography
