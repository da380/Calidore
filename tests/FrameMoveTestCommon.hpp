#pragma once

#include "TestCommon.hpp"

// A solution of the linear referential class moved to another frame
// (SpinSolutionToFrame()), measured by the linear system: the move is a
// null vector, the displacement's rigid motion with its parts in the
// potential and in the rate's border, and the operator with its borders
// on it is what the move adds to the residual. Row by row, over the same
// row of the operator on the solution (which is the load's). On serial
// spaces.

namespace frame_move_test {

struct BorderedState {
  Vector u, zeta, border;
};

inline BorderedState StateOf(
    const LinearQuasiStaticReferentialSelfGravitatingProblem& p) {
  BorderedState s;
  p.Displacement().GetTrueDofs(s.u);
  p.Potential().GetTrueDofs(s.zeta);
  s.border = p.BorderUnknowns();
  return s;
}

struct MoveRows {
  // The operator's rows on the move over the load's: the displacement's,
  // the potential's, the borders'.
  real_t u = 0.0, zeta = 0.0, border = 0.0;
  // The same without the move's part in the potential.
  real_t u_alone = 0.0, zeta_alone = 0.0, border_alone = 0.0;
  // The move's displacement over the solution's.
  real_t size = 0.0;
  // How near null the move is: the displacement's row on it against the
  // same row on the solution's displacement alone, which is no null
  // vector, each over its displacement's size.
  real_t nullness = 0.0;
};

// The rows of the move from `before` to the problem's solution as it
// stands.
inline MoveRows RowsOfTheMove(
    LinearQuasiStaticReferentialSelfGravitatingProblem& p,
    const BorderedState& before) {
  const BorderedState after = StateOf(p);
  Vector du(after.u), dzeta(after.zeta), dborder(after.border);
  du -= before.u;
  dzeta -= before.zeta;
  dborder -= before.border;
  Vector no_potential(dzeta.Size()), no_border(dborder.Size());
  no_potential = 0.0;
  no_border = 0.0;
  Vector r_u, r_zeta, r_border, a_u, a_zeta, a_border, f_u, f_zeta, f_border;
  Vector g_u, g_zeta, g_border;
  p.ApplyBorderedOperator(du, dzeta, dborder, r_u, r_zeta, r_border);
  p.ApplyBorderedOperator(du, no_potential, dborder, a_u, a_zeta, a_border);
  p.ApplyBorderedOperator(after.u, after.zeta, after.border, f_u, f_zeta,
                          f_border);
  p.ApplyBorderedOperator(after.u, no_potential, no_border, g_u, g_zeta,
                          g_border);
  MoveRows rows;
  rows.u = r_u.Norml2() / f_u.Norml2();
  rows.zeta = r_zeta.Norml2() / f_zeta.Norml2();
  rows.border = r_border.Norml2() / f_border.Norml2();
  rows.u_alone = a_u.Norml2() / f_u.Norml2();
  rows.zeta_alone = a_zeta.Norml2() / f_zeta.Norml2();
  rows.border_alone = a_border.Norml2() / f_border.Norml2();
  rows.size = du.Norml2() / after.u.Norml2();
  rows.nullness = r_u.Norml2() / (g_u.Norml2() * rows.size);
  return rows;
}

inline std::ostream& operator<<(std::ostream& out, const MoveRows& rows) {
  return out << "a move of " << rows.size
             << " of the displacement; the operator's rows on it over the "
                "load's: displacement "
             << rows.u << ", potential " << rows.zeta << ", the borders' "
             << rows.border << " (without the move's part in the potential "
             << rows.u_alone << ", " << rows.zeta_alone << ", "
             << rows.border_alone
             << "); the displacement's row on the move against the same on "
                "a displacement that is no null vector, size for size: "
             << rows.nullness;
}

}  // namespace frame_move_test
