(*
 Copyright (C) 2017 M.A.L. Marques

 This Source Code Form is subject to the terms of the Mozilla Public
 License, v. 2.0. If a copy of the MPL was not distributed with this
 file, You can obtain one at http://mozilla.org/MPL/2.0/.
*)

(* type: mgga_vxc *)

(* replace: "BesselI\(0, " -> "xc_bessel_I0(" *)
(* replace: "BesselI\(1, " -> "xc_bessel_I1(" *)

$define xc_dimensions_2d
$include "mgga_x_2d_prhg07.mpl"

# Floor the Fermi curvature q = t - x^2/8 at one ulp of the scale of its two
# cancelling terms (8*XC_EPSILON*(t + x^2/8)).  q vanishes at the iso-orbital
# limit where t -> x^2/8, and below this level the subtraction has lost all its
# digits, so sqrt(q) and its derivatives would otherwise track the rounding of
# a meaningless difference (and disagree between FMA and non-FMA builds).
# Flooring against the local magnitude -- rather than the absolute
# xc_reduced_floor, which never engages where t is large in the density tail --
# routes those points through the cancellation-free sum t + x^2/8 and keeps them
# reproducible.
prp10_f := (rs, z, x, u, t) -> -(X_FACTOR_2D_C*prhg07_v(prhg07_y(prhg07_C(x, u, t)))
  - (2*sqrt(2)/(3*Pi)) * sqrt(2*m_max(t - x^2/8, 8*XC_EPSILON*(t + x^2/8))))*n_spin(rs, z)^(1/2):

f := (rs, z, xt, xs0, xs1, u0, u1, t0, t1) ->
  prp10_f(rs, z, xs0, u0, t0):
