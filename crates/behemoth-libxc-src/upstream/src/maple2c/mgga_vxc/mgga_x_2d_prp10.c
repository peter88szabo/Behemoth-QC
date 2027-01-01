/*
  Generated from python/mgga_vxc/mgga_x_2d_prp10.py via
  python/libxc_codegen.py with Python 3.9.25, SymPy 1.14.0.
  Do not edit -- regenerate via
  scripts/sympy2c/compile.py mgga_x_2d_prp10
*/

#ifndef _MGGA_X_2D_PRP10_KERNEL_BODY
#define maple2c_order 4
#define MAPLE2C_FLAGS (XC_FLAGS_I_HAVE_VXC | XC_FLAGS_I_HAVE_FXC | XC_FLAGS_I_HAVE_KXC | XC_FLAGS_I_HAVE_LXC)

/* ---- top-level dispatch ---- */

#define _MGGA_X_2D_PRP10_KERNEL_BODY
#if XC_MAXORDER >= 1
#define _KMAX 1
#define _MGGA_X_2D_PRP10_HELPER_BODIES
#include "mgga_x_2d_prp10.c"
#undef _MGGA_X_2D_PRP10_HELPER_BODIES
#undef _KMAX
#endif
#if XC_MAXORDER >= 2
#define _KMAX 2
#define _MGGA_X_2D_PRP10_HELPER_BODIES
#include "mgga_x_2d_prp10.c"
#undef _MGGA_X_2D_PRP10_HELPER_BODIES
#undef _KMAX
#endif
#if XC_MAXORDER >= 3
#define _KMAX 3
#define _MGGA_X_2D_PRP10_HELPER_BODIES
#include "mgga_x_2d_prp10.c"
#undef _MGGA_X_2D_PRP10_HELPER_BODIES
#undef _KMAX
#endif
#if XC_MAXORDER >= 4
#define _KMAX 4
#define _MGGA_X_2D_PRP10_HELPER_BODIES
#include "mgga_x_2d_prp10.c"
#undef _MGGA_X_2D_PRP10_HELPER_BODIES
#undef _KMAX
#endif
#if XC_MAXORDER >= 1
#define _KMAX 1
#define _SPIN_UNPOL 1
#define FUNC_NAME func_vxc_unpol
#include "mgga_x_2d_prp10.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 1
#define _KMAX 1
#define _SPIN_UNPOL 0
#define FUNC_NAME func_vxc_pol
#include "mgga_x_2d_prp10.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 2
#define _KMAX 2
#define _SPIN_UNPOL 1
#define FUNC_NAME func_fxc_unpol
#include "mgga_x_2d_prp10.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 2
#define _KMAX 2
#define _SPIN_UNPOL 0
#define FUNC_NAME func_fxc_pol
#include "mgga_x_2d_prp10.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 3
#define _KMAX 3
#define _SPIN_UNPOL 1
#define FUNC_NAME func_kxc_unpol
#include "mgga_x_2d_prp10.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 3
#define _KMAX 3
#define _SPIN_UNPOL 0
#define FUNC_NAME func_kxc_pol
#include "mgga_x_2d_prp10.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 4
#define _KMAX 4
#define _SPIN_UNPOL 1
#define FUNC_NAME func_lxc_unpol
#include "mgga_x_2d_prp10.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 4
#define _KMAX 4
#define _SPIN_UNPOL 0
#define FUNC_NAME func_lxc_pol
#include "mgga_x_2d_prp10.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#elif defined(_MGGA_X_2D_PRP10_HELPER_BODIES)

/* ---- helpers (one graded body -> <name>_k<order>) ---- */

GPU_DEVICE_FUNCTION static inline void XC_CAT(prhg07_C_k, _KMAX)(const xc_func_type *p, double x, double u, double t, double *out) {


  const double f = -t + (0.1e1 / 0.4e1)*u + (0.1e1 / 0.8e1)*(x * x);
  out[0] = f;
#if _KMAX >= 1
  const double df_dt = -0.1e1;
  out[1] = df_dt;
  const double df_du = 0.1e1 / 0.4e1;
  out[2] = df_du;
  const double df_dx = (0.1e1 / 0.4e1)*x;
  out[3] = df_dx;
#endif
#if _KMAX >= 2
  const double d2f_dt2 = 0;
  out[4] = d2f_dt2;
  const double d2f_du_dt = 0;
  out[5] = d2f_du_dt;
  const double d2f_du2 = 0;
  out[6] = d2f_du2;
  const double d2f_dx_dt = 0;
  out[7] = d2f_dx_dt;
  const double d2f_dx_du = 0;
  out[8] = d2f_dx_du;
  const double d2f_dx2 = 0.1e1 / 0.4e1;
  out[9] = d2f_dx2;
#endif
#if _KMAX >= 3
  const double d3f_dt3 = 0;
  out[10] = d3f_dt3;
  const double d3f_du_dt2 = 0;
  out[11] = d3f_du_dt2;
  const double d3f_du2_dt = 0;
  out[12] = d3f_du2_dt;
  const double d3f_du3 = 0;
  out[13] = d3f_du3;
  const double d3f_dx_dt2 = 0;
  out[14] = d3f_dx_dt2;
  const double d3f_dx_du_dt = 0;
  out[15] = d3f_dx_du_dt;
  const double d3f_dx_du2 = 0;
  out[16] = d3f_dx_du2;
  const double d3f_dx2_dt = 0;
  out[17] = d3f_dx2_dt;
  const double d3f_dx2_du = 0;
  out[18] = d3f_dx2_du;
  const double d3f_dx3 = 0;
  out[19] = d3f_dx3;
#endif
#if _KMAX >= 4
  const double d4f_dt4 = 0;
  out[20] = d4f_dt4;
  const double d4f_du_dt3 = 0;
  out[21] = d4f_du_dt3;
  const double d4f_du2_dt2 = 0;
  out[22] = d4f_du2_dt2;
  const double d4f_du3_dt = 0;
  out[23] = d4f_du3_dt;
  const double d4f_du4 = 0;
  out[24] = d4f_du4;
  const double d4f_dx_dt3 = 0;
  out[25] = d4f_dx_dt3;
  const double d4f_dx_du_dt2 = 0;
  out[26] = d4f_dx_du_dt2;
  const double d4f_dx_du2_dt = 0;
  out[27] = d4f_dx_du2_dt;
  const double d4f_dx_du3 = 0;
  out[28] = d4f_dx_du3;
  const double d4f_dx2_dt2 = 0;
  out[29] = d4f_dx2_dt2;
  const double d4f_dx2_du_dt = 0;
  out[30] = d4f_dx2_du_dt;
  const double d4f_dx2_du2 = 0;
  out[31] = d4f_dx2_du2;
  const double d4f_dx3_dt = 0;
  out[32] = d4f_dx3_dt;
  const double d4f_dx3_du = 0;
  out[33] = d4f_dx3_du;
  const double d4f_dx4 = 0;
  out[34] = d4f_dx4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(prhg07_y_k, _KMAX)(const xc_func_type *p, double x, double *out) {

  const double _t1 = exp(-0.1e1);
  const double _t2 = (0.1e1 / M_PI);
  const double _t3 = _t2*x;
  const double _t4 = _t3 > -0.99999999989999999;
  const double _t5 = _t1*my_piecewise3(_t4, _t3, -0.99999999989999999);
#if _KMAX >= 1
  const double _t6 = my_piecewise3(_t4, _t2, 0);
#endif

  const double f = LambertW(_t5) + 0.1e1;
  out[0] = f;
#if _KMAX >= 1
  const double df_dx = _t1*_t6*xc_lambertw_d1(_t5);
  out[1] = df_dx;
#endif
#if _KMAX >= 2
  const double d2f_dx2 = (_t6 * _t6)*xc_lambertw_d2(_t5)*exp(-0.2e1);
  out[2] = d2f_dx2;
#endif
#if _KMAX >= 3
  const double d3f_dx3 = (_t6 * _t6 * _t6)*xc_lambertw_d3(_t5)*exp(-0.3e1);
  out[3] = d3f_dx3;
#endif
#if _KMAX >= 4
  const double d4f_dx4 = (_t6 * _t6 * _t6 * _t6)*xc_lambertw_d4(_t5)*exp(-0.4e1);
  out[4] = d4f_dx4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(prhg07_v_k, _KMAX)(const xc_func_type *p, double y, double *out) {

  const double _t1 = xc_powr(M_PI, 3, 2);
  const double _t2 = (0.1e1 / 0.2e1)*y;
  const double _t3 = xc_bessel_I0(_t2);
#if _KMAX >= 1
  const double _t4 = xc_bessel_I1(_t2);
  const double _t5 = (0.3e1 / 0.16e2)*_t1;
#endif
#if _KMAX >= 2
  const double _t6 = (0.1e1 / y);
  const double _t7 = _t4*_t6;
  const double _t8 = (0.1e1 / 0.2e1)*_t3 - _t7;
#endif
#if _KMAX >= 3
  const double _t9 = (0.1e1 / (y * y));
  const double _t10 = _t4*_t9 + (0.1e1 / 0.4e1)*_t4 - _t6*_t8;
#endif

  const double f = (0.3e1 / 0.8e1)*_t1*_t3;
  out[0] = f;
#if _KMAX >= 1
  const double df_dy = _t4*_t5;
  out[1] = df_dy;
#endif
#if _KMAX >= 2
  const double d2f_dy2 = _t5*_t8;
  out[2] = d2f_dy2;
#endif
#if _KMAX >= 3
  const double d3f_dy3 = _t10*_t5;
  out[3] = d3f_dy3;
#endif
#if _KMAX >= 4
  const double d4f_dy4 = _t5*(-_t10*_t6 + (0.1e1 / 0.8e1)*_t3 - 0.2e1*_t4/(y * y * y) - 0.1e1 / 0.4e1*_t7 + 0.2e1*_t8*_t9);
  out[4] = d4f_dy4;
#endif
}

#else  /* re-inclusion: one graded body -> func_<order>_<spin> */
GPU_DEVICE_FUNCTION static inline void
FUNC_NAME(const xc_func_type *p, size_t ip, const double *rho, const double *sigma, const double *lapl, const double *tau, xc_mgga_out_params *out)
{
#if _SPIN_UNPOL
  const double na = rho[0];
  const double gaa = sigma[0];
  const double la = lapl[0];
  const double ta = tau[0];

  const double _t1 = xc_powr(gaa, 1, 2);
  const double _t2 = xc_powr(0.2e1, 1, 2);
  const double _t3 = xc_powr(na, -3, 2);
  const double _t4 = _t2*_t3;
  const double _t5 = _t1*_t4;
  const double _t6 = (0.1e1 / (na * na));
  const double _t7 = 0.2e1*_t6;
  const double _t8 = _t7*ta;
  const double _t9 = xc_powr(M_PI, -1, 2);
  const double _t10 = (0.8e1 / 0.3e1)*_t9;
  const double _t11 = (0.1e1 / M_PI);
  const double _t12 = 0.8e1*XC_EPSILON;
  const double _t13 = (0.1e1 / (na * na * na));
  const double _t14 = (0.1e1 / 0.4e1)*_t13;
  const double _t15 = _t14*(-0.64e2*XC_EPSILON*na*ta - _t12*gaa - gaa + 0.8e1*na*ta) > 0;
  const double _t16 = _t14*gaa;
  const double _t17 = my_piecewise3(_t15, -_t16 + 0.2e1*_t6*ta, _t12*(_t16 + _t8));
  const double _t18 = xc_powr(_t17, 1, 2);
  const double _t21 = xc_powr(na, 1, 2);
  const double _t22 = (0.1e1 / 0.2e1)*_t21;
  double _hc0[(_KMAX) >= 4 ? 35 : (_KMAX) >= 3 ? 20 : (_KMAX) >= 2 ? 10 : (_KMAX) >= 1 ? 4 : 1];
  XC_CAT(prhg07_C_k, _KMAX)(p, _t5, _t7*la, _t8, _hc0);
  double _hc1[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(prhg07_y_k, _KMAX)(p, _hc0[0], _hc1);
  double _hc2[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(prhg07_v_k, _KMAX)(p, _hc1[0], _hc2);
  const double _t19 = -_hc2[0]*_t10 + (0.4e1 / 0.3e1)*_t11*_t18;
  const double _t20 = _t19*_t2;
  const double vrho_0 = _t20*_t22;
  if(out->vrho != NULL) out->vrho[ip*p->dim.vrho + 0] += vrho_0;
#if _KMAX >= 2
  const double _t23 = (0.1e1 / _t21);
  const double _t24 = (0.1e1 / 0.4e1)*_t23;
  const double _t26 = 0.4e1*_t13;
  const double _t27 = _t26*ta;
  const double _t31 = xc_powr(na, -5, 2);
  const double _t32 = (0.3e1 / 0.2e1)*_t31;
  const double _t35 = (0.1e1 / (na * na * na * na));
  const double _t36 = (0.3e1 / 0.4e1)*_t35;
  const double _t37 = _t36*gaa;
  const double _t38 = my_piecewise3(_t15, -_t27 + _t37, _t12*(-_t27 - _t37));
  const double _t39 = (0.1e1 / _t18);
  const double _t41 = _t2*_t22;
  const double _t46 = (0.1e1 / _t1);
  const double _t47 = (0.4e1 / 0.3e1)*_t46;
  const double _t48 = XC_EPSILON*_t13;
  const double _t49 = my_piecewise3(_t15, -_t14, 0.2e1*_t48);
  const double _t52 = (0.16e2 / 0.3e1)*_t6;
  const double _t54 = 0.16e2*_t6;
  const double _t55 = my_piecewise3(_t15, _t7, XC_EPSILON*_t54);
  double _hc3[(_KMAX) >= 4 ? 35 : (_KMAX) >= 3 ? 20 : (_KMAX) >= 2 ? 10 : (_KMAX) >= 1 ? 4 : 1];
  XC_CAT(prhg07_C_k, _KMAX)(p, 0, 0, 0, _hc3);
  double _hc4[(_KMAX) >= 4 ? 35 : (_KMAX) >= 3 ? 20 : (_KMAX) >= 2 ? 10 : (_KMAX) >= 1 ? 4 : 1];
  XC_CAT(prhg07_C_k, _KMAX)(p, _t5, 0, 0, _hc4);
  const double _t25 = _hc2[1]*_t10;
  const double _t28 = _hc3[2]*la;
  const double _t29 = _hc4[3]*_t2;
  const double _t30 = _t1*_t29;
  const double _t33 = -_hc3[1]*_t27 - _t26*_t28 - _t30*_t32;
  const double _t34 = _hc1[1]*_t33;
  const double _t40 = (0.2e1 / 0.3e1)*_t11*_t38*_t39 - _t25*_t34;
  const double _t42 = _hc2[1]*_t9;
  const double _t43 = _hc1[1]*_t42;
  const double _t44 = _hc4[3]*_t4;
  const double _t45 = _t43*_t44;
  const double _t50 = (0.2e1 / 0.3e1)*_t11*_t39*_t49 - _t45*_t47;
  const double _t51 = _hc1[1]*_t25;
  const double _t53 = _hc3[1]*_t43;
  const double _t56 = (0.2e1 / 0.3e1)*_t11*_t39*_t55 - _t52*_t53;
  const double v2rho2_0 = _t20*_t24 + _t40*_t41;
  const double v2rhosigma_0 = _t41*_t50;
  const double v2rholapl_0 = -_hc3[2]*_t4*_t51;
  const double v2rhotau_0 = _t41*_t56;
  if(out->v2rho2 != NULL) out->v2rho2[ip*p->dim.v2rho2 + 0] += v2rho2_0;
  if(out->v2rhosigma != NULL) out->v2rhosigma[ip*p->dim.v2rhosigma + 0] += v2rhosigma_0;
  if(out->v2rholapl != NULL) out->v2rholapl[ip*p->dim.v2rholapl + 0] += v2rholapl_0;
  if(out->v2rhotau != NULL) out->v2rhotau[ip*p->dim.v2rhotau + 0] += v2rhotau_0;
#endif
#if _KMAX >= 3
  const double _t57 = (0.1e1 / 0.8e1)*_t4;
  const double _t58 = _t2*_t23;
  const double _t59 = (0.1e1 / 0.2e1)*_t58;
  const double _t65 = 0.12e2*_t35;
  const double _t66 = _t65*ta;
  const double _t67 = xc_powi(na, -5);
  const double _t70 = xc_powr(na, -7, 2);
  const double _t73 = 0.3e1*_t67;
  const double _t74 = _t73*gaa;
  const double _t75 = my_piecewise3(_t15, 0.12e2*_t35*ta - _t74, _t12*(_t66 + _t74));
  const double _t76 = xc_powr(_t17, -3, 2);
  const double _t77 = (0.1e1 / 0.3e1)*_t76;
  const double _t78 = (_t38 * _t38);
  const double _t80 = _t2*_t24;
  const double _t88 = XC_EPSILON*_t35;
  const double _t89 = my_piecewise3(_t15, _t36, -0.6e1*_t88);
  const double _t90 = _t11*_t38;
  const double _t91 = _t77*_t90;
  const double _t100 = my_piecewise3(_t15, -_t26, -0.32e2*_t48);
  const double _t102 = (0.1e1 / gaa);
  const double _t104 = (0.4e1 / 0.3e1)*_t13;
  const double _t107 = _t102*_t104;
  const double _t108 = xc_powr(gaa, -3, 2);
  const double _t109 = (_t49 * _t49);
  const double _t110 = _t11*_t77;
  const double _t116 = _t110*_t49;
  const double _t119 = (0.16e2 / 0.3e1)*_t2*_t70;
  const double _t123 = (0.32e2 / 0.3e1)*_t35;
  const double _t125 = (_t55 * _t55);
  const double _t60 = (_t33 * _t33);
  const double _t61 = _hc1[2]*_t25;
  const double _t62 = ((_hc1[1]) * (_hc1[1]));
  const double _t63 = _hc2[2]*_t62;
  const double _t64 = _t10*_t63;
  const double _t68 = _hc3[9]*_t67;
  const double _t69 = _t68*gaa;
  const double _t71 = _t30*_t70;
  const double _t72 = _hc3[1]*_t66 + _t28*_t65 + (0.9e1 / 0.2e1)*_t69 + (0.15e2 / 0.4e1)*_t71;
  const double _t79 = (0.2e1 / 0.3e1)*_t11*_t39*_t75 - _t11*_t77*_t78 - _t51*_t72 - _t60*_t61 - _t60*_t64;
  const double _t81 = _hc3[9]*_t35;
  const double _t82 = _t29*_t46;
  const double _t83 = -0.3e1 / 0.4e1*_t31*_t82 - 0.3e1 / 0.2e1*_t81;
  const double _t84 = _hc1[2]*_t42;
  const double _t85 = _t44*_t47;
  const double _t86 = _t33*_t85;
  const double _t87 = _t63*_t9;
  const double _t92 = (0.2e1 / 0.3e1)*_t11*_t39*_t89 - _t49*_t91 - _t51*_t83 - _t84*_t86 - _t86*_t87;
  const double _t93 = _hc3[2]*_t43;
  const double _t94 = _t2*_t93;
  const double _t95 = _t33*_t52;
  const double _t96 = _hc3[2]*_t84;
  const double _t97 = _t87*_t95;
  const double _t98 = (0.32e2 / 0.3e1)*_hc1[1]*_hc2[1]*_hc3[2]*_t13*_t9 - _hc3[2]*_t97 - _t95*_t96;
  const double _t99 = _hc3[1]*_t84;
  const double _t101 = (0.32e2 / 0.3e1)*_hc1[1]*_hc2[1]*_hc3[1]*_t13*_t9 - _hc3[1]*_t97 + (0.2e1 / 0.3e1)*_t100*_t11*_t39 - _t55*_t91 - _t95*_t99;
  const double _t103 = _hc3[9]*_t102;
  const double _t105 = _t103*_t104;
  const double _t106 = ((_hc4[3]) * (_hc4[3]));
  const double _t111 = (0.2e1 / 0.3e1)*_hc1[1]*_hc2[1]*_hc4[3]*_t108*_t2*_t3*_t9 - _t105*_t43 - _t106*_t107*_t84 - _t106*_t107*_t87 - _t109*_t110;
  const double _t112 = _t70*_t82;
  const double _t113 = _hc3[2]*_t112;
  const double _t114 = -_t113*_t61 - _t113*_t64;
  const double _t115 = _hc3[1]*_t112;
  const double _t117 = -_t115*_t61 - _t115*_t64 - _t116*_t55;
  const double _t118 = ((_hc3[2]) * (_hc3[2]));
  const double _t120 = _t119*_t87;
  const double _t121 = _hc3[1]*_hc3[2];
  const double _t122 = ((_hc3[1]) * (_hc3[1]));
  const double _t124 = _t122*_t123;
  const double _t126 = -_t110*_t125 - _t124*_t84 - _t124*_t87;
  const double v3rho3_0 = -_t19*_t57 + _t40*_t59 + _t41*_t79;
  const double v3rho2sigma_0 = _t41*_t92 + _t50*_t80;
  const double v3rho2lapl_0 = (0.1e1 / 0.2e1)*_t2*_t21*_t98 - 0.4e1 / 0.3e1*_t31*_t94;
  const double v3rho2tau_0 = _t101*_t41 + _t56*_t80;
  const double v3rhosigma2_0 = _t111*_t41;
  const double v3rhosigmalapl_0 = _t114*_t41;
  const double v3rhosigmatau_0 = _t117*_t41;
  const double v3rholapl2_0 = -_t118*_t119*_t84 - _t118*_t120;
  const double v3rholapltau_0 = -_hc3[1]*_t119*_t96 - _t120*_t121;
  const double v3rhotau2_0 = _t126*_t41;
  if(out->v3rho3 != NULL) out->v3rho3[ip*p->dim.v3rho3 + 0] += v3rho3_0;
  if(out->v3rho2sigma != NULL) out->v3rho2sigma[ip*p->dim.v3rho2sigma + 0] += v3rho2sigma_0;
  if(out->v3rho2lapl != NULL) out->v3rho2lapl[ip*p->dim.v3rho2lapl + 0] += v3rho2lapl_0;
  if(out->v3rho2tau != NULL) out->v3rho2tau[ip*p->dim.v3rho2tau + 0] += v3rho2tau_0;
  if(out->v3rhosigma2 != NULL) out->v3rhosigma2[ip*p->dim.v3rhosigma2 + 0] += v3rhosigma2_0;
  if(out->v3rhosigmalapl != NULL) out->v3rhosigmalapl[ip*p->dim.v3rhosigmalapl + 0] += v3rhosigmalapl_0;
  if(out->v3rhosigmatau != NULL) out->v3rhosigmatau[ip*p->dim.v3rhosigmatau + 0] += v3rhosigmatau_0;
  if(out->v3rholapl2 != NULL) out->v3rholapl2[ip*p->dim.v3rholapl2 + 0] += v3rholapl2_0;
  if(out->v3rholapltau != NULL) out->v3rholapltau[ip*p->dim.v3rholapltau + 0] += v3rholapltau_0;
  if(out->v3rhotau2 != NULL) out->v3rhotau2[ip*p->dim.v3rhotau2 + 0] += v3rhotau2_0;
#endif
#if _KMAX >= 4
  const double _t134 = 0.48e2*_t67;
  const double _t135 = _t134*ta;
  const double _t136 = xc_powi(na, -6);
  const double _t137 = _t136*gaa;
  const double _t138 = xc_powr(na, -9, 2);
  const double _t140 = 0.24e2*_t35;
  const double _t143 = 0.15e2*_t137;
  const double _t144 = xc_powr(_t17, -5, 2);
  const double _t145 = _t76*_t90;
  const double _t152 = (0.2e1 / 0.3e1)*_t145;
  const double _t153 = 0.32e2*_t35;
  const double _t164 = _t110*_t55;
  const double _t171 = (0.2e1 / 0.3e1)*_t11*_t76;
  const double _t177 = _t138*_t2;
  const double _t182 = (0.1e1 / (gaa * gaa));
  const double _t193 = xc_powr(na, -11, 2);
  const double _t205 = 0.32e2*_t193;
  const double _t206 = (0.32e2 / 0.3e1)*_t2;
  const double _t207 = _t2*_t205;
  const double _t127 = (_t33 * _t33 * _t33);
  const double _t128 = _hc1[3]*_t25;
  const double _t129 = _hc1[2]*_hc2[2]*_t9;
  const double _t130 = _hc1[1]*_t129;
  const double _t131 = 0.8e1*_t130;
  const double _t132 = ((_hc1[1]) * (_hc1[1]) * (_hc1[1]))*_hc2[3];
  const double _t133 = _t10*_t132;
  const double _t139 = _t33*_t61;
  const double _t141 = _hc3[1]*_t140*ta + _t140*_t28 + 0.9e1*_t69 + (0.15e2 / 0.2e1)*_t71;
  const double _t142 = _t33*_t64;
  const double _t146 = _hc1[3]*_t42;
  const double _t147 = _t60*_t85;
  const double _t148 = _t44*_t46;
  const double _t149 = _t132*_t9;
  const double _t150 = _t72*_t85;
  const double _t151 = -_t32*_t82 - 0.3e1*_t81;
  const double _t154 = _t52*_t60;
  const double _t155 = _hc3[2]*_t146;
  const double _t156 = _hc3[2]*_t130;
  const double _t157 = _t54*_t60;
  const double _t158 = _t149*_t154;
  const double _t159 = _t52*_t72;
  const double _t160 = _hc3[2]*_t87;
  const double _t161 = _hc3[1]*_t146;
  const double _t162 = _hc3[1]*_t130;
  const double _t163 = _hc3[1]*_t87;
  const double _t165 = _t148*_t83;
  const double _t166 = _t105*_t33;
  const double _t167 = _t146*_t33;
  const double _t168 = _t106*_t107;
  const double _t169 = _t129*_t34;
  const double _t170 = _t149*_t33;
  const double _t172 = _t52*_t83;
  const double _t173 = _t113*_t33;
  const double _t174 = 0.8e1*_t169;
  const double _t175 = _hc3[1]*_t33;
  const double _t176 = _t112*_t175;
  const double _t178 = _t118*_t177;
  const double _t179 = _t118*_t123;
  const double _t180 = _t153*_t169;
  const double _t181 = _t121*_t177;
  const double _t183 = 0.2e1*_hc3[9]*_t108*_t138*_t29;
  const double _t184 = ((_hc4[3]) * (_hc4[3]) * (_hc4[3]))*_t177;
  const double _t185 = (0.2e1 / 0.3e1)*_t108*_t184;
  const double _t186 = _hc3[2]*_t102;
  const double _t187 = _t186*_t68;
  const double _t188 = _t106*_t67;
  const double _t189 = _t186*_t188;
  const double _t190 = _hc3[1]*_t102;
  const double _t191 = _t190*_t68;
  const double _t192 = _t188*_t190;
  const double _t194 = _t146*_t193;
  const double _t195 = (0.16e2 / 0.3e1)*_t82;
  const double _t196 = _t118*_t195;
  const double _t197 = _t118*_t193;
  const double _t198 = 0.16e2*_t130*_t82;
  const double _t199 = _t149*_t193;
  const double _t200 = _t155*_t193;
  const double _t201 = _t193*_t198;
  const double _t202 = _t122*_t195;
  const double _t203 = ((_hc3[2]) * (_hc3[2]) * (_hc3[2]))*_t2;
  const double _t204 = (0.32e2 / 0.3e1)*_t203;
  const double _t208 = _t199*_t206;
  const double _t209 = ((_hc3[1]) * (_hc3[1]) * (_hc3[1]))*_t136;
  const double _t210 = (0.64e2 / 0.3e1)*_t209;
  const double v4rho4_0 = (0.3e1 / 0.16e2)*_t20*_t31 - 0.3e1 / 0.8e1*_t4*_t40 + _t41*((0.1e1 / 0.2e1)*_t11*_t144*(_t38 * _t38 * _t38) + (0.2e1 / 0.3e1)*_t11*_t39*my_piecewise3(_t15, -_t135 + _t143, _t12*(-_t135 - _t143)) - _t127*_t128 - _t127*_t131 - _t127*_t133 - _t139*_t141 - _t139*_t72 - _t141*_t142 - _t142*_t72 - _t145*_t75 - _t51*(-_hc3[1]*_t135 - 0.135e3 / 0.4e1*_hc3[9]*_t137 - _t134*_t28 - 0.105e3 / 0.8e1*_t138*_t30)) + (0.3e1 / 0.4e1)*_t58*_t79;
  const double v4rho3sigma_0 = _t41*((0.1e1 / 0.2e1)*_t11*_t144*_t49*_t78 + (0.2e1 / 0.3e1)*_t11*_t39*my_piecewise3(_t15, -_t73, 0.24e2*XC_EPSILON*_t67) - _t116*_t75 - 0.4e1*_t130*_t148*_t60 - _t139*_t151 - _t142*_t151 - _t146*_t147 - _t147*_t149 - _t150*_t84 - _t150*_t87 - _t152*_t89 - _t51*((0.15e2 / 0.8e1)*_t112 + (0.33e2 / 0.4e1)*_t68)) - _t50*_t57 + _t59*_t92;
  const double v4rho3lapl_0 = _t41*((0.64e2 / 0.3e1)*_hc1[2]*_hc2[1]*_hc3[2]*_t13*_t33*_t9 + (0.64e2 / 0.3e1)*_hc2[2]*_hc3[2]*_t13*_t33*_t62*_t9 - _hc3[2]*_t158 - _t153*_t93 - _t154*_t155 - _t156*_t157 - _t159*_t160 - _t159*_t96) + _t59*_t98 + (0.2e1 / 0.3e1)*_t70*_t94;
  const double v4rho3tau_0 = _t101*_t59 + _t41*((0.64e2 / 0.3e1)*_hc1[2]*_hc2[1]*_hc3[1]*_t13*_t33*_t9 + (0.64e2 / 0.3e1)*_hc2[2]*_hc3[1]*_t13*_t33*_t62*_t9 - _hc3[1]*_t158 - _t100*_t152 + (0.1e1 / 0.2e1)*_t11*_t144*_t55*_t78 + (0.2e1 / 0.3e1)*_t11*_t39*my_piecewise3(_t15, _t65, 0.96e2*_t88) - _t153*_t53 - _t154*_t161 - _t157*_t162 - _t159*_t163 - _t159*_t99 - _t164*_t75) - _t56*_t57;
  const double v4rho2sigma2_0 = _t111*_t80 + _t41*((0.2e1 / 0.3e1)*_hc1[2]*_hc2[1]*_hc4[3]*_t108*_t2*_t3*_t33*_t9 + (0.2e1 / 0.3e1)*_hc2[2]*_hc4[3]*_t108*_t2*_t3*_t33*_t62*_t9 - _t102*_t106*_t169*_t26 + (0.1e1 / 0.2e1)*_t109*_t11*_t144*_t38 - _t165*_t61 - _t165*_t64 - _t166*_t84 - _t166*_t87 - _t167*_t168 - _t168*_t170 - _t171*_t49*_t89 - _t51*((0.3e1 / 0.8e1)*_hc4[3]*_t108*_t2*_t31 - _t103*_t36));
  const double v4rho2sigmalapl_0 = _t114*_t80 + _t41*((0.16e2 / 0.3e1)*_hc1[2]*_hc2[1]*_hc3[2]*_hc4[3]*_t138*_t2*_t46*_t9 + (0.16e2 / 0.3e1)*_hc2[2]*_hc3[2]*_hc4[3]*_t138*_t2*_t46*_t62*_t9 - _t113*_t174 - _t128*_t173 - _t133*_t173 - _t160*_t172 - _t172*_t96);
  const double v4rho2sigmatau_0 = _t117*_t80 + _t41*((0.16e2 / 0.3e1)*_hc1[2]*_hc2[1]*_hc3[1]*_hc4[3]*_t138*_t2*_t46*_t9 + (0.16e2 / 0.3e1)*_hc2[2]*_hc3[1]*_hc4[3]*_t138*_t2*_t46*_t62*_t9 - _t100*_t116 + (0.1e1 / 0.2e1)*_t11*_t144*_t38*_t49*_t55 - _t115*_t174 - _t128*_t176 - _t133*_t176 - _t163*_t172 - _t164*_t89 - _t172*_t99);
  const double v4rho2lapl2_0 = -_t178*_t61 - _t178*_t64 + (0.1e1 / 0.2e1)*_t2*_t21*((0.128e3 / 0.3e1)*_hc1[2]*_hc2[1]*_t118*_t67*_t9 + (0.128e3 / 0.3e1)*_hc2[2]*_t118*_t62*_t67*_t9 - _t118*_t180 - _t167*_t179 - _t170*_t179);
  const double v4rho2lapltau_0 = -_t181*_t61 - _t181*_t64 + (0.1e1 / 0.2e1)*_t2*_t21*((0.128e3 / 0.3e1)*_hc1[2]*_hc2[1]*_hc3[1]*_hc3[2]*_t67*_t9 + (0.128e3 / 0.3e1)*_hc2[2]*_hc3[1]*_hc3[2]*_t62*_t67*_t9 - _t121*_t123*_t170 - _t121*_t180 - _t123*_t155*_t175);
  const double v4rho2tau2_0 = _t126*_t80 + _t41*((0.128e3 / 0.3e1)*_hc1[2]*_hc2[1]*_t122*_t67*_t9 + (0.128e3 / 0.3e1)*_hc2[2]*_t122*_t62*_t67*_t9 - _t100*_t171*_t55 + (0.1e1 / 0.2e1)*_t11*_t125*_t144*_t38 - _t122*_t180 - _t124*_t167 - _t124*_t170);
  const double v4rhosigma3_0 = _t41*(0.2e1*_hc1[1]*_hc2[1]*_hc3[9]*_t13*_t182*_t9 + 0.2e1*_hc1[2]*_hc2[1]*_t106*_t13*_t182*_t9 + 0.2e1*_hc2[2]*_t106*_t13*_t182*_t62*_t9 - 0.2e1*_t108*_t130*_t184 + (0.1e1 / 0.2e1)*_t11*_t144*(_t49 * _t49 * _t49) - _t146*_t185 - _t149*_t185 - _t183*_t84 - _t183*_t87 - _t45/xc_powr(gaa, 5, 2));
  const double v4rhosigma2lapl_0 = _t41*((0.4e1 / 0.3e1)*_hc1[2]*_hc2[1]*_hc3[2]*_hc4[3]*_t108*_t2*_t70*_t9 + (0.4e1 / 0.3e1)*_hc2[2]*_hc3[2]*_hc4[3]*_t108*_t2*_t62*_t70*_t9 - _t128*_t189 - _t131*_t189 - _t133*_t189 - _t187*_t61 - _t187*_t64);
  const double v4rhosigma2tau_0 = _t41*((0.4e1 / 0.3e1)*_hc1[2]*_hc2[1]*_hc3[1]*_hc4[3]*_t108*_t2*_t70*_t9 + (0.4e1 / 0.3e1)*_hc2[2]*_hc3[1]*_hc4[3]*_t108*_t2*_t62*_t70*_t9 + (0.1e1 / 0.2e1)*_t109*_t11*_t144*_t55 - _t128*_t192 - _t131*_t192 - _t133*_t192 - _t191*_t61 - _t191*_t64);
  const double v4rhosigmalapl2_0 = _t41*(-_t194*_t196 - _t196*_t199 - _t197*_t198);
  const double v4rhosigmalapltau_0 = _t41*(-_hc3[1]*_t195*_t200 - _t121*_t195*_t199 - _t121*_t201);
  const double v4rhosigmatau2_0 = _t41*((0.1e1 / 0.2e1)*_t11*_t125*_t144*_t49 - _t122*_t201 - _t194*_t202 - _t199*_t202);
  const double v4rholapl3_0 = -_t130*_t203*_t205 - _t194*_t204 - _t199*_t204;
  const double v4rholapl2tau_0 = -_hc3[1]*_t118*_t208 - _t118*_t162*_t207 - _t161*_t197*_t206;
  const double v4rholapltau2_0 = -_hc3[2]*_t122*_t208 - _t122*_t156*_t207 - _t122*_t200*_t206;
  const double v4rhotau3_0 = _t41*((0.1e1 / 0.2e1)*_t11*_t144*(_t55 * _t55 * _t55) - 0.64e2*_t130*_t209 - _t146*_t210 - _t149*_t210);
  if(out->v4rho4 != NULL) out->v4rho4[ip*p->dim.v4rho4 + 0] += v4rho4_0;
  if(out->v4rho3sigma != NULL) out->v4rho3sigma[ip*p->dim.v4rho3sigma + 0] += v4rho3sigma_0;
  if(out->v4rho3lapl != NULL) out->v4rho3lapl[ip*p->dim.v4rho3lapl + 0] += v4rho3lapl_0;
  if(out->v4rho3tau != NULL) out->v4rho3tau[ip*p->dim.v4rho3tau + 0] += v4rho3tau_0;
  if(out->v4rho2sigma2 != NULL) out->v4rho2sigma2[ip*p->dim.v4rho2sigma2 + 0] += v4rho2sigma2_0;
  if(out->v4rho2sigmalapl != NULL) out->v4rho2sigmalapl[ip*p->dim.v4rho2sigmalapl + 0] += v4rho2sigmalapl_0;
  if(out->v4rho2sigmatau != NULL) out->v4rho2sigmatau[ip*p->dim.v4rho2sigmatau + 0] += v4rho2sigmatau_0;
  if(out->v4rho2lapl2 != NULL) out->v4rho2lapl2[ip*p->dim.v4rho2lapl2 + 0] += v4rho2lapl2_0;
  if(out->v4rho2lapltau != NULL) out->v4rho2lapltau[ip*p->dim.v4rho2lapltau + 0] += v4rho2lapltau_0;
  if(out->v4rho2tau2 != NULL) out->v4rho2tau2[ip*p->dim.v4rho2tau2 + 0] += v4rho2tau2_0;
  if(out->v4rhosigma3 != NULL) out->v4rhosigma3[ip*p->dim.v4rhosigma3 + 0] += v4rhosigma3_0;
  if(out->v4rhosigma2lapl != NULL) out->v4rhosigma2lapl[ip*p->dim.v4rhosigma2lapl + 0] += v4rhosigma2lapl_0;
  if(out->v4rhosigma2tau != NULL) out->v4rhosigma2tau[ip*p->dim.v4rhosigma2tau + 0] += v4rhosigma2tau_0;
  if(out->v4rhosigmalapl2 != NULL) out->v4rhosigmalapl2[ip*p->dim.v4rhosigmalapl2 + 0] += v4rhosigmalapl2_0;
  if(out->v4rhosigmalapltau != NULL) out->v4rhosigmalapltau[ip*p->dim.v4rhosigmalapltau + 0] += v4rhosigmalapltau_0;
  if(out->v4rhosigmatau2 != NULL) out->v4rhosigmatau2[ip*p->dim.v4rhosigmatau2 + 0] += v4rhosigmatau2_0;
  if(out->v4rholapl3 != NULL) out->v4rholapl3[ip*p->dim.v4rholapl3 + 0] += v4rholapl3_0;
  if(out->v4rholapl2tau != NULL) out->v4rholapl2tau[ip*p->dim.v4rholapl2tau + 0] += v4rholapl2tau_0;
  if(out->v4rholapltau2 != NULL) out->v4rholapltau2[ip*p->dim.v4rholapltau2 + 0] += v4rholapltau2_0;
  if(out->v4rhotau3 != NULL) out->v4rhotau3[ip*p->dim.v4rhotau3 + 0] += v4rhotau3_0;
#endif
#else
  const double na = rho[0];
  const double nb = rho[1];
  const double gaa = sigma[0];
  const double gbb = sigma[2];
  const double la = lapl[0];
  const double lb = lapl[1];
  const double ta = tau[0];
  const double tb = tau[1];

  const double _t1 = xc_powr(gaa, 1, 2);
  const double _t2 = xc_powr(na, -3, 2);
  const double _t3 = _t1*_t2;
  const double _t4 = (0.1e1 / (na * na));
  const double _t5 = _t4*ta;
  const double _t6 = xc_powr(gbb, 1, 2);
  const double _t7 = xc_powr(nb, -3, 2);
  const double _t8 = _t6*_t7;
  const double _t9 = (0.1e1 / (nb * nb));
  const double _t10 = _t9*tb;
  const double _t11 = xc_powr(na, 1, 2);
  const double _t12 = xc_powr(M_PI, -1, 2);
  const double _t13 = (0.8e1 / 0.3e1)*_t12;
  const double _t14 = (0.1e1 / M_PI);
  const double _t15 = 0.8e1*XC_EPSILON;
  const double _t16 = 0.64e2*XC_EPSILON;
  const double _t17 = (0.1e1 / (na * na * na));
  const double _t18 = (0.1e1 / 0.8e1)*_t17;
  const double _t19 = _t18*(-_t15*gaa - _t16*na*ta - gaa + 0.8e1*na*ta) > 0;
  const double _t20 = _t18*gaa;
  const double _t21 = my_piecewise3(_t19, -_t20 + _t4*ta, _t15*(_t20 + _t5));
  const double _t22 = xc_powr(_t21, 1, 2);
  const double _t24 = xc_powr(nb, 1, 2);
  const double _t25 = (0.1e1 / (nb * nb * nb));
  const double _t26 = (0.1e1 / 0.8e1)*_t25;
  const double _t27 = _t26*(-_t15*gbb - _t16*nb*tb - gbb + 0.8e1*nb*tb) > 0;
  const double _t28 = _t26*gbb;
  const double _t29 = my_piecewise3(_t27, -_t28 + _t9*tb, _t15*(_t10 + _t28));
  const double _t30 = xc_powr(_t29, 1, 2);
  double _hc0[(_KMAX) >= 4 ? 35 : (_KMAX) >= 3 ? 20 : (_KMAX) >= 2 ? 10 : (_KMAX) >= 1 ? 4 : 1];
  XC_CAT(prhg07_C_k, _KMAX)(p, _t3, _t4*la, _t5, _hc0);
  double _hc1[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(prhg07_y_k, _KMAX)(p, _hc0[0], _hc1);
  double _hc2[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(prhg07_v_k, _KMAX)(p, _hc1[0], _hc2);
  double _hc3[(_KMAX) >= 4 ? 35 : (_KMAX) >= 3 ? 20 : (_KMAX) >= 2 ? 10 : (_KMAX) >= 1 ? 4 : 1];
  XC_CAT(prhg07_C_k, _KMAX)(p, _t8, _t9*lb, _t10, _hc3);
  double _hc4[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(prhg07_y_k, _KMAX)(p, _hc3[0], _hc4);
  double _hc5[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(prhg07_v_k, _KMAX)(p, _hc4[0], _hc5);
  const double _t23 = -_hc2[0]*_t13 + (0.4e1 / 0.3e1)*_t14*_t22;
  const double _t31 = -_hc5[0]*_t13 + (0.4e1 / 0.3e1)*_t14*_t30;
  const double vrho_0 = _t11*_t23;
  const double vrho_1 = _t24*_t31;
  if(out->vrho != NULL) out->vrho[ip*p->dim.vrho + 0] += vrho_0;
  if(out->vrho != NULL) out->vrho[ip*p->dim.vrho + 1] += vrho_1;
#if _KMAX >= 2
  const double _t32 = (0.1e1 / _t11);
  const double _t33 = (0.1e1 / 0.2e1)*_t32;
  const double _t35 = 0.2e1*_t17;
  const double _t36 = _t35*ta;
  const double _t39 = xc_powr(na, -5, 2);
  const double _t40 = (0.3e1 / 0.2e1)*_t39;
  const double _t43 = (0.1e1 / (na * na * na * na));
  const double _t44 = (0.3e1 / 0.8e1)*_t43;
  const double _t45 = _t44*gaa;
  const double _t46 = my_piecewise3(_t19, -_t36 + _t45, _t15*(-_t36 - _t45));
  const double _t47 = (0.1e1 / _t22);
  const double _t49 = (0.1e1 / _t24);
  const double _t50 = (0.1e1 / 0.2e1)*_t49;
  const double _t52 = 0.2e1*_t25;
  const double _t53 = _t52*tb;
  const double _t56 = xc_powr(nb, -5, 2);
  const double _t57 = (0.3e1 / 0.2e1)*_t56;
  const double _t60 = (0.1e1 / (nb * nb * nb * nb));
  const double _t61 = (0.3e1 / 0.8e1)*_t60;
  const double _t62 = _t61*gbb;
  const double _t63 = my_piecewise3(_t27, -_t53 + _t62, _t15*(-_t53 - _t62));
  const double _t64 = (0.1e1 / _t30);
  const double _t67 = _t12*_t2;
  const double _t69 = (0.1e1 / _t1);
  const double _t72 = XC_EPSILON*_t17;
  const double _t73 = my_piecewise3(_t19, -_t18, _t72);
  const double _t76 = _t12*_t7;
  const double _t78 = (0.1e1 / _t6);
  const double _t81 = XC_EPSILON*_t25;
  const double _t82 = my_piecewise3(_t27, -_t26, _t81);
  const double _t87 = my_piecewise3(_t19, _t4, _t15*_t4);
  const double _t90 = my_piecewise3(_t27, _t9, _t15*_t9);
  double _hc6[(_KMAX) >= 4 ? 35 : (_KMAX) >= 3 ? 20 : (_KMAX) >= 2 ? 10 : (_KMAX) >= 1 ? 4 : 1];
  XC_CAT(prhg07_C_k, _KMAX)(p, 0, 0, 0, _hc6);
  double _hc7[(_KMAX) >= 4 ? 35 : (_KMAX) >= 3 ? 20 : (_KMAX) >= 2 ? 10 : (_KMAX) >= 1 ? 4 : 1];
  XC_CAT(prhg07_C_k, _KMAX)(p, _t3, 0, 0, _hc7);
  double _hc8[(_KMAX) >= 4 ? 35 : (_KMAX) >= 3 ? 20 : (_KMAX) >= 2 ? 10 : (_KMAX) >= 1 ? 4 : 1];
  XC_CAT(prhg07_C_k, _KMAX)(p, _t8, 0, 0, _hc8);
  const double _t34 = _hc2[1]*_t13;
  const double _t37 = _hc6[2]*la;
  const double _t38 = _hc7[3]*_t1;
  const double _t41 = -_hc6[1]*_t36 - _t35*_t37 - _t38*_t40;
  const double _t42 = _hc1[1]*_t41;
  const double _t48 = (0.2e1 / 0.3e1)*_t14*_t46*_t47 - _t34*_t42;
  const double _t51 = _hc5[1]*_t13;
  const double _t54 = _hc6[2]*lb;
  const double _t55 = _hc8[3]*_t6;
  const double _t58 = -_hc6[1]*_t53 - _t52*_t54 - _t55*_t57;
  const double _t59 = _hc4[1]*_t58;
  const double _t65 = (0.2e1 / 0.3e1)*_t14*_t63*_t64 - _t51*_t59;
  const double _t66 = _hc1[1]*_hc2[1];
  const double _t68 = _t66*_t67;
  const double _t70 = _hc7[3]*_t69;
  const double _t71 = (0.4e1 / 0.3e1)*_t70;
  const double _t74 = (0.2e1 / 0.3e1)*_t14*_t47*_t73 - _t68*_t71;
  const double _t75 = _hc4[1]*_hc5[1];
  const double _t77 = _t75*_t76;
  const double _t79 = _hc8[3]*_t78;
  const double _t80 = (0.4e1 / 0.3e1)*_t79;
  const double _t83 = (0.2e1 / 0.3e1)*_t14*_t64*_t82 - _t77*_t80;
  const double _t84 = _hc1[1]*_t34;
  const double _t85 = _hc4[1]*_t51;
  const double _t86 = _hc6[1]*_t4;
  const double _t88 = (0.2e1 / 0.3e1)*_t14*_t47*_t87 - _t84*_t86;
  const double _t89 = _hc6[1]*_t9;
  const double _t91 = (0.2e1 / 0.3e1)*_t14*_t64*_t90 - _t85*_t89;
  const double v2rho2_0 = _t11*_t48 + _t23*_t33;
  const double v2rho2_2 = _t24*_t65 + _t31*_t50;
  const double v2rhosigma_0 = _t11*_t74;
  const double v2rhosigma_5 = _t24*_t83;
  const double v2rholapl_0 = -_hc6[2]*_t2*_t84;
  const double v2rholapl_3 = -_hc6[2]*_t7*_t85;
  const double v2rhotau_0 = _t11*_t88;
  const double v2rhotau_3 = _t24*_t91;
  if(out->v2rho2 != NULL) out->v2rho2[ip*p->dim.v2rho2 + 0] += v2rho2_0;
  if(out->v2rho2 != NULL) out->v2rho2[ip*p->dim.v2rho2 + 2] += v2rho2_2;
  if(out->v2rhosigma != NULL) out->v2rhosigma[ip*p->dim.v2rhosigma + 0] += v2rhosigma_0;
  if(out->v2rhosigma != NULL) out->v2rhosigma[ip*p->dim.v2rhosigma + 5] += v2rhosigma_5;
  if(out->v2rholapl != NULL) out->v2rholapl[ip*p->dim.v2rholapl + 0] += v2rholapl_0;
  if(out->v2rholapl != NULL) out->v2rholapl[ip*p->dim.v2rholapl + 3] += v2rholapl_3;
  if(out->v2rhotau != NULL) out->v2rhotau[ip*p->dim.v2rhotau + 0] += v2rhotau_0;
  if(out->v2rhotau != NULL) out->v2rhotau[ip*p->dim.v2rhotau + 3] += v2rhotau_3;
#endif
#if _KMAX >= 3
  const double _t92 = (0.1e1 / 0.4e1)*_t2;
  const double _t98 = 0.6e1*_t43;
  const double _t99 = _t98*ta;
  const double _t101 = xc_powi(na, -5);
  const double _t102 = _t101*gaa;
  const double _t103 = xc_powr(na, -7, 2);
  const double _t106 = (0.3e1 / 0.2e1)*_t101;
  const double _t107 = _t106*gaa;
  const double _t108 = my_piecewise3(_t19, -_t107 + 0.6e1*_t43*ta, _t15*(_t107 + _t99));
  const double _t109 = (_t46 * _t46);
  const double _t110 = xc_powr(_t21, -3, 2);
  const double _t111 = (0.1e1 / 0.3e1)*_t14;
  const double _t112 = _t110*_t111;
  const double _t114 = (0.1e1 / 0.4e1)*_t7;
  const double _t120 = 0.6e1*_t60;
  const double _t121 = _t120*tb;
  const double _t122 = xc_powi(nb, -5);
  const double _t123 = _t122*gbb;
  const double _t124 = xc_powr(nb, -7, 2);
  const double _t127 = (0.3e1 / 0.2e1)*_t122;
  const double _t128 = _t127*gbb;
  const double _t129 = my_piecewise3(_t27, -_t128 + 0.6e1*_t60*tb, _t15*(_t121 + _t128));
  const double _t130 = (_t63 * _t63);
  const double _t131 = xc_powr(_t29, -3, 2);
  const double _t132 = _t111*_t131;
  const double _t140 = 0.3e1*XC_EPSILON;
  const double _t141 = my_piecewise3(_t19, _t44, -_t140*_t43);
  const double _t142 = _t112*_t46;
  const double _t148 = my_piecewise3(_t27, _t61, -_t140*_t60);
  const double _t149 = _t132*_t63;
  const double _t163 = my_piecewise3(_t19, -_t35, -0.16e2*_t72);
  const double _t165 = my_piecewise3(_t27, -_t52, -0.16e2*_t81);
  const double _t167 = (0.1e1 / gaa);
  const double _t169 = (0.2e1 / 0.3e1)*_t12;
  const double _t171 = xc_powr(gaa, -3, 2);
  const double _t174 = (_t73 * _t73);
  const double _t176 = (0.1e1 / gbb);
  const double _t179 = xc_powr(gbb, -3, 2);
  const double _t182 = (_t82 * _t82);
  const double _t193 = _t112*_t73;
  const double _t196 = _t132*_t82;
  const double _t206 = (_t87 * _t87);
  const double _t209 = (_t90 * _t90);
  const double _t93 = (_t41 * _t41);
  const double _t94 = _hc1[2]*_t34;
  const double _t95 = ((_hc1[1]) * (_hc1[1]));
  const double _t96 = _hc2[2]*_t95;
  const double _t97 = _t13*_t93;
  const double _t100 = (0.9e1 / 0.4e1)*_hc6[9];
  const double _t104 = _t103*_t38;
  const double _t105 = _hc6[1]*_t99 + _t100*_t102 + (0.15e2 / 0.4e1)*_t104 + _t37*_t98;
  const double _t113 = -_t105*_t84 + (0.2e1 / 0.3e1)*_t108*_t14*_t47 - _t109*_t112 - _t93*_t94 - _t96*_t97;
  const double _t115 = (_t58 * _t58);
  const double _t116 = _hc4[2]*_t51;
  const double _t117 = ((_hc4[1]) * (_hc4[1]));
  const double _t118 = _hc5[2]*_t117;
  const double _t119 = _t115*_t13;
  const double _t125 = _t124*_t55;
  const double _t126 = _hc6[1]*_t121 + _t100*_t123 + _t120*_t54 + (0.15e2 / 0.4e1)*_t125;
  const double _t133 = -_t115*_t116 - _t118*_t119 - _t126*_t85 + (0.2e1 / 0.3e1)*_t129*_t14*_t64 - _t130*_t132;
  const double _t134 = (0.3e1 / 0.4e1)*_hc6[9];
  const double _t135 = -_t134*_t43 - 0.3e1 / 0.4e1*_t39*_t70;
  const double _t136 = _hc1[2]*_hc2[1];
  const double _t137 = _t136*_t41;
  const double _t138 = _t67*_t71;
  const double _t139 = _t41*_t96;
  const double _t143 = -_t135*_t84 - _t137*_t138 - _t138*_t139 + (0.2e1 / 0.3e1)*_t14*_t141*_t47 - _t142*_t73;
  const double _t144 = -_t134*_t60 - 0.3e1 / 0.4e1*_t56*_t79;
  const double _t145 = _hc4[2]*_hc5[1];
  const double _t146 = _t76*_t80;
  const double _t147 = _t146*_t58;
  const double _t150 = -_t118*_t147 + (0.2e1 / 0.3e1)*_t14*_t148*_t64 - _t144*_t85 - _t145*_t147 - _t149*_t82;
  const double _t151 = _hc6[2]*_t12;
  const double _t152 = (0.4e1 / 0.3e1)*_t151;
  const double _t153 = _t41*_t94;
  const double _t154 = _hc6[2]*_t4;
  const double _t155 = _t13*_t96;
  const double _t156 = _t155*_t41;
  const double _t157 = (0.16e2 / 0.3e1)*_hc1[1]*_hc2[1]*_hc6[2]*_t12*_t17 - _t153*_t154 - _t154*_t156;
  const double _t158 = _t116*_t58;
  const double _t159 = _hc6[2]*_t9;
  const double _t160 = _t118*_t13;
  const double _t161 = _t160*_t58;
  const double _t162 = (0.16e2 / 0.3e1)*_hc4[1]*_hc5[1]*_hc6[2]*_t12*_t25 - _t158*_t159 - _t159*_t161;
  const double _t164 = (0.16e2 / 0.3e1)*_hc1[1]*_hc2[1]*_hc6[1]*_t12*_t17 + (0.2e1 / 0.3e1)*_t14*_t163*_t47 - _t142*_t87 - _t153*_t86 - _t156*_t86;
  const double _t166 = (0.16e2 / 0.3e1)*_hc4[1]*_hc5[1]*_hc6[1]*_t12*_t25 + (0.2e1 / 0.3e1)*_t14*_t165*_t64 - _t149*_t90 - _t158*_t89 - _t161*_t89;
  const double _t168 = _hc6[9]*_t167;
  const double _t170 = _t168*_t169;
  const double _t172 = ((_hc7[3]) * (_hc7[3]));
  const double _t173 = _t167*_t169*_t17*_t172;
  const double _t175 = (0.2e1 / 0.3e1)*_hc1[1]*_hc2[1]*_hc7[3]*_t12*_t171*_t2 - _t112*_t174 - _t136*_t173 - _t17*_t170*_t66 - _t173*_t96;
  const double _t177 = _hc6[9]*_t176;
  const double _t178 = _t169*_t177;
  const double _t180 = ((_hc8[3]) * (_hc8[3]));
  const double _t181 = _t169*_t176*_t180*_t25;
  const double _t183 = (0.2e1 / 0.3e1)*_hc4[1]*_hc5[1]*_hc8[3]*_t12*_t179*_t7 - _t118*_t181 - _t132*_t182 - _t145*_t181 - _t178*_t25*_t75;
  const double _t184 = _t103*_t70;
  const double _t185 = _t152*_t184;
  const double _t186 = -_t136*_t185 - _t185*_t96;
  const double _t187 = _t124*_t79;
  const double _t188 = _t152*_t187;
  const double _t189 = -_t118*_t188 - _t145*_t188;
  const double _t190 = _hc6[1]*_t12;
  const double _t191 = (0.4e1 / 0.3e1)*_t190;
  const double _t192 = _t184*_t191;
  const double _t194 = -_t136*_t192 - _t192*_t96 - _t193*_t87;
  const double _t195 = _t187*_t191;
  const double _t197 = -_t118*_t195 - _t145*_t195 - _t196*_t90;
  const double _t198 = ((_hc6[2]) * (_hc6[2]));
  const double _t199 = _t103*_t198;
  const double _t200 = _t124*_t198;
  const double _t201 = _hc6[1]*_hc6[2];
  const double _t202 = _t103*_t201;
  const double _t203 = _t124*_t201;
  const double _t204 = ((_hc6[1]) * (_hc6[1]));
  const double _t205 = _t204*_t43;
  const double _t207 = -_t112*_t206 - _t155*_t205 - _t205*_t94;
  const double _t208 = _t204*_t60;
  const double _t210 = -_t116*_t208 - _t132*_t209 - _t160*_t208;
  const double v3rho3_0 = _t11*_t113 - _t23*_t92 + _t32*_t48;
  const double v3rho3_3 = -_t114*_t31 + _t133*_t24 + _t49*_t65;
  const double v3rho2sigma_0 = _t11*_t143 + _t33*_t74;
  const double v3rho2sigma_8 = _t150*_t24 + _t50*_t83;
  const double v3rho2lapl_0 = _t11*_t157 - _t152*_t39*_t66;
  const double v3rho2lapl_5 = -_t152*_t56*_t75 + _t162*_t24;
  const double v3rho2tau_0 = _t11*_t164 + _t33*_t88;
  const double v3rho2tau_5 = _t166*_t24 + _t50*_t91;
  const double v3rhosigma2_0 = _t11*_t175;
  const double v3rhosigma2_11 = _t183*_t24;
  const double v3rhosigmalapl_0 = _t11*_t186;
  const double v3rhosigmalapl_11 = _t189*_t24;
  const double v3rhosigmatau_0 = _t11*_t194;
  const double v3rhosigmatau_11 = _t197*_t24;
  const double v3rholapl2_0 = -_t155*_t199 - _t199*_t94;
  const double v3rholapl2_5 = -_t116*_t200 - _t160*_t200;
  const double v3rholapltau_0 = -_t155*_t202 - _t202*_t94;
  const double v3rholapltau_7 = -_t116*_t203 - _t160*_t203;
  const double v3rhotau2_0 = _t11*_t207;
  const double v3rhotau2_5 = _t210*_t24;
  if(out->v3rho3 != NULL) out->v3rho3[ip*p->dim.v3rho3 + 0] += v3rho3_0;
  if(out->v3rho3 != NULL) out->v3rho3[ip*p->dim.v3rho3 + 3] += v3rho3_3;
  if(out->v3rho2sigma != NULL) out->v3rho2sigma[ip*p->dim.v3rho2sigma + 0] += v3rho2sigma_0;
  if(out->v3rho2sigma != NULL) out->v3rho2sigma[ip*p->dim.v3rho2sigma + 8] += v3rho2sigma_8;
  if(out->v3rho2lapl != NULL) out->v3rho2lapl[ip*p->dim.v3rho2lapl + 0] += v3rho2lapl_0;
  if(out->v3rho2lapl != NULL) out->v3rho2lapl[ip*p->dim.v3rho2lapl + 5] += v3rho2lapl_5;
  if(out->v3rho2tau != NULL) out->v3rho2tau[ip*p->dim.v3rho2tau + 0] += v3rho2tau_0;
  if(out->v3rho2tau != NULL) out->v3rho2tau[ip*p->dim.v3rho2tau + 5] += v3rho2tau_5;
  if(out->v3rhosigma2 != NULL) out->v3rhosigma2[ip*p->dim.v3rhosigma2 + 0] += v3rhosigma2_0;
  if(out->v3rhosigma2 != NULL) out->v3rhosigma2[ip*p->dim.v3rhosigma2 + 11] += v3rhosigma2_11;
  if(out->v3rhosigmalapl != NULL) out->v3rhosigmalapl[ip*p->dim.v3rhosigmalapl + 0] += v3rhosigmalapl_0;
  if(out->v3rhosigmalapl != NULL) out->v3rhosigmalapl[ip*p->dim.v3rhosigmalapl + 11] += v3rhosigmalapl_11;
  if(out->v3rhosigmatau != NULL) out->v3rhosigmatau[ip*p->dim.v3rhosigmatau + 0] += v3rhosigmatau_0;
  if(out->v3rhosigmatau != NULL) out->v3rhosigmatau[ip*p->dim.v3rhosigmatau + 11] += v3rhosigmatau_11;
  if(out->v3rholapl2 != NULL) out->v3rholapl2[ip*p->dim.v3rholapl2 + 0] += v3rholapl2_0;
  if(out->v3rholapl2 != NULL) out->v3rholapl2[ip*p->dim.v3rholapl2 + 5] += v3rholapl2_5;
  if(out->v3rholapltau != NULL) out->v3rholapltau[ip*p->dim.v3rholapltau + 0] += v3rholapltau_0;
  if(out->v3rholapltau != NULL) out->v3rholapltau[ip*p->dim.v3rholapltau + 7] += v3rholapltau_7;
  if(out->v3rhotau2 != NULL) out->v3rhotau2[ip*p->dim.v3rhotau2 + 0] += v3rhotau2_0;
  if(out->v3rhotau2 != NULL) out->v3rhotau2[ip*p->dim.v3rhotau2 + 5] += v3rhotau2_5;
#endif
#if _KMAX >= 4
  const double _t213 = 0.8e1*_t12;
  const double _t219 = 0.24e2*_t101;
  const double _t220 = _t219*ta;
  const double _t221 = xc_powi(na, -6);
  const double _t222 = _t221*gaa;
  const double _t224 = xc_powr(na, -9, 2);
  const double _t225 = 0.12e2*_t43;
  const double _t228 = (0.15e2 / 0.2e1)*_t222;
  const double _t229 = xc_powr(_t21, -5, 2);
  const double _t230 = _t110*_t46;
  const double _t238 = 0.24e2*_t122;
  const double _t239 = _t238*tb;
  const double _t240 = xc_powi(nb, -6);
  const double _t241 = _t240*gbb;
  const double _t242 = xc_powr(nb, -9, 2);
  const double _t243 = 0.12e2*_t60;
  const double _t245 = (0.15e2 / 0.2e1)*_t241;
  const double _t246 = xc_powr(_t29, -5, 2);
  const double _t247 = _t131*_t63;
  const double _t256 = 0.12e2*XC_EPSILON;
  const double _t257 = (0.2e1 / 0.3e1)*_t14;
  const double _t258 = _t230*_t257;
  const double _t264 = _t247*_t257;
  const double _t266 = 0.16e2*_t43;
  const double _t272 = 0.16e2*_t60;
  const double _t278 = 0.48e2*XC_EPSILON;
  const double _t279 = _t112*_t87;
  const double _t281 = _t132*_t90;
  const double _t286 = _t110*_t257;
  const double _t292 = _t131*_t257;
  const double _t324 = (0.1e1 / (gaa * gaa));
  const double _t327 = (0.1e1 / 0.3e1)*_t12;
  const double _t330 = (0.1e1 / (gbb * gbb));
  const double _t335 = (0.2e1 / 0.3e1)*_t101;
  const double _t341 = (0.2e1 / 0.3e1)*_t122;
  const double _t352 = xc_powr(na, -11, 2);
  const double _t358 = xc_powr(nb, -11, 2);
  const double _t211 = (_t41 * _t41 * _t41);
  const double _t212 = _hc1[3]*_t34;
  const double _t214 = _hc1[2]*_hc2[2];
  const double _t215 = _hc1[1]*_t214;
  const double _t216 = _t213*_t215;
  const double _t217 = ((_hc1[1]) * (_hc1[1]) * (_hc1[1]))*_hc2[3];
  const double _t218 = _t13*_t217;
  const double _t223 = (0.135e3 / 0.8e1)*_hc6[9];
  const double _t226 = (0.9e1 / 0.2e1)*_hc6[9];
  const double _t227 = _hc6[1]*_t225*ta + _t102*_t226 + (0.15e2 / 0.2e1)*_t104 + _t225*_t37;
  const double _t231 = (_t58 * _t58 * _t58);
  const double _t232 = _hc4[3]*_t51;
  const double _t233 = _hc4[2]*_hc5[2];
  const double _t234 = _hc4[1]*_t233;
  const double _t235 = _t213*_t234;
  const double _t236 = ((_hc4[1]) * (_hc4[1]) * (_hc4[1]))*_hc5[3];
  const double _t237 = _t13*_t236;
  const double _t244 = _hc6[1]*_t243*tb + _t123*_t226 + (0.15e2 / 0.2e1)*_t125 + _t243*_t54;
  const double _t248 = (0.33e2 / 0.8e1)*_hc6[9];
  const double _t249 = _hc1[3]*_hc2[1];
  const double _t250 = _t138*_t93;
  const double _t251 = _t215*_t93;
  const double _t252 = 0.4e1*_t70;
  const double _t253 = _t105*_t138;
  const double _t254 = (0.3e1 / 0.2e1)*_hc6[9];
  const double _t255 = -_t254*_t43 - _t40*_t70;
  const double _t259 = _hc4[3]*_hc5[1];
  const double _t260 = _t115*_t146;
  const double _t261 = 0.4e1*_t79;
  const double _t262 = _t126*_t146;
  const double _t263 = -_t254*_t60 - _t57*_t79;
  const double _t265 = _t151*_t66;
  const double _t267 = _t212*_t93;
  const double _t268 = 0.8e1*_t151;
  const double _t269 = _t217*_t97;
  const double _t270 = _t105*_t154;
  const double _t271 = _t151*_t75;
  const double _t273 = _t115*_t232;
  const double _t274 = _t234*_t268;
  const double _t275 = _t119*_t236;
  const double _t276 = _t126*_t159;
  const double _t277 = _t105*_t86;
  const double _t280 = _t126*_t89;
  const double _t282 = _t135*_t2;
  const double _t283 = _t173*_t41;
  const double _t284 = _t214*_t42;
  const double _t285 = _t167*_t172;
  const double _t287 = _t144*_t7;
  const double _t288 = _t178*_t25*_t58;
  const double _t289 = _t181*_t58;
  const double _t290 = _t233*_t59;
  const double _t291 = _t176*_t180;
  const double _t293 = _t135*_t154;
  const double _t294 = _t185*_t41;
  const double _t295 = 0.4e1*_t151;
  const double _t296 = _t184*_t284;
  const double _t297 = _t144*_t159;
  const double _t298 = _t188*_t58;
  const double _t299 = _t187*_t290;
  const double _t300 = _t135*_t86;
  const double _t301 = _t192*_t41;
  const double _t302 = 0.4e1*_t190;
  const double _t303 = _t144*_t89;
  const double _t304 = _t195*_t58;
  const double _t305 = _t12*_t198;
  const double _t306 = (0.4e1 / 0.3e1)*_t305;
  const double _t307 = _t136*_t224;
  const double _t308 = _t224*_t96;
  const double _t309 = _t212*_t41;
  const double _t310 = _t198*_t43;
  const double _t311 = _t213*_t284;
  const double _t312 = _t218*_t41;
  const double _t313 = _t242*_t306;
  const double _t314 = _t232*_t58;
  const double _t315 = _t198*_t60;
  const double _t316 = _t213*_t290;
  const double _t317 = _t237*_t58;
  const double _t318 = _hc6[1]*_t152;
  const double _t319 = _t201*_t43;
  const double _t320 = _hc6[1]*_t151;
  const double _t321 = 0.8e1*_t320;
  const double _t322 = _t242*_t318;
  const double _t323 = _t201*_t60;
  const double _t325 = _hc6[9]*_t12;
  const double _t326 = _hc7[3]*_t171*_t325;
  const double _t328 = ((_hc7[3]) * (_hc7[3]) * (_hc7[3]))*_t171*_t224;
  const double _t329 = _t327*_t328;
  const double _t331 = _hc8[3]*_t179;
  const double _t332 = _t242*_t325;
  const double _t333 = ((_hc8[3]) * (_hc8[3]) * (_hc8[3]))*_t179*_t242;
  const double _t334 = _t327*_t333;
  const double _t336 = _t168*_t335;
  const double _t337 = _t285*_t335;
  const double _t338 = _t151*_t337;
  const double _t339 = 0.2e1*_t151;
  const double _t340 = _t101*_t215*_t285;
  const double _t342 = _t151*_t341;
  const double _t343 = _t177*_t342;
  const double _t344 = _t291*_t342;
  const double _t345 = _t122*_t234*_t291;
  const double _t346 = _t190*_t336;
  const double _t347 = _t190*_t337;
  const double _t348 = 0.2e1*_t190;
  const double _t349 = _t190*_t341;
  const double _t350 = _t177*_t349;
  const double _t351 = _t291*_t349;
  const double _t353 = _t249*_t352;
  const double _t354 = _t306*_t70;
  const double _t355 = _t215*_t352;
  const double _t356 = _t252*_t355;
  const double _t357 = _t217*_t352;
  const double _t359 = _t259*_t358;
  const double _t360 = _t306*_t79;
  const double _t361 = _t234*_t358;
  const double _t362 = _t261*_t361;
  const double _t363 = _t236*_t358;
  const double _t364 = _t318*_t70;
  const double _t365 = _t318*_t79;
  const double _t366 = _t12*_t204;
  const double _t367 = _t366*_t71;
  const double _t368 = _t366*_t80;
  const double _t369 = ((_hc6[2]) * (_hc6[2]) * (_hc6[2]));
  const double _t370 = _t352*_t369;
  const double _t371 = _t358*_t369;
  const double _t372 = _hc6[1]*_t198;
  const double _t373 = _t212*_t352;
  const double _t374 = 0.8e1*_t190*_t198;
  const double _t375 = _t218*_t352;
  const double _t376 = _t358*_t372;
  const double _t377 = _hc6[2]*_t204;
  const double _t378 = _t358*_t377;
  const double _t379 = ((_hc6[1]) * (_hc6[1]) * (_hc6[1]));
  const double _t380 = _t221*_t379;
  const double _t381 = _t240*_t379;
  const double v4rho4_0 = _t11*(-_t105*_t153 - _t105*_t156 - _t108*_t14*_t230 + (0.1e1 / 0.2e1)*_t14*_t229*(_t46 * _t46 * _t46) + (0.2e1 / 0.3e1)*_t14*_t47*my_piecewise3(_t19, -_t220 + _t228, _t15*(-_t220 - _t228)) - _t153*_t227 - _t156*_t227 - _t211*_t212 - _t211*_t216 - _t211*_t218 - _t84*(-_hc6[1]*_t220 - _t219*_t37 - _t222*_t223 - 0.105e3 / 0.8e1*_t224*_t38)) + (0.3e1 / 0.2e1)*_t113*_t32 - 0.3e1 / 0.4e1*_t2*_t48 + (0.3e1 / 0.8e1)*_t23*_t39;
  const double v4rho4_4 = (0.3e1 / 0.2e1)*_t133*_t49 + _t24*(-_t126*_t158 - _t126*_t161 - _t129*_t14*_t247 + (0.1e1 / 0.2e1)*_t14*_t246*(_t63 * _t63 * _t63) + (0.2e1 / 0.3e1)*_t14*_t64*my_piecewise3(_t27, -_t239 + _t245, _t15*(-_t239 - _t245)) - _t158*_t244 - _t161*_t244 - _t231*_t232 - _t231*_t235 - _t231*_t237 - _t85*(-_hc6[1]*_t239 - _t223*_t241 - _t238*_t54 - 0.105e3 / 0.8e1*_t242*_t55)) + (0.3e1 / 0.8e1)*_t31*_t56 - 0.3e1 / 0.4e1*_t65*_t7;
  const double v4rho3sigma_0 = _t11*(-_t108*_t193 + (0.1e1 / 0.2e1)*_t109*_t14*_t229*_t73 - _t136*_t253 + (0.2e1 / 0.3e1)*_t14*_t47*my_piecewise3(_t19, -_t106, _t101*_t256) - _t141*_t258 - _t153*_t255 - _t156*_t255 - _t217*_t250 - _t249*_t250 - _t251*_t252*_t67 - _t253*_t96 - _t84*(_t101*_t248 + (0.15e2 / 0.8e1)*_t184)) + _t143*_t32 - _t74*_t92;
  const double v4rho3sigma_11 = -_t114*_t83 + _t150*_t49 + _t24*(-_t115*_t234*_t261*_t76 - _t118*_t262 - _t129*_t196 + (0.1e1 / 0.2e1)*_t130*_t14*_t246*_t82 + (0.2e1 / 0.3e1)*_t14*_t64*my_piecewise3(_t27, -_t127, _t122*_t256) - _t145*_t262 - _t148*_t264 - _t158*_t263 - _t161*_t263 - _t236*_t260 - _t259*_t260 - _t85*(_t122*_t248 + (0.15e2 / 0.8e1)*_t187));
  const double v4rho3lapl_0 = (0.2e1 / 0.3e1)*_t103*_t265 + _t11*((0.32e2 / 0.3e1)*_hc1[2]*_hc2[1]*_hc6[2]*_t12*_t17*_t41 + (0.32e2 / 0.3e1)*_hc2[2]*_hc6[2]*_t12*_t17*_t41*_t95 - _t154*_t267 - _t154*_t269 - _t155*_t270 - _t251*_t268*_t4 - _t265*_t266 - _t270*_t94) + _t157*_t32;
  const double v4rho3lapl_7 = (0.2e1 / 0.3e1)*_t124*_t271 + _t162*_t49 + _t24*((0.32e2 / 0.3e1)*_hc4[2]*_hc5[1]*_hc6[2]*_t12*_t25*_t58 + (0.32e2 / 0.3e1)*_hc5[2]*_hc6[2]*_t117*_t12*_t25*_t58 - _t115*_t274*_t9 - _t116*_t276 - _t159*_t273 - _t159*_t275 - _t160*_t276 - _t271*_t272);
  const double v4rho3tau_0 = _t11*((0.32e2 / 0.3e1)*_hc1[2]*_hc2[1]*_hc6[1]*_t12*_t17*_t41 + (0.32e2 / 0.3e1)*_hc2[2]*_hc6[1]*_t12*_t17*_t41*_t95 - _t108*_t279 + (0.1e1 / 0.2e1)*_t109*_t14*_t229*_t87 + (0.2e1 / 0.3e1)*_t14*_t47*my_piecewise3(_t19, _t98, _t278*_t43) - _t155*_t277 - _t163*_t258 - _t190*_t266*_t66 - _t216*_t86*_t93 - _t267*_t86 - _t269*_t86 - _t277*_t94) + _t164*_t32 - _t88*_t92;
  const double v4rho3tau_7 = -_t114*_t91 + _t166*_t49 + _t24*((0.32e2 / 0.3e1)*_hc4[2]*_hc5[1]*_hc6[1]*_t12*_t25*_t58 + (0.32e2 / 0.3e1)*_hc5[2]*_hc6[1]*_t117*_t12*_t25*_t58 - _t115*_t235*_t89 - _t116*_t280 - _t129*_t281 + (0.1e1 / 0.2e1)*_t130*_t14*_t246*_t90 + (0.2e1 / 0.3e1)*_t14*_t64*my_piecewise3(_t27, _t120, _t278*_t60) - _t160*_t280 - _t165*_t264 - _t190*_t272*_t75 - _t273*_t89 - _t275*_t89);
  const double v4rho2sigma2_0 = _t11*((0.2e1 / 0.3e1)*_hc1[2]*_hc2[1]*_hc7[3]*_t12*_t171*_t2*_t41 + (0.2e1 / 0.3e1)*_hc2[2]*_hc7[3]*_t12*_t171*_t2*_t41*_t95 - _t12*_t284*_t285*_t35 - _t137*_t17*_t170 - _t139*_t17*_t170 + (0.1e1 / 0.2e1)*_t14*_t174*_t229*_t46 - _t141*_t286*_t73 - _t155*_t282*_t70 - _t217*_t283 - _t249*_t283 - _t282*_t70*_t94 - _t84*((0.3e1 / 0.8e1)*_hc7[3]*_t171*_t39 - _t168*_t44)) + _t175*_t33;
  const double v4rho2sigma2_17 = _t183*_t50 + _t24*((0.2e1 / 0.3e1)*_hc4[2]*_hc5[1]*_hc8[3]*_t12*_t179*_t58*_t7 + (0.2e1 / 0.3e1)*_hc5[2]*_hc8[3]*_t117*_t12*_t179*_t58*_t7 - _t116*_t287*_t79 - _t118*_t288 - _t12*_t290*_t291*_t52 + (0.1e1 / 0.2e1)*_t14*_t182*_t246*_t63 - _t145*_t288 - _t148*_t292*_t82 - _t160*_t287*_t79 - _t236*_t289 - _t259*_t289 - _t85*((0.3e1 / 0.8e1)*_hc8[3]*_t179*_t56 - _t177*_t61));
  const double v4rho2sigmalapl_0 = _t11*((0.8e1 / 0.3e1)*_hc1[2]*_hc2[1]*_hc6[2]*_hc7[3]*_t12*_t224*_t69 + (0.8e1 / 0.3e1)*_hc2[2]*_hc6[2]*_hc7[3]*_t12*_t224*_t69*_t95 - _t155*_t293 - _t217*_t294 - _t249*_t294 - _t293*_t94 - _t295*_t296) + _t186*_t33;
  const double v4rho2sigmalapl_17 = _t189*_t50 + _t24*((0.8e1 / 0.3e1)*_hc4[2]*_hc5[1]*_hc6[2]*_hc8[3]*_t12*_t242*_t78 + (0.8e1 / 0.3e1)*_hc5[2]*_hc6[2]*_hc8[3]*_t117*_t12*_t242*_t78 - _t116*_t297 - _t160*_t297 - _t236*_t298 - _t259*_t298 - _t295*_t299);
  const double v4rho2sigmatau_0 = _t11*((0.8e1 / 0.3e1)*_hc1[2]*_hc2[1]*_hc6[1]*_hc7[3]*_t12*_t224*_t69 + (0.8e1 / 0.3e1)*_hc2[2]*_hc6[1]*_hc7[3]*_t12*_t224*_t69*_t95 + (0.1e1 / 0.2e1)*_t14*_t229*_t46*_t73*_t87 - _t141*_t279 - _t155*_t300 - _t163*_t193 - _t217*_t301 - _t249*_t301 - _t296*_t302 - _t300*_t94) + _t194*_t33;
  const double v4rho2sigmatau_17 = _t197*_t50 + _t24*((0.8e1 / 0.3e1)*_hc4[2]*_hc5[1]*_hc6[1]*_hc8[3]*_t12*_t242*_t78 + (0.8e1 / 0.3e1)*_hc5[2]*_hc6[1]*_hc8[3]*_t117*_t12*_t242*_t78 - _t116*_t303 + (0.1e1 / 0.2e1)*_t14*_t246*_t63*_t82*_t90 - _t148*_t281 - _t160*_t303 - _t165*_t196 - _t236*_t304 - _t259*_t304 - _t299*_t302);
  const double v4rho2lapl2_0 = _t11*((0.32e2 / 0.3e1)*_hc1[2]*_hc2[1]*_t101*_t12*_t198 + (0.32e2 / 0.3e1)*_hc2[2]*_t101*_t12*_t198*_t95 - _t309*_t310 - _t310*_t311 - _t310*_t312) - _t306*_t307 - _t306*_t308;
  const double v4rho2lapl2_8 = -_t118*_t313 - _t145*_t313 + _t24*((0.32e2 / 0.3e1)*_hc4[2]*_hc5[1]*_t12*_t122*_t198 + (0.32e2 / 0.3e1)*_hc5[2]*_t117*_t12*_t122*_t198 - _t314*_t315 - _t315*_t316 - _t315*_t317);
  const double v4rho2lapltau_0 = _t11*((0.32e2 / 0.3e1)*_hc1[2]*_hc2[1]*_hc6[1]*_hc6[2]*_t101*_t12 + (0.32e2 / 0.3e1)*_hc2[2]*_hc6[1]*_hc6[2]*_t101*_t12*_t95 - _t284*_t321*_t43 - _t309*_t319 - _t312*_t319) - _t307*_t318 - _t308*_t318;
  const double v4rho2lapltau_11 = -_t118*_t322 - _t145*_t322 + _t24*((0.32e2 / 0.3e1)*_hc4[2]*_hc5[1]*_hc6[1]*_hc6[2]*_t12*_t122 + (0.32e2 / 0.3e1)*_hc5[2]*_hc6[1]*_hc6[2]*_t117*_t12*_t122 - _t290*_t321*_t60 - _t314*_t323 - _t317*_t323);
  const double v4rho2tau2_0 = _t11*((0.32e2 / 0.3e1)*_hc1[2]*_hc2[1]*_t101*_t12*_t204 + (0.32e2 / 0.3e1)*_hc2[2]*_t101*_t12*_t204*_t95 + (0.1e1 / 0.2e1)*_t14*_t206*_t229*_t46 - _t163*_t286*_t87 - _t205*_t309 - _t205*_t311 - _t205*_t312) + _t207*_t33;
  const double v4rho2tau2_8 = _t210*_t50 + _t24*((0.32e2 / 0.3e1)*_hc4[2]*_hc5[1]*_t12*_t122*_t204 + (0.32e2 / 0.3e1)*_hc5[2]*_t117*_t12*_t122*_t204 + (0.1e1 / 0.2e1)*_t14*_t209*_t246*_t63 - _t165*_t292*_t90 - _t208*_t314 - _t208*_t316 - _t208*_t317);
  const double v4rhosigma3_0 = _t11*(_hc1[1]*_hc2[1]*_hc6[9]*_t12*_t17*_t324 + _hc1[2]*_hc2[1]*_t12*_t17*_t172*_t324 + _hc2[2]*_t12*_t17*_t172*_t324*_t95 - _hc7[3]*_t68/xc_powr(gaa, 5, 2) - _t12*_t215*_t328 + (0.1e1 / 0.2e1)*_t14*_t229*(_t73 * _t73 * _t73) - _t217*_t329 - _t249*_t329 - _t307*_t326 - _t308*_t326);
  const double v4rhosigma3_19 = _t24*(_hc4[1]*_hc5[1]*_hc6[9]*_t12*_t25*_t330 + _hc4[2]*_hc5[1]*_t12*_t180*_t25*_t330 + _hc5[2]*_t117*_t12*_t180*_t25*_t330 - _hc8[3]*_t77/xc_powr(gbb, 5, 2) - _t118*_t331*_t332 - _t12*_t234*_t333 + (0.1e1 / 0.2e1)*_t14*_t246*(_t82 * _t82 * _t82) - _t145*_t331*_t332 - _t236*_t334 - _t259*_t334);
  const double v4rhosigma2lapl_0 = _t11*((0.2e1 / 0.3e1)*_hc1[2]*_hc2[1]*_hc6[2]*_hc7[3]*_t103*_t12*_t171 + (0.2e1 / 0.3e1)*_hc2[2]*_hc6[2]*_hc7[3]*_t103*_t12*_t171*_t95 - _t136*_t151*_t336 - _t151*_t336*_t96 - _t217*_t338 - _t249*_t338 - _t339*_t340);
  const double v4rhosigma2lapl_23 = _t24*((0.2e1 / 0.3e1)*_hc4[2]*_hc5[1]*_hc6[2]*_hc8[3]*_t12*_t124*_t179 + (0.2e1 / 0.3e1)*_hc5[2]*_hc6[2]*_hc8[3]*_t117*_t12*_t124*_t179 - _t118*_t343 - _t145*_t343 - _t236*_t344 - _t259*_t344 - _t339*_t345);
  const double v4rhosigma2tau_0 = _t11*((0.2e1 / 0.3e1)*_hc1[2]*_hc2[1]*_hc6[1]*_hc7[3]*_t103*_t12*_t171 + (0.2e1 / 0.3e1)*_hc2[2]*_hc6[1]*_hc7[3]*_t103*_t12*_t171*_t95 - _t136*_t346 + (0.1e1 / 0.2e1)*_t14*_t174*_t229*_t87 - _t217*_t347 - _t249*_t347 - _t340*_t348 - _t346*_t96);
  const double v4rhosigma2tau_23 = _t24*((0.2e1 / 0.3e1)*_hc4[2]*_hc5[1]*_hc6[1]*_hc8[3]*_t12*_t124*_t179 + (0.2e1 / 0.3e1)*_hc5[2]*_hc6[1]*_hc8[3]*_t117*_t12*_t124*_t179 - _t118*_t350 + (0.1e1 / 0.2e1)*_t14*_t182*_t246*_t90 - _t145*_t350 - _t236*_t351 - _t259*_t351 - _t345*_t348);
  const double v4rhosigmalapl2_0 = _t11*(-_t305*_t356 - _t353*_t354 - _t354*_t357);
  const double v4rhosigmalapl2_17 = _t24*(-_t305*_t362 - _t359*_t360 - _t360*_t363);
  const double v4rhosigmalapltau_0 = _t11*(-_t320*_t356 - _t353*_t364 - _t357*_t364);
  const double v4rhosigmalapltau_23 = _t24*(-_t320*_t362 - _t359*_t365 - _t363*_t365);
  const double v4rhosigmatau2_0 = _t11*((0.1e1 / 0.2e1)*_t14*_t206*_t229*_t73 - _t353*_t367 - _t356*_t366 - _t357*_t367);
  const double v4rhosigmatau2_17 = _t24*((0.1e1 / 0.2e1)*_t14*_t209*_t246*_t82 - _t359*_t368 - _t362*_t366 - _t363*_t368);
  const double v4rholapl3_0 = -_t212*_t370 - _t216*_t370 - _t218*_t370;
  const double v4rholapl3_7 = -_t232*_t371 - _t235*_t371 - _t237*_t371;
  const double v4rholapl2tau_0 = -_t355*_t374 - _t372*_t373 - _t372*_t375;
  const double v4rholapl2tau_11 = -_t232*_t376 - _t237*_t376 - _t361*_t374;
  const double v4rholapltau2_0 = -_t204*_t268*_t355 - _t373*_t377 - _t375*_t377;
  const double v4rholapltau2_11 = -_t204*_t274*_t358 - _t232*_t378 - _t237*_t378;
  const double v4rhotau3_0 = _t11*((0.1e1 / 0.2e1)*_t14*_t229*(_t87 * _t87 * _t87) - _t212*_t380 - _t216*_t380 - _t218*_t380);
  const double v4rhotau3_7 = _t24*((0.1e1 / 0.2e1)*_t14*_t246*(_t90 * _t90 * _t90) - _t232*_t381 - _t235*_t381 - _t237*_t381);
  if(out->v4rho4 != NULL) out->v4rho4[ip*p->dim.v4rho4 + 0] += v4rho4_0;
  if(out->v4rho4 != NULL) out->v4rho4[ip*p->dim.v4rho4 + 4] += v4rho4_4;
  if(out->v4rho3sigma != NULL) out->v4rho3sigma[ip*p->dim.v4rho3sigma + 0] += v4rho3sigma_0;
  if(out->v4rho3sigma != NULL) out->v4rho3sigma[ip*p->dim.v4rho3sigma + 11] += v4rho3sigma_11;
  if(out->v4rho3lapl != NULL) out->v4rho3lapl[ip*p->dim.v4rho3lapl + 0] += v4rho3lapl_0;
  if(out->v4rho3lapl != NULL) out->v4rho3lapl[ip*p->dim.v4rho3lapl + 7] += v4rho3lapl_7;
  if(out->v4rho3tau != NULL) out->v4rho3tau[ip*p->dim.v4rho3tau + 0] += v4rho3tau_0;
  if(out->v4rho3tau != NULL) out->v4rho3tau[ip*p->dim.v4rho3tau + 7] += v4rho3tau_7;
  if(out->v4rho2sigma2 != NULL) out->v4rho2sigma2[ip*p->dim.v4rho2sigma2 + 0] += v4rho2sigma2_0;
  if(out->v4rho2sigma2 != NULL) out->v4rho2sigma2[ip*p->dim.v4rho2sigma2 + 17] += v4rho2sigma2_17;
  if(out->v4rho2sigmalapl != NULL) out->v4rho2sigmalapl[ip*p->dim.v4rho2sigmalapl + 0] += v4rho2sigmalapl_0;
  if(out->v4rho2sigmalapl != NULL) out->v4rho2sigmalapl[ip*p->dim.v4rho2sigmalapl + 17] += v4rho2sigmalapl_17;
  if(out->v4rho2sigmatau != NULL) out->v4rho2sigmatau[ip*p->dim.v4rho2sigmatau + 0] += v4rho2sigmatau_0;
  if(out->v4rho2sigmatau != NULL) out->v4rho2sigmatau[ip*p->dim.v4rho2sigmatau + 17] += v4rho2sigmatau_17;
  if(out->v4rho2lapl2 != NULL) out->v4rho2lapl2[ip*p->dim.v4rho2lapl2 + 0] += v4rho2lapl2_0;
  if(out->v4rho2lapl2 != NULL) out->v4rho2lapl2[ip*p->dim.v4rho2lapl2 + 8] += v4rho2lapl2_8;
  if(out->v4rho2lapltau != NULL) out->v4rho2lapltau[ip*p->dim.v4rho2lapltau + 0] += v4rho2lapltau_0;
  if(out->v4rho2lapltau != NULL) out->v4rho2lapltau[ip*p->dim.v4rho2lapltau + 11] += v4rho2lapltau_11;
  if(out->v4rho2tau2 != NULL) out->v4rho2tau2[ip*p->dim.v4rho2tau2 + 0] += v4rho2tau2_0;
  if(out->v4rho2tau2 != NULL) out->v4rho2tau2[ip*p->dim.v4rho2tau2 + 8] += v4rho2tau2_8;
  if(out->v4rhosigma3 != NULL) out->v4rhosigma3[ip*p->dim.v4rhosigma3 + 0] += v4rhosigma3_0;
  if(out->v4rhosigma3 != NULL) out->v4rhosigma3[ip*p->dim.v4rhosigma3 + 19] += v4rhosigma3_19;
  if(out->v4rhosigma2lapl != NULL) out->v4rhosigma2lapl[ip*p->dim.v4rhosigma2lapl + 0] += v4rhosigma2lapl_0;
  if(out->v4rhosigma2lapl != NULL) out->v4rhosigma2lapl[ip*p->dim.v4rhosigma2lapl + 23] += v4rhosigma2lapl_23;
  if(out->v4rhosigma2tau != NULL) out->v4rhosigma2tau[ip*p->dim.v4rhosigma2tau + 0] += v4rhosigma2tau_0;
  if(out->v4rhosigma2tau != NULL) out->v4rhosigma2tau[ip*p->dim.v4rhosigma2tau + 23] += v4rhosigma2tau_23;
  if(out->v4rhosigmalapl2 != NULL) out->v4rhosigmalapl2[ip*p->dim.v4rhosigmalapl2 + 0] += v4rhosigmalapl2_0;
  if(out->v4rhosigmalapl2 != NULL) out->v4rhosigmalapl2[ip*p->dim.v4rhosigmalapl2 + 17] += v4rhosigmalapl2_17;
  if(out->v4rhosigmalapltau != NULL) out->v4rhosigmalapltau[ip*p->dim.v4rhosigmalapltau + 0] += v4rhosigmalapltau_0;
  if(out->v4rhosigmalapltau != NULL) out->v4rhosigmalapltau[ip*p->dim.v4rhosigmalapltau + 23] += v4rhosigmalapltau_23;
  if(out->v4rhosigmatau2 != NULL) out->v4rhosigmatau2[ip*p->dim.v4rhosigmatau2 + 0] += v4rhosigmatau2_0;
  if(out->v4rhosigmatau2 != NULL) out->v4rhosigmatau2[ip*p->dim.v4rhosigmatau2 + 17] += v4rhosigmatau2_17;
  if(out->v4rholapl3 != NULL) out->v4rholapl3[ip*p->dim.v4rholapl3 + 0] += v4rholapl3_0;
  if(out->v4rholapl3 != NULL) out->v4rholapl3[ip*p->dim.v4rholapl3 + 7] += v4rholapl3_7;
  if(out->v4rholapl2tau != NULL) out->v4rholapl2tau[ip*p->dim.v4rholapl2tau + 0] += v4rholapl2tau_0;
  if(out->v4rholapl2tau != NULL) out->v4rholapl2tau[ip*p->dim.v4rholapl2tau + 11] += v4rholapl2tau_11;
  if(out->v4rholapltau2 != NULL) out->v4rholapltau2[ip*p->dim.v4rholapltau2 + 0] += v4rholapltau2_0;
  if(out->v4rholapltau2 != NULL) out->v4rholapltau2[ip*p->dim.v4rholapltau2 + 11] += v4rholapltau2_11;
  if(out->v4rhotau3 != NULL) out->v4rhotau3[ip*p->dim.v4rhotau3 + 0] += v4rhotau3_0;
  if(out->v4rhotau3 != NULL) out->v4rhotau3[ip*p->dim.v4rhotau3 + 7] += v4rhotau3_7;
#endif
#endif
}
#endif