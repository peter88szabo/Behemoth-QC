/*
  Generated from python/lda_exc/lda_c_pmgb06.py via
  python/libxc_codegen.py with Python 3.14.6, SymPy 1.14.0.
  Do not edit -- regenerate via
  scripts/sympy2c/compile.py lda_c_pmgb06
*/

#ifndef _LDA_C_PMGB06_KERNEL_BODY
#define maple2c_order 4
#define MAPLE2C_FLAGS (XC_FLAGS_I_HAVE_EXC | XC_FLAGS_I_HAVE_VXC | XC_FLAGS_I_HAVE_FXC | XC_FLAGS_I_HAVE_KXC | XC_FLAGS_I_HAVE_LXC)

/* ---- top-level dispatch ---- */

#define _LDA_C_PMGB06_KERNEL_BODY
#define _KMAX 0
#define _LDA_C_PMGB06_HELPER_BODIES
#include "lda_c_pmgb06.c"
#undef _LDA_C_PMGB06_HELPER_BODIES
#undef _KMAX
#if XC_MAXORDER >= 1
#define _KMAX 1
#define _LDA_C_PMGB06_HELPER_BODIES
#include "lda_c_pmgb06.c"
#undef _LDA_C_PMGB06_HELPER_BODIES
#undef _KMAX
#endif
#if XC_MAXORDER >= 2
#define _KMAX 2
#define _LDA_C_PMGB06_HELPER_BODIES
#include "lda_c_pmgb06.c"
#undef _LDA_C_PMGB06_HELPER_BODIES
#undef _KMAX
#endif
#if XC_MAXORDER >= 3
#define _KMAX 3
#define _LDA_C_PMGB06_HELPER_BODIES
#include "lda_c_pmgb06.c"
#undef _LDA_C_PMGB06_HELPER_BODIES
#undef _KMAX
#endif
#if XC_MAXORDER >= 4
#define _KMAX 4
#define _LDA_C_PMGB06_HELPER_BODIES
#include "lda_c_pmgb06.c"
#undef _LDA_C_PMGB06_HELPER_BODIES
#undef _KMAX
#endif
#define _KMAX 0
#define _SPIN_UNPOL 1
#define FUNC_NAME func_exc_unpol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#define _KMAX 0
#define _SPIN_UNPOL 0
#define FUNC_NAME func_exc_pol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#if XC_MAXORDER >= 1
#define _KMAX 1
#define _SPIN_UNPOL 1
#define FUNC_NAME func_vxc_unpol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 1
#define _KMAX 1
#define _SPIN_UNPOL 0
#define FUNC_NAME func_vxc_pol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 2
#define _KMAX 2
#define _SPIN_UNPOL 1
#define FUNC_NAME func_fxc_unpol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 2
#define _KMAX 2
#define _SPIN_UNPOL 0
#define FUNC_NAME func_fxc_pol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 3
#define _KMAX 3
#define _SPIN_UNPOL 1
#define FUNC_NAME func_kxc_unpol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 3
#define _KMAX 3
#define _SPIN_UNPOL 0
#define FUNC_NAME func_kxc_pol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 4
#define _KMAX 4
#define _SPIN_UNPOL 1
#define FUNC_NAME func_lxc_unpol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#if XC_MAXORDER >= 4
#define _KMAX 4
#define _SPIN_UNPOL 0
#define FUNC_NAME func_lxc_pol
#include "lda_c_pmgb06.c"
#undef _KMAX
#undef _SPIN_UNPOL
#undef FUNC_NAME
#endif
#elif defined(_LDA_C_PMGB06_HELPER_BODIES)

/* ---- helpers (one graded body -> <name>_k<order>) ---- */

GPU_DEVICE_FUNCTION static inline void XC_CAT(opz_pow_n_gen_k, _KMAX)(const xc_func_type *p, double z, double n, double *out) {

  const double _t1 = z + 0.1e1;
  const double _t2 = _t1 <= p->zeta_threshold;
  const double _t3 = pow(p->zeta_threshold, n);
  const double _t4 = pow(_t1, n);
#if _KMAX >= 1
  const double _t5 = log(p->zeta_threshold);
  const double _t6 = log(_t1);
  const double _t7 = _t4*_t6;
  const double _t8 = (0.1e1 / _t1);
  const double _t9 = _t4*_t8;
  const double _t10 = _t9*n;
#endif
#if _KMAX >= 2
  const double _t11 = _t4*(_t6 * _t6);
  const double _t12 = _t7*_t8;
  const double _t13 = (0.1e1 / (_t1 * _t1));
  const double _t14 = _t13*_t4;
  const double _t15 = _t14*n;
  const double _t16 = (n * n);
#endif
#if _KMAX >= 3
  const double _t17 = (_t6 * _t6 * _t6);
  const double _t18 = _t11*_t8;
  const double _t19 = _t13*_t7;
  const double _t20 = _t19*n;
  const double _t21 = (0.1e1 / (_t1 * _t1 * _t1));
  const double _t22 = _t21*_t4;
  const double _t23 = 0.2e1*_t22;
  const double _t24 = (n * n * n);
  const double _t25 = 0.3e1*_t16;
  const double _t26 = _t22*_t25;
#endif
#if _KMAX >= 4
  const double _t27 = _t11*_t13;
  const double _t28 = 0.6e1*n;
  const double _t29 = _t21*_t7;
  const double _t30 = _t4/(_t1 * _t1 * _t1 * _t1);
#endif

  const double f = my_piecewise3(_t2, _t3, _t4);
  out[0] = f;
#if _KMAX >= 1
  const double df_dn = my_piecewise3(_t2, _t3*_t5, _t7);
  out[1] = df_dn;
  const double df_dz = my_piecewise3(_t2, 0, _t10);
  out[2] = df_dz;
#endif
#if _KMAX >= 2
  const double d2f_dn2 = my_piecewise3(_t2, _t3*(_t5 * _t5), _t11);
  out[3] = d2f_dn2;
  const double d2f_dz_dn = my_piecewise3(_t2, 0, _t12*n + _t9);
  out[4] = d2f_dz_dn;
  const double d2f_dz2 = my_piecewise3(_t2, 0, _t14*_t16 - _t15);
  out[5] = d2f_dz2;
#endif
#if _KMAX >= 3
  const double d3f_dn3 = my_piecewise3(_t2, _t3*(_t5 * _t5 * _t5), _t17*_t4);
  out[6] = d3f_dn3;
  const double d3f_dz_dn2 = my_piecewise3(_t2, 0, 0.2e1*_t12 + _t18*n);
  out[7] = d3f_dz_dn2;
  const double d3f_dz2_dn = my_piecewise3(_t2, 0, -_t14 + 0.2e1*_t15 + _t16*_t19 - _t20);
  out[8] = d3f_dz2_dn;
  const double d3f_dz3 = my_piecewise3(_t2, 0, _t22*_t24 + _t23*n - _t26);
  out[9] = d3f_dz3;
#endif
#if _KMAX >= 4
  const double d4f_dn4 = my_piecewise3(_t2, _t3*(_t5 * _t5 * _t5 * _t5), _t4*(_t6 * _t6 * _t6 * _t6));
  out[10] = d4f_dn4;
  const double d4f_dz_dn3 = my_piecewise3(_t2, 0, _t10*_t17 + 0.3e1*_t18);
  out[11] = d4f_dz_dn3;
  const double d4f_dz2_dn2 = my_piecewise3(_t2, 0, 0.2e1*_t14 + _t16*_t27 - 0.2e1*_t19 + 0.4e1*_t20 - _t27*n);
  out[12] = d4f_dz2_dn2;
  const double d4f_dz3_dn = my_piecewise3(_t2, 0, -_t22*_t28 + _t23 + _t24*_t29 - _t25*_t29 + _t26 + 0.2e1*_t29*n);
  out[13] = d4f_dz3_dn;
  const double d4f_dz4 = my_piecewise3(_t2, 0, 0.11e2*_t16*_t30 - 0.6e1*_t24*_t30 - _t28*_t30 + _t30*(n * n * n * n));
  out[14] = d4f_dz4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(f_zeta_k, _KMAX)(const xc_func_type *p, double z, double *out) {

  const double _t1 = (0.1e1 / (-0.2e1 + 0.2e1*M_CBRT2));
  const double _t2 = z + 0.1e1 <= p->zeta_threshold;
  const double _t3 = xc_powr(p->zeta_threshold, 4, 3) - 0.1e1;
  const double _t4 = p->zeta_threshold - 0.1e1;
  const double _t5 = z > _t4;
  const double _t6 = my_piecewise3(_t5, z, _t4);
  const double _t7 = xc_expm1((0.4e1 / 0.3e1)*xc_log1p(_t6));
  const double _t8 = 0.1e1 - z <= p->zeta_threshold;
  const double _t9 = -z;
  const double _t10 = _t9 > _t4;
  const double _t11 = my_piecewise3(_t10, _t9, _t4);
  const double _t12 = xc_expm1((0.4e1 / 0.3e1)*xc_log1p(_t11));
#if _KMAX >= 1
  const double _t13 = my_piecewise3(_t5, 0.1e1, 0);
  const double _t14 = _t6 + 0.1e1;
  const double _t15 = _t7 + 0.1e1;
  const double _t16 = my_piecewise3(_t10, -0.1e1, 0);
  const double _t17 = _t11 + 0.1e1;
  const double _t18 = _t12 + 0.1e1;
#endif

  const double f = _t1*(my_piecewise3(_t2, _t3, _t7) + my_piecewise3(_t8, _t3, _t12));
  out[0] = f;
#if _KMAX >= 1
  const double df_dz = _t1*(my_piecewise3(_t2, 0, (0.4e1 / 0.3e1)*_t13*_t15/_t14) + my_piecewise3(_t8, 0, (0.4e1 / 0.3e1)*_t16*_t18/_t17));
  out[1] = df_dz;
#endif
#if _KMAX >= 2
  const double d2f_dz2 = _t1*(my_piecewise3(_t2, 0, (0.4e1 / 0.9e1)*(_t13 * _t13)*_t15/(_t14 * _t14)) + my_piecewise3(_t8, 0, (0.4e1 / 0.9e1)*(_t16 * _t16)*_t18/(_t17 * _t17)));
  out[2] = d2f_dz2;
#endif
#if _KMAX >= 3
  const double d3f_dz3 = _t1*(my_piecewise3(_t2, 0, -0.8e1 / 0.27e2*(_t13 * _t13 * _t13)*_t15/(_t14 * _t14 * _t14)) + my_piecewise3(_t8, 0, -0.8e1 / 0.27e2*(_t16 * _t16 * _t16)*_t18/(_t17 * _t17 * _t17)));
  out[3] = d3f_dz3;
#endif
#if _KMAX >= 4
  const double d4f_dz4 = _t1*(my_piecewise3(_t2, 0, (0.40e2 / 0.81e2)*(_t13 * _t13 * _t13 * _t13)*_t15/(_t14 * _t14 * _t14 * _t14)) + my_piecewise3(_t8, 0, (0.40e2 / 0.81e2)*(_t16 * _t16 * _t16 * _t16)*_t18/(_t17 * _t17 * _t17 * _t17)));
  out[4] = d4f_dz4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(opz_pow_n_m1_k, _KMAX)(const xc_func_type *p, double z, double n, double *out) {

  const double _t1 = z + 0.1e1 <= p->zeta_threshold;
  const double _t2 = pow(p->zeta_threshold, n);
  const double _t3 = p->zeta_threshold - 0.1e1;
  const double _t4 = z > _t3;
  const double _t5 = my_piecewise3(_t4, z, _t3);
  const double _t6 = xc_log1p(_t5);
  const double _t7 = _t6*n;
  const double _t8 = xc_expm1(_t7);
#if _KMAX >= 1
  const double _t9 = log(p->zeta_threshold);
  const double _t10 = _t8 + 0.1e1;
  const double _t11 = _t10*_t6;
  const double _t12 = _t5 + 0.1e1;
  const double _t13 = my_piecewise3(_t4, 0.1e1, 0);
  const double _t14 = _t13/_t12;
  const double _t15 = _t10*_t14;
#endif
#if _KMAX >= 2
  const double _t16 = _t10*(_t6 * _t6);
  const double _t17 = (_t13 * _t13)/(_t12 * _t12);
  const double _t18 = _t10*_t17;
  const double _t19 = _t18*n;
  const double _t20 = (n * n);
#endif
#if _KMAX >= 3
  const double _t21 = _t10*(_t6 * _t6 * _t6);
  const double _t22 = 0.2e1*_t11;
  const double _t23 = _t14*_t16;
  const double _t24 = _t18*_t7;
  const double _t25 = _t17*_t20;
  const double _t26 = (_t13 * _t13 * _t13)/(_t12 * _t12 * _t12);
  const double _t27 = _t10*_t26;
  const double _t28 = 0.2e1*_t27;
  const double _t29 = (n * n * n);
  const double _t30 = _t10*_t29;
  const double _t31 = 0.3e1*_t20;
  const double _t32 = _t27*_t31;
#endif
#if _KMAX >= 4
  const double _t33 = 0.6e1*n;
  const double _t34 = _t11*_t26;
  const double _t35 = (_t13 * _t13 * _t13 * _t13)/(_t12 * _t12 * _t12 * _t12);
  const double _t36 = _t10*_t35;
#endif

  const double f = my_piecewise3(_t1, _t2 - 0.1e1, _t8);
  out[0] = f;
#if _KMAX >= 1
  const double df_dn = my_piecewise3(_t1, _t2*_t9, _t11);
  out[1] = df_dn;
  const double df_dz = my_piecewise3(_t1, 0, _t15*n);
  out[2] = df_dz;
#endif
#if _KMAX >= 2
  const double d2f_dn2 = my_piecewise3(_t1, _t2*(_t9 * _t9), _t16);
  out[3] = d2f_dn2;
  const double d2f_dz_dn = my_piecewise3(_t1, 0, _t15*_t7 + _t15);
  out[4] = d2f_dz_dn;
  const double d2f_dz2 = my_piecewise3(_t1, 0, _t18*_t20 - _t19);
  out[5] = d2f_dz2;
#endif
#if _KMAX >= 3
  const double d3f_dn3 = my_piecewise3(_t1, _t2*(_t9 * _t9 * _t9), _t21);
  out[6] = d3f_dn3;
  const double d3f_dz_dn2 = my_piecewise3(_t1, 0, _t14*_t22 + _t23*n);
  out[7] = d3f_dz_dn2;
  const double d3f_dz2_dn = my_piecewise3(_t1, 0, _t11*_t25 - _t18 + 0.2e1*_t19 - _t24);
  out[8] = d3f_dz2_dn;
  const double d3f_dz3 = my_piecewise3(_t1, 0, _t26*_t30 + _t28*n - _t32);
  out[9] = d3f_dz3;
#endif
#if _KMAX >= 4
  const double d4f_dn4 = my_piecewise3(_t1, _t2*(_t9 * _t9 * _t9 * _t9), _t10*(_t6 * _t6 * _t6 * _t6));
  out[10] = d4f_dn4;
  const double d4f_dz_dn3 = my_piecewise3(_t1, 0, _t14*_t21*n + 0.3e1*_t23);
  out[11] = d4f_dz_dn3;
  const double d4f_dz2_dn2 = my_piecewise3(_t1, 0, -_t16*_t17*n + _t16*_t25 - _t17*_t22 + 0.2e1*_t18 + 0.4e1*_t24);
  out[12] = d4f_dz2_dn2;
  const double d4f_dz3_dn = my_piecewise3(_t1, 0, -_t27*_t33 + _t28*_t7 + _t28 + _t29*_t34 - _t31*_t34 + _t32);
  out[13] = d4f_dz3_dn;
  const double d4f_dz4 = my_piecewise3(_t1, 0, 0.11e2*_t20*_t36 - 0.6e1*_t30*_t35 - _t33*_t36 + _t36*(n * n * n * n));
  out[14] = d4f_dz4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(f_pw_k, _KMAX)(const xc_func_type *p, double rs, double zeta, double *out) {

  double _hc0[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(f_zeta_k, _KMAX)(p, zeta, _hc0);
  const double _t1 = 0.01328816518*rs + 0.062181399999999998;
  const double _t2 = -_t1;
  const double _t3 = pow(rs, 1.5);
  const double _t4 = xc_powr(rs, 1, 2);
  const double _t5 = (rs * rs);
  const double _t6 = 0.10186556948*_t3 + 0.47231125997999995*_t4 + 0.030651699315999998*_t5 + 0.22308199064000001*rs;
  const double _t7 = (0.1e1 / _t6);
  const double _t8 = xc_log1p(_t7);
  const double _t9 = _t2*_t8;
  const double _t10 = 0.029729725187999999*_t3 + 0.3497952466*_t4 + 0.016775784198*_t5 + 0.12236585478000001*rs;
  const double _t11 = (0.1e1 / _t10);
  const double _t12 = xc_log1p(_t11);
  const double _t13 = -0.00375733525*rs - 0.0337738;
  const double _t14 = 0.58482236226346462*_t13;
  const double _t15 = _t12*_t14;
  const double _t16 = (zeta * zeta * zeta * zeta);
  const double _t17 = 0.0063885170359999997*rs + 0.031090699999999999;
  const double _t18 = -_t17;
  const double _t19 = 0.10465751433999999*_t3 + 0.43896648423000001*_t4 + 0.019436972918999998*_t5 + 0.19269083139000001*rs;
  const double _t20 = (0.1e1 / _t19);
  const double _t21 = xc_log1p(_t20);
  const double _t22 = _t15 + _t18*_t21 - _t9;
  const double _t23 = _t16*_t22;
#if _KMAX >= 1
  const double _t24 = _hc0[0]*_t22;
  const double _t25 = (zeta * zeta * zeta);
  const double _t26 = 0.4e1*_t25;
  const double _t27 = 0.0021973736767207854*_t12;
  const double _t28 = sqrt(rs);
  const double _t29 = (0.1e1 / _t4);
  const double _t30 = -0.15698627151*_t28 - 0.219483242115*_t29 - 0.038873945837999996*rs - 0.19269083139000001;
  const double _t31 = (0.1e1 / (_t19 * _t19));
  const double _t32 = _t20 + 0.1e1;
  const double _t33 = (0.1e1 / _t32);
  const double _t34 = -0.044594587781999998*_t28 - 0.1748976233*_t29 - 0.033551568396000001*rs - 0.12236585478000001;
  const double _t35 = (0.1e1 / (_t10 * _t10));
  const double _t36 = _t11 + 0.1e1;
  const double _t37 = (0.1e1 / _t36);
  const double _t38 = _t7 + 0.1e1;
  const double _t39 = (0.1e1 / _t38);
  const double _t40 = _t39/(_t6 * _t6);
  const double _t41 = -0.15279835421999999*_t28 - 0.23615562998999998*_t29 - 0.061303398631999996*rs - 0.22308199064000001;
  const double _t42 = _t2*_t41;
  const double _t43 = _t40*_t42 - 0.01328816518*_t8;
  const double _t44 = 0.58482236226346462*_t13*_t34*_t35*_t37 + _t18*_t30*_t31*_t33 - 0.0063885170359999997*_t21 - _t27 - _t43;
  const double _t45 = _t16*_t44;
  const double _t46 = _t35*_t37;
  const double _t47 = _t34*_t46;
  const double _t48 = _t14*_t47;
#endif
#if _KMAX >= 2
  const double _t49 = (zeta * zeta);
  const double _t50 = 0.12e2*_t49;
  const double _t51 = _t22*_t25;
  const double _t52 = 0.8e1*_hc0[1];
  const double _t53 = _hc0[0]*_t44;
  const double _t54 = 0.026576330360000001*_t40*_t41;
  const double _t55 = 0.0043947473534415708*_t47;
  const double _t56 = (0.1e1 / _t28);
  const double _t57 = xc_powr(rs, -3, 2);
  const double _t58 = -0.076399177109999994*_t56 + 0.11807781499499999*_t57 - 0.061303398631999996;
  const double _t59 = _t40*_t58;
  const double _t60 = _t2*_t59;
  const double _t61 = -0.022297293890999999*_t56 + 0.08744881165*_t57 - 0.033551568396000001;
  const double _t62 = _t46*_t61;
  const double _t63 = _t14*_t62;
  const double _t64 = (0.1e1 / (_t6 * _t6 * _t6 * _t6));
  const double _t65 = (0.1e1 / (_t38 * _t38));
  const double _t66 = (_t41 * _t41);
  const double _t67 = _t65*_t66;
  const double _t68 = _t64*_t67;
  const double _t69 = (0.1e1 / (_t10 * _t10 * _t10 * _t10));
  const double _t70 = (0.1e1 / (_t36 * _t36));
  const double _t71 = (_t34 * _t34);
  const double _t72 = _t70*_t71;
  const double _t73 = _t69*_t72;
  const double _t74 = _t14*_t73;
  const double _t75 = _t39/(_t6 * _t6 * _t6);
  const double _t76 = -0.30559670843999998*_t28 - 0.47231125997999995*_t29 - 0.12260679726399999*rs - 0.44616398128000001;
  const double _t77 = _t42*_t76;
  const double _t78 = _t75*_t77;
  const double _t79 = _t37/(_t10 * _t10 * _t10);
  const double _t80 = -0.089189175563999995*_t28 - 0.3497952466*_t29 - 0.067103136792000001*rs - 0.24473170956000001;
  const double _t81 = _t34*_t80;
  const double _t82 = _t79*_t81;
  const double _t83 = _t14*_t82;
  const double _t84 = _t31*_t33;
  const double _t85 = -0.078493135754999999*_t56 + 0.1097416210575*_t57 - 0.038873945837999996;
  const double _t86 = _t84*_t85;
  const double _t87 = 0.0021973736767207854*rs + 0.019751673498613801;
  const double _t88 = (0.1e1 / (_t19 * _t19 * _t19 * _t19));
  const double _t89 = (0.1e1 / (_t32 * _t32));
  const double _t90 = (_t30 * _t30);
  const double _t91 = _t89*_t90;
  const double _t92 = _t88*_t91;
  const double _t93 = _t2*_t64;
  const double _t94 = _t33/(_t19 * _t19 * _t19);
  const double _t95 = -0.31397254301999999*_t28 - 0.43896648423000001*_t29 - 0.077747891675999992*rs - 0.38538166278000002;
  const double _t96 = _t18*_t30;
  const double _t97 = _t95*_t96;
  const double _t98 = _t17*_t92 + _t18*_t86 - 0.012777034071999999*_t30*_t84 + _t54 - _t55 - _t60 + _t63 + _t67*_t93 + _t73*_t87 - _t78 + _t83 + _t94*_t97;
  const double _t99 = _t16*_t98;
#endif
#if _KMAX >= 3
  const double _t100 = 0.24e2*_t24;
  const double _t101 = _t22*_t49;
  const double _t102 = 0.36e2*_hc0[1];
  const double _t103 = 0.12e2*_hc0[2];
  const double _t104 = _t25*_t44;
  const double _t105 = _hc0[0]*_t98;
  const double _t106 = 0.039864495540000003*_t59;
  const double _t107 = 0.0065921210301623562*_t62;
  const double _t108 = (0.1e1 / _t3);
  const double _t109 = xc_powr(rs, -5, 2);
  const double _t110 = 0.038199588554999997*_t108 - 0.17711672249249999*_t109;
  const double _t111 = _t110*_t40;
  const double _t112 = _t111*_t2;
  const double _t113 = 0.039864495540000003*_t68;
  const double _t114 = 0.011148646945499999*_t108 - 0.13117321747499999*_t109;
  const double _t115 = _t114*_t46;
  const double _t116 = _t115*_t14;
  const double _t117 = 0.0065921210301623562*_t73;
  const double _t118 = 0.026576330360000001*rs + 0.1243628;
  const double _t119 = (_t41 * _t41 * _t41);
  const double _t120 = (0.1e1 / (_t38 * _t38 * _t38));
  const double _t121 = xc_powi(_t6, -6);
  const double _t122 = _t120*_t121;
  const double _t123 = _t119*_t122;
  const double _t124 = (_t34 * _t34 * _t34);
  const double _t125 = (0.1e1 / (_t36 * _t36 * _t36));
  const double _t126 = xc_powi(_t10, -6);
  const double _t127 = _t125*_t126;
  const double _t128 = _t124*_t127;
  const double _t129 = 1.1696447245269292*_t13;
  const double _t130 = _t128*_t129;
  const double _t131 = _t41*_t75;
  const double _t132 = 0.039864495540000003*_t131*_t76;
  const double _t133 = 0.0065921210301623562*_t82;
  const double _t134 = -0.15279835421999999*_t56 + 0.23615562998999998*_t57 - 0.12260679726399999;
  const double _t135 = _t42*_t75;
  const double _t136 = _t134*_t135;
  const double _t137 = _t64*_t65;
  const double _t138 = _t137*_t42;
  const double _t139 = _t134*_t138;
  const double _t140 = _t138*_t58;
  const double _t141 = _t75*_t76;
  const double _t142 = _t141*_t58;
  const double _t143 = 0.2e1*_t2;
  const double _t144 = _t142*_t143;
  const double _t145 = -0.044594587781999998*_t56 + 0.1748976233*_t57 - 0.067103136792000001;
  const double _t146 = _t69*_t70;
  const double _t147 = _t14*_t34;
  const double _t148 = _t146*_t147;
  const double _t149 = _t145*_t148;
  const double _t150 = _t146*_t61;
  const double _t151 = _t147*_t150;
  const double _t152 = _t145*_t79;
  const double _t153 = _t147*_t152;
  const double _t154 = _t79*_t80;
  const double _t155 = _t154*_t61;
  const double _t156 = _t129*_t155;
  const double _t157 = -0.61119341687999995*_t28 - 0.94462251995999991*_t29 - 0.24521359452799998*rs - 0.89232796256000002;
  const double _t158 = xc_powi(_t6, -5);
  const double _t159 = _t158*_t67;
  const double _t160 = _t159*_t2;
  const double _t161 = _t157*_t160;
  const double _t162 = _t160*_t76;
  const double _t163 = -0.17837835112799999*_t28 - 0.6995904932*_t29 - 0.134206273584*rs - 0.48946341912000002;
  const double _t164 = xc_powi(_t10, -5);
  const double _t165 = _t164*_t72;
  const double _t166 = _t14*_t165;
  const double _t167 = _t163*_t166;
  const double _t168 = _t166*_t80;
  const double _t169 = -0.45839506265999996*_t28 - 0.70846688996999996*_t29 - 0.18391019589599999*rs - 0.66924597192000002;
  const double _t170 = _t169*_t39;
  const double _t171 = _t170*_t64;
  const double _t172 = _t171*_t77;
  const double _t173 = -0.13378376334600001*_t28 - 0.52469286989999997*_t29 - 0.100654705188*rs - 0.36709756434000002;
  const double _t174 = _t173*_t37*_t69;
  const double _t175 = _t174*_t81;
  const double _t176 = _hc0[0]*_t14;
  const double _t177 = 0.039246567877499999*_t108 - 0.16461243158625*_t109;
  const double _t178 = _t177*_t84;
  const double _t179 = (_t30 * _t30 * _t30);
  const double _t180 = (0.1e1 / (_t32 * _t32 * _t32));
  const double _t181 = xc_powi(_t19, -6);
  const double _t182 = _t180*_t181;
  const double _t183 = _t179*_t182;
  const double _t184 = _t30*_t94;
  const double _t185 = -0.15698627151*_t56 + 0.219483242115*_t57 - 0.077747891675999992;
  const double _t186 = _t185*_t96;
  const double _t187 = _t88*_t89;
  const double _t188 = _t187*_t85;
  const double _t189 = _t94*_t95;
  const double _t190 = _t189*_t85;
  const double _t191 = 0.2e1*_t18;
  const double _t192 = -0.62794508603999999*_t28 - 0.87793296846000002*_t29 - 0.15549578335199998*rs - 0.77076332556000005;
  const double _t193 = xc_powi(_t19, -5);
  const double _t194 = _t193*_t91;
  const double _t195 = _t18*_t194;
  const double _t196 = -0.47095881452999999*_t28 - 0.65844972634499999*_t29 - 0.11662183751399999*rs - 0.57807249417000006;
  const double _t197 = _t196*_t33*_t88;
  const double _t198 = _t14*_t175;
  const double _t199 = _t106 - _t107 - _t112 - _t113 + _t116 + _t117 + _t118*_t123 + _t128*(-0.0043947473534415708*rs - 0.039503346997227602) + _t132 - _t133 - _t136 + _t139 + _t140 - _t144 - _t149 - _t151 + _t153 + _t156 + _t161 + _t162 - _t167 - _t168 - _t172 + _t178*_t18 + _t183*(-0.012777034071999999*rs - 0.062181399999999998) - 0.019165551108000001*_t184*_t95 - _t186*_t187 + _t186*_t94 - _t188*_t96 + _t190*_t191 - _t192*_t195 - _t195*_t95 + _t197*_t97 + _t198 - 0.019165551108000001*_t86 + 0.019165551108000001*_t92;
  const double _t200 = _t16*_t199;
#endif
#if _KMAX >= 4
  const double _t201 = 0.053152660720000001*_t111;
  const double _t202 = 0.0087894947068831416*_t115;
  const double _t203 = pow(rs, -2.5);
  const double _t204 = xc_powr(rs, -7, 2);
  const double _t205 = _t2*_t40*(-0.057299382832499995*_t203 + 0.44279180623124997*_t204);
  const double _t206 = 0.10630532144*_t123;
  const double _t207 = _t14*_t46*(-0.016722970418250001*_t203 + 0.32793304368749998*_t204);
  const double _t208 = 0.017578989413766283*_t128;
  const double _t209 = (_t58 * _t58)*_t65;
  const double _t210 = _t146*(_t61 * _t61);
  const double _t211 = 0.079728991080000006*rs + 0.37308839999999999;
  const double _t212 = (_t41 * _t41 * _t41 * _t41)/((_t38 * _t38 * _t38 * _t38)*xc_powi(_t6, 8));
  const double _t213 = (_t34 * _t34 * _t34 * _t34)/(xc_powi(_t10, 8)*(_t36 * _t36 * _t36 * _t36));
  const double _t214 = 0.053152660720000001*_t134;
  const double _t215 = _t137*_t41;
  const double _t216 = _t214*_t215;
  const double _t217 = 0.053152660720000001*_t215*_t58;
  const double _t218 = _t131*_t214;
  const double _t219 = 0.10630532144*_t142;
  const double _t220 = 0.0087894947068831416*_t34;
  const double _t221 = _t145*_t220;
  const double _t222 = _t146*_t221;
  const double _t223 = _t150*_t220;
  const double _t224 = _t221*_t79;
  const double _t225 = 0.017578989413766283*_t155;
  const double _t226 = _t134*_t58;
  const double _t227 = _t226*_t65*_t93;
  const double _t228 = 0.3e1*_t2;
  const double _t229 = _t226*_t228*_t75;
  const double _t230 = _t14*_t145;
  const double _t231 = _t150*_t230;
  const double _t232 = 1.7544670867903939*_t13;
  const double _t233 = _t232*_t61;
  const double _t234 = _t152*_t233;
  const double _t235 = 0.076399177109999994*_t108 - 0.35423344498499998*_t109;
  const double _t236 = _t135*_t235;
  const double _t237 = 0.032486556321720157*_t28 + 0.050209200311905303*_t29 + 0.013033754993878433*rs + 0.047429605444920545;
  const double _t238 = 0.016243278160860079*_t28 + 0.025104600155952651*_t29 + 0.0065168774969392163*rs + 0.023714802722460272;
  const double _t239 = 0.2e1*_t110*_t138;
  const double _t240 = _t138*_t235;
  const double _t241 = _t110*_t141*_t228;
  const double _t242 = _t114*_t129*_t146*_t34;
  const double _t243 = 0.022297293890999999*_t108 - 0.26234643494999998*_t109;
  const double _t244 = _t148*_t243;
  const double _t245 = _t114*_t154*_t232;
  const double _t246 = _t147*_t243*_t79;
  const double _t247 = 0.0087894947068831416*_t165;
  const double _t248 = _hc0[0]*_t163;
  const double _t249 = _hc0[0]*_t80;
  const double _t250 = -0.22919753132999998*_t56 + 0.35423344498499998*_t57 - 0.18391019589599999;
  const double _t251 = _t122*_t143*_t66;
  const double _t252 = _t250*_t251;
  const double _t253 = _t134*_t251;
  const double _t254 = _t251*_t58;
  const double _t255 = _t160*(-0.30559670843999998*_t56 + 0.47231125997999995*_t57 - 0.24521359452799998);
  const double _t256 = 0.2e1*_t134;
  const double _t257 = _t160*_t256;
  const double _t258 = -0.066891881673000003*_t56 + 0.26234643494999998*_t57 - 0.100654705188;
  const double _t259 = _t127*_t71;
  const double _t260 = _t129*_t259;
  const double _t261 = _t258*_t260;
  const double _t262 = _t145*_t260;
  const double _t263 = _t129*_t61;
  const double _t264 = _t259*_t263;
  const double _t265 = _t166*(-0.089189175563999995*_t56 + 0.3497952466*_t57 - 0.134206273584);
  const double _t266 = _t129*_t145;
  const double _t267 = _t165*_t266;
  const double _t268 = _t119*_t120*_t143/xc_powi(_t6, 7);
  const double _t269 = _t268*(-0.91679012531999993*_t28 - 1.4169337799399999*_t29 - 0.36782039179199999*rs - 1.33849194384);
  const double _t270 = _t157*_t268;
  const double _t271 = _t268*_t76;
  const double _t272 = _t124*_t125*_t129/xc_powi(_t10, 7);
  const double _t273 = _t272*(-0.26756752669200001*_t28 - 1.0493857397999999*_t29 - 0.201309410376*rs - 0.73419512868000003);
  const double _t274 = _t163*_t272;
  const double _t275 = _t272*_t80;
  const double _t276 = 0.053152660720000001*_t171*_t41*_t76;
  const double _t277 = 0.0087894947068831416*_t175;
  const double _t278 = _t250*_t39*_t64*_t77;
  const double _t279 = _t158*_t65;
  const double _t280 = _t157*_t42;
  const double _t281 = _t256*_t279*_t280;
  const double _t282 = _t134*_t279*_t77;
  const double _t283 = _t279*_t58;
  const double _t284 = _t280*_t283;
  const double _t285 = 0.2e1*_t283*_t77;
  const double _t286 = _t171*_t256*_t42;
  const double _t287 = 0.3e1*_t170*_t58*_t76*_t93;
  const double _t288 = _t266*_t34;
  const double _t289 = _t164*_t70;
  const double _t290 = _t248*_t289;
  const double _t291 = _t289*_t81;
  const double _t292 = _t230*_t291;
  const double _t293 = _t147*_t61;
  const double _t294 = _t263*_t291;
  const double _t295 = _t258*_t69;
  const double _t296 = _t37*_t81;
  const double _t297 = _t176*_t296;
  const double _t298 = _t174*_t288;
  const double _t299 = _t174*_t233;
  const double _t300 = -0.76399177109999994*_t28 - 1.1807781499499999*_t29 - 0.30651699315999997*rs - 1.1154099531999999;
  const double _t301 = _t121*_t157*_t2*_t300*_t67;
  const double _t302 = _t121*_t2*_t67*_t76;
  const double _t303 = _t300*_t302;
  const double _t304 = _t169*_t302;
  const double _t305 = -0.22297293890999997*_t28 - 0.87448811650000002*_t29 - 0.16775784197999999*rs - 0.61182927389999997;
  const double _t306 = _t126*_t163*_t305*_t72;
  const double _t307 = _t126*_t72*_t80;
  const double _t308 = _t176*_t307;
  const double _t309 = _t157*_t158*_t170*_t77;
  const double _t310 = _t163*_t164*_t173;
  const double _t311 = 0.025554068143999999*_t30;
  const double _t312 = _t18*_t185;
  const double _t313 = _t96*(0.078493135754999999*_t108 - 0.32922486317249999*_t109);
  const double _t314 = 0.3e1*_t18;
  const double _t315 = -0.235479407265*_t56 + 0.32922486317249999*_t57 - 0.11662183751399999;
  const double _t316 = _t182*_t90;
  const double _t317 = _t191*_t316;
  const double _t318 = _t179*_t180*_t191/xc_powi(_t19, 7);
  const double _t319 = _t197*_t95;
  const double _t320 = _t33*_t97;
  const double _t321 = _t163*_t289;
  const double _t322 = _t14*_t296;
  const double _t323 = _t193*_t89;
  const double _t324 = 0.2e1*_t186;
  const double _t325 = _t323*_t85;
  const double _t326 = _t14*_t307;
  const double _t327 = -0.78493135754999999*_t28 - 1.0974162105750001*_t29 - 0.19436972918999998*rs - 0.96345415695000003;
  const double _t328 = _t18*_t181*_t91;
  const double _t329 = _t328*_t95;
#endif

  const double f = -_hc0[0]*_t15 + _hc0[0]*_t23 + _t9;
  out[0] = f;
#if _KMAX >= 1
  const double df_dzeta = -_hc0[1]*_t15 + _hc0[1]*_t23 + _t24*_t26;
  out[1] = df_dzeta;
  const double df_drs = _hc0[0]*_t27 + _hc0[0]*_t45 - _hc0[0]*_t48 + _t43;
  out[2] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_dzeta2 = -_hc0[2]*_t15 + _hc0[2]*_t23 + _t24*_t50 + _t51*_t52;
  out[3] = d2f_dzeta2;
  const double d2f_drs_dzeta = _hc0[1]*_t27 + _hc0[1]*_t45 - _hc0[1]*_t48 + _t26*_t53;
  out[4] = d2f_drs_dzeta;
  const double d2f_drs2 = _hc0[0]*_t55 - _hc0[0]*_t63 + _hc0[0]*_t74 - _hc0[0]*_t83 + _hc0[0]*_t99 + _t1*_t68 - _t54 + _t60 + _t78;
  out[5] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_dzeta3 = -_hc0[3]*_t15 + _hc0[3]*_t23 + _t100*zeta + _t101*_t102 + _t103*_t51;
  out[6] = d3f_dzeta3;
  const double d3f_drs_dzeta2 = _hc0[2]*_t27 + _hc0[2]*_t45 - _hc0[2]*_t48 + _t104*_t52 + _t50*_t53;
  out[7] = d3f_drs_dzeta2;
  const double d3f_drs2_dzeta = _hc0[1]*_t55 - _hc0[1]*_t63 + _hc0[1]*_t74 - _hc0[1]*_t83 + _hc0[1]*_t99 + _t105*_t26;
  out[8] = d3f_drs2_dzeta;
  const double d3f_drs3 = _hc0[0]*_t107 - _hc0[0]*_t116 - _hc0[0]*_t117 - _hc0[0]*_t130 + _hc0[0]*_t133 + _hc0[0]*_t149 + _hc0[0]*_t151 - _hc0[0]*_t153 - _hc0[0]*_t156 + _hc0[0]*_t167 + _hc0[0]*_t168 + _hc0[0]*_t200 - _t106 + _t112 + _t113 - _t118*_t123 - _t132 + _t136 - _t139 - _t140 + _t144 - _t161 - _t162 + _t172 - _t175*_t176;
  out[9] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_dzeta4 = 0.96e2*_hc0[1]*_t22*zeta + 0.72e2*_hc0[2]*_t101 + 0.16e2*_hc0[3]*_t51 - _hc0[4]*_t15 + _hc0[4]*_t23 + _t100;
  out[10] = d4f_dzeta4;
  const double d4f_drs_dzeta3 = _hc0[3]*_t27 + _hc0[3]*_t45 - _hc0[3]*_t48 + _t102*_t44*_t49 + _t103*_t104 + 0.24e2*_t53*zeta;
  out[11] = d4f_drs_dzeta3;
  const double d4f_drs2_dzeta2 = _hc0[2]*_t55 - _hc0[2]*_t63 + _hc0[2]*_t74 - _hc0[2]*_t83 + _hc0[2]*_t99 + _t105*_t50 + _t25*_t52*_t98;
  out[12] = d4f_drs2_dzeta2;
  const double d4f_drs3_dzeta = _hc0[0]*_t199*_t26 + _hc0[1]*_t107 - _hc0[1]*_t116 - _hc0[1]*_t117 - _hc0[1]*_t130 + _hc0[1]*_t133 + _hc0[1]*_t149 + _hc0[1]*_t151 - _hc0[1]*_t153 - _hc0[1]*_t156 + _hc0[1]*_t167 + _hc0[1]*_t168 - _hc0[1]*_t198 + _hc0[1]*_t200;
  out[13] = d4f_drs3_dzeta;
  const double d4f_drs4 = 3.5089341735807877*_hc0[0]*_t13*_t213 + _hc0[0]*_t16*(-_t14*_t306 + _t159*_t237 + _t159*_t238 + _t165*(-0.0015678555730620984*_t28 - 0.0061490469369671664*_t29 - 0.0011796053312970788*rs - 0.0043021361315681648) + _t165*(-0.00078392778653104919*_t28 - 0.0030745234684835832*_t29 - 0.0005898026656485394*rs - 0.0021510680657840824) + _t17*_t187*(_t85 * _t85) - _t173*_t326 - 0.2e1*_t177*_t187*_t96 + _t177*_t189*_t314 - 0.025554068143999999*_t178 + _t18*_t84*(-0.058869851816249999*_t203 + 0.41153107896562502*_t204) - 0.051108136287999997*_t183 - 0.025554068143999999*_t184*_t185 + _t185*_t187*_t311 - 0.2e1*_t185*_t195 - _t185*_t323*_t97 - _t187*_t313 + _t188*_t311 - _t188*_t312 - 0.051108136287999997*_t190 + _t192*_t193*_t196*_t320 + _t192*_t318 - _t192*_t323*_t324 - _t192*_t325*_t96 - _t192*_t327*_t328 + _t194*(-0.016046551519356102*_t28 - 0.022434758901891044*_t29 - 0.0039735498438816684*rs - 0.019696138544256298) + _t194*(-0.0080232757596780512*_t28 - 0.011217379450945522*_t29 - 0.0019867749219408342*rs - 0.0098480692721281491) - _t195*(-0.31397254301999999*_t56 + 0.43896648423000001*_t57 - 0.15549578335199998) - _t196*_t329 + _t197*_t324 + _t201 - _t202 - _t205 + _t206 + _t207 - _t208 + _t209*_t93 + _t210*_t87 - _t211*_t212 + _t213*(0.013184242060324712*rs + 0.11851004099168281) - _t216 - _t217 + _t218 + _t219 + _t222 + _t223 - _t224 - _t225 + _t227 - _t229 - _t231 + _t234 - _t236 + _t239 + _t240 - _t241 - _t242 - _t244 + _t245 + _t246 - _t252 - _t253 - _t254 + _t255 + _t257 + _t261 + _t262 + _t264 - _t265 - _t267 - _t269 - _t270 - _t271 + _t273 + _t274 + _t275 + _t276 - _t277 - _t278 + _t281 + _t282 + _t284 + _t285 - _t286 - _t287 - _t288*_t321 - _t292 - _t293*_t321 - _t294 + _t295*_t322 + _t298 + _t299*_t80 + _t301 + _t303 + _t304 - _t305*_t326 - _t309 + _t310*_t322 - _t311*_t319 + 0.2e1*_t312*_t316 + 0.3e1*_t312*_t85*_t94 + _t313*_t94 + _t314*_t319*_t85 + _t315*_t317 + _t315*_t320*_t88 + _t317*_t85 + _t318*_t95 + _t318*(-0.94191762905999998*_t28 - 1.31689945269*_t29 - 0.23324367502799997*rs - 1.1561449883400001) - 0.2e1*_t325*_t97 - _t327*_t329 + (_t30 * _t30 * _t30 * _t30)*(0.038331102216000001*rs + 0.18654419999999999)/(xc_powi(_t19, 8)*(_t32 * _t32 * _t32 * _t32))) + _hc0[0]*_t202 - _hc0[0]*_t207 + _hc0[0]*_t208 - _hc0[0]*_t222 - _hc0[0]*_t223 + _hc0[0]*_t224 + _hc0[0]*_t225 + _hc0[0]*_t231 - _hc0[0]*_t234 + _hc0[0]*_t242 + _hc0[0]*_t244 - _hc0[0]*_t245 - _hc0[0]*_t246 - _hc0[0]*_t261 - _hc0[0]*_t262 - _hc0[0]*_t264 + _hc0[0]*_t265 + _hc0[0]*_t267 - _hc0[0]*_t273 - _hc0[0]*_t274 - _hc0[0]*_t275 + _hc0[0]*_t277 + _hc0[0]*_t292 + _hc0[0]*_t294 - _hc0[0]*_t298 + _t1*_t209*_t64 - _t159*_t237 - _t159*_t238 + _t173*_t308 + _t176*_t210 + _t176*_t306 - _t201 + _t205 - _t206 + _t211*_t212 + _t216 + _t217 - _t218 - _t219 - _t227 + _t229 + _t236 - _t239 - _t240 + _t241 - _t247*_t248 - _t247*_t249 - _t249*_t299 + _t252 + _t253 + _t254 - _t255 - _t257 + _t269 + _t270 + _t271 - _t276 + _t278 - _t281 - _t282 - _t284 - _t285 + _t286 + _t287 + _t288*_t290 + _t290*_t293 - _t295*_t297 - _t297*_t310 - _t301 - _t303 - _t304 + _t305*_t308 + _t309;
  out[14] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_g0_poly_k, _KMAX)(const xc_func_type *p, double rs, double *out) {

  const double _t1 = (rs * rs);
  const double _t2 = (rs * rs * rs);
  const double _t3 = -0.2e1 / 0.15e2*xc_powr(0.2e1, 2, 3)*M_CBRT3*(-0.3e1 + 0.6e1*M_LN2 + (M_PI * M_PI))/(M_PI * M_CBRTPI) + 0.75239999999999996;

  const double f = 0.081930000000000003*_t1 - 0.01277*_t2 + _t3*rs + 0.001859*(rs * rs * rs * rs);
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = -0.038309999999999997*_t1 + 0.0074359999999999999*_t2 + _t3 + 0.16386000000000001*rs;
  out[1] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_drs2 = 0.022308000000000001*_t1 - 0.076619999999999994*rs + 0.16386000000000001;
  out[2] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_drs3 = 0.044616000000000003*rs - 0.076619999999999994;
  out[3] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_drs4 = 0.044616000000000003;
  out[4] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_g0_k, _KMAX)(const xc_func_type *p, double rs, double *out) {

  double _hc0[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_g0_poly_k, _KMAX)(p, rs, _hc0);
  const double _t1 = _hc0[0] + 0.1e1;
  const double _t2 = exp(-0.75239999999999996*rs);
  const double _t3 = (0.1e1 / 0.2e1)*_t2;
#if _KMAX >= 1
  const double _t4 = _t1*_t2;
#endif
#if _KMAX >= 2
  const double _t5 = _hc0[1]*_t2;
#endif
#if _KMAX >= 3
  const double _t6 = _hc0[2]*_t2;
#endif

  const double f = _t1*_t3;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = _hc0[1]*_t3 - 0.37619999999999998*_t4;
  out[1] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_drs2 = _hc0[2]*_t3 + 0.28305287999999995*_t4 - 0.75239999999999996*_t5;
  out[2] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_drs3 = _hc0[3]*_t3 - 0.21296898691199995*_t4 + 0.84915863999999985*_t5 - 1.1286*_t6;
  out[3] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_drs4 = -1.5047999999999999*_hc0[3]*_t2 + _hc0[4]*_t3 + 0.16023786575258875*_t4 - 0.85187594764799979*_t5 + 1.6983172799999999*_t6;
  out[4] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_g0_m_half_k, _KMAX)(const xc_func_type *p, double rs, double *out) {

  double _hc0[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_g0_poly_k, _KMAX)(p, rs, _hc0);
  const double _t1 = xc_expm1(-0.75239999999999996*rs);
  const double _t2 = (0.1e1 / 0.2e1)*_hc0[0] + 0.1e1 / 0.2e1;
#if _KMAX >= 1
  const double _t3 = (0.1e1 / 0.2e1)*_hc0[1];
  const double _t4 = -0.75239999999999996*_t1 - 0.75239999999999996;
#endif
#if _KMAX >= 2
  const double _t5 = (0.1e1 / 0.2e1)*_hc0[2];
  const double _t6 = 0.5661057599999999*_t1 + 0.5661057599999999;
#endif
#if _KMAX >= 3
  const double _t7 = (0.1e1 / 0.2e1)*_hc0[3];
  const double _t8 = -0.42593797382399989*_t1 - 0.42593797382399989;
#endif
#if _KMAX >= 4
  const double _t9 = (0.1e1 / 0.2e1)*_hc0[4];
#endif

  const double f = (0.1e1 / 0.2e1)*_hc0[0] + _t1*_t2;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = _t1*_t3 + _t2*_t4 + _t3;
  out[1] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_drs2 = _hc0[1]*_t4 + _t1*_t5 + _t2*_t6 + _t5;
  out[2] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_drs3 = (0.3e1 / 0.2e1)*_hc0[1]*_t6 + (0.3e1 / 0.2e1)*_hc0[2]*_t4 + _t1*_t7 + _t2*_t8 + _t7;
  out[3] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_drs4 = 0.2e1*_hc0[1]*_t8 + 0.3e1*_hc0[2]*_t6 + 0.2e1*_hc0[3]*_t4 + _t1*_t9 + _t2*(0.3204757315051775*_t1 + 0.3204757315051775) + _t9;
  out[4] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_phi_k, _KMAX)(const xc_func_type *p, double n, double z, double *out) {

  const double _t1 = (0.1e1 / 0.3e1)*n;
  double _hc0[(_KMAX) >= 4 ? 15 : (_KMAX) >= 3 ? 10 : (_KMAX) >= 2 ? 6 : (_KMAX) >= 1 ? 3 : 1];
  XC_CAT(opz_pow_n_gen_k, _KMAX)(p, z, _t1, _hc0);
  double _hc1[(_KMAX) >= 4 ? 15 : (_KMAX) >= 3 ? 10 : (_KMAX) >= 2 ? 6 : (_KMAX) >= 1 ? 3 : 1];
  XC_CAT(opz_pow_n_gen_k, _KMAX)(p, -z, _t1, _hc1);

  const double f = (0.1e1 / 0.2e1)*_hc0[0] + (0.1e1 / 0.2e1)*_hc1[0];
  out[0] = f;
#if _KMAX >= 1
  const double df_dz = (0.1e1 / 0.2e1)*_hc0[2] - 0.1e1 / 0.2e1*_hc1[2];
  out[1] = df_dz;
  const double df_dn = (0.1e1 / 0.6e1)*_hc0[1] + (0.1e1 / 0.6e1)*_hc1[1];
  out[2] = df_dn;
#endif
#if _KMAX >= 2
  const double d2f_dz2 = (0.1e1 / 0.2e1)*_hc0[5] + (0.1e1 / 0.2e1)*_hc1[5];
  out[3] = d2f_dz2;
  const double d2f_dn_dz = (0.1e1 / 0.6e1)*_hc0[4] - 0.1e1 / 0.6e1*_hc1[4];
  out[4] = d2f_dn_dz;
  const double d2f_dn2 = (0.1e1 / 0.18e2)*_hc0[3] + (0.1e1 / 0.18e2)*_hc1[3];
  out[5] = d2f_dn2;
#endif
#if _KMAX >= 3
  const double d3f_dz3 = (0.1e1 / 0.2e1)*_hc0[9] - 0.1e1 / 0.2e1*_hc1[9];
  out[6] = d3f_dz3;
  const double d3f_dn_dz2 = (0.1e1 / 0.6e1)*_hc0[8] + (0.1e1 / 0.6e1)*_hc1[8];
  out[7] = d3f_dn_dz2;
  const double d3f_dn2_dz = (0.1e1 / 0.18e2)*_hc0[7] - 0.1e1 / 0.18e2*_hc1[7];
  out[8] = d3f_dn2_dz;
  const double d3f_dn3 = (0.1e1 / 0.54e2)*_hc0[6] + (0.1e1 / 0.54e2)*_hc1[6];
  out[9] = d3f_dn3;
#endif
#if _KMAX >= 4
  const double d4f_dz4 = (0.1e1 / 0.2e1)*_hc0[14] + (0.1e1 / 0.2e1)*_hc1[14];
  out[10] = d4f_dz4;
  const double d4f_dn_dz3 = (0.1e1 / 0.6e1)*_hc0[13] - 0.1e1 / 0.6e1*_hc1[13];
  out[11] = d4f_dn_dz3;
  const double d4f_dn2_dz2 = (0.1e1 / 0.18e2)*_hc0[12] + (0.1e1 / 0.18e2)*_hc1[12];
  out[12] = d4f_dn2_dz2;
  const double d4f_dn3_dz = (0.1e1 / 0.54e2)*_hc0[11] - 0.1e1 / 0.54e2*_hc1[11];
  out[13] = d4f_dn3_dz;
  const double d4f_dn4 = (0.1e1 / 0.162e3)*_hc0[10] + (0.1e1 / 0.162e3)*_hc1[10];
  out[14] = d4f_dn4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_Q_num_k, _KMAX)(const xc_func_type *p, double x, double *out) {

  const double _t1 = (x * x);
  const double _t2 = xc_powr(0.2e1, 2, 3)*M_CBRT3*(M_CBRTPI * M_CBRTPI)/(-0.4e1 + 0.4e1*M_LN2);
  const double _t3 = 3.4485100000000002 - _t2;

  const double f = _t1*_t3 + 3.91744*(x * x * x) + 5.84605*x + 0.1e1;
  out[0] = f;
#if _KMAX >= 1
  const double df_dx = 11.752320000000001*_t1 + 0.2e1*_t3*x + 5.84605;
  out[1] = df_dx;
#endif
#if _KMAX >= 2
  const double d2f_dx2 = -0.2e1*_t2 + 23.504640000000002*x + 6.8970200000000004;
  out[2] = d2f_dx2;
#endif
#if _KMAX >= 3
  const double d3f_dx3 = 23.504640000000002;
  out[3] = d3f_dx3;
#endif
#if _KMAX >= 4
  const double d4f_dx4 = 0;
  out[4] = d4f_dx4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_Q_den_k, _KMAX)(const xc_func_type *p, double x, double *out) {


  const double f = 3.4485100000000002*(x * x) + 5.84605*x + 0.1e1;
  out[0] = f;
#if _KMAX >= 1
  const double df_dx = 6.8970200000000004*x + 5.84605;
  out[1] = df_dx;
#endif
#if _KMAX >= 2
  const double d2f_dx2 = 6.8970200000000004;
  out[2] = d2f_dx2;
#endif
#if _KMAX >= 3
  const double d3f_dx3 = 0;
  out[3] = d3f_dx3;
#endif
#if _KMAX >= 4
  const double d4f_dx4 = 0;
  out[4] = d4f_dx4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_Q_k, _KMAX)(const xc_func_type *p, double x, double *out) {

  double _hc0[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_Q_den_k, _KMAX)(p, x, _hc0);
  double _hc1[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_Q_num_k, _KMAX)(p, x, _hc1);
  const double _t1 = (0.1e1 / (_hc0[0]));
  const double _t2 = -_hc0[0] + _hc1[0];
  const double _t3 = _t1*_t2;
  const double _t4 = (-0.2e1 + 0.2e1*M_LN2)/(M_PI * M_PI);
#if _KMAX >= 1
  const double _t5 = -_hc0[1] + _hc1[1];
  const double _t6 = _t1*_t5;
  const double _t7 = (0.1e1 / ((_hc0[0]) * (_hc0[0])));
  const double _t8 = _t2*_t7;
  const double _t9 = -_hc0[1]*_t8 + _t6;
  const double _t10 = _t3 + 0.1e1;
  const double _t11 = _t4/_t10;
#endif
#if _KMAX >= 2
  const double _t12 = -_t9;
  const double _t13 = _t4/(_t10 * _t10);
  const double _t14 = _t13*_t9;
  const double _t15 = -_hc0[2] + _hc1[2];
  const double _t16 = _t1*_t15;
  const double _t17 = _hc0[1]*_t7;
  const double _t18 = (0.1e1 / ((_hc0[0]) * (_hc0[0]) * (_hc0[0])));
  const double _t19 = ((_hc0[1]) * (_hc0[1]));
  const double _t20 = _t18*_t19;
  const double _t21 = _t2*_t20;
  const double _t22 = -_hc0[2]*_t8 + _t16 - 0.2e1*_t17*_t5 + 0.2e1*_t21;
#endif
#if _KMAX >= 3
  const double _t23 = 0.2e1*_hc0[1]*_t2*_t7 - 0.2e1*_t6;
  const double _t24 = (0.1e1 / (_t10 * _t10 * _t10));
  const double _t25 = _t12*_t24*_t4*_t9;
  const double _t26 = _hc0[2]*_t7;
  const double _t27 = 0.6e1*_t2;
  const double _t28 = (0.1e1 / ((_hc0[0]) * (_hc0[0]) * (_hc0[0]) * (_hc0[0])));
  const double _t29 = ((_hc0[1]) * (_hc0[1]) * (_hc0[1]))*_t28;
  const double _t30 = _hc0[1]*_hc0[2]*_t18*_t27 + _hc1[3]*_t1 - 0.3e1*_t15*_t17 + 0.6e1*_t20*_t5 - 0.3e1*_t26*_t5 - _t27*_t29;
  const double _t31 = -_t22;
  const double _t32 = _t12*_t13;
#endif
#if _KMAX >= 4
  const double _t33 = 0.3e1*_t22;
  const double _t34 = _t23*_t24*_t4;
#endif

  const double f = _t4*xc_log1p(_t3);
  out[0] = f;
#if _KMAX >= 1
  const double df_dx = _t11*_t9;
  out[1] = df_dx;
#endif
#if _KMAX >= 2
  const double d2f_dx2 = _t11*_t22 + _t12*_t14;
  out[2] = d2f_dx2;
#endif
#if _KMAX >= 3
  const double d3f_dx3 = _t11*_t30 + _t14*_t31 + 0.2e1*_t22*_t32 + _t23*_t25;
  out[3] = d3f_dx3;
#endif
#if _KMAX >= 4
  const double d4f_dx4 = _t11*(0.24e2*_hc0[1]*_hc0[2]*_t18*_t5 + 0.6e1*((_hc0[2]) * (_hc0[2]))*_t18*_t2 - 0.36e2*_hc0[2]*_t19*_t2*_t28 - 0.4e1*_hc1[3]*_t17 + 0.12e2*_t15*_t18*_t19 - 0.6e1*_t15*_t26 - 0.24e2*_t29*_t5 + 0.24e2*((_hc0[1]) * (_hc0[1]) * (_hc0[1]) * (_hc0[1]))*_t2/xc_powi((_hc0[0]), 5)) + _t12*_t33*_t34 + _t13*_t31*_t33 - _t14*_t30 + _t25*(0.4e1*_hc0[1]*_t5*_t7 + 0.2e1*_hc0[2]*_t2*_t7 - 0.2e1*_t16 - 0.4e1*_t21) + 0.3e1*_t30*_t32 + 0.2e1*_t31*_t34*_t9 + _t12*_t23*_t4*_t9*(0.3e1*_hc0[1]*_t2*_t7 - 0.3e1*_t6)/(_t10 * _t10 * _t10 * _t10);
  out[4] = d4f_dx4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_b0_k, _KMAX)(const xc_func_type *p, double rs, double *out) {


  const double f = 0.78494900000000001*rs;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = 0.78494900000000001;
  out[1] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_drs2 = 0;
  out[2] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_drs3 = 0;
  out[3] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_drs4 = 0;
  out[4] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_gpp1_k, _KMAX)(const xc_func_type *p, double rs, double *out) {

  const double _t1 = (rs * rs);
  const double _t2 = (0.1e1 / _t1);
  const double _t3 = 0.040000000000000001*_t1 + 0.43190000000000001*rs + 0.1e1;
  const double _t4 = xc_powr(0.6e1, 1, 3);
  const double _t5 = (M_CBRTPI * M_CBRTPI);
  const double _t6 = _t4*_t5;
  const double _t7 = _t6/_t3;
  const double _t8 = _t2*_t7;
  const double _t9 = 0.1e1 - 0.022669999999999999*rs;
  const double _t10 = (0.3e1 / 0.5e1)*_t9;
#if _KMAX >= 1
  const double _t11 = (0.1e1 / (rs * rs * rs));
  const double _t12 = _t11*_t7;
  const double _t13 = -0.080000000000000002*rs - 0.43190000000000001;
  const double _t14 = (0.1e1 / (_t3 * _t3));
#endif
#if _KMAX >= 2
  const double _t15 = _t14*_t6;
  const double _t16 = _t15*_t2;
  const double _t17 = (0.1e1 / (rs * rs * rs * rs));
  const double _t18 = _t17*_t7;
  const double _t19 = (0.18e2 / 0.5e1)*_t9;
  const double _t20 = _t11*_t15;
  const double _t21 = _t6/(_t3 * _t3 * _t3);
  const double _t22 = _t2*_t21;
  const double _t23 = -0.16*rs - 0.86380000000000001;
  const double _t24 = _t13*_t23;
  const double _t25 = _t22*_t24;
#endif
#if _KMAX >= 3
  const double _t26 = xc_powi(rs, -5);
  const double _t27 = _t26*_t7;
  const double _t28 = _t22*_t9;
  const double _t29 = 0.096000000000000002*_t28;
  const double _t30 = _t11*_t21;
  const double _t31 = _t24*_t30;
  const double _t32 = -0.23999999999999999*rs - 1.2957000000000001;
  const double _t33 = (0.1e1 / (_t3 * _t3 * _t3 * _t3));
#endif
#if _KMAX >= 4
  const double _t34 = _t15*_t17;
  const double _t35 = 0.0087052799999999993*_t22;
  const double _t36 = 0.76800000000000002*_t30;
  const double _t37 = _t23*_t9;
  const double _t38 = _t13*_t9;
  const double _t39 = _t2*_t33*_t6;
  const double _t40 = _t32*_t39;
  const double _t41 = _t24*_t9;
  const double _t42 = _t32*_t6;
#endif

  const double f = _t10*_t8;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = -0.6e1 / 0.5e1*_t12*_t9 + (0.3e1 / 0.5e1)*_t13*_t14*_t2*_t4*_t5*_t9 - 0.013602*_t8;
  out[1] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_drs2 = _t10*_t25 + 0.054407999999999998*_t12 - 0.027203999999999999*_t13*_t16 - 0.12e2 / 0.5e1*_t13*_t20*_t9 - 0.048000000000000001*_t16*_t9 + _t18*_t19;
  out[2] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_drs3 = 0.16322399999999998*_t11*_t13*_t14*_t4*_t5 + 0.28800000000000003*_t11*_t14*_t4*_t5*_t9 + (0.54e2 / 0.5e1)*_t13*_t14*_t17*_t4*_t5*_t9 + (0.3e1 / 0.5e1)*_t13*_t2*_t23*_t32*_t33*_t4*_t5*_t9 - _t13*_t29 + 0.0032644799999999997*_t14*_t2*_t4*_t5 - 0.244836*_t18 - _t19*_t31 - _t23*_t29 - 0.040805999999999995*_t25 - 0.72e2 / 0.5e1*_t27*_t9;
  out[3] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_drs4 = _t10*_t2*_t24*_t42*(-0.32000000000000001*rs - 1.7276)/xc_powi(_t3, 5) - 0.24e2 / 0.5e1*_t11*_t33*_t41*_t42 - 0.97934399999999999*_t13*_t34 + _t13*_t35 - 0.288e3 / 0.5e1*_t15*_t26*_t38 + (0.108e3 / 0.5e1)*_t17*_t21*_t41 - 0.026115840000000001*_t20 + _t23*_t35 - 0.054407999999999998*_t24*_t40 + 1.3057920000000001*_t27 + 0.023040000000000001*_t28 + 0.32644799999999996*_t31 - 1.7280000000000002*_t34*_t9 + _t36*_t37 + _t36*_t38 - 0.14400000000000002*_t37*_t40 - 0.192*_t38*_t40 - 0.14399999999999999*_t39*_t41 + 0.72e2*_t7*_t9/xc_powi(rs, 6);
  out[4] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_D2_k, _KMAX)(const xc_func_type *p, double rs, double *out) {

  const double _t1 = (rs * rs);
  const double _t2 = 0.67600000000000005*_t1 - 0.38800000000000001*rs;
  const double _t3 = (0.1e1 / _t1);
  const double _t4 = exp(-0.54700000000000004*rs);
  const double _t5 = _t3*_t4;
  const double _t6 = _t2*_t5;
#if _KMAX >= 1
  const double _t7 = 1.3520000000000001*rs - 0.38800000000000001;
  const double _t8 = (0.1e1 / (rs * rs * rs));
  const double _t9 = _t4*_t8;
  const double _t10 = _t2*_t9;
#endif
#if _KMAX >= 2
  const double _t11 = _t5*_t7;
  const double _t12 = _t7*_t9;
  const double _t13 = (0.1e1 / (rs * rs * rs * rs));
  const double _t14 = _t13*_t4;
  const double _t15 = _t14*_t2;
#endif
#if _KMAX >= 3
  const double _t16 = _t4/xc_powi(rs, 5);
  const double _t17 = _t16*_t2;
#endif

  const double f = _t6;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = -0.2e1*_t10 + _t3*_t4*_t7 - 0.54700000000000004*_t6;
  out[1] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_drs2 = 2.1880000000000002*_t10 - 1.0940000000000001*_t11 - 0.4e1*_t12 + 0.6e1*_t15 + 1.3520000000000001*_t5 + 0.29920900000000006*_t6;
  out[2] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_drs3 = -1.7952540000000003*_t10 + 0.18e2*_t13*_t4*_t7 - 9.8460000000000001*_t15 - 0.24e2*_t17 + 0.89762700000000017*_t3*_t4*_t7 + 6.5640000000000001*_t4*_t7*_t8 - 2.2186320000000004*_t5 - 0.16366732300000003*_t6 - 8.1120000000000001*_t9;
  out[3] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_drs4 = 1.3093385840000002*_t10 - 0.65466929200000012*_t11 - 7.1810160000000014*_t12 - 39.384*_t14*_t7 + 48.671999999999997*_t14 + 10.771524000000003*_t15 - 0.96e2*_t16*_t7 + 52.512*_t17 + 0.120e3*_t2*_t4/xc_powi(rs, 6) + 2.4271834080000008*_t5 + 0.089526025681000029*_t6 + 17.749056000000003*_t9;
  out[4] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_D3_k, _KMAX)(const xc_func_type *p, double rs, double *out) {

  const double _t1 = (rs * rs) - 4.9500000000000002*rs;
  const double _t2 = (0.1e1 / (rs * rs * rs));
  const double _t3 = exp(-0.31*rs);
  const double _t4 = _t2*_t3;
  const double _t5 = _t1*_t4;
#if _KMAX >= 1
  const double _t6 = 0.2e1*rs - 4.9500000000000002;
  const double _t7 = (0.1e1 / (rs * rs * rs * rs));
  const double _t8 = _t3*_t7;
  const double _t9 = _t1*_t8;
#endif
#if _KMAX >= 2
  const double _t10 = _t4*_t6;
  const double _t11 = _t6*_t8;
  const double _t12 = xc_powi(rs, -5);
  const double _t13 = _t12*_t3;
  const double _t14 = _t1*_t13;
#endif
#if _KMAX >= 3
  const double _t15 = _t3/xc_powi(rs, 6);
  const double _t16 = _t1*_t15;
#endif

  const double f = _t5;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = _t2*_t3*_t6 - 0.31*_t5 - 0.3e1*_t9;
  out[1] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_drs2 = -0.62*_t10 - 0.6e1*_t11 + 0.12e2*_t14 + 0.2e1*_t4 + 0.096100000000000005*_t5 + 1.8599999999999999*_t9;
  out[2] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_drs3 = 0.36e2*_t12*_t3*_t6 - 11.16*_t14 - 0.60e2*_t16 + 0.2883*_t2*_t3*_t6 + 5.5800000000000001*_t3*_t6*_t7 - 1.8599999999999999*_t4 - 0.029791000000000002*_t5 - 0.18e2*_t8 - 0.8649*_t9;
  out[3] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_drs4 = 0.360e3*_t1*_t3/xc_powi(rs, 7) - 0.11916399999999999*_t10 - 3.4596*_t11 - 44.640000000000001*_t13*_t6 + 0.144e3*_t13 + 6.9192*_t14 - 0.240e3*_t15*_t6 + 74.400000000000006*_t16 + 1.1532*_t4 + 0.0092352100000000006*_t5 + 22.32*_t8 + 0.35749200000000003*_t9;
  out[4] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_a5_k, _KMAX)(const xc_func_type *p, double rs, double z, double *out) {

  double _hc0[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_b0_k, _KMAX)(p, rs, _hc0);
  double _hc1[(_KMAX) >= 4 ? 15 : (_KMAX) >= 3 ? 10 : (_KMAX) >= 2 ? 6 : (_KMAX) >= 1 ? 3 : 1];
  XC_CAT(f_pw_k, _KMAX)(p, rs, z, _hc1);
  const double _t1 = xc_powi((_hc0[0]), 8);
#if _KMAX >= 1
  const double _t2 = xc_powi((_hc0[0]), 7)*_hc0[1];
  const double _t3 = 0.8e1*_t2;
#endif
#if _KMAX >= 2
  const double _t4 = 0.16e2*_t2;
  const double _t5 = xc_powi((_hc0[0]), 6)*((_hc0[1]) * (_hc0[1]));
  const double _t6 = 0.56e2*_t5;
#endif
#if _KMAX >= 3
  const double _t7 = 0.24e2*_t2;
  const double _t8 = xc_powi((_hc0[0]), 5)*((_hc0[1]) * (_hc0[1]) * (_hc0[1]));
  const double _t9 = 0.336e3*_t8;
  const double _t10 = 0.168e3*_t5;
#endif

  const double f = _hc1[0]*_t1;
  out[0] = f;
#if _KMAX >= 1
  const double df_dz = _hc1[1]*_t1;
  out[1] = df_dz;
  const double df_drs = _hc1[0]*_t3 + _hc1[2]*_t1;
  out[2] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_dz2 = _hc1[3]*_t1;
  out[3] = d2f_dz2;
  const double d2f_drs_dz = _hc1[1]*_t3 + _hc1[4]*_t1;
  out[4] = d2f_drs_dz;
  const double d2f_drs2 = _hc1[0]*_t6 + _hc1[2]*_t4 + _hc1[5]*_t1;
  out[5] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_dz3 = _hc1[6]*_t1;
  out[6] = d3f_dz3;
  const double d3f_drs_dz2 = _hc1[3]*_t3 + _hc1[7]*_t1;
  out[7] = d3f_drs_dz2;
  const double d3f_drs2_dz = _hc1[1]*_t6 + _hc1[4]*_t4 + _hc1[8]*_t1;
  out[8] = d3f_drs2_dz;
  const double d3f_drs3 = _hc1[0]*_t9 + _hc1[2]*_t10 + _hc1[5]*_t7 + _hc1[9]*_t1;
  out[9] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_dz4 = _hc1[10]*_t1;
  out[10] = d4f_dz4;
  const double d4f_drs_dz3 = _hc1[11]*_t1 + _hc1[6]*_t3;
  out[11] = d4f_drs_dz3;
  const double d4f_drs2_dz2 = _hc1[12]*_t1 + _hc1[3]*_t6 + _hc1[7]*_t4;
  out[12] = d4f_drs2_dz2;
  const double d4f_drs3_dz = _hc1[1]*_t9 + _hc1[13]*_t1 + _hc1[4]*_t10 + _hc1[8]*_t7;
  out[13] = d4f_drs3_dz;
  const double d4f_drs4 = 0.1680e4*((_hc0[0]) * (_hc0[0]) * (_hc0[0]) * (_hc0[0]))*((_hc0[1]) * (_hc0[1]) * (_hc0[1]) * (_hc0[1]))*_hc1[0] + _hc1[14]*_t1 + 0.1344e4*_hc1[2]*_t8 + 0.336e3*_hc1[5]*_t5 + 0.32e2*_hc1[9]*_t2;
  out[14] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(f_pw_zeta0_k, _KMAX)(const xc_func_type *p, double rs, double *out) {

  const double _t1 = 0.01328816518*rs + 0.062181399999999998;
  const double _t2 = -_t1;
  const double _t3 = pow(rs, 1.5);
  const double _t4 = xc_powr(rs, 1, 2);
  const double _t5 = 0.10186556948*_t3 + 0.47231125997999995*_t4 + 0.030651699315999998*(rs * rs) + 0.22308199064000001*rs;
  const double _t6 = (0.1e1 / _t5);
  const double _t7 = xc_log1p(_t6);
#if _KMAX >= 1
  const double _t8 = sqrt(rs);
  const double _t9 = (0.1e1 / _t4);
  const double _t10 = -0.15279835421999999*_t8 - 0.23615562998999998*_t9 - 0.061303398631999996*rs - 0.22308199064000001;
  const double _t11 = (0.1e1 / (_t5 * _t5));
  const double _t12 = _t6 + 0.1e1;
  const double _t13 = (0.1e1 / _t12);
#endif
#if _KMAX >= 2
  const double _t14 = _t11*_t13;
  const double _t15 = (0.1e1 / _t8);
  const double _t16 = xc_powr(rs, -3, 2);
  const double _t17 = -0.076399177109999994*_t15 + 0.11807781499499999*_t16 - 0.061303398631999996;
  const double _t18 = _t14*_t17;
  const double _t19 = (0.1e1 / (_t5 * _t5 * _t5 * _t5));
  const double _t20 = (0.1e1 / (_t12 * _t12));
  const double _t21 = (_t10 * _t10);
  const double _t22 = _t20*_t21;
  const double _t23 = _t19*_t22;
  const double _t24 = _t13/(_t5 * _t5 * _t5);
  const double _t25 = -0.30559670843999998*_t8 - 0.47231125997999995*_t9 - 0.12260679726399999*rs - 0.44616398128000001;
  const double _t26 = _t10*_t2;
  const double _t27 = _t25*_t26;
#endif
#if _KMAX >= 3
  const double _t28 = (0.1e1 / _t3);
  const double _t29 = xc_powr(rs, -5, 2);
  const double _t30 = 0.038199588554999997*_t28 - 0.17711672249249999*_t29;
  const double _t31 = _t14*_t30;
  const double _t32 = (_t10 * _t10 * _t10);
  const double _t33 = (0.1e1 / (_t12 * _t12 * _t12));
  const double _t34 = xc_powi(_t5, -6);
  const double _t35 = _t33*_t34;
  const double _t36 = _t32*_t35;
  const double _t37 = _t10*_t24;
  const double _t38 = -0.15279835421999999*_t15 + 0.23615562998999998*_t16 - 0.12260679726399999;
  const double _t39 = _t26*_t38;
  const double _t40 = _t19*_t20;
  const double _t41 = _t17*_t40;
  const double _t42 = _t24*_t25;
  const double _t43 = _t17*_t42;
  const double _t44 = 0.2e1*_t2;
  const double _t45 = -0.61119341687999995*_t8 - 0.94462251995999991*_t9 - 0.24521359452799998*rs - 0.89232796256000002;
  const double _t46 = xc_powi(_t5, -5);
  const double _t47 = _t22*_t46;
  const double _t48 = _t2*_t47;
  const double _t49 = -0.45839506265999996*_t8 - 0.70846688996999996*_t9 - 0.18391019589599999*rs - 0.66924597192000002;
  const double _t50 = _t13*_t19*_t49;
#endif
#if _KMAX >= 4
  const double _t51 = 0.053152660720000001*_t10;
  const double _t52 = _t2*_t38;
  const double _t53 = _t26*(0.076399177109999994*_t28 - 0.35423344498499998*_t29);
  const double _t54 = 0.3e1*_t2;
  const double _t55 = -0.22919753132999998*_t15 + 0.35423344498499998*_t16 - 0.18391019589599999;
  const double _t56 = _t21*_t35;
  const double _t57 = _t44*_t56;
  const double _t58 = _t32*_t33*_t44/xc_powi(_t5, 7);
  const double _t59 = _t25*_t50;
  const double _t60 = _t13*_t27;
  const double _t61 = _t20*_t46;
  const double _t62 = 0.2e1*_t39;
  const double _t63 = _t17*_t61;
  const double _t64 = -0.76399177109999994*_t8 - 1.1807781499499999*_t9 - 0.30651699315999997*rs - 1.1154099531999999;
  const double _t65 = _t2*_t22*_t25*_t34;
#endif

  const double f = _t2*_t7;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = _t10*_t11*_t13*_t2 - 0.01328816518*_t7;
  out[1] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_drs2 = _t1*_t23 - 0.026576330360000001*_t10*_t14 + _t18*_t2 + _t24*_t27;
  out[2] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_drs3 = -0.039864495540000003*_t18 + _t2*_t31 + 0.039864495540000003*_t23 + _t24*_t39 - 0.039864495540000003*_t25*_t37 - _t25*_t48 - _t26*_t41 + _t27*_t50 + _t36*(-0.026576330360000001*rs - 0.1243628) - _t39*_t40 + _t43*_t44 - _t45*_t48;
  out[3] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_drs4 = _t1*(_t17 * _t17)*_t40 + (_t10 * _t10 * _t10 * _t10)*(0.079728991080000006*rs + 0.37308839999999999)/((_t12 * _t12 * _t12 * _t12)*xc_powi(_t5, 8)) + _t14*_t2*(-0.057299382832499995*pow(rs, -2.5) + 0.44279180623124997/xc_powr(rs, 7, 2)) + 0.3e1*_t17*_t24*_t52 + _t17*_t54*_t59 + _t17*_t57 + _t19*_t55*_t60 - _t2*_t22*_t34*_t45*_t64 + _t24*_t53 + _t25*_t58 - 0.2e1*_t26*_t30*_t40 - _t26*_t45*_t63 - _t27*_t38*_t61 - 0.2e1*_t27*_t63 + _t30*_t42*_t54 - 0.053152660720000001*_t31 - 0.10630532144*_t36 - 0.053152660720000001*_t37*_t38 + _t38*_t40*_t51 - 0.2e1*_t38*_t48 - _t40*_t53 + _t41*_t51 - _t41*_t52 - 0.10630532144*_t43 + _t45*_t46*_t49*_t60 + _t45*_t58 - _t45*_t61*_t62 + _t47*(-0.032486556321720157*_t8 - 0.050209200311905303*_t9 - 0.013033754993878433*rs - 0.047429605444920545) + _t47*(-0.016243278160860079*_t8 - 0.025104600155952651*_t9 - 0.0065168774969392163*rs - 0.023714802722460272) - _t48*(-0.30559670843999998*_t15 + 0.47231125997999995*_t16 - 0.24521359452799998) - _t49*_t65 + _t50*_t62 - _t51*_t59 + 0.2e1*_t52*_t56 + _t55*_t57 + _t58*(-0.91679012531999993*_t8 - 1.4169337799399999*_t9 - 0.36782039179199999*rs - 1.33849194384) - _t64*_t65;
  out[4] = d4f_drs4;
#endif
}

GPU_DEVICE_FUNCTION static inline void XC_CAT(pmgb_a5_z0_k, _KMAX)(const xc_func_type *p, double rs, double *out) {

  double _hc0[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_b0_k, _KMAX)(p, rs, _hc0);
  double _hc1[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(f_pw_zeta0_k, _KMAX)(p, rs, _hc1);
  const double _t1 = xc_powi((_hc0[0]), 8);
#if _KMAX >= 1
  const double _t2 = xc_powi((_hc0[0]), 7)*_hc0[1];
#endif
#if _KMAX >= 2
  const double _t3 = xc_powi((_hc0[0]), 6)*((_hc0[1]) * (_hc0[1]));
#endif
#if _KMAX >= 3
  const double _t4 = xc_powi((_hc0[0]), 5)*((_hc0[1]) * (_hc0[1]) * (_hc0[1]));
#endif

  const double f = _hc1[0]*_t1;
  out[0] = f;
#if _KMAX >= 1
  const double df_drs = 0.8e1*_hc1[0]*_t2 + _hc1[1]*_t1;
  out[1] = df_drs;
#endif
#if _KMAX >= 2
  const double d2f_drs2 = 0.56e2*_hc1[0]*_t3 + 0.16e2*_hc1[1]*_t2 + _hc1[2]*_t1;
  out[2] = d2f_drs2;
#endif
#if _KMAX >= 3
  const double d3f_drs3 = 0.336e3*_hc1[0]*_t4 + 0.168e3*_hc1[1]*_t3 + 0.24e2*_hc1[2]*_t2 + _hc1[3]*_t1;
  out[3] = d3f_drs3;
#endif
#if _KMAX >= 4
  const double d4f_drs4 = 0.1680e4*((_hc0[0]) * (_hc0[0]) * (_hc0[0]) * (_hc0[0]))*((_hc0[1]) * (_hc0[1]) * (_hc0[1]) * (_hc0[1]))*_hc1[0] + 0.1344e4*_hc1[1]*_t4 + 0.336e3*_hc1[2]*_t3 + 0.32e2*_hc1[3]*_t2 + _hc1[4]*_t1;
  out[4] = d4f_drs4;
#endif
}

#else  /* re-inclusion: one graded body -> func_<order>_<spin> */
GPU_DEVICE_FUNCTION static inline void
FUNC_NAME(const xc_func_type *p, size_t ip, const double *rho, xc_lda_out_params *out)
{
#if _SPIN_UNPOL
  const double na = rho[0];

  const double _t1 = xc_powr(0.6e1, 1, 3);
  const double _t2 = M_CBRTPI;
  const double _t3 = (0.1e1 / _t2);
  const double _t4 = _t1*_t3;
  const double _t5 = xc_powr(na, -1, 3);
  const double _t6 = (0.1e1 / 0.2e1)*_t5;
  const double _t7 = _t4*_t6;
  const double _t8 = xc_powr(0.12e2, 1, 3);
  const double _t9 = _t3*_t8;
  const double _t10 = xc_powr(M_PI, 1, 6);
  const double _t11 = (0.1e1 / _t10);
  const double _t12 = xc_powr(0.2e1, 2, 3)*xc_powr(0.3e1, 1, 6)*_t11*p->cam_omega;
  const double _t14 = ((p->cam_omega) * (p->cam_omega));
  const double _t17 = xc_powi((p->cam_omega), 8);
  const double _t19 = xc_powr(0.2e1, 1, 2);
  const double _t20 = xc_powr(M_PI, 1, 2);
  const double _t21 = _t19*_t20;
  const double _t23 = xc_powi((p->cam_omega), 5);
  const double _t26 = xc_powi((p->cam_omega), 6);
  const double _t30 = ((p->cam_omega) * (p->cam_omega) * (p->cam_omega));
  const double _t36 = ((p->cam_omega) * (p->cam_omega) * (p->cam_omega) * (p->cam_omega));
  const double _t39 = xc_powr(0.3e1, 2, 3);
  const double _t40 = (M_PI * M_CBRTPI);
  const double _t41 = _t39*_t40;
  double _hc0[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_b0_k, _KMAX)(p, _t7, _hc0);
  double _hc1[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_g0_k, _KMAX)(p, _t7, _hc1);
  double _hc2[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_gpp1_k, _KMAX)(p, _t6*_t9, _hc2);
  double _hc3[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_D3_k, _KMAX)(p, _t7, _hc3);
  double _hc4[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(f_pw_zeta0_k, _KMAX)(p, _t7, _hc4);
  double _hc5[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_g0_m_half_k, _KMAX)(p, _t7, _hc5);
  double _hc6[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_D2_k, _KMAX)(p, _t7, _hc6);
  double _hc7[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_a5_z0_k, _KMAX)(p, _t7, _hc7);
  double _hc8[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_Q_k, _KMAX)(p, (0.1e1 / 0.2e1)*_t12/xc_powr(na, 1, 6), _hc8);
  const double _t13 = ((_hc0[0]) * (_hc0[0]));
  const double _t15 = _t13*_t14 + 0.1e1;
  const double _t16 = (0.1e1 / (_t15 * _t15 * _t15 * _t15));
  const double _t18 = xc_powi((_hc0[0]), 8);
  const double _t22 = _t18*_t21;
  const double _t24 = _hc1[0]*_t23;
  const double _t25 = (0.2e1 / 0.3e1)*_t22*_t24;
  const double _t27 = xc_powi((_hc0[0]), 6);
  const double _t28 = M_PI*_hc5[0];
  const double _t29 = (0.1e1 / 0.2e1)*_t18*_t28;
  const double _t31 = (0.8e1 / 0.3e1)*_hc1[0]*_t21*_t27;
  const double _t32 = (0.1e1 / 0.2e1)*_hc2[0];
  const double _t33 = _hc3[0] + _t32;
  const double _t34 = (0.3e1 / 0.20e2)*_t22;
  const double _t35 = _t33*_t34;
  const double _t37 = ((_hc0[0]) * (_hc0[0]) * (_hc0[0]) * (_hc0[0]));
  const double _t38 = 0.2e1*_t27*_t28;
  const double _t42 = _hc6[0] + _t32 - 0.1e1 / 0.5e1*_t41*xc_powr(na, 2, 3);
  const double _t43 = M_PI*_t18;
  const double _t44 = (0.3e1 / 0.16e2)*_t43;
  const double _t45 = _t42*_t44;
  const double _t46 = _hc7[0]*_t17 + _hc8[0] - _t25*na + _t26*(0.4e1*_hc4[0]*_t27 - _t29*na) + _t30*(-_t31*na - _t35*na) + _t36*(0.6e1*_hc4[0]*_t37 - _t38*na - _t45*na);
  const double _t47 = _t16*_t46;
  const double zk = _t47;
  if(out->zk != NULL) out->zk[ip*p->dim.zk + 0] += zk;
#if _KMAX >= 1
  const double _t52 = _t4*_t5;
  const double _t53 = xc_powr(na, -4, 3);
  const double _t54 = _t4*_t53;
  const double _t55 = (0.1e1 / 0.6e1)*_t54;
  const double _t58 = xc_powr(0.2e1, 5, 6);
  const double _t59 = M_CBRT3;
  const double _t60 = _t58*_t59;
  const double _t61 = _t10*_t60;
  const double _t70 = (M_CBRTPI * M_CBRTPI);
  double _hc9[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_b0_k, _KMAX)(p, 0, _hc9);
  const double _t48 = (0.4e1 / 0.3e1)*_hc9[1];
  const double _t49 = _t14/xc_powi(_t15, 5);
  const double _t50 = _hc0[0]*_t49;
  const double _t51 = _t46*_t50;
  const double _t56 = _hc7[1]*_t17;
  const double _t57 = _hc8[1]*_t12;
  const double _t62 = _hc1[1]*_t61;
  const double _t63 = _t18*_t23;
  const double _t64 = _t62*_t63;
  const double _t65 = xc_powi((_hc0[0]), 7);
  const double _t66 = _hc9[1]*_t65;
  const double _t67 = _t61*_t66;
  const double _t68 = _t5*_t67;
  const double _t69 = _hc4[1]*_t54;
  const double _t71 = 0.4e1*_hc4[0];
  const double _t72 = _t54*_t71;
  const double _t73 = xc_powi((_hc0[0]), 5);
  const double _t74 = _hc9[1]*_t73;
  const double _t75 = _hc2[1]*_t9;
  const double _t76 = (0.1e1 / 0.12e2)*_t53*_t75;
  const double _t77 = -_hc3[1]*_t55 - _t76;
  const double _t78 = _t34*na;
  const double _t79 = ((_hc0[0]) * (_hc0[0]) * (_hc0[0]));
  const double _t80 = _hc9[1]*_t79;
  const double _t81 = -_hc6[1]*_t55 - 0.2e1 / 0.15e2*_t41*_t5 - _t76;
  const double _t82 = _t44*na;
  const double _t83 = (0.8e1 / 0.9e1)*_t24*_t68 - _t25 + _t26*((0.2e1 / 0.3e1)*_hc5[0]*_hc9[1]*_t1*_t5*_t65*_t70 + (0.1e1 / 0.12e2)*_hc5[1]*_t1*_t18*_t5*_t70 - 0.2e1 / 0.3e1*_t27*_t69 - _t29 - _t72*_t74) + _t30*((0.8e1 / 0.3e1)*_hc1[0]*_hc9[1]*_t10*_t5*_t58*_t59*_t73 + (0.4e1 / 0.9e1)*_hc1[1]*_t10*_t27*_t5*_t58*_t59 + (0.1e1 / 0.5e1)*_hc9[1]*_t10*_t33*_t5*_t58*_t59*_t65 - _t31 - _t35 - _t77*_t78) + _t36*(0.2e1*_hc5[0]*_hc9[1]*_t1*_t5*_t70*_t73 + (0.1e1 / 0.3e1)*_hc5[1]*_t1*_t27*_t5*_t70 + (0.1e1 / 0.4e1)*_hc9[1]*_t1*_t42*_t5*_t65*_t70 - _t37*_t69 - _t38 - _t45 - _t72*_t80 - _t81*_t82) + (0.1e1 / 0.9e1)*_t5*_t64 - _t55*_t56 - 0.1e1 / 0.12e2*_t57/xc_powr(na, 7, 6);
  const double _t84 = _t16*_t83;
  const double dF_dna = _t47 + _t48*_t51*_t52 + _t84*na;
  if(out->vrho != NULL) out->vrho[ip*p->dim.vrho + 0] += dF_dna;
#endif
#if _KMAX >= 2
  const double _t86 = xc_powr(na, -5, 3);
  const double _t87 = (0.2e1 / 0.9e1)*_t86;
  const double _t88 = (0.1e1 / _t70);
  const double _t89 = xc_powr(0.6e1, 2, 3);
  const double _t90 = _t88*_t89;
  const double _t100 = xc_powr(na, -7, 3);
  const double _t101 = (0.2e1 / 0.9e1)*_t100;
  const double _t103 = _t100*_t4;
  const double _t105 = xc_powr(na, -8, 3);
  const double _t106 = _t105*_t88;
  const double _t107 = (0.1e1 / 0.36e2)*_t106;
  const double _t108 = _t107*_t89;
  const double _t110 = xc_powr(0.2e1, 1, 6);
  const double _t111 = _t11*_t110*_t39;
  const double _t116 = _t111*_t86;
  const double _t127 = _t1*_t70;
  const double _t130 = _t106*_t89;
  const double _t132 = _t2*_t89;
  const double _t135 = (0.16e2 / 0.3e1)*_t103;
  const double _t140 = (0.4e1 / 0.3e1)*_t130;
  const double _t85 = _hc9[1]*_t51;
  const double _t91 = _t46*_t90;
  const double _t92 = ((_hc9[1]) * (_hc9[1]));
  const double _t93 = _t49*_t92;
  const double _t94 = _t36/xc_powi(_t15, 6);
  const double _t95 = _t13*_t92;
  const double _t96 = (0.20e2 / 0.9e1)*_t95;
  const double _t97 = _t50*_t52;
  const double _t98 = _hc9[1]*_t97;
  const double _t99 = (0.8e1 / 0.3e1)*_t83;
  const double _t102 = _t4*_t56;
  const double _t104 = _hc8[2]*_t14;
  const double _t109 = _hc7[2]*_t17;
  const double _t112 = _hc1[2]*_t111;
  const double _t113 = _t112*_t63;
  const double _t114 = (0.1e1 / 0.27e2)*_t113;
  const double _t115 = (0.2e1 / 0.27e2)*_t63;
  const double _t117 = _t23*_t66;
  const double _t118 = (0.16e2 / 0.27e2)*_t117;
  const double _t119 = _t53*_t67;
  const double _t120 = _t27*_t86;
  const double _t121 = _t111*_t92;
  const double _t122 = _t120*_t121;
  const double _t123 = (0.56e2 / 0.27e2)*_t24;
  const double _t124 = (0.8e1 / 0.9e1)*_t27;
  const double _t125 = _hc4[1]*_t103;
  const double _t126 = (0.1e1 / 0.18e2)*_t18;
  const double _t128 = _hc5[1]*_t127;
  const double _t129 = _t128*_t53;
  const double _t131 = _hc4[2]*_t27;
  const double _t133 = _hc5[2]*_t132;
  const double _t134 = _t133*_t86;
  const double _t136 = _hc4[0]*_t74;
  const double _t137 = _hc9[1]*_t127;
  const double _t138 = _t137*_t65;
  const double _t139 = _t138*_t53;
  const double _t141 = _hc4[1]*_t74;
  const double _t142 = _hc5[1]*_t132;
  const double _t143 = _t142*_t66;
  const double _t144 = _hc4[0]*_t37*_t92;
  const double _t145 = _t132*_t92;
  const double _t146 = _t120*_t145;
  const double _t147 = (0.4e1 / 0.27e2)*_t112;
  const double _t148 = _t74*_t86;
  const double _t149 = _hc1[1]*_t111;
  const double _t150 = (0.16e2 / 0.9e1)*_t149;
  const double _t151 = _t37*_t92;
  const double _t152 = (0.40e2 / 0.9e1)*_hc1[0];
  const double _t153 = _t151*_t152;
  const double _t154 = (0.7e1 / 0.15e2)*_t33;
  const double _t155 = _hc3[1]*_t4;
  const double _t156 = xc_powr(0.18e2, 1, 3)*_hc2[2];
  const double _t157 = (0.1e1 / 0.9e1)*_t100*_t75 + _t107*_t156;
  const double _t158 = _hc3[2]*_t108 + _t101*_t155 + _t157;
  const double _t159 = (0.4e1 / 0.3e1)*_t37;
  const double _t160 = (0.2e1 / 0.9e1)*_t27;
  const double _t161 = _hc4[2]*_t37;
  const double _t162 = _hc4[0]*_t79;
  const double _t163 = _hc9[1]*_t162;
  const double _t164 = _hc5[0]*_t137*_t73;
  const double _t165 = _hc4[1]*_t80;
  const double _t166 = _hc4[0]*_t95;
  const double _t167 = _hc5[0]*_t145;
  const double _t168 = (0.5e1 / 0.3e1)*_t37;
  const double _t169 = _t138*_t81;
  const double _t170 = _hc6[1]*_t4;
  const double _t171 = _hc6[2]*_t108 + _t101*_t170 + _t157 + (0.2e1 / 0.45e2)*_t41*_t53;
  const double _t172 = -_hc1[1]*_t116*_t118 + _t101*_t102 + (0.1e1 / 0.72e2)*_t103*_t104 + _t108*_t109 - _t114*_t86 + _t115*_t53*_t62 + (0.16e2 / 0.27e2)*_t119*_t24 - _t122*_t123 + _t26*((0.4e1 / 0.9e1)*_hc5[0]*_t139 - 0.7e1 / 0.9e1*_hc5[0]*_t146 + _t124*_t125 + _t126*_t129 + (0.1e1 / 0.9e1)*_t130*_t131 + (0.10e2 / 0.3e1)*_t130*_t144 - 0.1e1 / 0.72e2*_t134*_t18 + _t135*_t136 + _t140*_t141 - _t143*_t87) + _t30*((0.16e2 / 0.9e1)*_hc1[0]*_hc9[1]*_t10*_t53*_t58*_t59*_t73 + (0.8e1 / 0.27e2)*_hc1[1]*_t10*_t27*_t53*_t58*_t59 + (0.2e1 / 0.15e2)*_hc9[1]*_t10*_t33*_t53*_t58*_t59*_t65 + (0.2e1 / 0.5e1)*_hc9[1]*_t10*_t5*_t58*_t59*_t65*_t77 - _t116*_t153 - _t120*_t147 - _t122*_t154 - _t148*_t150 - _t158*_t78 - 0.3e1 / 0.10e2*_t22*_t77) + _t36*(_t125*_t159 + _t129*_t160 + (0.1e1 / 0.6e1)*_t130*_t161 + 0.2e1*_t130*_t166 - 0.1e1 / 0.18e2*_t134*_t27 + _t135*_t163 + (0.1e1 / 0.6e1)*_t139*_t42 + _t140*_t165 - 0.2e1 / 0.3e1*_t142*_t148 - 0.7e1 / 0.24e2*_t146*_t42 + (0.4e1 / 0.3e1)*_t164*_t53 - _t167*_t168*_t86 + _t169*_t6 - _t171*_t82 - 0.3e1 / 0.8e1*_t43*_t81) + (0.7e1 / 0.72e2)*_t57/xc_powr(na, 13, 6);
  const double _t173 = _t16*_t172;
  const double d2F_dna2 = _t173*na + (0.8e1 / 0.9e1)*_t54*_t85 + 0.2e1*_t84 + _t86*_t91*_t94*_t96 - _t87*_t91*_t93 + _t98*_t99;
  if(out->v2rho2 != NULL) out->v2rho2[ip*p->dim.v2rho2 + 0] += d2F_dna2;
#endif
#if _KMAX >= 3
  const double _t174 = (0.1e1 / (na * na * na));
  const double _t175 = (0.20e2 / 0.3e1)*_t174;
  const double _t176 = (0.1e1 / M_PI);
  const double _t183 = (0.80e2 / 0.3e1)*_t174;
  const double _t190 = _t86*_t90;
  const double _t193 = (0.1e1 / (na * na * na * na));
  const double _t194 = (0.1e1 / 0.36e2)*_t193;
  const double _t195 = _t176*_t194;
  const double _t197 = (0.1e1 / _t20);
  const double _t199 = xc_powr(na, -10, 3);
  const double _t200 = (0.14e2 / 0.27e2)*_t199;
  const double _t201 = _t199*_t4;
  const double _t202 = xc_powr(na, -11, 3);
  const double _t203 = (0.1e1 / 0.9e1)*_t202;
  const double _t204 = _t203*_t90;
  const double _t205 = _t19*_t197;
  const double _t208 = _t174*_t23;
  const double _t225 = _t202*_t90;
  const double _t226 = _t176*_t193;
  const double _t230 = (0.112e3 / 0.9e1)*_t201;
  const double _t232 = (0.16e2 / 0.3e1)*_t225;
  const double _t177 = _t176*_t46;
  const double _t178 = ((_hc9[1]) * (_hc9[1]) * (_hc9[1]));
  const double _t179 = _hc0[0]*_t178;
  const double _t180 = _t179*_t94;
  const double _t181 = _t177*_t180;
  const double _t182 = _t46*_t93;
  const double _t184 = _t178*_t79;
  const double _t185 = _t26/xc_powi(_t15, 7);
  const double _t186 = _t184*_t185;
  const double _t187 = _t46*_t94;
  const double _t188 = _hc9[1]*_t50;
  const double _t189 = _t83*_t93;
  const double _t191 = _t94*_t95;
  const double _t192 = _t191*_t83;
  const double _t196 = _hc7[3]*_t17;
  const double _t198 = xc_powr(0.3e1, 1, 2)*_hc8[3]*_t197*_t30;
  const double _t206 = _hc1[3]*_t205;
  const double _t207 = _t174*_t206;
  const double _t209 = _hc1[2]*_t205;
  const double _t210 = _t209*_t66;
  const double _t211 = _t174*_t73;
  const double _t212 = _t178*_t211;
  const double _t213 = _hc1[1]*_t205;
  const double _t214 = _t213*_t92;
  const double _t215 = _t100*_t67;
  const double _t216 = _t105*_t27;
  const double _t217 = _t121*_t216;
  const double _t218 = _hc4[3]*_t176;
  const double _t219 = _t193*_t27;
  const double _t220 = _t193*_t73;
  const double _t221 = _hc4[2]*_hc9[1];
  const double _t222 = 0.2e1*_t221;
  const double _t223 = _hc4[1]*_t27;
  const double _t224 = _t128*_t18;
  const double _t227 = _t178*_t226;
  const double _t228 = _t193*_t37;
  const double _t229 = _t176*_t92;
  const double _t231 = _hc5[0]*_t138;
  const double _t233 = (0.80e2 / 0.9e1)*_t184;
  const double _t234 = _hc1[0]*_t205;
  const double _t235 = _t205*_t33;
  const double _t236 = _hc2[3]*_t176;
  const double _t237 = _t156*_t88;
  const double _t238 = _t194*_t236 + (0.7e1 / 0.27e2)*_t199*_t75 + _t203*_t237;
  const double _t239 = -_hc3[2]*_t204 - _hc3[3]*_t195 - _t155*_t200 - _t238;
  const double _t240 = _hc4[1]*_t37;
  const double _t241 = _t128*_t27;
  const double _t242 = _hc4[1]*_t95;
  const double _t243 = _t138*_t42;
  const double _t244 = -_hc6[2]*_t204 - _hc6[3]*_t195 - 0.8e1 / 0.135e3*_t100*_t41 - _t170*_t200 - _t238;
  const double _t245 = -0.8e1 / 0.81e2*_t100*_t64 - _t102*_t200 - 0.7e1 / 0.144e3*_t104*_t201 + _t105*_t114 + _t105*_t118*_t149 - _t109*_t204 + _t123*_t217 - _t195*_t196 - 0.1e1 / 0.432e3*_t198/xc_powr(na, 7, 2) + (0.56e2 / 0.9e1)*_t205*_t212*_t24 + (0.1e1 / 0.54e2)*_t207*_t63 + (0.4e1 / 0.9e1)*_t208*_t210 + (0.28e2 / 0.9e1)*_t208*_t214*_t27 - 0.64e2 / 0.81e2*_t215*_t24 + _t26*(-0.10e2*_hc4[1]*_t228*_t229 + (0.7e1 / 0.9e1)*_hc5[0]*_t105*_t2*_t27*_t89*_t92 + (0.14e2 / 0.3e1)*_hc5[0]*_t174*_t178*_t73 + (0.2e1 / 0.9e1)*_hc5[1]*_hc9[1]*_t105*_t2*_t65*_t89 + (0.7e1 / 0.3e1)*_hc5[1]*_t174*_t27*_t92 + (0.1e1 / 0.3e1)*_hc5[2]*_hc9[1]*_t174*_t65 + (0.1e1 / 0.72e2)*_hc5[2]*_t105*_t18*_t2*_t89 + (0.1e1 / 0.72e2)*_hc5[3]*_t174*_t18 - 0.2e1 / 0.27e2*_t100*_t224 - 0.16e2 / 0.27e2*_t100*_t231 - 0.4e1 / 0.9e1*_t131*_t225 - _t136*_t230 - _t141*_t232 - 0.40e2 / 0.3e1*_t144*_t225 - 0.40e2 / 0.3e1*_t162*_t227 - _t176*_t220*_t222 - 0.56e2 / 0.27e2*_t201*_t223 - 0.1e1 / 0.9e1*_t218*_t219) + _t30*(-0.64e2 / 0.27e2*_hc1[0]*_t100*_t61*_t74 - 0.32e2 / 0.81e2*_t100*_t27*_t62 - 0.8e1 / 0.45e2*_t100*_t33*_t67 + _t105*_t111*_t153 + _t105*_t150*_t74 + (0.2e1 / 0.5e1)*_t119*_t77 - 0.7e1 / 0.5e1*_t122*_t77 + _t147*_t216 + _t151*_t175*_t213 + _t154*_t217 - 0.9e1 / 0.20e2*_t158*_t22 + (0.3e1 / 0.5e1)*_t158*_t68 + _t174*_t233*_t234 + (0.2e1 / 0.27e2)*_t207*_t27 + _t209*_t211*_t48 + (0.7e1 / 0.5e1)*_t212*_t235 - _t239*_t78) + _t36*(-_hc0[0]*_t227*_t71 + (0.5e1 / 0.3e1)*_hc5[0]*_t105*_t2*_t37*_t89*_t92 + (0.20e2 / 0.3e1)*_hc5[0]*_t174*_t178*_t79 + (0.2e1 / 0.3e1)*_hc5[1]*_hc9[1]*_t105*_t2*_t73*_t89 + 0.5e1*_hc5[1]*_t174*_t37*_t92 + _hc5[2]*_hc9[1]*_t174*_t73 + (0.1e1 / 0.18e2)*_hc5[2]*_t105*_t2*_t27*_t89 + (0.1e1 / 0.18e2)*_hc5[3]*_t174*_t27 + (0.3e1 / 0.4e1)*_hc9[1]*_t1*_t171*_t5*_t65*_t70 + (0.1e1 / 0.2e1)*_hc9[1]*_t1*_t53*_t65*_t70*_t81 - 0.16e2 / 0.9e1*_t100*_t164 - 0.8e1 / 0.27e2*_t100*_t241 - _t101*_t243 + (0.7e1 / 0.24e2)*_t105*_t2*_t27*_t42*_t89*_t92 - 0.7e1 / 0.8e1*_t146*_t81 - 0.2e1 / 0.3e1*_t161*_t225 - _t163*_t230 - _t165*_t232 - 0.8e1*_t166*_t225 - 0.9e1 / 0.16e2*_t171*_t43 + (0.7e1 / 0.4e1)*_t174*_t178*_t42*_t73 - 0.28e2 / 0.9e1*_t201*_t240 - 0.1e1 / 0.6e1*_t218*_t228 - _t222*_t226*_t79 - 0.6e1*_t226*_t242 - _t244*_t82) - 0.91e2 / 0.432e3*_t57/xc_powr(na, 19, 6);
  const double _t246 = _t16*_t245;
  const double d3F_dna3 = -0.32e2 / 0.27e2*_t103*_t85 + (0.2e1 / 0.9e1)*_t130*_t182 - _t130*_t187*_t96 + 0.4e1*_t172*_t98 + 0.3e1*_t173 - _t175*_t181 + _t177*_t183*_t186 + _t188*_t54*_t99 - 0.2e1 / 0.3e1*_t189*_t190 + (0.20e2 / 0.3e1)*_t190*_t192 + _t246*na;
  if(out->v3rho3 != NULL) out->v3rho3[ip*p->dim.v3rho3 + 0] += d3F_dna3;
#endif
#if _KMAX >= 4
  const double _t247 = (0.80e2 / 0.3e1)*_t193;
  const double _t248 = (0.1e1 / _t40);
  const double _t249 = xc_powr(na, -13, 3);
  const double _t256 = xc_powi(na, -5);
  const double _t257 = (0.2e1 / 0.9e1)*_t256;
  const double _t258 = _t176*_t257;
  const double _t259 = _t248/xc_powr(na, 16, 3);
  const double _t260 = (0.1e1 / 0.216e3)*_t259;
  const double _t261 = _t1*_t260;
  const double _t262 = (0.140e3 / 0.81e2)*_t249;
  const double _t263 = _t249*_t4;
  const double _t264 = xc_powr(na, -14, 3);
  const double _t265 = (0.40e2 / 0.81e2)*_t264;
  const double _t266 = _t265*_t90;
  const double _t267 = _t264*_t90;
  const double _t269 = _t249*_t60/xc_powr(M_PI, 5, 6);
  const double _t284 = _t176*_t256;
  const double _t286 = _t1*_t259;
  const double _t292 = (0.1120e4 / 0.27e2)*_t263;
  const double _t294 = (0.640e3 / 0.27e2)*_t267;
  const double _t250 = ((_hc9[1]) * (_hc9[1]) * (_hc9[1]) * (_hc9[1]));
  const double _t251 = _t1*_t248*_t249*_t250;
  const double _t252 = _t185*_t46;
  const double _t253 = _t176*_t83;
  const double _t254 = (0.16e2 / 0.3e1)*_hc9[1];
  const double _t255 = _t172*_t190;
  const double _t268 = _t178*_t220;
  const double _t270 = _hc1[4]*_t269;
  const double _t271 = _hc1[3]*_t269;
  const double _t272 = _t202*_t27;
  const double _t273 = _t121*_t272;
  const double _t274 = _t250*_t269;
  const double _t275 = _t274*_t37;
  const double _t276 = _t178*_t73;
  const double _t277 = _hc1[1]*_t269;
  const double _t278 = _hc1[2]*_t269;
  const double _t279 = _hc5[3]*_t193;
  const double _t280 = _hc5[2]*_hc9[1];
  const double _t281 = _t218*_t256;
  const double _t282 = _hc5[0]*_t178;
  const double _t283 = _hc5[1]*_t92;
  const double _t285 = 0.16e2*_t221*_t284;
  const double _t287 = _hc4[4]*_t286;
  const double _t288 = _hc5[4]*_t263;
  const double _t289 = _t133*_t202;
  const double _t290 = _t178*_t284;
  const double _t291 = (0.4e1 / 0.9e1)*_hc4[3]*_t286;
  const double _t293 = _hc5[3]*_t263;
  const double _t295 = _hc4[0]*_t250*_t286;
  const double _t296 = _hc4[1]*_t286;
  const double _t297 = _t250*_t263;
  const double _t298 = _t297*_t37;
  const double _t299 = _hc5[1]*_t263;
  const double _t300 = _hc5[2]*_t263*_t92;
  const double _t301 = _t202*_t74;
  const double _t302 = _hc2[4]*_t260*_t8 + _t236*_t257 + _t237*_t265 + (0.70e2 / 0.81e2)*_t249*_t75;
  const double d4F_dna4 = -0.128e3 / 0.27e2*_t103*_t188*_t83 - 0.80e2 / 0.3e1*_t13*_t251*_t252 + (0.8e1 / 0.9e1)*_t130*_t189 - 0.80e2 / 0.9e1*_t130*_t192 + _t16*na*(_hc7[4]*_t17*_t261 + (0.1e1 / 0.5184e4)*_hc8[4]*_t267*_t36 + _t102*_t262 + (0.511e3 / 0.2592e4)*_t104*_t263 + _t109*_t266 - 0.16e2 / 0.243e3*_t113*_t202 - _t115*_t193*_t206 - 0.256e3 / 0.243e3*_t117*_t149*_t202 - 0.8e1 / 0.81e2*_t117*_t271 - 0.16e2 / 0.9e1*_t193*_t210*_t23 + _t196*_t258 + (0.7e1 / 0.432e3)*_t198/xc_powr(na, 9, 2) + (0.448e3 / 0.243e3)*_t199*_t24*_t67 + (0.56e2 / 0.243e3)*_t199*_t64 - 0.224e3 / 0.9e1*_t205*_t24*_t268 - 0.112e3 / 0.9e1*_t214*_t219*_t23 - 0.28e2 / 0.27e2*_t23*_t27*_t278*_t92 - 0.112e3 / 0.27e2*_t23*_t276*_t277 - 0.896e3 / 0.243e3*_t24*_t273 - 0.140e3 / 0.27e2*_t24*_t275 + _t26*(-0.35e2 / 0.9e1*_hc5[0]*_t298 + _t124*_t281 - _t126*_t279 + (0.20e2 / 0.3e1)*_t13*_t295 + (0.160e3 / 0.81e2)*_t131*_t267 + _t136*_t292 + _t141*_t294 - 0.32e2 / 0.81e2*_t143*_t202 + (0.1600e4 / 0.27e2)*_t144*_t267 + (0.10e2 / 0.3e1)*_t161*_t286*_t92 + (0.320e3 / 0.3e1)*_t162*_t290 - 0.112e3 / 0.81e2*_t167*_t272 - 0.1e1 / 0.432e3*_t18*_t288 - 0.2e1 / 0.81e2*_t18*_t289 - 0.4e1 / 0.3e1*_t193*_t280*_t65 + (0.14e2 / 0.81e2)*_t199*_t224 + (0.112e3 / 0.81e2)*_t199*_t231 - 0.28e2 / 0.3e1*_t219*_t283 - 0.56e2 / 0.3e1*_t220*_t282 + (0.560e3 / 0.81e2)*_t223*_t263 + 0.80e2*_t229*_t240*_t256 + _t233*_t296 + (0.1e1 / 0.54e2)*_t27*_t287 - 0.7e1 / 0.9e1*_t27*_t300 - 0.28e2 / 0.9e1*_t276*_t299 + _t285*_t73 + _t291*_t74 - 0.2e1 / 0.27e2*_t293*_t66) - 0.1e1 / 0.324e3*_t270*_t63 + _t30*((0.448e3 / 0.81e2)*_hc1[0]*_hc9[1]*_t10*_t199*_t58*_t59*_t73 - 0.640e3 / 0.81e2*_hc1[0]*_t111*_t151*_t202 + (0.224e3 / 0.243e3)*_hc1[1]*_t10*_t199*_t27*_t58*_t59 + (0.4e1 / 0.5e1)*_hc9[1]*_t10*_t158*_t53*_t58*_t59*_t65 + (0.56e2 / 0.135e3)*_hc9[1]*_t10*_t199*_t33*_t58*_t59*_t65 + (0.4e1 / 0.5e1)*_hc9[1]*_t10*_t239*_t5*_t58*_t59*_t65 + (0.28e2 / 0.15e2)*_t105*_t11*_t110*_t27*_t39*_t77*_t92 - 0.64e2 / 0.243e3*_t112*_t272 - 0.14e2 / 0.5e1*_t122*_t158 - _t13*_t152*_t274 - 0.256e3 / 0.81e2*_t149*_t301 - 0.20e2 / 0.9e1*_t151*_t278 + (0.28e2 / 0.5e1)*_t174*_t178*_t19*_t197*_t73*_t77 - 0.320e3 / 0.9e1*_t184*_t193*_t234 - 0.160e3 / 0.27e2*_t184*_t277 - 0.8e1 / 0.27e2*_t206*_t219 - _t209*_t220*_t254 - 0.80e2 / 0.3e1*_t214*_t228 - 0.32e2 / 0.45e2*_t215*_t77 - 0.3e1 / 0.5e1*_t22*_t239 - 0.28e2 / 0.5e1*_t235*_t268 - 0.1e1 / 0.81e2*_t27*_t270 - 0.8e1 / 0.27e2*_t271*_t74 - 0.112e3 / 0.135e3*_t273*_t33 - 0.7e1 / 0.6e1*_t275*_t33 - _t78*(_hc3[2]*_t266 + _hc3[3]*_t258 + _hc3[4]*_t261 + _t155*_t262 + _t302)) + _t36*(0.32e2*_hc0[0]*_hc4[0]*_t290 + 0.2e1*_hc4[2]*_t286*_t95 - 0.10e2 / 0.3e1*_hc5[0]*_t13*_t297 - 0.8e1 / 0.9e1*_t100*_t169 + _t138*_t244*_t5 + _t139*_t171 - 0.32e2 / 0.27e2*_t142*_t301 + (0.7e1 / 0.6e1)*_t145*_t216*_t81 - 0.14e2 / 0.27e2*_t145*_t272*_t42 - 0.7e1 / 0.4e1*_t146*_t171 + _t159*_t281 - _t160*_t279 + (0.80e2 / 0.27e2)*_t161*_t267 + _t163*_t292 + (0.112e3 / 0.27e2)*_t164*_t199 + _t165*_t294 + (0.320e3 / 0.9e1)*_t166*_t267 - 0.80e2 / 0.27e2*_t167*_t202*_t37 - _t168*_t300 + (0.8e1 / 0.3e1)*_t179*_t296 - 0.40e2 / 0.9e1*_t184*_t299 + (0.56e2 / 0.81e2)*_t199*_t241 + _t200*_t243 + 0.7e1*_t212*_t81 - 0.4e1*_t220*_t280 - 0.20e2*_t228*_t283 + (0.280e3 / 0.27e2)*_t240*_t263 + 0.48e2*_t242*_t284 - 0.3e1 / 0.4e1*_t244*_t43 - _t247*_t282*_t79 - 0.7e1*_t268*_t42 - 0.1e1 / 0.108e3*_t27*_t288 - 0.8e1 / 0.81e2*_t27*_t289 + _t285*_t79 + (0.1e1 / 0.36e2)*_t287*_t37 + _t291*_t80 - 0.2e1 / 0.9e1*_t293*_t74 + (0.2e1 / 0.3e1)*_t295 - 0.35e2 / 0.24e2*_t298*_t42 - _t82*(_hc6[2]*_t266 + _hc6[3]*_t258 + _hc6[4]*_t261 + _t170*_t262 + (0.56e2 / 0.405e3)*_t199*_t41 + _t302)) + (0.1729e4 / 0.2592e4)*_t57/xc_powr(na, 25, 6)) + _t172*_t254*_t50*_t54 + (0.320e3 / 0.3e1)*_t174*_t186*_t253 - _t180*_t183*_t253 + _t181*_t247 - 0.32e2 / 0.81e2*_t182*_t225 + (0.320e3 / 0.81e2)*_t187*_t225*_t95 + (0.10e2 / 0.9e1)*_t187*_t251 + (0.40e2 / 0.3e1)*_t191*_t255 + (0.224e3 / 0.81e2)*_t201*_t85 - 0.320e3 / 0.3e1*_t227*_t252*_t79 + _t245*_t254*_t97 + 0.4e1*_t246 - 0.4e1 / 0.3e1*_t255*_t93 + (0.560e3 / 0.9e1)*_t17*_t251*_t37*_t46/xc_powi(_t15, 8);
  if(out->v4rho4 != NULL) out->v4rho4[ip*p->dim.v4rho4 + 0] += d4F_dna4;
#endif
#else
  const double na = rho[0];
  const double nb = rho[1];

  const double _t1 = na + nb;
  const double _t2 = xc_powr(_t1, -1, 3);
  const double _t3 = xc_powr(0.6e1, 1, 3);
  const double _t4 = M_CBRTPI;
  const double _t5 = (0.1e1 / _t4);
  const double _t6 = _t3*_t5;
  const double _t7 = (0.1e1 / 0.2e1)*_t6;
  const double _t8 = _t2*_t7;
  const double _t9 = na - nb;
  const double _t10 = (0.1e1 / _t1);
  const double _t11 = _t10*_t9;
  const double _t12 = xc_powr(0.2e1, 2, 3);
  const double _t13 = xc_powr(0.3e1, 1, 6);
  const double _t14 = xc_powr(M_PI, 1, 6);
  const double _t15 = (0.1e1 / _t14);
  const double _t16 = _t12*_t13*_t15*p->cam_omega;
  const double _t18 = xc_powr(_t1, -1, 6);
  const double _t19 = (0.1e1 / 0.2e1)*_t18;
  const double _t21 = ((p->cam_omega) * (p->cam_omega));
  const double _t24 = xc_powi((p->cam_omega), 8);
  const double _t26 = na*nb;
  const double _t28 = xc_powi((p->cam_omega), 5);
  const double _t30 = xc_powr(0.2e1, 1, 2);
  const double _t31 = xc_powr(M_PI, 1, 2);
  const double _t32 = _t30*_t31;
  const double _t37 = xc_powi((p->cam_omega), 6);
  const double _t39 = 0.2e1*nb;
  const double _t44 = ((p->cam_omega) * (p->cam_omega) * (p->cam_omega));
  const double _t48 = (0.1e1 / (_t1 * _t1));
  const double _t49 = 0.4e1*_t48;
  const double _t58 = ((p->cam_omega) * (p->cam_omega) * (p->cam_omega) * (p->cam_omega));
  const double _t64 = xc_powr(0.3e1, 2, 3);
  const double _t66 = xc_powr(_t1, 2, 3);
  const double _t67 = (M_PI * M_CBRTPI);
  const double _t68 = (0.1e1 / 0.5e1)*_t67;
  const double _t69 = _t66*_t68;
  double _hc0[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_b0_k, _KMAX)(p, _t8, _hc0);
  double _hc1[(_KMAX) >= 4 ? 15 : (_KMAX) >= 3 ? 10 : (_KMAX) >= 2 ? 6 : (_KMAX) >= 1 ? 3 : 1];
  XC_CAT(opz_pow_n_m1_k, _KMAX)(p, _t11, 0.2e1, _hc1);
  double _hc2[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_gpp1_k, _KMAX)(p, _t7/xc_powr(na, 1, 3), _hc2);
  double _hc3[(_KMAX) >= 4 ? 15 : (_KMAX) >= 3 ? 10 : (_KMAX) >= 2 ? 6 : (_KMAX) >= 1 ? 3 : 1];
  XC_CAT(opz_pow_n_m1_k, _KMAX)(p, -_t11, 0.2e1, _hc3);
  double _hc4[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_gpp1_k, _KMAX)(p, _t7/xc_powr(nb, 1, 3), _hc4);
  double _hc5[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_D3_k, _KMAX)(p, _t8, _hc5);
  double _hc6[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_g0_k, _KMAX)(p, _t8, _hc6);
  double _hc7[(_KMAX) >= 4 ? 15 : (_KMAX) >= 3 ? 10 : (_KMAX) >= 2 ? 6 : (_KMAX) >= 1 ? 3 : 1];
  XC_CAT(f_pw_k, _KMAX)(p, _t8, _t11, _hc7);
  double _hc8[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_D2_k, _KMAX)(p, _t8, _hc8);
  double _hc9[(_KMAX) >= 4 ? 15 : (_KMAX) >= 3 ? 10 : (_KMAX) >= 2 ? 6 : (_KMAX) >= 1 ? 3 : 1];
  XC_CAT(pmgb_phi_k, _KMAX)(p, 0.8e1, _t11, _hc9);
  double _hc10[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_g0_m_half_k, _KMAX)(p, _t8, _hc10);
  double _hc11[(_KMAX) >= 4 ? 15 : (_KMAX) >= 3 ? 10 : (_KMAX) >= 2 ? 6 : (_KMAX) >= 1 ? 3 : 1];
  XC_CAT(pmgb_a5_k, _KMAX)(p, _t8, _t11, _hc11);
  double _hc12[(_KMAX) >= 4 ? 15 : (_KMAX) >= 3 ? 10 : (_KMAX) >= 2 ? 6 : (_KMAX) >= 1 ? 3 : 1];
  XC_CAT(pmgb_phi_k, _KMAX)(p, 0.2e1, _t11, _hc12);
  const double _t17 = _t16/_hc12[0];
  const double _t20 = ((_hc0[0]) * (_hc0[0]));
  const double _t22 = _t20*_t21 + 0.1e1;
  const double _t23 = (0.1e1 / (_t22 * _t22 * _t22 * _t22));
  const double _t25 = ((_hc12[0]) * (_hc12[0]) * (_hc12[0]));
  const double _t27 = _hc6[0]*_t10;
  const double _t29 = xc_powi((_hc0[0]), 8);
  const double _t33 = _t29*_t32;
  const double _t34 = _t28*_t33;
  const double _t35 = (0.8e1 / 0.3e1)*_t34;
  const double _t36 = _t27*_t35;
  const double _t38 = xc_powi((_hc0[0]), 6);
  const double _t40 = M_PI*_t29;
  const double _t41 = _hc10[0]*_t10;
  const double _t42 = _t40*_t41;
  const double _t43 = _t39*_t42;
  const double _t45 = _t32*_t38;
  const double _t46 = (0.32e2 / 0.3e1)*_t45;
  const double _t47 = _t27*_t46;
  const double _t50 = _hc5[0]*_t49;
  const double _t51 = _t50*nb;
  const double _t52 = (0.1e1 / 0.4e1)*_hc1[0] + 0.1e1 / 0.4e1;
  const double _t53 = (0.1e1 / 0.4e1)*_hc3[0] + 0.1e1 / 0.4e1;
  const double _t54 = _hc2[0]*_t52 + _hc4[0]*_t53;
  const double _t55 = _t51*na + _t54;
  const double _t56 = (0.3e1 / 0.20e2)*_t33;
  const double _t57 = _t55*_t56;
  const double _t59 = ((_hc0[0]) * (_hc0[0]) * (_hc0[0]) * (_hc0[0]));
  const double _t60 = M_PI*_t38;
  const double _t61 = 0.8e1*_t60;
  const double _t62 = _t41*_t61;
  const double _t63 = _t62*nb;
  const double _t65 = _hc9[0]*_t64;
  const double _t70 = _hc8[0]*_t49*na*nb + _t54 - _t65*_t69;
  const double _t71 = (0.3e1 / 0.16e2)*_t40;
  const double _t72 = _t70*_t71;
  double _hc13[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_Q_k, _KMAX)(p, _t17*_t19, _hc13);
  const double _t73 = _hc11[0]*_t24 + _hc13[0]*_t25 - _t26*_t36 + _t37*(0.4e1*_hc7[0]*_t38 - _t43*na) + _t44*(-_t1*_t57 - _t26*_t47) + _t58*(0.6e1*_hc7[0]*_t59 - _t1*_t72 - _t63*na);
  const double _t74 = _t23*_t73;
  const double zk = _t74;
  if(out->zk != NULL) out->zk[ip*p->dim.zk + 0] += zk;
#if _KMAX >= 1
  const double _t76 = -_t10;
  const double _t77 = _t48*_t9;
  const double _t78 = _t76 + _t77;
  const double _t79 = -_t78;
  const double _t83 = (0.1e1 / 0.6e1)*_t6;
  const double _t87 = (0.1e1 / (_t1 * _t1 * _t1));
  const double _t88 = 0.8e1*_t87;
  const double _t91 = xc_powr(_t1, -10, 3);
  const double _t92 = _t6*_t91;
  const double _t93 = (0.2e1 / 0.3e1)*_t92;
  const double _t101 = xc_powr(0.2e1, 5, 6);
  const double _t102 = M_CBRT3;
  const double _t103 = _t101*_t102;
  const double _t104 = _t103*_t14;
  const double _t106 = (0.1e1 / 0.5e1)*_t2;
  const double _t108 = (0.16e2 / 0.9e1)*_t26;
  const double _t109 = xc_powr(_t1, -7, 3);
  const double _t110 = _t104*_t109;
  const double _t118 = xc_powr(_t1, -4, 3);
  const double _t119 = (0.1e1 / 0.6e1)*_t118;
  const double _t125 = _t88*nb;
  const double _t128 = (0.2e1 / 0.15e2)*_t2;
  const double _t129 = _t93*nb;
  const double _t137 = _t118*_t6;
  const double _t140 = (M_CBRTPI * M_CBRTPI);
  const double _t141 = _t140*_t3;
  const double _t152 = 0.2e1*_t48;
  const double _t155 = _t119*_t6;
  const double _t157 = xc_powr(_t1, -7, 6);
  const double _t158 = (0.1e1 / 0.12e2)*_t157;
  const double _t171 = (0.4e1 / 0.9e1)*_t109;
  const double _t178 = (0.32e2 / 0.9e1)*_t28;
  const double _t187 = _t2*_t6;
  const double _t188 = (0.4e1 / 0.3e1)*_t187;
  const double _t190 = _t10 + _t77;
  const double _t191 = -_t190;
  const double _t195 = xc_powr(nb, -4, 3);
  const double _t196 = _t195*_t83;
  const double _t203 = 0.2e1*na;
  const double _t75 = (0.1e1 / 0.4e1)*_hc2[0];
  const double _t80 = _hc1[2]*_t79;
  const double _t81 = (0.1e1 / 0.4e1)*_hc4[0];
  const double _t82 = _hc3[2]*_t78;
  const double _t84 = _hc2[1]/xc_powr(na, 4, 3);
  const double _t85 = _t83*_t84;
  const double _t86 = _t52*_t85;
  const double _t89 = _hc5[0]*na;
  const double _t90 = _t88*_t89;
  const double _t94 = _hc5[1]*na;
  const double _t95 = _t93*_t94;
  const double _t96 = -_t90*nb - _t95*nb;
  const double _t97 = _t51 + _t75*_t80 + _t81*_t82 - _t86 + _t96;
  const double _t98 = _t56*_t97;
  const double _t99 = xc_powi((_hc0[0]), 7);
  const double _t107 = _hc6[0]*_t48;
  const double _t111 = _hc6[1]*_t110;
  const double _t112 = xc_powi((_hc0[0]), 5);
  const double _t115 = _hc6[0]*_t110;
  const double _t117 = _hc7[2]*_t6;
  const double _t120 = -_t117*_t119;
  const double _t121 = _hc7[1]*_t79 + _t120;
  const double _t122 = 0.6e1*_t59;
  const double _t123 = _hc9[1]*_t64;
  const double _t124 = _t123*_t69;
  const double _t126 = _hc8[0]*na;
  const double _t127 = _t65*_t67;
  const double _t130 = _hc8[1]*na;
  const double _t131 = _t125*_t126 + _t127*_t128 + _t129*_t130;
  const double _t132 = (0.1e1 / 0.4e1)*_hc1[2]*_hc2[0]*_t79 + (0.1e1 / 0.4e1)*_hc3[2]*_hc4[0]*_t78 + 0.4e1*_hc8[0]*_t48*nb - _t124*_t79 - _t131 - _t86;
  const double _t133 = _t132*_t71;
  const double _t134 = ((_hc0[0]) * (_hc0[0]) * (_hc0[0]));
  const double _t136 = 0.4e1*_hc7[0];
  const double _t138 = _t136*_t137;
  const double _t139 = _hc10[0]*na;
  const double _t145 = _hc10[1]*_t141;
  const double _t146 = _t109*_t145;
  const double _t147 = _t146*_t26;
  const double _t149 = _t109*_t139;
  const double _t151 = 0.4e1*_t38;
  const double _t153 = _hc10[0]*_t40;
  const double _t156 = -_hc11[2]*_t155;
  const double _t159 = _t158*_t17;
  const double _t160 = ((_hc12[0]) * (_hc12[0]));
  const double _t161 = (0.1e1 / _t160);
  const double _t162 = _t16*_t161;
  const double _t163 = _hc12[1]*_t162;
  const double _t164 = _t163*_t19;
  const double _t165 = -_t159 - _t164*_t79;
  const double _t168 = _hc12[1]*_t160;
  const double _t169 = 0.3e1*_t168;
  const double _t170 = _t107*_t35;
  const double _t172 = _hc6[1]*_t104;
  const double _t173 = _t171*_t172;
  const double _t174 = _t26*_t29;
  const double _t175 = _t174*_t28;
  const double _t183 = _t21/xc_powi(_t22, 5);
  const double _t192 = _hc1[2]*_t75;
  const double _t193 = _hc3[2]*_t81;
  const double _t194 = _hc4[1]*_t53;
  const double _t197 = _t194*_t196;
  const double _t198 = _t190*_t193 + _t191*_t192 - _t197 + _t50*na + _t96;
  const double _t199 = _t198*_t56;
  const double _t200 = _hc7[1]*_t191 + _t120;
  const double _t201 = (0.1e1 / 0.4e1)*_hc1[2]*_hc2[0]*_t191 + (0.1e1 / 0.4e1)*_hc3[2]*_hc4[0]*_t190 + 0.4e1*_hc8[0]*_t48*na - _t124*_t191 - _t131 - _t197;
  const double _t202 = _t201*_t71;
  const double _t204 = -_t159 - _t164*_t191;
  double _hc14[(_KMAX) >= 4 ? 5 : (_KMAX) >= 3 ? 4 : (_KMAX) >= 2 ? 3 : (_KMAX) >= 1 ? 2 : 1];
  XC_CAT(pmgb_b0_k, _KMAX)(p, 0, _hc14);
  const double _t100 = _hc14[1]*_t99;
  const double _t105 = _t100*_t104;
  const double _t113 = _hc14[1]*_t112;
  const double _t114 = (0.32e2 / 0.3e1)*_t113;
  const double _t116 = _t105*_t106*_t55 + _t107*_t26*_t46 + _t108*_t111*_t38 + _t114*_t115*_t26 - _t57;
  const double _t135 = _hc14[1]*_t134;
  const double _t142 = _t100*_t141;
  const double _t143 = _t142*_t2;
  const double _t144 = (0.1e1 / 0.4e1)*_t143;
  const double _t148 = _t113*_t141;
  const double _t150 = -_t135*_t138 + _t139*_t48*_t61*nb + _t144*_t70 + (0.4e1 / 0.3e1)*_t147*_t38 + 0.8e1*_t148*_t149*nb - _t72;
  const double _t154 = -_t113*_t138 + (0.8e1 / 0.3e1)*_t142*_t149*nb + (0.1e1 / 0.3e1)*_t147*_t29 + _t152*_t153*na*nb;
  const double _t166 = _hc13[1]*_t25;
  const double _t167 = _hc13[0]*_t79;
  const double _t176 = _t100*_t110;
  const double _t177 = _hc6[0]*_t176;
  const double _t179 = _t177*_t178;
  const double _t180 = _t170*_t26 + _t173*_t175 + _t179*_t26;
  const double _t181 = _t165*_t166 + _t167*_t169 + _t180 + _t24*(_hc11[1]*_t79 + _t156) - _t36*nb + _t37*(_t121*_t151 + _t154 - _t43) + _t44*(-_t1*_t98 + _t116 - _t47*nb) + _t58*(-_t1*_t133 + _t121*_t122 + _t150 - _t63);
  const double _t182 = _t181*_t23;
  const double _t184 = _t183*_t73;
  const double _t185 = _hc0[0]*_hc14[1];
  const double _t186 = _t184*_t185;
  const double _t189 = _t186*_t188 + _t74;
  const double _t205 = _hc13[0]*_t169;
  const double _t206 = _t166*_t204 + _t180 + _t191*_t205 + _t24*(_hc11[1]*_t191 + _t156) - _t36*na + _t37*(_t151*_t200 + _t154 - _t203*_t42) + _t44*(-_t1*_t199 + _t116 - _t47*na) + _t58*(-_t1*_t202 + _t122*_t200 + _t150 - _t62*na);
  const double _t207 = _t206*_t23;
  const double dF_dna = _t1*_t182 + _t189;
  const double dF_dnb = _t1*_t207 + _t189;
  if(out->vrho != NULL) out->vrho[ip*p->dim.vrho + 0] += dF_dna;
  if(out->vrho != NULL) out->vrho[ip*p->dim.vrho + 1] += dF_dnb;
#endif
#if _KMAX >= 2
  const double _t209 = 0.16e2*_t87;
  const double _t211 = (0.4e1 / 0.3e1)*_t92;
  const double _t213 = (0.1e1 / (_t1 * _t1 * _t1 * _t1));
  const double _t214 = 0.24e2*_t213;
  const double _t216 = xc_powr(_t1, -14, 3);
  const double _t217 = xc_powr(0.6e1, 2, 3);
  const double _t218 = (0.1e1 / _t140);
  const double _t219 = _t217*_t218;
  const double _t220 = _t216*_t219;
  const double _t222 = (0.1e1 / 0.9e1)*na;
  const double _t224 = xc_powr(_t1, -13, 3);
  const double _t225 = _t224*_t6;
  const double _t226 = (0.32e2 / 0.9e1)*_t225;
  const double _t229 = 0.2e1*_t87;
  const double _t230 = _t229*_t9;
  const double _t231 = -_t152 + _t230;
  const double _t232 = (_t79 * _t79);
  const double _t234 = -_t231;
  const double _t235 = (_t78 * _t78);
  const double _t237 = xc_powr(na, -8, 3);
  const double _t238 = (0.1e1 / 0.36e2)*_t219;
  const double _t240 = (0.2e1 / 0.9e1)*_t6;
  const double _t241 = xc_powr(na, -7, 3);
  const double _t250 = xc_powr(0.2e1, 1, 6);
  const double _t251 = _t15*_t250*_t64;
  const double _t258 = xc_powr(_t1, -11, 3);
  const double _t265 = _t251*_t258;
  const double _t272 = (0.160e3 / 0.9e1)*_t26;
  const double _t277 = (0.2e1 / 0.9e1)*_t109;
  const double _t286 = _t68*xc_powr(0.3e1*na + 0.3e1*nb, 2, 3);
  const double _t291 = (0.4e1 / 0.15e2)*_t2;
  const double _t292 = (0.2e1 / 0.45e2)*_t118;
  const double _t299 = xc_powr(_t1, -8, 3);
  const double _t303 = _t217*_t4;
  const double _t310 = (0.40e2 / 0.9e1)*nb;
  const double _t327 = 0.4e1*nb;
  const double _t334 = (0.10e2 / 0.9e1)*_t26;
  const double _t345 = _t277*_t6;
  const double _t352 = (0.1e1 / 0.6e1)*_t157;
  const double _t354 = xc_powr(_t1, -13, 6);
  const double _t357 = _t16*_t18;
  const double _t369 = 0.3e1*_t231;
  const double _t385 = (0.64e2 / 0.9e1)*_t28;
  const double _t406 = (0.8e1 / 0.3e1)*_t187;
  const double _t409 = (0.8e1 / 0.9e1)*_t137;
  const double _t415 = (0.1e1 / 0.2e1)*_t87;
  const double _t439 = _t64*_t69;
  const double _t441 = _t191*_t79;
  const double _t452 = xc_powr(_t1, -19, 6);
  const double _t464 = 0.6e1*_t87;
  const double _t465 = _t464*_t9;
  const double _t473 = _t152 + _t230;
  const double _t474 = (_t191 * _t191);
  const double _t475 = -_t473;
  const double _t476 = (_t190 * _t190);
  const double _t477 = xc_powr(nb, -8, 3);
  const double _t479 = xc_powr(nb, -7, 3);
  const double _t496 = 0.3e1*_t473;
  const double _t208 = (0.3e1 / 0.10e2)*_t33;
  const double _t210 = _hc5[0]*_t209;
  const double _t212 = _hc5[1]*_t211;
  const double _t215 = _t214*_t89;
  const double _t221 = _hc5[2]*_t220;
  const double _t223 = _t221*_t222;
  const double _t227 = _t226*_t94;
  const double _t228 = _t215*nb + _t223*nb + _t227*nb;
  const double _t233 = _hc1[5]*_t75;
  const double _t236 = _hc3[5]*_t81;
  const double _t239 = _hc2[2]*_t52;
  const double _t242 = _hc2[1]*_t241;
  const double _t243 = _t6*_t84;
  const double _t244 = (0.1e1 / 0.12e2)*_t243;
  const double _t245 = _t192*_t231 + _t193*_t234 + _t232*_t233 + _t235*_t236 + _t237*_t238*_t239 + _t240*_t242*_t52 - _t244*_t80;
  const double _t246 = -_t210*nb - _t212*nb + _t228 + _t245;
  const double _t247 = _t246*_t56;
  const double _t252 = _t251*_t38;
  const double _t254 = (0.7e1 / 0.15e2)*_t55;
  const double _t255 = _hc6[0]*_t45;
  const double _t256 = (0.64e2 / 0.3e1)*_t255;
  const double _t257 = _t256*_t87;
  const double _t259 = _t258*_t38;
  const double _t260 = _t251*_t259;
  const double _t261 = _hc6[2]*_t260;
  const double _t262 = (0.16e2 / 0.27e2)*_t261;
  const double _t263 = _t172*_t38;
  const double _t264 = _t263*_t91;
  const double _t266 = _hc6[1]*_t265;
  const double _t270 = _hc6[0]*_t265;
  const double _t273 = _hc6[0]*_t91;
  const double _t278 = _t117*_t277;
  const double _t279 = -_hc7[5]*_t155;
  const double _t280 = _hc7[4]*_t79 + _t279;
  const double _t281 = -_hc7[4]*_t155;
  const double _t282 = _hc7[3]*_t79 + _t281;
  const double _t283 = _hc7[1]*_t231 - _t155*_t280 + _t278 + _t282*_t79;
  const double _t284 = (0.3e1 / 0.8e1)*_t40;
  const double _t285 = _hc8[0]*_t209;
  const double _t287 = _hc9[3]*_t232;
  const double _t288 = _hc8[1]*_t211;
  const double _t289 = _t123*_t67;
  const double _t290 = _t289*_t79;
  const double _t293 = _hc8[2]*_t220;
  const double _t294 = _t126*_t214*nb + _t127*_t292 + _t130*_t226*nb + _t222*_t293*nb;
  const double _t295 = -_t124*_t231 + _t245 - _t285*nb - _t286*_t287 - _t288*nb - _t290*_t291 + _t294;
  const double _t296 = _t295*_t71;
  const double _t298 = 0.8e1*_t121;
  const double _t300 = _hc10[0]*_t60;
  const double _t301 = _t209*_t300;
  const double _t302 = _t301*na;
  const double _t304 = _t303*_t38;
  const double _t305 = (0.7e1 / 0.24e2)*_t304;
  const double _t306 = _t305*_t70;
  const double _t307 = _hc10[2]*_t303;
  const double _t308 = _t258*_t307;
  const double _t309 = (0.2e1 / 0.9e1)*_t308*_t38;
  const double _t311 = _t145*_t38;
  const double _t312 = _t311*_t91;
  const double _t313 = _t310*_t312;
  const double _t314 = _hc10[1]*_t303;
  const double _t318 = _t139*_t258;
  const double _t322 = _t139*_t91;
  const double _t328 = _t153*_t87;
  const double _t329 = _t327*_t328;
  const double _t330 = _t29*_t308;
  const double _t331 = (0.1e1 / 0.18e2)*_t330;
  const double _t332 = _t145*_t29;
  const double _t333 = _t332*_t91;
  const double _t335 = _t258*_t314;
  const double _t346 = _hc11[2]*_t345;
  const double _t347 = -_hc11[5]*_t155;
  const double _t348 = _hc11[4]*_t79 + _t347;
  const double _t349 = -_hc11[4]*_t155;
  const double _t350 = _hc11[3]*_t79 + _t349;
  const double _t351 = _t163*_t79;
  const double _t353 = _t351*_t352;
  const double _t355 = _t17*_t354;
  const double _t356 = (0.7e1 / 0.72e2)*_t355;
  const double _t358 = ((_hc12[1]) * (_hc12[1]));
  const double _t359 = (0.1e1 / _t25);
  const double _t360 = _t358*_t359;
  const double _t361 = _t357*_t360;
  const double _t362 = _t232*_t361;
  const double _t363 = _hc12[3]*_t232;
  const double _t364 = _t162*_t19;
  const double _t365 = _t356 + _t362 - _t363*_t364;
  const double _t366 = -_t164*_t231 + _t353 + _t365;
  const double _t367 = (_t165 * _t165);
  const double _t371 = 0.3e1*_t160;
  const double _t375 = _hc12[0]*_t358;
  const double _t379 = _t165*_t79;
  const double _t380 = (0.16e2 / 0.3e1)*_t34;
  const double _t381 = _t107*_t380;
  const double _t382 = (0.8e1 / 0.9e1)*_t111;
  const double _t383 = _t29*nb;
  const double _t384 = _t28*_t383;
  const double _t387 = _t380*_t87;
  const double _t388 = _hc6[0]*_t387;
  const double _t389 = _t172*_t91;
  const double _t390 = (0.40e2 / 0.27e2)*_t389;
  const double _t391 = _hc6[2]*_t251;
  const double _t392 = _t258*_t391;
  const double _t410 = _t58/xc_powi(_t22, 6);
  const double _t416 = _hc1[2]*_hc2[0];
  const double _t417 = _t415*_t416;
  const double _t418 = _hc3[2]*_hc4[0];
  const double _t419 = _t415*_t418;
  const double _t420 = _t419*_t9;
  const double _t421 = _t233*_t79;
  const double _t422 = _t236*_t78;
  const double _t423 = _hc1[2]*_t191;
  const double _t424 = (0.1e1 / 0.24e2)*_t243;
  const double _t425 = _t423*_t424;
  const double _t426 = _hc4[1]*_t6;
  const double _t427 = _t195*_t426;
  const double _t428 = (0.1e1 / 0.24e2)*_t427;
  const double _t429 = _t428*_t82;
  const double _t430 = -_hc5[0]*_t125 - _hc5[1]*_t129 + _t190*_t422 + _t191*_t421 + _t228 + _t417*_t9 - _t420 - _t425 - _t429 + _t50 - _t90 - _t95;
  const double _t431 = _t1*_t56;
  const double _t432 = _hc7[3]*_t191 + _t281;
  const double _t433 = _hc7[4]*_t191 + _t279;
  const double _t434 = -_t155*_t433 + _t278;
  const double _t435 = _hc7[1]*_t230 + _t432*_t79 + _t434;
  const double _t436 = (0.2e1 / 0.5e1)*_t289;
  const double _t437 = _t109*_t436;
  const double _t438 = _t191*_t289;
  const double _t440 = _hc9[3]*_t439;
  const double _t442 = (0.1e1 / 0.2e1)*_hc1[2]*_hc2[0]*_t87*_t9 + (0.1e1 / 0.4e1)*_hc1[5]*_hc2[0]*_t191*_t79 + (0.1e1 / 0.4e1)*_hc3[5]*_hc4[0]*_t190*_t78 - _hc8[0]*_t125 + 0.24e2*_hc8[0]*_t213*na*nb + 0.4e1*_hc8[0]*_t48 - _hc8[1]*_t129 + (0.32e2 / 0.9e1)*_hc8[1]*_t224*_t3*_t5*na*nb + (0.1e1 / 0.9e1)*_hc8[2]*_t216*_t217*_t218*na*nb + (0.2e1 / 0.45e2)*_hc9[0]*_t118*_t64*_t67 - _t126*_t88 - _t128*_t290 - _t128*_t438 - _t130*_t93 - _t420 - _t425 - _t429 - _t437*_t9 - _t440*_t441;
  const double _t443 = _t1*_t71;
  const double _t446 = _hc11[3]*_t191 + _t349;
  const double _t447 = _hc11[4]*_t191 + _t347;
  const double _t448 = -_t155*_t447 + _t346;
  const double _t449 = _t163*_t191;
  const double _t450 = _t361*_t441;
  const double _t451 = _hc12[3]*_t364;
  const double _t453 = _t163*_t452;
  const double _t454 = _t453*_t9;
  const double _t455 = _t356 - _t454;
  const double _t456 = _t158*_t351 + _t158*_t449 - _t441*_t451 + _t450 + _t455;
  const double _t459 = _t204*_t79;
  const double _t466 = _t29*na;
  const double _t467 = _t28*_t466;
  const double _t468 = _hc6[0]*na;
  const double _t478 = _hc4[2]*_t53;
  const double _t480 = _hc3[2]*_t190;
  const double _t481 = (0.1e1 / 0.12e2)*_t427;
  const double _t482 = _t192*_t473 + _t193*_t475 + _t194*_t240*_t479 + _t233*_t474 + _t236*_t476 + _t238*_t477*_t478 - _t480*_t481;
  const double _t483 = -_t210*na - _t212*na + _t228 + _t482;
  const double _t484 = _t483*_t56;
  const double _t485 = _hc7[1]*_t473 + _t191*_t432 + _t434;
  const double _t486 = _hc9[3]*_t474;
  const double _t487 = -_t124*_t473 - _t285*na - _t286*_t486 - _t288*na - _t291*_t438 + _t294 + _t482;
  const double _t488 = _t487*_t71;
  const double _t489 = 0.8e1*_t200;
  const double _t490 = _t352*_t449;
  const double _t491 = _t361*_t474;
  const double _t492 = _hc12[3]*_t474;
  const double _t493 = _t356 - _t364*_t492 + _t491;
  const double _t494 = -_t164*_t473 + _t490 + _t493;
  const double _t495 = (_t204 * _t204);
  const double _t248 = ((_hc14[1]) * (_hc14[1]));
  const double _t249 = _t248/xc_powr(_t1, 5, 3);
  const double _t253 = _t249*_t252;
  const double _t267 = _t113*_t266;
  const double _t268 = (0.64e2 / 0.9e1)*_t267;
  const double _t269 = _t248*_t59;
  const double _t271 = _t269*_t270;
  const double _t274 = _t104*_t113;
  const double _t275 = _t273*_t274;
  const double _t276 = -0.2e1 / 0.15e2*_hc14[1]*_t101*_t102*_t118*_t14*_t55*_t99 + _t253*_t254 + _t257*_t26 + _t26*_t262 + (0.160e3 / 0.27e2)*_t26*_t264 + _t26*_t268 + (0.320e3 / 0.9e1)*_t26*_t275 + _t271*_t272;
  const double _t297 = _t135*_t137;
  const double _t315 = _t113*_t314;
  const double _t316 = _t258*_t315;
  const double _t317 = (0.8e1 / 0.3e1)*_t316;
  const double _t319 = _t269*_t303;
  const double _t320 = (0.20e2 / 0.3e1)*_t319;
  const double _t321 = _t318*_t320;
  const double _t323 = _t148*_t322;
  const double _t324 = (0.80e2 / 0.3e1)*_t323;
  const double _t325 = -0.16e2 / 0.3e1*_hc14[1]*_hc7[0]*_t109*_t134*_t3*_t5 - 0.1e1 / 0.6e1*_hc14[1]*_t118*_t140*_t3*_t70*_t99 - 0.2e1*_hc7[0]*_t20*_t217*_t218*_t248*_t299 + _t249*_t306 + _t26*_t309 + _t26*_t317 + _t302*nb + _t313*na + _t321*nb + _t324*nb;
  const double _t326 = _t113*_t137;
  const double _t336 = _t100*_t335;
  const double _t337 = (0.8e1 / 0.9e1)*_t336;
  const double _t338 = _t248*_t303;
  const double _t339 = _t259*_t338;
  const double _t340 = _t139*_t339;
  const double _t341 = (0.28e2 / 0.9e1)*_t340;
  const double _t342 = _t142*_t322;
  const double _t343 = (0.80e2 / 0.9e1)*_t342;
  const double _t344 = -0.16e2 / 0.3e1*_hc14[1]*_hc7[0]*_t109*_t112*_t3*_t5 - 0.10e2 / 0.3e1*_hc7[0]*_t217*_t218*_t248*_t299*_t59 + _t26*_t331 + _t26*_t337 + _t329*na + _t333*_t334 + _t341*nb + _t343*nb;
  const double _t368 = _hc13[2]*_t25;
  const double _t370 = _hc13[0]*_t168;
  const double _t372 = _hc12[3]*_hc13[0];
  const double _t373 = _t232*_t372;
  const double _t374 = 0.6e1*_hc13[0];
  const double _t376 = _t374*_t375;
  const double _t377 = 0.6e1*_hc13[1];
  const double _t378 = _t168*_t377;
  const double _t386 = _t177*_t385;
  const double _t393 = _t105*_t28;
  const double _t394 = _t273*_t393;
  const double _t395 = _t248*_t260;
  const double _t396 = _t28*_t395;
  const double _t397 = _hc6[0]*_t396;
  const double _t398 = _t100*_t28;
  const double _t399 = _t266*_t398;
  const double _t400 = (0.64e2 / 0.27e2)*_t399;
  const double _t401 = -_t175*_t390 - 0.4e1 / 0.27e2*_t175*_t392 - _t26*_t388 - 0.320e3 / 0.27e2*_t26*_t394 - 0.224e3 / 0.27e2*_t26*_t397 - _t26*_t400;
  const double _t402 = _t166*_t366 + _t232*_t376 + _t24*(_hc11[1]*_t231 - _t155*_t348 + _t346 + _t350*_t79) + _t367*_t368 + _t369*_t370 + _t37*((0.16e2 / 0.3e1)*_hc10[0]*_hc14[1]*_t109*_t140*_t3*_t99*nb + 0.4e1*M_PI*_hc10[0]*_t29*_t48*nb + (0.2e1 / 0.3e1)*_hc10[1]*_t109*_t140*_t29*_t3*nb + 0.4e1*_t283*_t38 - _t298*_t326 - _t344) + _t371*_t373 + _t378*_t379 + _t381*nb + _t382*_t384 + _t386*nb + _t401 + _t44*((0.64e2 / 0.3e1)*_hc14[1]*_hc6[0]*_t101*_t102*_t109*_t112*_t14*nb + (0.2e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t2*_t97*_t99 + (0.64e2 / 0.3e1)*_hc6[0]*_t30*_t31*_t38*_t48*nb + (0.32e2 / 0.9e1)*_hc6[1]*_t101*_t102*_t109*_t14*_t38*nb - _t1*_t247 - _t208*_t97 - _t276) + _t58*(0.16e2*_hc10[0]*_hc14[1]*_t109*_t112*_t140*_t3*nb + 0.16e2*M_PI*_hc10[0]*_t38*_t48*nb + (0.8e1 / 0.3e1)*_hc10[1]*_t109*_t140*_t3*_t38*nb + (0.1e1 / 0.2e1)*_hc14[1]*_t132*_t140*_t2*_t3*_t99 - _t1*_t296 - _t132*_t284 + 0.6e1*_t283*_t59 - _t297*_t298 - _t325);
  const double _t403 = _t23*_t402;
  const double _t404 = _t183*_t185;
  const double _t405 = _t181*_t404;
  const double _t407 = _t219*_t249;
  const double _t408 = (0.2e1 / 0.9e1)*_t184;
  const double _t411 = _t410*_t73;
  const double _t412 = (0.20e2 / 0.9e1)*_t411;
  const double _t413 = _t20*_t407;
  const double _t414 = _t186*_t409 - _t407*_t408 + _t412*_t413;
  const double _t444 = 0.4e1*_t297;
  const double _t445 = 0.4e1*_t326;
  const double _t457 = _t165*_t368;
  const double _t458 = _hc13[1]*_t169;
  const double _t460 = _t191*_t458;
  const double _t461 = _hc12[3]*_t167;
  const double _t462 = _t371*_t461;
  const double _t463 = _t376*_t79;
  const double _t469 = _t176*_t468;
  const double _t470 = _t165*_t460 + _t166*_t456 + _t170*na + _t170*nb + _t173*_t384 + _t173*_t467 + _t178*_t469 + _t179*nb + _t191*_t462 + _t191*_t463 + _t204*_t457 + _t24*(_hc11[1]*_t230 + _t446*_t79 + _t448) - _t36 + _t37*((0.8e1 / 0.3e1)*_hc10[0]*_hc14[1]*_t109*_t140*_t3*_t99*na + (0.8e1 / 0.3e1)*_hc10[0]*_hc14[1]*_t109*_t140*_t3*_t99*nb + 0.2e1*M_PI*_hc10[0]*_t29*_t48*na + 0.2e1*M_PI*_hc10[0]*_t29*_t48*nb + (0.1e1 / 0.3e1)*_hc10[1]*_t109*_t140*_t29*_t3*na + (0.1e1 / 0.3e1)*_hc10[1]*_t109*_t140*_t29*_t3*nb - _t121*_t445 - _t200*_t445 - _t344 + 0.4e1*_t38*_t435 - 0.2e1*_t42) + _t370*_t465 + _t401 + _t44*((0.32e2 / 0.3e1)*_hc14[1]*_hc6[0]*_t101*_t102*_t109*_t112*_t14*na + (0.32e2 / 0.3e1)*_hc14[1]*_hc6[0]*_t101*_t102*_t109*_t112*_t14*nb + (0.1e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t198*_t2*_t99 + (0.1e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t2*_t97*_t99 + (0.32e2 / 0.3e1)*_hc6[0]*_t30*_t31*_t38*_t48*na + (0.32e2 / 0.3e1)*_hc6[0]*_t30*_t31*_t38*_t48*nb + (0.16e2 / 0.9e1)*_hc6[1]*_t101*_t102*_t109*_t14*_t38*na + (0.16e2 / 0.9e1)*_hc6[1]*_t101*_t102*_t109*_t14*_t38*nb - _t199 - _t276 - _t430*_t431 - _t47 - _t98) + _t458*_t459 + _t58*(0.8e1*_hc10[0]*_hc14[1]*_t109*_t112*_t140*_t3*na + 0.8e1*_hc10[0]*_hc14[1]*_t109*_t112*_t140*_t3*nb + 0.8e1*M_PI*_hc10[0]*_t38*_t48*na + 0.8e1*M_PI*_hc10[0]*_t38*_t48*nb + (0.4e1 / 0.3e1)*_hc10[1]*_t109*_t140*_t3*_t38*na + (0.4e1 / 0.3e1)*_hc10[1]*_t109*_t140*_t3*_t38*nb + (0.1e1 / 0.4e1)*_hc14[1]*_t132*_t140*_t2*_t3*_t99 + (0.1e1 / 0.4e1)*_hc14[1]*_t140*_t2*_t201*_t3*_t99 - _t121*_t444 - _t133 - _t200*_t444 - _t202 - _t325 + 0.6e1*_t435*_t59 - _t442*_t443 - _t62);
  const double _t471 = _t23*_t470;
  const double _t472 = _t206*_t404;
  const double _t497 = _t371*_t372;
  const double _t498 = _t191*_t378;
  const double _t499 = _t166*_t494 + _t204*_t498 + _t24*(_hc11[1]*_t473 + _t191*_t446 + _t448) + _t368*_t495 + _t37*((0.16e2 / 0.3e1)*_hc10[0]*_hc14[1]*_t109*_t140*_t3*_t99*na + 0.4e1*M_PI*_hc10[0]*_t29*_t48*na + (0.2e1 / 0.3e1)*_hc10[1]*_t109*_t140*_t29*_t3*na - _t326*_t489 - _t344 + 0.4e1*_t38*_t485) + _t370*_t496 + _t376*_t474 + _t381*na + _t382*_t467 + _t385*_t469 + _t401 + _t44*((0.64e2 / 0.3e1)*_hc14[1]*_hc6[0]*_t101*_t102*_t109*_t112*_t14*na + (0.2e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t198*_t2*_t99 + (0.64e2 / 0.3e1)*_hc6[0]*_t30*_t31*_t38*_t48*na + (0.32e2 / 0.9e1)*_hc6[1]*_t101*_t102*_t109*_t14*_t38*na - _t1*_t484 - _t198*_t208 - _t276) + _t474*_t497 + _t58*(0.16e2*_hc10[0]*_hc14[1]*_t109*_t112*_t140*_t3*na + 0.16e2*M_PI*_hc10[0]*_t38*_t48*na + (0.8e1 / 0.3e1)*_hc10[1]*_t109*_t140*_t3*_t38*na + (0.1e1 / 0.2e1)*_hc14[1]*_t140*_t2*_t201*_t3*_t99 - _t1*_t488 - _t201*_t284 - _t297*_t489 - _t325 + 0.6e1*_t485*_t59);
  const double _t500 = _t23*_t499;
  const double d2F_dna2 = _t1*_t403 + 0.2e1*_t182 + _t405*_t406 + _t414;
  const double d2F_dna_dnb = _t1*_t471 + _t182 + _t188*_t405 + _t188*_t472 + _t207 + _t414;
  const double d2F_dnb2 = _t1*_t500 + 0.2e1*_t207 + _t406*_t472 + _t414;
  if(out->v2rho2 != NULL) out->v2rho2[ip*p->dim.v2rho2 + 0] += d2F_dna2;
  if(out->v2rho2 != NULL) out->v2rho2[ip*p->dim.v2rho2 + 1] += d2F_dna_dnb;
  if(out->v2rho2 != NULL) out->v2rho2[ip*p->dim.v2rho2 + 2] += d2F_dnb2;
#endif
#if _KMAX >= 3
  const double _t503 = _t213*_t9;
  const double _t504 = 0.6e1*_t503;
  const double _t505 = -_t464 + _t504;
  const double _t506 = -_t505;
  const double _t507 = (_t79 * _t79 * _t79);
  const double _t509 = (_t78 * _t78 * _t78);
  const double _t512 = (0.1e1 / (na * na * na * na));
  const double _t513 = (0.1e1 / M_PI);
  const double _t514 = (0.1e1 / 0.36e2)*_t513;
  const double _t515 = _t512*_t514;
  const double _t517 = 0.4e1*_t87*_t9;
  const double _t518 = -_t49 + _t517;
  const double _t519 = -_t518;
  const double _t521 = xc_powr(na, -10, 3);
  const double _t522 = (0.14e2 / 0.27e2)*_t6;
  const double _t523 = _t521*_t522;
  const double _t525 = xc_powr(na, -11, 3);
  const double _t526 = (0.1e1 / 0.9e1)*_t219;
  const double _t527 = _t525*_t526;
  const double _t538 = (0.1e1 / 0.48e2)*_t219;
  const double _t539 = _t237*_t538;
  const double _t540 = xc_powi(_t1, -5);
  const double _t541 = 0.96e2*_t540;
  const double _t543 = xc_powi(_t1, -6);
  const double _t544 = _t543*nb;
  const double _t548 = xc_powr(_t1, -16, 3);
  const double _t549 = _t548*_t6;
  const double _t550 = (0.524e3 / 0.27e2)*_t549;
  const double _t552 = xc_powr(_t1, -17, 3);
  const double _t553 = _t219*_t552;
  const double _t560 = (0.160e3 / 0.9e1)*_t91;
  const double _t567 = (0.2e1 / 0.5e1)*_t118;
  const double _t569 = (0.3e1 / 0.5e1)*_t2;
  const double _t575 = (0.1e1 / _t31);
  const double _t576 = _t30*_t575;
  const double _t581 = 0.64e2*_t26;
  const double _t588 = _t26*_t540;
  const double _t589 = _t576*_t588;
  const double _t592 = _t216*_t26;
  const double _t596 = _t224*_t26;
  const double _t601 = (0.14e2 / 0.27e2)*_t91;
  const double _t605 = 0.2e1*_t231;
  const double _t620 = (0.2e1 / 0.5e1)*_t2;
  const double _t621 = _t64*_t67;
  const double _t626 = (0.8e1 / 0.135e3)*_t109;
  const double _t646 = _t109*_t6;
  const double _t661 = 0.8e1*_t258;
  const double _t676 = 0.48e2*_t213;
  const double _t679 = (0.112e3 / 0.9e1)*_t92;
  const double _t681 = _t540*nb;
  const double _t684 = _t216*nb;
  const double _t686 = _t224*nb;
  const double _t689 = 0.12e2*_t87;
  const double _t694 = (0.10e2 / 0.3e1)*nb;
  const double _t702 = 0.12e2*_t213;
  const double _t705 = _t219*_t258;
  const double _t711 = _t6*_t601;
  const double _t714 = _t171*_t6;
  const double _t733 = 0.3e1*_t357;
  const double _t734 = _t157*_t16;
  const double _t742 = (0.1e1 / 0.3e1)*_t157;
  const double _t748 = 0.3e1*_t506;
  const double _t757 = -_t48*_t9;
  const double _t758 = _t10 + _t757;
  const double _t779 = _t540*_t576;
  const double _t796 = 0.4e1*_t187;
  const double _t809 = (0.32e2 / 0.27e2)*_t646;
  const double _t813 = _t504 - 0.2e1*_t87;
  const double _t814 = -_t813;
  const double _t816 = _t757 + _t76;
  const double _t817 = _t232*_t816;
  const double _t821 = _t79*_t87;
  const double _t827 = (0.2e1 / 0.9e1)*nb;
  const double _t829 = (0.64e2 / 0.9e1)*_t225;
  const double _t837 = (0.1e1 / 0.144e3)*_t219;
  const double _t838 = _t237*_t837;
  const double _t839 = _t87*_t9;
  const double _t851 = (0.2e1 / 0.15e2)*_t118;
  const double _t853 = (0.4e1 / 0.15e2)*_t118;
  const double _t885 = (0.40e2 / 0.9e1)*na;
  const double _t889 = (0.16e2 / 0.3e1)*_t646;
  const double _t898 = 0.4e1*na;
  const double _t900 = (0.10e2 / 0.9e1)*na;
  const double _t901 = (0.1e1 / 0.9e1)*nb;
  const double _t905 = (0.2e1 / 0.3e1)*_t109;
  const double _t914 = xc_powr(_t1, -25, 6);
  const double _t917 = _t191*_t231;
  const double _t919 = _t79*_t9;
  const double _t982 = (0.2e1 / 0.9e1)*na;
  const double _t983 = (0.3e1 / 0.2e1)*_t503;
  const double _t984 = _t474*_t758;
  const double _t990 = (0.1e1 / 0.18e2)*_t479;
  const double _t993 = _t190*_t78;
  const double _t1007 = (0.2e1 / 0.3e1)*_t9;
  const double _t1009 = _t191*_t9;
  const double _t1017 = (0.10e2 / 0.9e1)*nb;
  const double _t1029 = 0.18e2*_t503;
  const double _t1038 = _t689*_t9;
  const double _t1040 = _t191*_t839;
  const double _t1044 = _t464 + _t504;
  const double _t1045 = -_t1044;
  const double _t1046 = (_t191 * _t191 * _t191);
  const double _t1047 = (_t190 * _t190 * _t190);
  const double _t1049 = (0.1e1 / (nb * nb * nb * nb));
  const double _t1050 = _t1049*_t514;
  const double _t1052 = _t49 + _t517;
  const double _t1053 = -_t1052;
  const double _t1054 = xc_powr(nb, -10, 3);
  const double _t1055 = _t1054*_t522;
  const double _t1057 = xc_powr(nb, -11, 3);
  const double _t1058 = _t1057*_t526;
  const double _t1069 = 0.2e1*_t473;
  const double _t1071 = _t1052*_t191;
  const double _t1079 = _t191*_t473;
  const double _t1085 = 0.3e1*_t1045;
  const double _t501 = (0.9e1 / 0.20e2)*_t33;
  const double _t502 = 0.72e2*_hc5[0]*_t213;
  const double _t508 = _hc1[9]*_t75;
  const double _t510 = _hc3[9]*_t81;
  const double _t511 = _hc2[3]*_t52;
  const double _t516 = _t511*_t515;
  const double _t520 = _hc2[1]*_t52;
  const double _t524 = _t520*_t523;
  const double _t528 = _t239*_t527;
  const double _t529 = (0.1e1 / 0.3e1)*_hc5[2]*_t220;
  const double _t530 = (0.32e2 / 0.3e1)*_hc5[1]*_t225;
  const double _t531 = (0.1e1 / 0.8e1)*_t243;
  const double _t532 = _hc1[2]*_t231;
  const double _t533 = _t531*_t532;
  const double _t534 = _hc1[5]*_t232;
  const double _t535 = _t531*_t534;
  const double _t536 = _t242*_t83;
  const double _t537 = _hc2[2]*_t80;
  const double _t542 = _t541*_t89;
  const double _t545 = _hc5[3]*_t513;
  const double _t546 = (0.1e1 / 0.9e1)*_t545;
  const double _t547 = _t544*_t546;
  const double _t551 = _t550*_t94;
  const double _t554 = _hc5[2]*_t553;
  const double _t555 = -_t334*_t554 - _t542*nb - _t547*na - _t551*nb;
  const double _t556 = _t192*_t506 + _t193*_t505 + _t231*_t421 + _t234*_t422 + _t421*_t518 + _t422*_t519 + _t502*nb + _t507*_t508 + _t509*_t510 - _t516 - _t524 - _t528 + _t529*nb + _t530*nb - _t533 - _t535 + _t536*_t80 + _t537*_t539 + _t555;
  const double _t557 = _t556*_t56;
  const double _t558 = _t255*_t87;
  const double _t559 = 0.64e2*_t558;
  const double _t561 = _t38*nb;
  const double _t562 = _t172*_t561;
  const double _t563 = (0.16e2 / 0.9e1)*_hc6[2];
  const double _t564 = _t260*_t563;
  const double _t577 = _t55*_t576;
  const double _t584 = _t26*_t38;
  const double _t585 = _hc6[3]*_t576;
  const double _t586 = _t540*_t585;
  const double _t587 = (0.8e1 / 0.27e2)*_t586;
  const double _t591 = (0.112e3 / 0.27e2)*_hc6[2];
  const double _t593 = _t252*_t592;
  const double _t595 = _hc6[0]*_t589;
  const double _t602 = _t117*_t601;
  const double _t603 = -_t602;
  const double _t604 = _t280*_t6;
  const double _t606 = _hc7[5]*_t345;
  const double _t607 = -_hc7[9]*_t155;
  const double _t608 = _hc7[8]*_t79 + _t607;
  const double _t609 = -_hc7[8]*_t155;
  const double _t610 = _hc7[7]*_t79 + _t609;
  const double _t611 = _hc7[4]*_t231 - _t155*_t608 + _t606 + _t610*_t79;
  const double _t612 = _hc7[4]*_t345;
  const double _t613 = -_hc7[7]*_t155;
  const double _t614 = _hc7[6]*_t79 + _t613;
  const double _t615 = _hc7[3]*_t231 - _t155*_t610 + _t612 + _t614*_t79;
  const double _t616 = _hc7[1]*_t506 - _t155*_t611 + _t171*_t604 + _t282*_t605 + _t603 + _t615*_t79;
  const double _t617 = (0.9e1 / 0.16e2)*_t40;
  const double _t618 = _hc9[6]*_t286;
  const double _t619 = _t2*_t436;
  const double _t622 = _t287*_t621;
  const double _t623 = _t440*_t79;
  const double _t624 = _t126*_t541;
  const double _t625 = _t624*nb;
  const double _t627 = _t127*_t626;
  const double _t628 = _hc8[3]*_t513;
  const double _t629 = (0.1e1 / 0.9e1)*_t544*_t628;
  const double _t630 = _t629*na;
  const double _t631 = _hc8[2]*_t553;
  const double _t632 = _t334*_t631;
  const double _t633 = _t130*_t550;
  const double _t634 = _t633*nb;
  const double _t635 = _t625 + _t627 + _t630 + _t632 + _t634;
  const double _t636 = (0.1e1 / 0.4e1)*_hc1[2]*_hc2[0]*_t506 + (0.1e1 / 0.6e1)*_hc1[2]*_hc2[1]*_t241*_t3*_t5*_t79 + (0.1e1 / 0.48e2)*_hc1[2]*_hc2[2]*_t217*_t218*_t237*_t79 + (0.1e1 / 0.4e1)*_hc1[5]*_hc2[0]*_t231*_t79 + (0.1e1 / 0.4e1)*_hc1[5]*_hc2[0]*_t518*_t79 + (0.1e1 / 0.4e1)*_hc1[9]*_hc2[0]*_t507 + (0.1e1 / 0.4e1)*_hc3[2]*_hc4[0]*_t505 + (0.1e1 / 0.4e1)*_hc3[5]*_hc4[0]*_t234*_t78 + (0.1e1 / 0.4e1)*_hc3[5]*_hc4[0]*_t519*_t78 + (0.1e1 / 0.4e1)*_hc3[9]*_hc4[0]*_t509 + 0.72e2*_hc8[0]*_t213*nb + (0.32e2 / 0.3e1)*_hc8[1]*_t224*_t3*_t5*nb + (0.1e1 / 0.3e1)*_hc8[2]*_t216*_t217*_t218*nb + (0.2e1 / 0.15e2)*_hc9[1]*_t118*_t64*_t67*_t79 - _t124*_t506 - _t231*_t619 - _t231*_t623 - _t507*_t618 - _t516 - _t518*_t623 - _t524 - _t528 - _t533 - _t535 - _t620*_t622 - _t635;
  const double _t637 = _t636*_t71;
  const double _t638 = _t300*_t87;
  const double _t639 = 0.48e2*_t638;
  const double _t642 = 0.12e2*_t283;
  const double _t644 = _t121*_t20;
  const double _t647 = _t121*_t646;
  const double _t649 = (0.40e2 / 0.3e1)*_t312;
  const double _t652 = _t259*_t307;
  const double _t653 = (0.2e1 / 0.3e1)*_t652;
  const double _t655 = _hc10[0]*nb;
  const double _t656 = _t655*_t91;
  const double _t658 = 0.20e2*_t59;
  const double _t660 = _t258*_t655;
  const double _t667 = _hc10[3]*_t540;
  const double _t668 = _t667*nb;
  const double _t669 = _t38*_t668;
  const double _t671 = _hc10[2]*_t540;
  const double _t677 = _t26*_t300;
  const double _t682 = _t139*_t681;
  const double _t683 = _t216*_t307;
  const double _t685 = _t139*_t684;
  const double _t687 = _t139*_t686;
  const double _t690 = _t153*_t689;
  const double _t695 = (0.1e1 / 0.6e1)*_t330;
  const double _t700 = (0.40e2 / 0.3e1)*_hc7[0];
  const double _t701 = _t29*_t668;
  const double _t703 = _t153*na;
  const double _t712 = _hc11[2]*_t711;
  const double _t713 = -_t712;
  const double _t715 = _hc11[5]*_t345;
  const double _t716 = -_hc11[9]*_t155;
  const double _t717 = _hc11[8]*_t79 + _t716;
  const double _t718 = -_hc11[8]*_t155;
  const double _t719 = _hc11[7]*_t79 + _t718;
  const double _t720 = _hc11[4]*_t231 - _t155*_t717 + _t715 + _t719*_t79;
  const double _t721 = _hc11[4]*_t345;
  const double _t722 = -_hc11[7]*_t155;
  const double _t723 = _hc11[6]*_t79 + _t722;
  const double _t724 = _hc11[3]*_t231 - _t155*_t719 + _t721 + _t723*_t79;
  const double _t725 = _t17*_t452;
  const double _t726 = (0.91e2 / 0.432e3)*_t725;
  const double _t727 = _t351*_t354;
  const double _t728 = _hc12[6]*_t507;
  const double _t729 = (0.1e1 / ((_hc12[0]) * (_hc12[0]) * (_hc12[0]) * (_hc12[0])));
  const double _t730 = ((_hc12[1]) * (_hc12[1]) * (_hc12[1]));
  const double _t731 = _t507*_t730;
  const double _t732 = _t729*_t731;
  const double _t735 = _t360*_t734;
  const double _t736 = _t232*_t735;
  const double _t737 = _t451*_t79;
  const double _t738 = 0.3e1*_hc12[1]*_hc12[3]*_t12*_t13*_t15*_t18*_t359*_t507*p->cam_omega + (0.1e1 / 0.4e1)*_hc12[1]*_t12*_t13*_t15*_t157*_t161*_t231*p->cam_omega + (0.1e1 / 0.4e1)*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t232*p->cam_omega + _t12*_t13*_t15*_t18*_t231*_t358*_t359*_t79*p->cam_omega + _t12*_t13*_t15*_t18*_t358*_t359*_t518*_t79*p->cam_omega - _t164*_t506 - _t231*_t737 - _t364*_t728 - _t518*_t737 - _t726 - 0.7e1 / 0.24e2*_t727 - _t732*_t733 - 0.1e1 / 0.2e1*_t736;
  const double _t739 = (_t165 * _t165 * _t165);
  const double _t741 = _t163*_t18;
  const double _t743 = (0.7e1 / 0.36e2)*_t355;
  const double _t744 = _t162*_t18;
  const double _t745 = _t363*_t744;
  const double _t746 = 0.2e1*_t362 + _t743 - _t745;
  const double _t747 = -_t231*_t741 + _t351*_t742 + _t746;
  const double _t750 = _t160*_t369;
  const double _t752 = 0.9e1*_t168;
  const double _t753 = _t366*_t752;
  const double _t755 = _t231*_t752;
  const double _t759 = _t752*_t758;
  const double _t760 = -_t159 - _t164*_t758;
  const double _t762 = 0.9e1*_t160;
  const double _t764 = 0.18e2*_hc12[0];
  const double _t765 = _hc12[1]*_t764;
  const double _t767 = _t232*_t375;
  const double _t769 = _hc6[0]*_t34;
  const double _t770 = _t209*_t769;
  const double _t771 = _t28*_t29;
  const double _t772 = _t389*_t771;
  const double _t773 = _t384*_t392;
  const double _t778 = _t213*_t769;
  const double _t780 = _t216*_t391;
  const double _t784 = _t172*_t771;
  const double _t799 = (0.20e2 / 0.3e1)*_t20;
  const double _t803 = (0.20e2 / 0.3e1)*_t410;
  const double _t805 = _t37/xc_powi(_t22, 7);
  const double _t806 = (0.80e2 / 0.3e1)*_t805;
  const double _t812 = _hc5[0]*nb;
  const double _t815 = _t191*_t233;
  const double _t818 = _t190*_t236;
  const double _t819 = _t235*_t510;
  const double _t820 = _hc1[5]*_hc2[0];
  const double _t822 = _t820*_t821;
  const double _t823 = _hc3[5]*_hc4[0];
  const double _t824 = _t823*_t87;
  const double _t825 = _t78*_t824;
  const double _t826 = _t825*_t9;
  const double _t828 = _hc5[1]*nb;
  const double _t830 = _hc3[2]*_t428;
  const double _t831 = _t234*_t830;
  const double _t832 = _hc3[5]*_t235;
  const double _t833 = _t428*_t832;
  const double _t834 = _t242*_t6;
  const double _t835 = (0.1e1 / 0.18e2)*_t834;
  const double _t836 = _hc2[2]*_t423;
  const double _t840 = _hc1[2]*_t85;
  const double _t841 = _t839*_t840;
  const double _t842 = _hc1[5]*_t441;
  const double _t843 = _t244*_t842;
  const double _t844 = -_t210 - _t212 + _t555;
  const double _t845 = _t190*_t819 + _t192*_t814 + _t193*_t813 + _t215 + _t221*_t827 + _t223 + _t227 + _t231*_t815 + _t234*_t818 + _t423*_t835 + _t508*_t817 + _t676*_t812 + _t822*_t9 - _t826 + _t828*_t829 - _t831 - _t833 + _t836*_t838 - _t841 - _t843 + _t844;
  const double _t846 = (0.128e3 / 0.3e1)*_t558;
  const double _t847 = _t562*_t91;
  const double _t848 = _t264*na;
  const double _t849 = (0.32e2 / 0.27e2)*_t261;
  const double _t855 = (0.320e3 / 0.9e1)*_t468;
  const double _t860 = (0.32e2 / 0.9e1)*_t38;
  const double _t862 = _hc7[7]*_t191 + _t609;
  const double _t863 = _hc7[8]*_t191 + _t607;
  const double _t864 = -_t155*_t863 + _t606;
  const double _t865 = _hc7[4]*_t230 + _t79*_t862 + _t864;
  const double _t866 = _hc7[6]*_t191 + _t613;
  const double _t867 = -_t155*_t862 + _t612;
  const double _t868 = _hc7[3]*_t230 + _t79*_t866 + _t867;
  const double _t869 = _hc7[1]*_t814 - _t155*_t865 + _t230*_t282 + _t231*_t432 + _t280*_t345 + _t345*_t433 + _t603 + _t79*_t868;
  const double _t870 = _t128*_t289;
  const double _t871 = _t289*_t91;
  const double _t872 = (0.8e1 / 0.15e2)*_t871;
  const double _t873 = _t191*_t440;
  const double _t874 = _hc9[3]*_t621;
  const double _t875 = _t109*_t874;
  const double _t876 = (0.4e1 / 0.5e1)*_t875;
  const double _t877 = _t79*_t876;
  const double _t878 = _t441*_t874;
  const double _t879 = _t291*_t878;
  const double _t880 = (0.1e1 / 0.4e1)*_hc1[2]*_hc2[0]*_t814 + (0.1e1 / 0.18e2)*_hc1[2]*_hc2[1]*_t191*_t241*_t3*_t5 + (0.1e1 / 0.144e3)*_hc1[2]*_hc2[2]*_t191*_t217*_t218*_t237 + (0.1e1 / 0.4e1)*_hc1[5]*_hc2[0]*_t191*_t231 + _hc1[5]*_hc2[0]*_t79*_t87*_t9 + (0.1e1 / 0.4e1)*_hc1[9]*_hc2[0]*_t232*_t816 + (0.1e1 / 0.4e1)*_hc3[2]*_hc4[0]*_t813 + (0.1e1 / 0.4e1)*_hc3[5]*_hc4[0]*_t190*_t234 + (0.1e1 / 0.4e1)*_hc3[9]*_hc4[0]*_t190*_t235 + 0.24e2*_hc8[0]*_t213*na + 0.48e2*_hc8[0]*_t213*nb + (0.32e2 / 0.9e1)*_hc8[1]*_t224*_t3*_t5*na + (0.64e2 / 0.9e1)*_hc8[1]*_t224*_t3*_t5*nb + (0.1e1 / 0.9e1)*_hc8[2]*_t216*_t217*_t218*na + (0.2e1 / 0.9e1)*_hc8[2]*_t216*_t217*_t218*nb + (0.2e1 / 0.45e2)*_hc9[1]*_t118*_t191*_t64*_t67 + (0.4e1 / 0.45e2)*_hc9[1]*_t118*_t64*_t67*_t79 - _t124*_t814 - _t128*_t622 - _t231*_t870 - _t231*_t873 - _t285 - _t288 - _t618*_t817 - _t635 - _t826 - _t831 - _t833 - _t841 - _t843 - _t872*_t9 - _t877*_t9 - _t879;
  const double _t881 = 0.32e2*_t638;
  const double _t883 = _t20*_t200;
  const double _t884 = (0.80e2 / 0.9e1)*_t312;
  const double _t887 = (0.4e1 / 0.9e1)*_t652;
  const double _t890 = _t200*_t889;
  const double _t893 = (0.8e1 / 0.3e1)*_t38;
  const double _t895 = 0.8e1*_t435;
  const double _t896 = _hc10[0]*_t109;
  const double _t899 = (0.20e2 / 0.9e1)*_t333;
  const double _t907 = _hc11[7]*_t191 + _t718;
  const double _t908 = _hc11[8]*_t191 + _t716;
  const double _t909 = -_t155*_t908 + _t715;
  const double _t910 = _hc11[4]*_t230 + _t79*_t907 + _t909;
  const double _t911 = _hc11[6]*_t191 + _t722;
  const double _t912 = -_t155*_t907 + _t721;
  const double _t913 = _hc11[3]*_t230 + _t79*_t911 + _t912;
  const double _t915 = (0.7e1 / 0.36e2)*_t727;
  const double _t916 = _t354*_t449;
  const double _t918 = _hc12[6]*_t817;
  const double _t920 = _hc12[3]*_t162;
  const double _t921 = _t452*_t920;
  const double _t922 = 0.2e1*_t921;
  const double _t923 = _t730*_t817;
  const double _t924 = _t729*_t733;
  const double _t925 = _t441*_t735;
  const double _t926 = -0.1e1 / 0.6e1*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t191*_t79*p->cam_omega + _t726 + (0.1e1 / 0.3e1)*_t925;
  const double _t927 = 0.3e1*_hc12[1]*_hc12[3]*_t12*_t13*_t15*_t18*_t232*_t359*_t816*p->cam_omega + (0.1e1 / 0.12e2)*_hc12[1]*_t12*_t13*_t15*_t157*_t161*_t231*p->cam_omega + (0.1e1 / 0.3e1)*_hc12[1]*_t12*_t13*_t15*_t161*_t9*_t914*p->cam_omega + (0.1e1 / 0.12e2)*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t232*p->cam_omega + _t12*_t13*_t15*_t18*_t191*_t231*_t358*_t359*p->cam_omega + 0.4e1*_t12*_t13*_t15*_t358*_t359*_t452*_t79*_t9*p->cam_omega - _t164*_t814 - _t364*_t918 - _t451*_t917 - 0.1e1 / 0.6e1*_t736 - _t915 - 0.7e1 / 0.72e2*_t916 - _t919*_t922 - _t923*_t924 - _t926;
  const double _t928 = _hc12[3]*_t744;
  const double _t929 = _t353 - _t441*_t928 + 0.2e1*_t450 - 0.2e1*_t454 + _t490 + _t743;
  const double _t931 = -_t159 - _t164*_t816;
  const double _t936 = _t169*_t816;
  const double _t942 = 0.6e1*_t931;
  const double _t945 = _t165*_t204;
  const double _t947 = 0.6e1*_t168;
  const double _t949 = _hc12[3]*_t160;
  const double _t950 = _t379*_t949;
  const double _t952 = _t191*_t375;
  const double _t963 = _t769*_t87;
  const double _t964 = (0.32e2 / 0.3e1)*_t963;
  const double _t965 = (0.80e2 / 0.27e2)*_t389;
  const double _t966 = _t392*_t467;
  const double _t975 = _t1*_t23;
  const double _t985 = _t476*_t510;
  const double _t986 = _t191*_t820;
  const double _t987 = _hc1[2]*_t473;
  const double _t988 = _hc1[5]*_t474;
  const double _t989 = _t426*_t82;
  const double _t991 = _hc4[2]*_t477;
  const double _t992 = _t837*_t991;
  const double _t994 = _hc3[5]*_t481;
  const double _t995 = _hc4[1]*_t196;
  const double _t996 = _hc3[2]*_t995;
  const double _t997 = -_t190*_t824*_t9 - _t416*_t983 - _t417 + _t418*_t983 + _t419 + _t421*_t473 + _t422*_t475 - _t424*_t987 - _t424*_t988 + _t508*_t984 + _t78*_t985 + _t82*_t992 + _t839*_t986 + _t839*_t996 + _t989*_t990 - _t993*_t994;
  const double _t998 = _t214*_t812 + _t221*_t901 + _t221*_t982 + _t226*_t828 + _t676*_t89 + _t829*_t94 + _t844 + _t997;
  const double _t1001 = _hc7[4]*_t473 + _t191*_t862 + _t864;
  const double _t1002 = _t1001*_t155;
  const double _t1003 = _hc7[3]*_t473 + _t191*_t866 + _t867;
  const double _t1004 = -_hc7[1]*_t229 - _hc7[1]*_t504 - _t1002 + _t1003*_t79 + (0.4e1 / 0.9e1)*_t109*_t3*_t433*_t5 + 0.4e1*_t432*_t87*_t9 - _t602;
  const double _t1005 = _hc8[0]*nb;
  const double _t1006 = _t486*_t621;
  const double _t1008 = _hc8[1]*nb;
  const double _t1010 = _t1005*_t214 - _t1006*_t128 + _t1007*_t871 + _t1008*_t226 - _t1009*_t876 + (0.4e1 / 0.45e2)*_t118*_t438 + _t126*_t676 + _t130*_t829 - _t285 - _t288 + _t290*_t292 + _t293*_t901 + _t293*_t982 + _t437 - _t473*_t623 - _t473*_t870 - _t618*_t984 - _t625 - _t627 - _t630 - _t632 - _t634 - _t879 + _t997;
  const double _t1014 = _t121*_t889;
  const double _t1015 = _t200*_t646;
  const double _t1019 = _hc11[4]*_t473 + _t191*_t907 + _t909;
  const double _t1020 = _t1019*_t155;
  const double _t1021 = _hc11[3]*_t473 + _t191*_t911 + _t912;
  const double _t1022 = _t474*_t735;
  const double _t1023 = (0.7e1 / 0.36e2)*_t916;
  const double _t1024 = _hc12[6]*_t984;
  const double _t1025 = _t730*_t984;
  const double _t1026 = 0.3e1*_hc12[1]*_hc12[3]*_t12*_t13*_t15*_t18*_t359*_t474*_t758*p->cam_omega + (0.1e1 / 0.12e2)*_hc12[1]*_t12*_t13*_t15*_t157*_t161*_t473*p->cam_omega + _hc12[1]*_t12*_t13*_t15*_t161*_t452*p->cam_omega + (0.10e2 / 0.3e1)*_hc12[1]*_t12*_t13*_t15*_t161*_t9*_t914*p->cam_omega + (0.1e1 / 0.12e2)*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t474*p->cam_omega - _t1009*_t922 - 0.1e1 / 0.6e1*_t1022 - _t1023 - _t1024*_t364 - _t1025*_t924 + _t12*_t13*_t15*_t18*_t358*_t359*_t473*_t79*p->cam_omega + 0.4e1*_t12*_t13*_t15*_t191*_t358*_t359*_t452*_t9*p->cam_omega - _t473*_t737 - 0.7e1 / 0.72e2*_t727 - _t926;
  const double _t1032 = _t169*_t758;
  const double _t1033 = _t160*_t496;
  const double _t1036 = _t375*_t474;
  const double _t1048 = _hc4[3]*_t53;
  const double _t1051 = _t1048*_t1050;
  const double _t1056 = _t1055*_t194;
  const double _t1059 = _t1058*_t478;
  const double _t1060 = (0.1e1 / 0.8e1)*_t427;
  const double _t1061 = _hc3[2]*_t475;
  const double _t1062 = _t1060*_t1061;
  const double _t1063 = _hc3[5]*_t476;
  const double _t1064 = _t1060*_t1063;
  const double _t1065 = _hc4[1]*_t480;
  const double _t1066 = _t1044*_t193 + _t1045*_t192 + _t1046*_t508 + _t1047*_t510 - _t1051 + _t1052*_t815 + _t1053*_t818 - _t1056 - _t1059 - _t1062 - _t1064 + _t1065*_t479*_t83 + _t473*_t815 + _t475*_t818 + _t480*_t538*_t991 + _t502*na + _t529*na + _t530*na + _t555;
  const double _t1067 = _t1066*_t56;
  const double _t1068 = _t263*_t560;
  const double _t1070 = _hc7[1]*_t1045 - _t1002 + _t1003*_t191 + _t1069*_t432 + _t433*_t714 + _t603;
  const double _t1072 = (0.1e1 / 0.4e1)*_hc1[2]*_hc2[0]*_t1045 + (0.1e1 / 0.4e1)*_hc1[5]*_hc2[0]*_t1052*_t191 + (0.1e1 / 0.4e1)*_hc1[5]*_hc2[0]*_t191*_t473 + (0.1e1 / 0.4e1)*_hc1[9]*_hc2[0]*_t1046 + (0.1e1 / 0.4e1)*_hc3[2]*_hc4[0]*_t1044 + (0.1e1 / 0.6e1)*_hc3[2]*_hc4[1]*_t190*_t3*_t479*_t5 + (0.1e1 / 0.48e2)*_hc3[2]*_hc4[2]*_t190*_t217*_t218*_t477 + (0.1e1 / 0.4e1)*_hc3[5]*_hc4[0]*_t1053*_t190 + (0.1e1 / 0.4e1)*_hc3[5]*_hc4[0]*_t190*_t475 + (0.1e1 / 0.4e1)*_hc3[9]*_hc4[0]*_t1047 + 0.72e2*_hc8[0]*_t213*na + (0.32e2 / 0.3e1)*_hc8[1]*_t224*_t3*_t5*na + (0.1e1 / 0.3e1)*_hc8[2]*_t216*_t217*_t218*na + (0.2e1 / 0.15e2)*_hc9[1]*_t118*_t191*_t64*_t67 - _t1006*_t620 - _t1045*_t124 - _t1046*_t618 - _t1051 - _t1056 - _t1059 - _t1062 - _t1064 - _t1071*_t440 - _t473*_t619 - _t473*_t873 - _t635;
  const double _t1073 = _t1072*_t71;
  const double _t1074 = 0.12e2*_t485;
  const double _t1075 = (0.10e2 / 0.3e1)*_t333;
  const double _t1076 = _hc12[6]*_t1046;
  const double _t1077 = _t1046*_t730;
  const double _t1078 = _t1077*_t729;
  const double _t1080 = 0.3e1*_hc12[1]*_hc12[3]*_t1046*_t12*_t13*_t15*_t18*_t359*p->cam_omega + (0.1e1 / 0.4e1)*_hc12[1]*_t12*_t13*_t15*_t157*_t161*_t473*p->cam_omega + (0.1e1 / 0.4e1)*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t474*p->cam_omega - 0.1e1 / 0.2e1*_t1022 - _t1045*_t164 + _t1052*_t12*_t13*_t15*_t18*_t191*_t358*_t359*p->cam_omega - _t1071*_t451 - _t1076*_t364 - _t1078*_t733 - _t1079*_t451 + _t12*_t13*_t15*_t18*_t191*_t358*_t359*_t473*p->cam_omega - _t726 - 0.7e1 / 0.24e2*_t916;
  const double _t1081 = (_t204 * _t204 * _t204);
  const double _t1082 = _t492*_t744;
  const double _t1083 = -_t1082 + 0.2e1*_t491 + _t743;
  const double _t1084 = _t1083 + _t449*_t742 - _t473*_t741;
  const double _t1087 = _t191*_t752;
  const double _t1088 = _t473*_t752;
  const double _t1089 = _t752*_t816;
  const double _t1090 = _t492*_t762;
  const double _t1091 = 0.18e2*_t1036;
  const double _t565 = _t253*_t97;
  const double _t566 = _t105*_t97;
  const double _t568 = _t105*_t246;
  const double _t570 = (0.320e3 / 0.3e1)*_t275;
  const double _t571 = (0.160e3 / 0.3e1)*_t269;
  const double _t572 = _t270*_t571;
  const double _t573 = (0.64e2 / 0.3e1)*_t113;
  const double _t574 = _t266*_t573;
  const double _t578 = ((_hc14[1]) * (_hc14[1]) * (_hc14[1]));
  const double _t579 = _t112*_t578;
  const double _t580 = _t579*_t87;
  const double _t582 = (0.8e1 / 0.45e2)*_t176;
  const double _t583 = _t248*_t299;
  const double _t590 = _hc6[1]*_t269;
  const double _t594 = _t134*_t578;
  const double _t597 = _hc6[1]*_t113*_t251;
  const double _t598 = _t251*_t269;
  const double _t599 = _hc6[0]*_t274;
  const double _t600 = (0.1120e4 / 0.9e1)*_hc6[0]*_t592*_t598 + (0.16e2 / 0.3e1)*_hc6[2]*_t113*_t589 + _t213*_t255*_t581 + _t252*_t254*_t583 + (0.1888e4 / 0.81e2)*_t263*_t596 - _t55*_t582 + (0.7e1 / 0.5e1)*_t577*_t580 + _t584*_t587 + (0.80e2 / 0.3e1)*_t589*_t590 + _t591*_t593 + (0.448e3 / 0.9e1)*_t592*_t597 + (0.320e3 / 0.9e1)*_t594*_t595 + (0.3776e4 / 0.27e2)*_t596*_t599;
  const double _t640 = _t118*_t142;
  const double _t641 = _t132*_t640;
  const double _t643 = _t219*_t583;
  const double _t645 = _t643*_t644;
  const double _t648 = _t135*_t647;
  const double _t650 = _t249*_t304;
  const double _t651 = _t132*_t650;
  const double _t654 = (0.3e1 / 0.4e1)*_t143;
  const double _t657 = _t148*_t656;
  const double _t659 = _t338*_t658;
  const double _t662 = _t315*_t661;
  const double _t663 = _t579*_t70;
  const double _t664 = _t513*_t578;
  const double _t665 = _t213*_t664;
  const double _t666 = _hc0[0]*_t665;
  const double _t670 = _hc7[0]*_t20*_t248;
  const double _t672 = _t113*_t671*na;
  const double _t673 = _hc10[1]*_t248;
  const double _t674 = _t540*_t673;
  const double _t675 = _t26*_t674;
  const double _t678 = _hc7[0]*_t135;
  const double _t680 = _t142*_t70;
  const double _t688 = -_t136*_t666 + (0.944e3 / 0.9e1)*_t148*_t687 - _t219*_t661*_t670 - _t277*_t680 + _t306*_t583 + (0.472e3 / 0.27e2)*_t311*_t596 + (0.56e2 / 0.3e1)*_t315*_t592 + (0.140e3 / 0.3e1)*_t319*_t685 + _t327*_t672 + (0.14e2 / 0.9e1)*_t584*_t683 + (0.80e2 / 0.3e1)*_t594*_t682 + _t658*_t675 + (0.7e1 / 0.4e1)*_t663*_t87 + (0.2e1 / 0.9e1)*_t669*na + _t676*_t677 - _t678*_t679;
  const double _t691 = _t59*_t643;
  const double _t692 = _t121*_t691;
  const double _t693 = 0.16e2*_t113;
  const double _t696 = _t142*_t656;
  const double _t697 = _t339*_t655;
  const double _t698 = (0.8e1 / 0.3e1)*_t336;
  const double _t699 = _t134*_t665;
  const double _t704 = _hc7[0]*_t113;
  const double _t706 = _t269*_t705;
  const double _t707 = _t100*_t671;
  const double _t708 = _t100*_t314;
  const double _t709 = _t248*_t304;
  const double _t710 = (0.944e3 / 0.27e2)*_t142*_t687 + (0.7e1 / 0.18e2)*_t174*_t683 + (0.4e1 / 0.3e1)*_t26*_t707 + (0.118e3 / 0.27e2)*_t332*_t596 + (0.28e2 / 0.3e1)*_t38*_t675 + (0.56e2 / 0.3e1)*_t579*_t682 + (0.56e2 / 0.9e1)*_t592*_t708 - _t679*_t704 + (0.196e3 / 0.9e1)*_t685*_t709 - _t699*_t700 - _t700*_t706 + (0.1e1 / 0.18e2)*_t701*na + _t702*_t703*nb;
  const double _t740 = _hc13[3]*_t25;
  const double _t749 = _hc13[0]*_t371;
  const double _t751 = _hc13[1]*_t79;
  const double _t754 = _hc13[1]*_t165;
  const double _t756 = _hc13[2]*_t367;
  const double _t761 = _hc13[1]*_t760;
  const double _t763 = _t761*_t762;
  const double _t766 = _t372*_t765;
  const double _t768 = 0.18e2*_t761;
  const double _t774 = (0.320e3 / 0.9e1)*_t394;
  const double _t775 = (0.224e3 / 0.9e1)*_t397;
  const double _t776 = _t100*_t385;
  const double _t777 = _t266*_t776;
  const double _t781 = _t248*_t584;
  const double _t782 = _t28*_t781;
  const double _t783 = _t28*_t579;
  const double _t785 = _hc6[1]*_t398;
  const double _t786 = _t251*_t785;
  const double _t787 = _t248*_t28;
  const double _t788 = _hc6[0]*_t787;
  const double _t789 = _hc6[0]*_t393;
  const double _t790 = (0.112e3 / 0.9e1)*_hc6[1]*_t779*_t782 + _hc6[2]*_t108*_t398*_t779 + (0.2e1 / 0.27e2)*_t175*_t586 + (0.28e2 / 0.27e2)*_t175*_t780 + 0.16e2*_t26*_t778 + (0.448e3 / 0.27e2)*_t592*_t786 + (0.1568e4 / 0.27e2)*_t593*_t788 + (0.224e3 / 0.9e1)*_t595*_t783 + (0.472e3 / 0.81e2)*_t596*_t784 + (0.3776e4 / 0.81e2)*_t596*_t789;
  const double _t791 = _t166*_t738 + _t231*_t463 + _t24*(_hc11[1]*_t506 - _t155*_t720 + _t348*_t714 + _t350*_t605 + _t713 + _t724*_t79) - _t310*_t772 + _t363*_t763 + _t366*_t457 + _t37*(_t151*_t616 - _t326*_t642 - _t333*_t694 + _t647*_t693 - _t690*nb + 0.10e2*_t692 - _t695*nb - 0.80e2 / 0.3e1*_t696 - 0.28e2 / 0.3e1*_t697 - _t698*nb + _t710) + _t370*_t748 + _t374*_t731 + _t44*(-_t1*_t557 - _t246*_t501 - _t559*nb - _t560*_t562 - _t564*nb - 0.7e1 / 0.5e1*_t565 + _t566*_t567 + _t568*_t569 - _t570*nb - _t572*nb - _t574*nb + _t600) + _t457*_t747 + _t461*_t750 + _t462*_t518 + _t463*_t518 + _t507*_t766 + _t58*(-_t1*_t637 + _t122*_t616 - _t295*_t617 + _t295*_t654 - _t297*_t642 - _t639*nb + (0.1e1 / 0.2e1)*_t641 + 0.6e1*_t645 + 0.16e2*_t648 - _t649*nb - 0.7e1 / 0.8e1*_t651 - _t653*nb - 0.80e2*_t657 - _t659*_t660 - _t662*nb + _t688) + _t728*_t749 + _t739*_t740 + _t751*_t753 + _t754*_t755 + _t756*_t759 + _t767*_t768 - _t770*nb - 0.4e1 / 0.9e1*_t773 - _t774*nb - _t775*nb - _t777*nb + _t790;
  const double _t792 = _t23*_t791;
  const double _t793 = _t183*_t407;
  const double _t794 = _t181*_t793;
  const double _t795 = _t402*_t404;
  const double _t797 = _t137*_t405;
  const double _t798 = _t181*_t410;
  const double _t800 = _t407*_t799;
  const double _t801 = _t73*_t87;
  const double _t802 = _hc0[0]*_t664;
  const double _t804 = _t802*_t803;
  const double _t807 = _t134*_t664;
  const double _t808 = _t806*_t807;
  const double _t810 = _t20*_t643;
  const double _t811 = -_t186*_t809 + _t408*_t643 - _t412*_t810 - _t801*_t804 + _t801*_t808;
  const double _t850 = _t198*_t253;
  const double _t852 = _t105*_t198;
  const double _t854 = _t275*nb;
  const double _t856 = _t274*_t91;
  const double _t857 = _t271*nb;
  const double _t858 = _t265*_t269;
  const double _t859 = (0.128e3 / 0.9e1)*_t267;
  const double _t861 = _t105*_t430*_t620 + _t111*_t860 + _t115*_t573 - _t208*_t430 + _t256*_t48 + _t600;
  const double _t882 = 0.2e1*_t643;
  const double _t886 = _t249*_t305;
  const double _t888 = _t119*_t142;
  const double _t891 = (0.40e2 / 0.3e1)*_t319;
  const double _t892 = (0.16e2 / 0.3e1)*_t316;
  const double _t894 = (0.1e1 / 0.2e1)*_t143;
  const double _t897 = _t141*_t693*_t896 + _t146*_t893 - _t284*_t442 - _t297*_t895 + 0.16e2*_t300*_t48 + _t442*_t894 + _t688;
  const double _t902 = (0.10e2 / 0.3e1)*_t691;
  const double _t903 = _t142*_t560;
  const double _t904 = (0.16e2 / 0.9e1)*_t336;
  const double _t906 = (0.16e2 / 0.3e1)*_t142*_t896 + _t153*_t49 - _t326*_t895 + _t332*_t905 + _t710;
  const double _t930 = _t204*_t368;
  const double _t932 = _t367*_t740;
  const double _t933 = _t374*_t730;
  const double _t934 = _hc13[1]*_t204;
  const double _t935 = _t168*_t934;
  const double _t937 = _t191*_t372;
  const double _t938 = _hc13[1]*_t931;
  const double _t939 = _t371*_t938;
  const double _t940 = _hc12[6]*_t749;
  const double _t941 = _t191*_t376;
  const double _t943 = _hc13[1]*_t767;
  const double _t944 = _t378*_t79;
  const double _t946 = _hc13[2]*_t945;
  const double _t948 = _t946*_t947;
  const double _t951 = _t191*_t377;
  const double _t953 = 0.12e2*_hc13[1];
  const double _t954 = _t952*_t953;
  const double _t955 = _t168*_t754;
  const double _t956 = _t689*_t955;
  const double _t957 = _t160*_t461;
  const double _t958 = _t689*_t957;
  const double _t959 = _t373*_t765;
  const double _t960 = 0.24e2*_hc13[0];
  const double _t961 = _t375*_t960;
  const double _t962 = _t821*_t961;
  const double _t967 = _t394*nb;
  const double _t968 = _t397*nb;
  const double _t969 = _t393*_t91;
  const double _t970 = _t468*_t969;
  const double _t971 = _t396*_t468;
  const double _t972 = (0.128e3 / 0.27e2)*_t399;
  const double _t973 = _t381 + _t382*_t771 + _t386 + _t790;
  const double _t974 = _t166*_t927 + _t205*_t814 + _t231*_t941 + _t24*(_hc11[1]*_t814 - _t155*_t910 + _t230*_t350 + _t231*_t446 + _t345*_t348 + _t345*_t447 + _t713 + _t79*_t913) + _t363*_t939 + _t366*_t460 + _t366*_t930 + _t369*_t935 + _t37*(_t113*_t890 + _t114*_t647 - _t125*_t153 + _t151*_t869 + _t200*_t902 - _t283*_t445 - _t328*_t898 - _t330*_t901 - _t331*na - _t333*_t900 - _t337*na - _t341 - _t343 - _t655*_t903 + (0.20e2 / 0.3e1)*_t692 - 0.56e2 / 0.9e1*_t697 - _t899*nb - _t904*nb + _t906) + _t379*_t954 - _t384*_t965 - _t387*_t468 - _t390*_t467 - _t400*na + _t44*(_t106*_t568 - _t247 - _t257*na - _t262*na - _t268*na - _t431*_t845 - 0.160e3 / 0.9e1*_t468*_t858 - 0.14e2 / 0.15e2*_t565 + _t566*_t853 - _t846*nb - 0.320e3 / 0.27e2*_t847 - 0.160e3 / 0.27e2*_t848 - _t849*nb - 0.7e1 / 0.15e2*_t850 + _t851*_t852 - 0.640e3 / 0.9e1*_t854 - _t855*_t856 - 0.320e3 / 0.9e1*_t857 - _t859*nb + _t861) + _t456*_t944 + _t457*_t929 + _t58*(_t122*_t869 + _t135*_t890 + _t144*_t295 - _t201*_t886 + _t201*_t888 - _t283*_t444 - _t296 - _t302 - _t309*na - _t312*_t885 - _t317*na - _t321 - _t324 - _t443*_t880 + (0.1e1 / 0.3e1)*_t641 + 0.4e1*_t645 + (0.32e2 / 0.3e1)*_t648 - 0.7e1 / 0.12e2*_t651 - 0.160e3 / 0.3e1*_t657 - _t660*_t891 - _t881*nb + _t882*_t883 - _t884*nb - _t887*nb - _t892*nb + _t897) + _t750*_t937 + _t756*_t936 - 0.8e1 / 0.27e2*_t773 + _t79*_t948 + _t816*_t959 + _t817*_t933 + _t817*_t940 + _t9*_t956 + _t9*_t958 + _t9*_t962 + _t931*_t932 + _t942*_t943 + _t950*_t951 - _t964*nb - 0.4e1 / 0.27e2*_t966 - 0.640e3 / 0.27e2*_t967 - 0.448e3 / 0.27e2*_t968 - 0.320e3 / 0.27e2*_t970 - 0.224e3 / 0.27e2*_t971 - _t972*nb + _t973;
  const double _t976 = _t206*_t793;
  const double _t977 = (0.20e2 / 0.9e1)*_t413;
  const double _t978 = _t206*_t410;
  const double _t979 = (0.40e2 / 0.9e1)*_t413;
  const double _t980 = _t404*_t470;
  const double _t981 = _t406*_t980 + 0.2e1*_t471 + _t811;
  const double _t999 = _t105*_t483;
  const double _t1000 = _t468*_t856;
  const double _t1011 = _t643*_t883;
  const double _t1012 = _t201*_t650;
  const double _t1013 = _t201*_t640;
  const double _t1016 = _t1015*_t135;
  const double _t1018 = _t200*_t691;
  const double _t1027 = _t495*_t740;
  const double _t1028 = 0.2e1*_t930;
  const double _t1030 = _t458*_t79;
  const double _t1031 = _hc13[2]*_t495;
  const double _t1034 = _t371*_t761;
  const double _t1035 = _t377*_t760;
  const double _t1037 = _t949*_t951;
  const double _t1039 = _t160*_t937;
  const double _t1041 = _t1026*_t166 + _t1027*_t760 + _t1028*_t456 - _t1029*_t370 + _t1030*_t494 + _t1031*_t1032 + _t1033*_t461 + _t1034*_t492 + _t1035*_t1036 + _t1037*_t459 + _t1038*_t1039 + _t1038*_t935 + _t1040*_t961 + _t191*_t948 + _t24*(-_hc11[1]*_t229 - _hc11[1]*_t504 - _t1020 + _t1021*_t79 + (0.4e1 / 0.9e1)*_t109*_t3*_t447*_t5 + 0.4e1*_t446*_t87*_t9 - _t712) + _t37*(_t1004*_t151 + _t1014*_t113 + _t1015*_t114 - _t1017*_t333 + (0.20e2 / 0.3e1)*_t1018 + _t121*_t902 - _t139*_t903 - _t222*_t330 - _t329 - _t331*nb - _t337*nb - 0.56e2 / 0.9e1*_t340 - _t445*_t485 - 0.80e2 / 0.9e1*_t696 - 0.28e2 / 0.9e1*_t697 - _t703*_t88 - _t899*na - _t904*na + _t906) - _t370*_t464 - _t384*_t390 - _t388*nb - _t400*nb + _t44*(-0.640e3 / 0.9e1*_t1000 + _t106*_t999 - _t257*nb - _t262*nb - _t268*nb - _t431*_t998 - _t484 - 0.7e1 / 0.15e2*_t565 + _t566*_t851 - _t846*na - 0.160e3 / 0.27e2*_t847 - 0.320e3 / 0.27e2*_t848 - _t849*na - 0.14e2 / 0.15e2*_t850 + _t852*_t853 - 0.320e3 / 0.9e1*_t854 - _t855*_t858 - 0.160e3 / 0.9e1*_t857 - _t859*na + _t861) + _t456*_t498 + _t457*_t494 + _t459*_t954 + _t463*_t473 - _t467*_t965 + _t496*_t955 + _t58*(_t1004*_t122 - _t1010*_t443 + 0.4e1*_t1011 - 0.7e1 / 0.12e2*_t1012 + (0.1e1 / 0.3e1)*_t1013 + _t1014*_t135 + (0.32e2 / 0.3e1)*_t1016 - _t132*_t886 + _t132*_t888 + _t144*_t487 - _t301*nb - _t309*nb - _t313 - _t317*nb - _t318*_t891 - _t320*_t660 - 0.160e3 / 0.3e1*_t323 - _t444*_t485 - _t488 + _t644*_t882 - 0.80e2 / 0.3e1*_t657 - _t881*na - _t884*na - _t887*na - _t892*na + _t897) + _t766*_t984 - 0.4e1 / 0.27e2*_t773 + _t933*_t984 + _t940*_t984 - _t964*na - 0.8e1 / 0.27e2*_t966 - 0.320e3 / 0.27e2*_t967 - 0.224e3 / 0.27e2*_t968 - 0.640e3 / 0.27e2*_t970 - 0.448e3 / 0.27e2*_t971 - _t972*na + _t973;
  const double _t1042 = _t404*_t499;
  const double _t1043 = _t137*_t472;
  const double _t1086 = _hc13[1]*_t494;
  const double _t1092 = _t1031*_t1089 + _t1033*_t937 + _t1046*_t766 + _t1046*_t933 + _t1046*_t940 + _t1052*_t941 + _t1071*_t497 + _t1080*_t166 + _t1081*_t740 + _t1084*_t930 + _t1085*_t370 + _t1086*_t1087 + _t1088*_t934 + _t1090*_t938 + _t1091*_t938 + _t24*(_hc11[1]*_t1045 - _t1020 + _t1021*_t191 + _t1069*_t446 + _t447*_t714 + _t713) + _t37*(_t1015*_t693 + 0.10e2*_t1018 + _t1070*_t151 - _t1074*_t326 - _t1075*na - 0.28e2 / 0.3e1*_t340 - 0.80e2 / 0.3e1*_t342 - _t690*na - _t695*na - _t698*na + _t710) + _t44*(-_t1*_t1067 - 0.320e3 / 0.3e1*_t1000 - _t1068*na - _t265*_t468*_t571 - _t483*_t501 - _t559*na - _t564*na + _t567*_t852 + _t569*_t999 - _t574*na + _t600 - 0.7e1 / 0.5e1*_t850) + _t473*_t941 + _t494*_t930 + _t58*(-_t1*_t1073 + 0.6e1*_t1011 - 0.7e1 / 0.8e1*_t1012 + (0.1e1 / 0.2e1)*_t1013 + 0.16e2*_t1016 + _t1070*_t122 - _t1074*_t297 - _t318*_t659 - 0.80e2*_t323 - _t487*_t617 + _t487*_t654 - _t639*na - _t649*na - _t653*na - _t662*na + _t688) - _t770*na - _t772*_t885 - _t777*na + _t790 - _t855*_t969 - 0.4e1 / 0.9e1*_t966 - 0.224e3 / 0.9e1*_t971;
  const double _t1093 = _t1092*_t23;
  const double d3F_dna3 = _t1*_t792 + 0.3e1*_t403 - 0.2e1 / 0.3e1*_t794 + _t795*_t796 + (0.8e1 / 0.3e1)*_t797 + _t798*_t800 + _t811;
  const double d3F_dna2_dnb = _t188*_t795 + _t403 + _t409*_t472 - 0.4e1 / 0.9e1*_t794 + (0.16e2 / 0.9e1)*_t797 + _t798*_t979 + _t974*_t975 - 0.2e1 / 0.9e1*_t976 + _t977*_t978 + _t981;
  const double d3F_dna_dnb2 = _t1041*_t975 + _t1042*_t188 + (0.16e2 / 0.9e1)*_t1043 + _t405*_t409 + _t500 - 0.2e1 / 0.9e1*_t794 + _t798*_t977 - 0.4e1 / 0.9e1*_t976 + _t978*_t979 + _t981;
  const double d3F_dnb3 = _t1*_t1093 + _t1042*_t796 + (0.8e1 / 0.3e1)*_t1043 + 0.3e1*_t500 + _t800*_t978 + _t811 - 0.2e1 / 0.3e1*_t976;
  if(out->v3rho3 != NULL) out->v3rho3[ip*p->dim.v3rho3 + 0] += d3F_dna3;
  if(out->v3rho3 != NULL) out->v3rho3[ip*p->dim.v3rho3 + 1] += d3F_dna2_dnb;
  if(out->v3rho3 != NULL) out->v3rho3[ip*p->dim.v3rho3 + 2] += d3F_dna_dnb2;
  if(out->v3rho3 != NULL) out->v3rho3[ip*p->dim.v3rho3 + 3] += d3F_dnb3;
#endif
#if _KMAX >= 4
  const double _t1095 = 0.384e3*_t540;
  const double _t1096 = (0.4e1 / 0.9e1)*_t544;
  const double _t1097 = (0.2096e4 / 0.27e2)*_t549;
  const double _t1098 = 0.480e3*_t544;
  const double _t1099 = xc_powi(_t1, -7);
  const double _t1100 = _t108*_t1099;
  const double _t1101 = xc_powr(_t1, -22, 3);
  const double _t1102 = (0.1e1 / _t67);
  const double _t1103 = _t1102*_t3;
  const double _t1104 = (0.1e1 / 0.54e2)*_t1101*_t1103*_t26;
  const double _t1105 = xc_powr(_t1, -20, 3);
  const double _t1106 = (0.772e3 / 0.81e2)*_t1105*_t219*_t26;
  const double _t1107 = xc_powr(_t1, -19, 3);
  const double _t1108 = _t1107*_t6;
  const double _t1109 = _t1108*nb;
  const double _t1110 = (0.9680e4 / 0.81e2)*_t1109;
  const double _t1112 = (_t79 * _t79 * _t79 * _t79);
  const double _t1114 = _t540*_t9;
  const double _t1115 = 0.24e2*_t1114;
  const double _t1116 = _t1115 - _t214;
  const double _t1117 = (_t231 * _t231);
  const double _t1119 = _t506*_t79;
  const double _t1121 = _t702*_t9;
  const double _t1122 = _t1121 - _t689;
  const double _t1123 = -_t1122;
  const double _t1125 = 0.6e1*_t48;
  const double _t1126 = 0.6e1*na - 0.6e1*nb;
  const double _t1127 = -_t1125 + _t1126*_t87;
  const double _t1129 = -_t327 + _t898;
  const double _t1130 = _t1129*_t87 - _t49;
  const double _t1131 = _t203 - _t39;
  const double _t1132 = _t1131*_t87 - _t152;
  const double _t1134 = (0.2e1 / 0.9e1)*_t513;
  const double _t1135 = (0.1e1 / 0.216e3)*_t1103;
  const double _t1136 = (0.40e2 / 0.81e2)*_t219;
  const double _t1137 = (0.140e3 / 0.81e2)*_t6;
  const double _t1139 = (0.1e1 / 0.24e2)*_t219;
  const double _t1148 = _t103/xc_powr(M_PI, 5, 6);
  const double _t1150 = _t544*na;
  const double _t1152 = _t1150*_t576;
  const double _t1154 = _t1107*_t1148;
  const double _t1157 = _t26*_t552;
  const double _t1159 = _t26*_t548;
  const double _t1160 = _t1154*_t26;
  const double _t1165 = (0.140e3 / 0.81e2)*_t224;
  const double _t1168 = _t6*_t905;
  const double _t1187 = (0.8e1 / 0.15e2)*_t2;
  const double _t1204 = (0.8e1 / 0.9e1)*_t109;
  const double _t1212 = 0.192e3*_t540;
  const double _t1225 = _t1108*_t26;
  const double _t1278 = (0.7e1 / 0.12e2)*_t354;
  const double _t1286 = _t1112*_t357;
  const double _t1299 = _t231*_t79;
  const double _t1301 = _t518*_t79;
  const double _t1315 = 0.6e1*_t357;
  const double _t1319 = (0.1e1 / 0.2e1)*_t157;
  const double _t1333 = 0.12e2*_t506;
  const double _t1356 = _t576*_t681;
  const double _t1381 = (0.16e2 / 0.3e1)*_t187;
  const double _t1390 = 0.288e3*_t540;
  const double _t1391 = _t1115 - _t702;
  const double _t1392 = -_t1391;
  const double _t1393 = (0.1e1 / 0.3e1)*_t544;
  const double _t1394 = _t543*na;
  const double _t1395 = _t507*_t816;
  const double _t1396 = _t1121 - 0.4e1*_t87;
  const double _t1397 = -_t1396;
  const double _t1398 = _t415*_t9;
  const double _t1400 = (0.524e3 / 0.9e1)*_t549;
  const double _t1401 = (0.3e1 / 0.2e1)*_t839;
  const double _t1408 = (0.1e1 / 0.144e3)*_t513;
  const double _t1425 = _t821*_t9;
  const double _t1436 = 0.2e1*_t814;
  const double _t1441 = _t518*_t9;
  const double _t1443 = _t231*_t9;
  const double _t1447 = _t232*_t9;
  const double _t1451 = _t9*_t91;
  const double _t1453 = _t441*_t518;
  const double _t1481 = (0.7e1 / 0.24e2)*_t354;
  const double _t1482 = (0.1e1 / 0.4e1)*_t157;
  const double _t1486 = _t914*_t919;
  const double _t1488 = _t191*_t506;
  const double _t1489 = _t16*_t452;
  const double _t1490 = _t1489*_t9;
  const double _t1508 = _t357*_t441;
  const double _t1509 = _t1508*_t369;
  const double _t1526 = _t758*_t816;
  const double _t1539 = _t191*_t518;
  const double _t1571 = _t779*na;
  const double _t1579 = _t224*na;
  const double _t1581 = _t216*na;
  const double _t1599 = 0.96e2*_t213;
  const double _t1601 = (0.4e1 / 0.9e1)*_t220;
  const double _t1602 = (0.128e3 / 0.9e1)*_t225;
  const double _t1603 = (0.1048e4 / 0.27e2)*_t549;
  const double _t1607 = 0.6e1*_t1114;
  const double _t1609 = (_t9 * _t9);
  const double _t1610 = _t1609*_t543;
  const double _t1611 = 0.2e1*_t1610;
  const double _t1612 = _t232*_t474;
  const double _t1613 = _t1131*_t87 + _t152;
  const double _t1614 = _t1132*_t474;
  const double _t1615 = 0.3e1*_t503;
  const double _t1630 = (0.1120e4 / 0.27e2)*_t225;
  const double _t1647 = (0.28e2 / 0.27e2)*_t92;
  const double _t1657 = _t191*_t814;
  const double _t1658 = _t441*_t9;
  const double _t1668 = _t1609/xc_powr(_t1, 37, 6);
  const double _t1669 = (0.7e1 / 0.72e2)*_t354;
  const double _t1675 = _t1009*_t914;
  const double _t1677 = _t473*_t79;
  const double _t1685 = 0.24e2*_t1489*_t1658;
  const double _t1692 = 0.36e2*_t503;
  const double _t1694 = 0.6e1*_t191;
  const double _t1702 = _t1009*_t821;
  const double _t1719 = (0.10e2 / 0.3e1)*na;
  const double _t1727 = (0.14e2 / 0.9e1)*_t92;
  const double _t1730 = _t1046*_t758;
  const double _t1733 = _t473*_t9;
  const double _t1734 = _t474*_t9;
  const double _t1735 = _t1071*_t79;
  const double _t1747 = _t1508*_t496;
  const double _t1750 = 0.54e2*_t503;
  const double _t1760 = (_t191 * _t191 * _t191 * _t191);
  const double _t1761 = _t1115 + _t214;
  const double _t1762 = (_t473 * _t473);
  const double _t1763 = _t1121 + _t689;
  const double _t1764 = -_t1763;
  const double _t1765 = _t1052*_t473;
  const double _t1767 = _t1129*_t87 + _t49;
  const double _t1768 = _t1125 + _t1126*_t87;
  const double _t1774 = _t1045*_t191;
  const double _t1775 = _t1764*_t191;
  const double _t1777 = _t1760*_t357;
  const double _t1094 = (0.3e1 / 0.5e1)*_t33;
  const double _t1111 = _hc5[2]*_t1106 + _hc5[4]*_t1104 + _t1098*_t89 + _t1100*_t545 + _t1110*_t94;
  const double _t1113 = _hc1[14]*_t75;
  const double _t1118 = _hc3[14]*_t81;
  const double _t1120 = (0.1e1 / 0.2e1)*_t823;
  const double _t1124 = _t231*_t233;
  const double _t1128 = _t232*_t508;
  const double _t1133 = _t234*_t236;
  const double _t1138 = (0.1e1 / 0.3e1)*_t834;
  const double _t1140 = _hc2[2]*_t1139*_t237;
  const double _t1141 = _hc1[5]*_t79;
  const double _t1142 = _t1141*_t85;
  const double _t1143 = -_hc1[9]*_t507*_t85 - _hc2[1]*_t523*_t80 - _hc2[3]*_t515*_t80 + _hc2[4]*_t1135*_t52/xc_powr(na, 16, 3) + _t1112*_t1113 + _t1116*_t192 - _t1116*_t193 + _t1117*_t233 + _t1118*(_t78 * _t78 * _t78 * _t78) + (0.1e1 / 0.2e1)*_t1119*_t820 + _t1120*_t505*_t78 + _t1122*_t422 + _t1123*_t421 + _t1124*_t518 + _t1127*_t1128 + _t1128*_t1130 + _t1128*_t1132 + _t1133*_t519 + _t1134*_t511/xc_powi(na, 5) + _t1136*_t239/xc_powr(na, 14, 3) + _t1137*_t520/xc_powr(na, 13, 3) + _t1138*_t532 + _t1138*_t534 + _t1140*_t532 + _t1140*_t534 - _t1142*_t231 - _t1142*_t518 + (_t234 * _t234)*_t236 + _t234*_t819 - _t506*_t840 + _t519*_t819 - _t527*_t537 + _t819*(_t1125 - _t465);
  const double _t1151 = _t1150*_t585;
  const double _t1153 = _hc6[2]*_t1152;
  const double _t1155 = _hc6[4]*_t1154;
  const double _t1156 = _hc6[0]*_t1152;
  const double _t1158 = _t1157*_t252;
  const double _t1161 = _hc6[3]*_t1160;
  const double _t1163 = _hc6[1]*_t1160;
  const double _t1166 = _t1165*_t117;
  const double _t1167 = _t604*_t91;
  const double _t1169 = _hc7[5]*_t711;
  const double _t1170 = -_t1169;
  const double _t1171 = _hc7[9]*_t345;
  const double _t1172 = -_hc7[14]*_t155;
  const double _t1173 = -_hc7[13]*_t155;
  const double _t1174 = _hc7[12]*_t79 + _t1173;
  const double _t1175 = _hc7[8]*_t345;
  const double _t1176 = -_hc7[12]*_t155;
  const double _t1177 = _hc7[11]*_t79 + _t1176;
  const double _t1178 = _hc7[7]*_t231 - _t1174*_t155 + _t1175 + _t1177*_t79;
  const double _t1179 = _hc7[4]*_t711;
  const double _t1180 = -_t1179;
  const double _t1181 = _hc7[7]*_t345;
  const double _t1182 = -_hc7[11]*_t155;
  const double _t1183 = _hc7[1]*_t1116 + _t1166 - 0.14e2 / 0.9e1*_t1167 + _t1168*_t611 - _t155*(_hc7[4]*_t506 + _t1170 + _t1178*_t79 - _t155*(_hc7[8]*_t231 + _t1171 + _t1174*_t79 - _t155*(_hc7[13]*_t79 + _t1172)) + _t605*_t610 + _t608*_t714) + _t282*_t748 + _t369*_t615 + _t79*(_hc7[3]*_t506 - _t1178*_t155 + _t1180 + _t605*_t614 + _t610*_t714 + _t79*(_hc7[6]*_t231 - _t1177*_t155 + _t1181 + _t79*(_hc7[10]*_t79 + _t1182)));
  const double _t1184 = (0.3e1 / 0.4e1)*_t40;
  const double _t1185 = _hc9[10]*_t286;
  const double _t1186 = _t109*_t290;
  const double _t1188 = _t1187*_t289;
  const double _t1189 = _hc9[6]*_t621;
  const double _t1190 = _t1189*_t507;
  const double _t1191 = _t232*_t618;
  const double _t1192 = _t231*_t289;
  const double _t1193 = _t79*_t874;
  const double _t1194 = _t1187*_t1193;
  const double _t1195 = (0.2e1 / 0.5e1)*_t66*_t874;
  const double _t1196 = _t231*_t440;
  const double _t1197 = _hc8[2]*_t1106 + _hc8[4]*_t1104 + _t1098*_t126 + _t1100*_t628 + _t1110*_t130 + (0.56e2 / 0.405e3)*_t127*_t91;
  const double _t1205 = _t121*_t92;
  const double _t1206 = (0.448e3 / 0.9e1)*_t1205;
  const double _t1208 = _hc10[3]*_t1150;
  const double _t1209 = _t1208*_t893;
  const double _t1210 = _hc10[2]*_t1150;
  const double _t1213 = _t1212*_t677;
  const double _t1216 = _t139*_t544;
  const double _t1220 = _hc10[4]*_t1108;
  const double _t1221 = (0.1e1 / 0.27e2)*_t1220*_t584;
  const double _t1222 = _t307*_t552;
  const double _t1223 = (0.824e3 / 0.81e2)*_t1222*_t584;
  const double _t1224 = (0.6784e4 / 0.81e2)*_t1159*_t311;
  const double _t1226 = _hc10[3]*_t1225;
  const double _t1229 = _t1109*_t139;
  const double _t1231 = _hc10[1]*_t1225;
  const double _t1234 = _t139*nb;
  const double _t1235 = _t1234*_t552;
  const double _t1237 = _t1234*_t548;
  const double _t1243 = (0.2e1 / 0.3e1)*_t1208*_t29;
  const double _t1245 = 0.48e2*_t681*_t703;
  const double _t1248 = (0.1e1 / 0.108e3)*_t1220*_t174;
  const double _t1249 = (0.206e3 / 0.81e2)*_t1222*_t174;
  const double _t1250 = (0.1696e4 / 0.81e2)*_t1159*_t332;
  const double _t1259 = _hc11[2]*_t1165*_t6;
  const double _t1260 = _t348*_t92;
  const double _t1261 = _hc11[5]*_t711;
  const double _t1262 = -_t1261;
  const double _t1263 = _hc11[9]*_t345;
  const double _t1264 = -_hc11[14]*_t155;
  const double _t1265 = -_hc11[13]*_t155;
  const double _t1266 = _hc11[12]*_t79 + _t1265;
  const double _t1267 = _hc11[8]*_t345;
  const double _t1268 = -_hc11[12]*_t155;
  const double _t1269 = _hc11[11]*_t79 + _t1268;
  const double _t1270 = _hc11[7]*_t231 - _t1266*_t155 + _t1267 + _t1269*_t79;
  const double _t1271 = _hc11[4]*_t711;
  const double _t1272 = -_t1271;
  const double _t1273 = _hc11[7]*_t345;
  const double _t1274 = -_hc11[11]*_t155;
  const double _t1275 = (0.1729e4 / 0.2592e4)*_t17*_t914;
  const double _t1276 = _t453*_t79;
  const double _t1277 = _t163*_t231;
  const double _t1279 = _t163*_t742;
  const double _t1280 = _hc12[10]*_t364;
  const double _t1281 = _t162*_t363;
  const double _t1282 = _t162*_t728;
  const double _t1283 = _hc12[3]*_t507;
  const double _t1284 = _hc12[1]*_t359;
  const double _t1285 = _t1283*_t1284*_t734;
  const double _t1287 = 0.4e1*_t1284;
  const double _t1288 = _hc12[6]*_t1287;
  const double _t1289 = 0.12e2*((_hc12[1]) * (_hc12[1]) * (_hc12[1]) * (_hc12[1]))/xc_powi((_hc12[0]), 5);
  const double _t1290 = _t732*_t734;
  const double _t1291 = _t16*_t360;
  const double _t1292 = _t1291*_t232;
  const double _t1293 = _t1292*_t354;
  const double _t1294 = ((_hc12[3]) * (_hc12[3]));
  const double _t1295 = _t1112*_t1294;
  const double _t1296 = _t359*_t733;
  const double _t1297 = 0.18e2*_t729;
  const double _t1298 = _hc12[3]*_t1297*_t358;
  const double _t1300 = _t742*_t920;
  const double _t1302 = _t361*_t79;
  const double _t1303 = (0.2e1 / 0.3e1)*_t735;
  const double _t1304 = 0.2e1*_t361;
  const double _t1305 = _t231*_t451;
  const double _t1306 = _t231*_t361;
  const double _t1307 = _hc12[6]*_t232;
  const double _t1308 = _t1307*_t364;
  const double _t1309 = _hc12[1]*_t1296;
  const double _t1310 = _t1309*_t363;
  const double _t1311 = _t232*_t730;
  const double _t1312 = _t1311*_t924;
  const double _t1314 = (0.91e2 / 0.216e3)*_t725;
  const double _t1316 = _t79*_t928;
  const double _t1318 = (0.7e1 / 0.24e2)*_t355;
  const double _t1320 = _t163*_t758;
  const double _t1321 = _t1132*_t741;
  const double _t1322 = -_t1132*_t164 + _t1320*_t352 + _t365;
  const double _t1327 = 0.36e2*_t358;
  const double _t1335 = 0.12e2*_t168;
  const double _t1339 = 0.18e2*_t168;
  const double _t1340 = _t1339*_t366;
  const double _t1343 = 0.18e2*_t160;
  const double _t1344 = _hc12[0]*_hc12[1];
  const double _t1348 = _t1335*_t379;
  const double _t1351 = _t375*_t379;
  const double _t1352 = 0.24e2*_t1351;
  const double _t1353 = 0.72e2*_t1344;
  const double _t1354 = _t778*nb;
  const double _t1355 = _t585*_t681*_t771;
  const double _t1357 = _hc6[2]*_t1356;
  const double _t1358 = _t384*_t780;
  const double _t1360 = _hc6[1]*_t1356*_t38;
  const double _t1362 = _t686*_t784;
  const double _t1369 = (0.80e2 / 0.3e1)*_t410;
  const double _t1382 = (0.40e2 / 0.3e1)*_t410;
  const double _t1399 = _t1398*_t820;
  const double _t1402 = _hc3[9]*_hc4[0];
  const double _t1403 = _t1401*_t1402;
  const double _t1404 = _t1403*_t235;
  const double _t1405 = _t1398*_t823;
  const double _t1406 = _t1405*_t234;
  const double _t1407 = _t1405*_t519;
  const double _t1409 = _hc2[3]*_t1408*_t423*_t512;
  const double _t1410 = _t441*_t508;
  const double _t1411 = _t510*_t993;
  const double _t1412 = _hc1[9]*_hc2[0];
  const double _t1413 = (0.7e1 / 0.54e2)*_hc2[1]*_t423*_t521*_t6;
  const double _t1414 = _hc1[2]*_t531*_t814;
  const double _t1415 = _t505*_t830;
  const double _t1416 = _hc3[9]*_t428*_t509;
  const double _t1417 = _t238*_t525*_t836;
  const double _t1418 = _hc1[5]*_t531*_t917;
  const double _t1419 = _hc1[9]*_t531*_t817;
  const double _t1420 = _hc3[5]*_t78;
  const double _t1421 = _t1420*_t428;
  const double _t1422 = _t1421*_t234;
  const double _t1423 = _t1421*_t519;
  const double _t1424 = _hc1[2]*_t839;
  const double _t1426 = _t7*_t84;
  const double _t1427 = _hc1[5]*_t1425*_t1426;
  const double _t1430 = _hc7[11]*_t191 + _t1176;
  const double _t1431 = _hc7[12]*_t191 + _t1173;
  const double _t1432 = _t1175 - _t1431*_t155;
  const double _t1433 = _hc7[7]*_t230 + _t1430*_t79 + _t1432;
  const double _t1434 = _hc7[10]*_t191 + _t1182;
  const double _t1435 = _t1181 - _t1430*_t155;
  const double _t1437 = _t1171 - _t155*(_hc7[13]*_t191 + _t1172);
  const double _t1438 = _t1166 + _t714*_t865;
  const double _t1439 = _hc7[1]*_t1391 - 0.28e2 / 0.27e2*_t1167 + _t1436*_t282 + _t1438 - _t155*(_hc7[4]*_t814 + _t1170 + _t1433*_t79 - _t155*(_hc7[8]*_t230 + _t1431*_t79 + _t1437) + _t230*_t610 + _t231*_t862 + _t345*_t608 + _t345*_t863) + _t230*_t615 + _t345*_t611 + _t432*_t506 - _t433*_t711 + _t605*_t868 + _t79*(_hc7[3]*_t814 + _t1180 - _t1433*_t155 + _t230*_t614 + _t231*_t866 + _t345*_t610 + _t345*_t862 + _t79*(_hc7[6]*_t230 + _t1434*_t79 + _t1435));
  const double _t1440 = _t1394*_t628;
  const double _t1442 = (0.2e1 / 0.5e1)*_t875;
  const double _t1444 = _t874*_t917;
  const double _t1445 = _t1189*_t817;
  const double _t1446 = _t1193*_t128;
  const double _t1448 = _t109*_t1189;
  const double _t1449 = (0.6e1 / 0.5e1)*_t1448;
  const double _t1450 = (0.8e1 / 0.5e1)*_t874;
  const double _t1452 = _hc9[6]*_t439;
  const double _t1454 = _t1452*_t441;
  const double _t1455 = -0.72e2*_hc8[0]*_t213 - 0.480e3*_hc8[0]*_t543*na*nb - 0.9680e4 / 0.81e2*_hc8[1]*_t1107*_t3*_t5*na*nb - 0.32e2 / 0.3e1*_hc8[1]*_t224*_t3*_t5 - 0.772e3 / 0.81e2*_hc8[2]*_t1105*_t217*_t218*na*nb - 0.1e1 / 0.3e1*_hc8[2]*_t216*_t217*_t218 - 0.16e2 / 0.9e1*_hc8[3]*_t1099*_t513*na*nb - 0.1e1 / 0.54e2*_hc8[4]*_t1101*_t1102*_t3*na*nb - 0.56e2 / 0.405e3*_hc9[0]*_t64*_t67*_t91 - 0.2e1 / 0.15e2*_hc9[3]*_t118*_t191*_t64*_t67*_t79;
  const double _t1458 = 0.12e2*_t869;
  const double _t1460 = (0.112e3 / 0.3e1)*_t1205;
  const double _t1461 = _t200*_t679;
  const double _t1462 = _hc10[0]*_t258;
  const double _t1463 = _hc10[0]*_t91;
  const double _t1472 = _hc11[11]*_t191 + _t1268;
  const double _t1473 = _hc11[12]*_t191 + _t1265;
  const double _t1474 = _t1267 - _t1473*_t155;
  const double _t1475 = _hc11[7]*_t230 + _t1472*_t79 + _t1474;
  const double _t1476 = _hc11[10]*_t191 + _t1274;
  const double _t1477 = _t1273 - _t1472*_t155;
  const double _t1478 = _t1263 - _t155*(_hc11[13]*_t191 + _t1264);
  const double _t1479 = _t1259 + _t714*_t910;
  const double _t1480 = _t163*_t9/xc_powr(_t1, 31, 6);
  const double _t1483 = _t1482*_t163;
  const double _t1484 = _t158*_t163;
  const double _t1485 = _t191*_t453;
  const double _t1487 = _t1486*_t920;
  const double _t1491 = _t1297*_t1490;
  const double _t1492 = _hc12[6]*_t162*_t452;
  const double _t1493 = 0.3e1*_t1492;
  const double _t1494 = _t1291*_t1486;
  const double _t1495 = _t1291*_t452;
  const double _t1496 = _t1294*_t1296;
  const double _t1497 = _t1289*_t357;
  const double _t1498 = _t735*_t917;
  const double _t1499 = (0.1e1 / 0.6e1)*_t735;
  const double _t1500 = _t917*_t920;
  const double _t1501 = _t162*_t918;
  const double _t1502 = _t158*_t920;
  const double _t1503 = _t729*_t734;
  const double _t1504 = _t1503*_t923;
  const double _t1505 = _t1298*_t357;
  const double _t1506 = _t730*_t924;
  const double _t1507 = _t729*_t730;
  const double _t1510 = _t728*_t816;
  const double _t1511 = 0.18e2*_t1284*_t1490;
  const double _t1512 = _hc12[3]*_t817;
  const double _t1513 = _t1284*_t734;
  const double _t1514 = _t1512*_t1513;
  const double _t1515 = _hc12[6]*_t364;
  const double _t1516 = _t1515*_t441;
  const double _t1517 = _hc12[3]*_t1309;
  const double _t1518 = _hc12[3]*_t1284;
  const double _t1519 = _t441*_t920;
  const double _t1520 = _t1291*_t441;
  const double _t1521 = _t1275 + _t1278*_t1520 - _t1481*_t1519;
  const double _t1522 = 0.4e1*_t921;
  const double _t1523 = _t1315*_t729;
  const double _t1524 = -0.1e1 / 0.3e1*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t191*_t79*p->cam_omega + _t1314 + (0.2e1 / 0.3e1)*_t925;
  const double _t1527 = _t1526*_t361;
  const double _t1531 = _t1320*_t158 + _t1484*_t816 - _t1526*_t451 + _t1527 + _t455;
  const double _t1535 = _t165*_t191;
  const double _t1536 = _t1535*_t169;
  const double _t1537 = _hc12[3]*_t459;
  const double _t1551 = _hc12[3]*_t762;
  const double _t1552 = _t1551*_t191;
  const double _t1557 = 0.18e2*_t952;
  const double _t1558 = 0.18e2*_t375;
  const double _t1559 = _t1343*_t839;
  const double _t1561 = _t778*na;
  const double _t1564 = _t676*_t769;
  const double _t1565 = _t1344*_t1512;
  const double _t1566 = _t1425*_t375;
  const double _t1567 = 0.108e3*_t1344*_t839;
  const double _t1568 = _t586*_t771;
  const double _t1569 = _t467*_t586;
  const double _t1573 = _t467*_t780;
  const double _t1575 = _t38*na;
  const double _t1576 = _t1575*_t779;
  const double _t1580 = _t1579*_t784;
  const double _t1585 = _t392*_t771;
  const double _t1600 = (0.2e1 / 0.9e1)*_t545;
  const double _t1604 = (0.20e2 / 0.9e1)*_t554;
  const double _t1605 = (0.1e1 / 0.2e1)*_t986;
  const double _t1606 = _t1120*_t190;
  const double _t1608 = _t1607*_t418;
  const double _t1616 = _t426*_t990;
  const double _t1617 = _hc3[2]*_t234;
  const double _t1618 = _hc2[2]*_t838;
  const double _t1619 = _hc1[2]*_t1426*_t503 - 0.1e1 / 0.3e1*_hc1[5]*_t1040*_t243 - _hc1[9]*_t244*_t984 - _hc3[2]*_t481*_t813 - _hc3[9]*_t190*_t235*_t481 + _t1113*_t1612 + _t1118*_t235*_t476 + _t1124*_t473 + _t1128*_t1613 + _t1133*_t475 - _t1141*_t244*_t473 - _t1402*_t230*_t993 + _t1412*_t230*_t441 + (0.1e1 / 0.3e1)*_t1420*_t427*_t839 + _t1605*_t814 + _t1606*_t813 + _t1607*_t416 - _t1608 + _t1611*_t820 + _t1611*_t823 + _t1614*_t508 + _t1615*_t78*_t823 - _t1615*_t79*_t820 + _t1616*_t1617 + _t1616*_t832 + _t1617*_t992 + _t1618*_t987 + _t1618*_t988 - _t190*_t234*_t994 + _t234*_t985 + _t475*_t819 - _t822 + _t825 + _t832*_t992 + _t835*_t987 + _t835*_t988 + _t840*_t87;
  const double _t1622 = _t667*na;
  const double _t1623 = _hc10[2]*_t681;
  const double _t1624 = _hc7[0]*_t540;
  const double _t1625 = _t139*_t540;
  const double _t1626 = _t540*_t655;
  const double _t1631 = _t139*_t224;
  const double _t1632 = _t224*_t655;
  const double _t1633 = _t139*_t216;
  const double _t1634 = _t216*_t655;
  const double _t1636 = _t200*_t92;
  const double _t1638 = (0.64e2 / 0.3e1)*_t435;
  const double _t1643 = _hc7[1]*_t1115;
  const double _t1644 = _hc7[7]*_t473 + _t1430*_t191 + _t1432;
  const double _t1645 = _t155*_t1644;
  const double _t1646 = _hc7[6]*_t473 + _t1434*_t191 + _t1435;
  const double _t1648 = _t155*(_hc7[8]*_t473 + _t1431*_t191 + _t1437);
  const double _t1649 = _t1001*_t345 + _t1003*_t231 + _t1436*_t432 + _t1438 - _t155*(-_hc7[4]*_t229 - _hc7[4]*_t504 + (0.4e1 / 0.9e1)*_t109*_t3*_t5*_t863 - _t1169 + _t1644*_t79 - _t1648 + 0.4e1*_t862*_t87*_t9) + _t1643 - _t1647*_t433 - _t229*_t282 - _t282*_t504 + _t517*_t868 - _t601*_t604 + _t79*(-_hc7[3]*_t229 - _hc7[3]*_t504 + (0.4e1 / 0.9e1)*_t109*_t3*_t5*_t862 - _t1179 - _t1645 + _t1646*_t79 + 0.4e1*_t866*_t87*_t9);
  const double _t1650 = _hc8[3]*_t1134;
  const double _t1651 = _t224*_t289*_t9;
  const double _t1652 = (0.20e2 / 0.9e1)*_t631;
  const double _t1653 = _t109*_t438;
  const double _t1654 = _t289*_t473;
  const double _t1655 = _t1193*_t473;
  const double _t1656 = _t1189*_t984;
  const double _t1662 = _hc11[1]*_t1115;
  const double _t1663 = _hc11[7]*_t473 + _t1472*_t191 + _t1474;
  const double _t1664 = _t155*_t1663;
  const double _t1665 = _hc11[6]*_t473 + _t1476*_t191 + _t1477;
  const double _t1666 = _t155*(_hc11[8]*_t473 + _t1473*_t191 + _t1478);
  const double _t1667 = _t163*_t914;
  const double _t1670 = _t163*_t473;
  const double _t1671 = _t163*_t352;
  const double _t1672 = _t162*_t492;
  const double _t1673 = _t1291*_t474;
  const double _t1674 = _t1673*_t354;
  const double _t1676 = _t1291*_t1675;
  const double _t1678 = _t1677*_t920;
  const double _t1679 = _t1024*_t162;
  const double _t1680 = _t1025*_t1503;
  const double _t1681 = _t1677*_t735;
  const double _t1682 = _hc12[3]*_t984;
  const double _t1683 = _t1513*_t1682;
  const double _t1684 = _t1288*_t357;
  const double _t1687 = -_t1613*_t164 + _t1671*_t816 + _t493;
  const double _t1688 = _t168*_t366;
  const double _t1689 = _t371*_t492;
  const double _t1699 = _t191*_t949;
  const double _t1700 = 0.24e2*_t952;
  const double _t1701 = 0.24e2*_t168*_t839;
  const double _t1704 = 0.24e2*_t375;
  const double _t1706 = _t1344*_t1682;
  const double _t1707 = _t839*_t952;
  const double _t1708 = _hc6[2]*_t1571;
  const double _t1718 = _t1394*_t545;
  const double _t1720 = _hc3[2]*_t427;
  const double _t1721 = (0.1e1 / 0.3e1)*_t426*_t479;
  const double _t1722 = _hc3[2]*_t839;
  const double _t1723 = _hc1[5]*_t424;
  const double _t1724 = _t1139*_t991;
  const double _t1725 = -0.1e1 / 0.4e1*_hc1[14]*_hc2[0]*_t1046*_t758 - 0.3e1*_hc1[2]*_hc2[0]*_t213 - 0.6e1*_hc1[2]*_hc2[0]*_t540*_t9 + _hc1[2]*_t1045*_t424 - 0.1e1 / 0.4e1*_hc1[5]*_hc2[0]*_t1045*_t79 - 0.3e1 / 0.2e1*_hc1[5]*_hc2[0]*_t473*_t87*_t9 - 0.1e1 / 0.4e1*_hc1[9]*_hc2[0]*_t1052*_t191*_t79 - 0.1e1 / 0.4e1*_hc1[9]*_hc2[0]*_t191*_t473*_t79 - 0.3e1 / 0.2e1*_hc1[9]*_hc2[0]*_t474*_t87*_t9 + _hc1[9]*_t1046*_t424 - 0.1e1 / 0.4e1*_hc3[14]*_hc4[0]*_t1047*_t78 - 0.1e1 / 0.4e1*_hc3[5]*_hc4[0]*_t1044*_t78 - 0.9e1 / 0.2e1*_hc3[5]*_hc4[0]*_t190*_t213*_t9 - 0.3e1 / 0.2e1*_hc3[5]*_hc4[0]*_t190*_t87 - 0.1e1 / 0.2e1*_hc3[5]*_hc4[1]*_t190*_t195*_t3*_t5*_t87*_t9 - 0.1e1 / 0.6e1*_hc3[5]*_hc4[1]*_t190*_t3*_t479*_t5*_t78 - 0.1e1 / 0.48e2*_hc3[5]*_hc4[2]*_t190*_t217*_t218*_t477*_t78 - 0.1e1 / 0.4e1*_hc3[9]*_hc4[0]*_t1053*_t190*_t78 - 0.1e1 / 0.4e1*_hc3[9]*_hc4[0]*_t190*_t475*_t78 + _hc3[9]*_t1060*_t476*_t78 + _hc4[2]*_t1057*_t238*_t82 + _hc4[3]*_t1049*_t1408*_t82 + (0.7e1 / 0.54e2)*_t1054*_t989 + _t1060*_t1420*_t475 + _t1071*_t1723 + _t1079*_t1723 + _t1403*_t476 + _t1608 + (0.3e1 / 0.4e1)*_t1720*_t503 + (0.1e1 / 0.4e1)*_t1720*_t87 + _t1721*_t1722 + _t1722*_t1724 + 0.3e1*_t213*_t418 + (0.3e1 / 0.2e1)*_t475*_t824*_t9 + (0.9e1 / 0.2e1)*_t503*_t986 + (0.3e1 / 0.2e1)*_t87*_t986;
  const double _t1726 = _hc7[3]*_t1045 + _t1069*_t866 + _t1180 - _t1645 + _t1646*_t191 + _t714*_t862;
  const double _t1728 = _t1001*_t1168 + _t1166 - _t155*(_hc7[4]*_t1045 + _t1069*_t862 + _t1170 + _t1644*_t191 - _t1648 + _t714*_t863) - _t1727*_t433;
  const double _t1729 = _hc7[1]*_t702 + _t1003*_t465 - _t1029*_t432 + _t1643 + _t1726*_t79 + _t1728 - _t432*_t464;
  const double _t1731 = _t1046*_t1189;
  const double _t1732 = _t128*_t874;
  const double _t1736 = 0.12e2*_t1004;
  const double _t1738 = (0.112e3 / 0.3e1)*_t1636;
  const double _t1739 = _t121*_t679;
  const double _t1740 = _hc11[3]*_t1045 + _t1069*_t911 + _t1272 - _t1664 + _t1665*_t191 + _t714*_t907;
  const double _t1741 = _t1019*_t1168 + _t1259 - _t155*(_hc11[4]*_t1045 + _t1069*_t907 + _t1262 + _t1663*_t191 - _t1666 + _t714*_t908) - _t1727*_t447;
  const double _t1742 = _t1078*_t734;
  const double _t1743 = _t1076*_t162;
  const double _t1744 = _t474*_t730;
  const double _t1745 = _hc12[3]*_t1046;
  const double _t1746 = _t1513*_t1745;
  const double _t1757 = _hc12[6]*_t474;
  const double _t1766 = _t474*_t508;
  const double _t1769 = _hc3[5]*_t190*_t995;
  const double _t1770 = -_hc3[9]*_t1047*_t995 - _hc4[2]*_t1058*_t480 - _hc4[3]*_t1050*_t480 + _hc4[4]*_t1135*_t53/xc_powr(nb, 16, 3) + _t1044*_t1606 - _t1044*_t996 + _t1045*_t1605 + _t1048*_t1134/xc_powi(nb, 5) - _t1053*_t1769 + _t1053*_t236*_t475 + _t1053*_t985 - _t1055*_t1065 + _t1061*_t1721 + _t1061*_t1724 + _t1063*_t1721 + _t1063*_t1724 + _t1113*_t1760 + _t1118*(_t190 * _t190 * _t190 * _t190) + _t1136*_t478/xc_powr(nb, 14, 3) + _t1137*_t194/xc_powr(nb, 13, 3) + _t1613*_t1766 + _t1761*_t192 - _t1761*_t193 + _t1762*_t233 + _t1763*_t818 + _t1764*_t815 + _t1765*_t233 + _t1766*_t1767 + _t1766*_t1768 - _t1769*_t475 + _t236*(_t475 * _t475) + _t475*_t985 + _t985*(-_t1125 - _t465);
  const double _t1771 = _hc7[1]*_t1761 + _t1003*_t496 + _t1085*_t432 + _t1726*_t191 + _t1728;
  const double _t1772 = _t474*_t618;
  const double _t1773 = _t1187*_t874;
  const double _t1776 = (0.448e3 / 0.9e1)*_t1636;
  const double _t1778 = _t1757*_t364;
  const double _t1779 = _t1309*_t492;
  const double _t1780 = _t1744*_t924;
  const double _t1781 = _t1613*_t741;
  const double _t1784 = _t1335*_t191;
  const double _t1785 = _t1343*_t492;
  const double _t1787 = 0.36e2*_t1036;
  const double _t1144 = _t246*_t253;
  const double _t1145 = _t176*_t97;
  const double _t1146 = ((_hc14[1]) * (_hc14[1]) * (_hc14[1]) * (_hc14[1]));
  const double _t1147 = _t1146*_t59;
  const double _t1149 = _t1147*_t1148;
  const double _t1162 = _t1146*_t20;
  const double _t1164 = -0.56e2 / 0.135e3*_hc14[1]*_t101*_t102*_t14*_t55*_t91*_t99 + _hc6[0]*_t1154*_t1162*_t272 + (0.65920e5 / 0.81e2)*_hc6[0]*_t1157*_t598 + (0.6592e4 / 0.243e3)*_hc6[2]*_t1158 + (0.80e2 / 0.9e1)*_hc6[2]*_t1160*_t269 + 0.64e2*_t113*_t1153 + (0.32e2 / 0.27e2)*_t113*_t1161 + (0.7e1 / 0.6e1)*_t1149*_t224*_t55 + _t1151*_t860 + 0.320e3*_t1152*_t590 + (0.4e1 / 0.81e2)*_t1155*_t584 + (0.1280e4 / 0.3e1)*_t1156*_t594 + (0.26368e5 / 0.81e2)*_t1157*_t597 + (0.27136e5 / 0.243e3)*_t1159*_t263 + (0.54272e5 / 0.81e2)*_t1159*_t599 + (0.640e3 / 0.27e2)*_t1163*_t594 + (0.28e2 / 0.5e1)*_t213*_t577*_t579 + 0.256e3*_t255*_t588 + (0.112e3 / 0.135e3)*_t395*_t55;
  const double _t1198 = _t121*_t666;
  const double _t1199 = 0.16e2*_t297;
  const double _t1200 = _t248*_t705;
  const double _t1201 = _t1200*_t644;
  const double _t1202 = _t295*_t650;
  const double _t1203 = _t132*_t142;
  const double _t1207 = 0.7e1*_t213*_t663;
  const double _t1211 = 0.48e2*_t113*_t1210;
  const double _t1214 = _t1150*_t673;
  const double _t1215 = 0.240e3*_t1214*_t59;
  const double _t1217 = 0.320e3*_t1216*_t594;
  const double _t1218 = (0.14e2 / 0.27e2)*_t339*_t70;
  const double _t1219 = (0.35e2 / 0.24e2)*_t1147*_t225*_t70;
  const double _t1227 = (0.8e1 / 0.9e1)*_t113*_t1226;
  const double _t1228 = (0.20e2 / 0.3e1)*_hc10[2]*_t1225*_t269;
  const double _t1230 = (0.40e2 / 0.3e1)*_t1162*_t1229;
  const double _t1232 = (0.160e3 / 0.9e1)*_t1231*_t594;
  const double _t1233 = (0.3296e4 / 0.27e2)*_t1157*_t315;
  const double _t1236 = (0.8240e4 / 0.27e2)*_t1235*_t319;
  const double _t1238 = (0.13568e5 / 0.27e2)*_t1237*_t148;
  const double _t1239 = -0.32e2*_hc0[0]*_hc7[0]*_t513*_t540*_t578 - 0.1120e4 / 0.27e2*_hc14[1]*_hc7[0]*_t134*_t224*_t3*_t5 - 0.14e2 / 0.27e2*_hc14[1]*_t140*_t3*_t70*_t91*_t99 - 0.2e1 / 0.3e1*_hc7[0]*_t1102*_t1146*_t3*_t548 - 0.320e3 / 0.9e1*_hc7[0]*_t20*_t216*_t217*_t218*_t248 + _t1207 + _t1209 + _t1211 + _t1213 + _t1215 + _t1217 + _t1218 + _t1219 + _t1221 + _t1223 + _t1224 + _t1227 + _t1228 + _t1230 + _t1232 + _t1233 + _t1236 + _t1238;
  const double _t1240 = _t121*_t699;
  const double _t1241 = _t137*_t693;
  const double _t1242 = _t121*_t706;
  const double _t1244 = 0.16e2*_t100*_t1210;
  const double _t1246 = 0.112e3*_t1214*_t38;
  const double _t1247 = 0.224e3*_t1216*_t579;
  const double _t1251 = (0.8e1 / 0.27e2)*_t100*_t1226;
  const double _t1252 = (0.28e2 / 0.9e1)*_hc10[2]*_t1108*_t781;
  const double _t1253 = (0.112e3 / 0.9e1)*_t1231*_t579;
  const double _t1254 = (0.140e3 / 0.9e1)*_t1147*_t1229;
  const double _t1255 = (0.3296e4 / 0.81e2)*_t1157*_t708;
  const double _t1256 = (0.11536e5 / 0.81e2)*_t1235*_t709;
  const double _t1257 = (0.13568e5 / 0.81e2)*_t1237*_t142;
  const double _t1258 = -0.1120e4 / 0.27e2*_hc14[1]*_hc7[0]*_t112*_t224*_t3*_t5 - 0.20e2 / 0.3e1*_hc7[0]*_t1102*_t1146*_t20*_t3*_t548 - 0.320e3 / 0.3e1*_hc7[0]*_t134*_t513*_t540*_t578 - 0.1600e4 / 0.27e2*_hc7[0]*_t216*_t217*_t218*_t248*_t59 + _t1243 + _t1244 + _t1245 + _t1246 + _t1247 + _t1248 + _t1249 + _t1250 + _t1251 + _t1252 + _t1253 + _t1254 + _t1255 + _t1256 + _t1257;
  const double _t1313 = _hc13[4]*_t25;
  const double _t1317 = _t368*_t747;
  const double _t1323 = _hc12[10]*_t749;
  const double _t1324 = _t232*_t933;
  const double _t1325 = _hc13[0]*_t764;
  const double _t1326 = _hc13[1]*_t731;
  const double _t1328 = _t1327*_t372;
  const double _t1329 = _t372*_t750;
  const double _t1330 = _t232*_t940;
  const double _t1331 = _t231*_t376;
  const double _t1332 = _t374*_t949;
  const double _t1334 = _t167*_t375;
  const double _t1336 = _hc13[3]*_t739;
  const double _t1337 = 0.12e2*_t761;
  const double _t1338 = _hc13[1]*_t231;
  const double _t1341 = _t1339*_t756;
  const double _t1342 = _hc13[1]*_t363;
  const double _t1345 = _hc12[6]*_t960;
  const double _t1346 = _t1344*_t1345;
  const double _t1347 = _hc13[2]*_t747;
  const double _t1349 = _hc13[2]*_t366;
  const double _t1350 = _hc13[1]*_t518;
  const double _t1359 = (0.448e3 / 0.9e1)*_t787;
  const double _t1361 = _hc6[0]*_t1356*_t783;
  const double _t1363 = _t251*_t684*_t785;
  const double _t1364 = _t216*_t251*_t788;
  const double _t1365 = _t1364*_t561;
  const double _t1366 = _t686*_t789;
  const double _t1367 = _hc6[1]*_t787;
  const double _t1368 = -0.560e3 / 0.27e2*_hc6[0]*_t1107*_t1149*_t26*_t28 - 0.8e1 / 0.9e1*_t1151*_t771 - 0.448e3 / 0.3e1*_t1152*_t1367*_t38 - 0.64e2 / 0.3e1*_t1153*_t398 - _t1154*_t591*_t782 - 0.1e1 / 0.81e2*_t1155*_t175 - 0.896e3 / 0.3e1*_t1156*_t783 - 0.26368e5 / 0.243e3*_t1157*_t786 - 0.92288e5 / 0.243e3*_t1158*_t788 - 0.54272e5 / 0.243e3*_t1159*_t789 - 0.32e2 / 0.81e2*_t1161*_t398 - 0.448e3 / 0.27e2*_t1163*_t783 - 0.6784e4 / 0.243e3*_t172*_t175*_t548 - 0.1648e4 / 0.243e3*_t175*_t391*_t552 - _t540*_t581*_t769;
  const double _t1370 = _t181*_t87;
  const double _t1371 = _t1370*_t802;
  const double _t1372 = _t402*_t793;
  const double _t1373 = _t183*_t643;
  const double _t1374 = _t1373*_t181;
  const double _t1375 = (0.320e3 / 0.3e1)*_t134*_t664;
  const double _t1376 = _t1370*_t805;
  const double _t1377 = _t405*_t646;
  const double _t1378 = _t798*_t810;
  const double _t1379 = _t137*_t795;
  const double _t1380 = _t404*_t791;
  const double _t1383 = _t1382*_t413;
  const double _t1384 = _t1103*_t1146;
  const double _t1385 = _t1384*_t224;
  const double _t1386 = _t1385*_t73;
  const double _t1387 = _t1200*_t20;
  const double _t1388 = -0.32e2 / 0.81e2*_t1200*_t184 + _t1369*_t666*_t73 + (0.10e2 / 0.9e1)*_t1385*_t411 - _t1386*_t20*_t806 + (0.560e3 / 0.9e1)*_t1386*_t24*_t59/xc_powi(_t22, 8) + (0.320e3 / 0.81e2)*_t1387*_t411 + (0.224e3 / 0.81e2)*_t186*_t92 - 0.320e3 / 0.3e1*_t699*_t73*_t805;
  const double _t1389 = _t23*_t974;
  const double _t1428 = _t253*_t430;
  const double _t1429 = -0.2e1 / 0.5e1*_hc14[1]*_t101*_t102*_t118*_t14*_t430*_t99 + _t1068 + _t1164 + (0.7e1 / 0.5e1)*_t1428 + _t559 + _t564 + _t570 + _t572 + _t574;
  const double _t1456 = _t200*_t666;
  const double _t1457 = _t702*_t802;
  const double _t1459 = _t142*_t201;
  const double _t1464 = _t1463*_t148;
  const double _t1465 = _t442*_t650;
  const double _t1466 = -0.16e2*_hc14[1]*_t109*_t134*_t3*_t435*_t5 - 0.1e1 / 0.2e1*_hc14[1]*_t118*_t140*_t3*_t442*_t99 + _t1239 + _t1462*_t659 + 0.80e2*_t1464 + (0.7e1 / 0.8e1)*_t1465 - 0.6e1*_t20*_t217*_t218*_t248*_t299*_t435 + _t639 + _t649 + _t653 + _t662;
  const double _t1467 = _t200*_t699;
  const double _t1468 = _t200*_t706;
  const double _t1469 = _hc10[0]*_t339;
  const double _t1470 = _t142*_t1463;
  const double _t1471 = -0.16e2*_hc14[1]*_t109*_t112*_t3*_t435*_t5 + _t1075 + _t1258 + (0.28e2 / 0.3e1)*_t1469 + (0.80e2 / 0.3e1)*_t1470 - 0.10e2*_t217*_t218*_t248*_t299*_t435*_t59 + _t690 + _t695 + _t698;
  const double _t1525 = _t366*_t368;
  const double _t1528 = _t740*_t945;
  const double _t1529 = _t441*_t933;
  const double _t1530 = _hc13[1]*_t456;
  const double _t1532 = _t1294*_t1325;
  const double _t1533 = 0.36e2*_hc13[0];
  const double _t1534 = _t1533*_t839;
  const double _t1538 = _hc13[1]*_t1537;
  const double _t1540 = _hc12[6]*_t167;
  const double _t1541 = _t1540*_t371;
  const double _t1542 = _t1540*_t191;
  const double _t1543 = _t375*_t377;
  const double _t1544 = _t1543*_t459;
  const double _t1545 = _t160*_t372;
  const double _t1546 = _t1545*_t465;
  const double _t1547 = _hc13[2]*_t379;
  const double _t1548 = _hc13[2]*_t459;
  const double _t1549 = _hc13[3]*_t367;
  const double _t1550 = _t366*_t751;
  const double _t1553 = _hc13[2]*_t760*_t931;
  const double _t1554 = _t1526*_t756;
  const double _t1555 = _hc13[0]*_t375;
  const double _t1556 = _t1038*_t1555;
  const double _t1560 = _hc13[0]*_t1559;
  const double _t1562 = _t461*_t765;
  const double _t1563 = _t754*_t949;
  const double _t1570 = _t1357*_t398;
  const double _t1572 = _t398*_t563;
  const double _t1574 = _t1360*_t787;
  const double _t1577 = _t1367*_t1576;
  const double _t1578 = _t468*_t779*_t783;
  const double _t1582 = _t1581*_t786;
  const double _t1583 = _t1364*_t1575;
  const double _t1584 = _t1579*_t789;
  const double _t1586 = -0.4e1 / 0.9e1*_t1585 - _t770 - 0.40e2 / 0.9e1*_t772 - _t774 - _t775 - _t777;
  const double _t1587 = _t1371*_t410;
  const double _t1588 = _t1376*_t807;
  const double _t1589 = _t206*_t87;
  const double _t1590 = _t1373*_t206;
  const double _t1591 = _t404*_t974;
  const double _t1592 = _t803*_t810;
  const double _t1593 = _t810*_t978;
  const double _t1594 = _t410*_t800;
  const double _t1595 = _t470*_t793;
  const double _t1596 = _t137*_t980;
  const double _t1597 = _t1388 + _t1594*_t470 - 0.2e1 / 0.3e1*_t1595 + (0.8e1 / 0.3e1)*_t1596;
  const double _t1598 = _t1041*_t23;
  const double _t1620 = _t253*_t483;
  const double _t1621 = _t176*_t198;
  const double _t1627 = _t674*na;
  const double _t1628 = _t673*_t681;
  const double _t1629 = _hc7[0]*_t1384*_t548;
  const double _t1635 = (0.224e3 / 0.9e1)*_t135;
  const double _t1637 = _t1200*_t883;
  const double _t1639 = _t135*_t889;
  const double _t1640 = _t20*_t882;
  const double _t1641 = _t304*_t583;
  const double _t1642 = 0.8e1*_t297;
  const double _t1659 = (0.224e3 / 0.9e1)*_t113;
  const double _t1660 = _t113*_t889;
  const double _t1661 = 0.8e1*_t326;
  const double _t1686 = _t368*_t456;
  const double _t1690 = 0.12e2*_t1555;
  const double _t1691 = 0.12e2*_t938;
  const double _t1693 = _hc13[2]*_t204;
  const double _t1695 = _hc13[3]*_t495*_t760;
  const double _t1696 = _t377*_t473;
  const double _t1697 = 0.12e2*_t934;
  const double _t1698 = _t456*_t751;
  const double _t1703 = _t441*_t946;
  const double _t1705 = _t934*_t949;
  const double _t1709 = _t1708*_t398;
  const double _t1710 = 0.72e2*_t1114*_t370 + _t1368;
  const double _t1711 = _t1589*_t802;
  const double _t1712 = _t499*_t793;
  const double _t1713 = _t1589*_t805;
  const double _t1714 = _t1713*_t807;
  const double _t1715 = _t472*_t646;
  const double _t1716 = _t1041*_t404;
  const double _t1717 = _t410*_t977;
  const double _t1737 = _t487*_t650;
  const double _t1748 = _hc13[3]*_t1081;
  const double _t1749 = _hc13[1]*_t1531;
  const double _t1751 = _t1548*_t169;
  const double _t1752 = _hc12[3]*_t754;
  const double _t1753 = _t494*_t751;
  const double _t1754 = _t1031*_t1526;
  const double _t1755 = _t1086*_t1339;
  const double _t1756 = _t1031*_t1339;
  const double _t1758 = _t1092*_t404;
  const double _t1759 = _t1042*_t137;
  const double _t1782 = _t474*_t933;
  const double _t1783 = _t474*_t940;
  const double _t1786 = _hc13[1]*_t1687;
  const double _t1788 = _t1693*_t1784;
  const double _t1789 = _t474*_t766;
  const double d4F_dna4 = -_t1369*_t1371 - 0.4e1 / 0.3e1*_t1372 + (0.8e1 / 0.9e1)*_t1374 + _t1375*_t1376 - 0.128e3 / 0.27e2*_t1377 - 0.80e2 / 0.9e1*_t1378 + (0.16e2 / 0.3e1)*_t1379 + _t1380*_t1381 + _t1383*_t402 + _t1388 + 0.4e1*_t792 + _t975*(_t1112*_t1323 + _t1112*_t1328 + _t1112*_t1346 + _t1116*_t205 + _t1117*_t376 + _t1117*_t497 + _t1119*_t1332 + _t1123*_t462 + _t1123*_t463 + _t1127*_t1324 + _t1127*_t1330 + _t1127*_t959 + _t1130*_t1324 + _t1130*_t1330 + _t1130*_t959 + _t1132*_t1324 + _t1132*_t1330 + _t1132*_t1341 + _t1132*_t959 + _t1283*_t1353*_t761 + _t1295*_t1325 + _t1313*(_t165 * _t165 * _t165 * _t165) + _t1317*_t366 + _t1322*_t1342*_t1343 + _t1322*_t932 + 0.36e2*_t1322*_t943 + 0.24e2*_t1326*_t760 + _t1329*_t518 + _t1331*_t518 + _t1333*_t1334 + _t1333*_t955 + _t1335*_t1336*_t758 + _t1335*_t738*_t751 + _t1337*_t160*_t728 + _t1338*_t1340 + _t1338*_t1352 + 0.12e2*_t1338*_t950 + _t1343*_t363*_t756 + _t1347*_t1348 + _t1348*_t1349 + _t1350*_t1352 + 0.64e2*_t1354 + (0.8e1 / 0.27e2)*_t1355 + _t1357*_t776 + (0.112e3 / 0.27e2)*_t1358 + _t1359*_t1360 + (0.896e3 / 0.9e1)*_t1361 + (0.1888e4 / 0.81e2)*_t1362 + (0.1792e4 / 0.27e2)*_t1363 + (0.6272e4 / 0.27e2)*_t1365 + (0.15104e5 / 0.81e2)*_t1366 + _t1368 + _t166*(-_t1112*_t1280 - _t1116*_t164 + _t1117*_t361 - _t1117*_t451 + _t1119*_t1304 - _t1119*_t928 + _t1123*_t1302 - _t1123*_t737 - _t1127*_t1308 + _t1127*_t1310 - _t1127*_t1312 - _t1130*_t1308 + _t1130*_t1310 - _t1130*_t1312 - _t1132*_t1308 + _t1132*_t1310 - _t1132*_t1312 + _t1275 + (0.91e2 / 0.108e3)*_t1276 - _t1277*_t1278 - _t1278*_t1281 + _t1279*_t506 + _t1282*_t742 - 0.2e1*_t1285 + _t1286*_t1288 + _t1286*_t1289 - _t1286*_t1298 + 0.2e1*_t1290 + (0.7e1 / 0.6e1)*_t1293 + _t1295*_t1296 + _t1299*_t1300 - _t1299*_t1303 + _t1300*_t1301 - _t1301*_t1303 - _t1305*_t518 + _t1306*_t518) + _t24*(_hc11[1]*_t1116 + _t1168*_t720 + _t1259 - 0.14e2 / 0.9e1*_t1260 - _t155*(_hc11[4]*_t506 + _t1262 + _t1270*_t79 - _t155*(_hc11[8]*_t231 + _t1263 + _t1266*_t79 - _t155*(_hc11[13]*_t79 + _t1264)) + _t605*_t719 + _t714*_t717) + _t350*_t748 + _t369*_t724 + _t79*(_hc11[3]*_t506 - _t1270*_t155 + _t1272 + _t605*_t723 + _t714*_t719 + _t79*(_hc11[6]*_t231 - _t1269*_t155 + _t1273 + _t79*(_hc11[10]*_t79 + _t1274)))) + (_t366 * _t366)*_t368 + _t37*((0.3776e4 / 0.27e2)*_hc10[0]*_hc14[1]*_t140*_t224*_t3*_t99*nb + (0.224e3 / 0.3e1)*_hc10[0]*_t112*_t540*_t578*nb + 0.48e2*M_PI*_hc10[0]*_t213*_t29*nb + (0.784e3 / 0.9e1)*_hc10[0]*_t216*_t217*_t248*_t38*_t4*nb + (0.224e3 / 0.9e1)*_hc10[1]*_hc14[1]*_t216*_t217*_t4*_t99*nb + (0.472e3 / 0.27e2)*_hc10[1]*_t140*_t224*_t29*_t3*nb + (0.112e3 / 0.3e1)*_hc10[1]*_t248*_t38*_t540*nb + (0.16e2 / 0.3e1)*_hc10[2]*_hc14[1]*_t540*_t99*nb + (0.14e2 / 0.9e1)*_hc10[2]*_t216*_t217*_t29*_t4*nb + (0.2e1 / 0.9e1)*_hc10[3]*_t29*_t540*nb + 0.32e2*_hc14[1]*_t109*_t112*_t283*_t3*_t5 - _t113*_t1206 + 0.4e1*_t1183*_t38 - 0.160e3 / 0.3e1*_t1240 - _t1241*_t616 - 0.160e3 / 0.3e1*_t1242 - _t1258 + 0.20e2*_t217*_t218*_t248*_t283*_t299*_t59) + _t44*((0.15104e5 / 0.27e2)*_hc14[1]*_hc6[0]*_t101*_t102*_t112*_t14*_t224*nb + (0.1792e4 / 0.9e1)*_hc14[1]*_hc6[1]*_t112*_t15*_t216*_t250*_t64*nb + (0.64e2 / 0.3e1)*_hc14[1]*_hc6[2]*_t112*_t30*_t540*_t575*nb + (0.4e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t118*_t14*_t246*_t99 + (0.4e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t2*_t556*_t99 + (0.1280e4 / 0.9e1)*_hc6[0]*_t134*_t30*_t540*_t575*_t578*nb + (0.4480e4 / 0.9e1)*_hc6[0]*_t15*_t216*_t248*_t250*_t59*_t64*nb + 0.256e3*_hc6[0]*_t213*_t30*_t31*_t38*nb + (0.7552e4 / 0.81e2)*_hc6[1]*_t101*_t102*_t14*_t224*_t38*nb + (0.320e3 / 0.3e1)*_hc6[1]*_t248*_t30*_t540*_t575*_t59*nb + (0.448e3 / 0.27e2)*_hc6[2]*_t15*_t216*_t250*_t38*_t64*nb + (0.32e2 / 0.27e2)*_hc6[3]*_t30*_t38*_t540*_t575*nb - _t1094*_t556 + (0.28e2 / 0.5e1)*_t112*_t30*_t575*_t578*_t87*_t97 - 0.14e2 / 0.5e1*_t1144 - 0.32e2 / 0.45e2*_t1145 - _t1164 + (0.28e2 / 0.15e2)*_t15*_t248*_t250*_t299*_t38*_t64*_t97 - _t431*(-_t1095*_t812 - _t1096*_t545 - _t1097*_t828 + _t1111 + _t1143 - _t310*_t554)) + 0.2e1*_t457*_t738 + _t457*(0.6e1*_hc12[1]*_hc12[3]*_t12*_t13*_t15*_t18*_t359*_t507*p->cam_omega + (0.1e1 / 0.2e1)*_hc12[1]*_t12*_t13*_t15*_t157*_t161*_t231*p->cam_omega + (0.1e1 / 0.2e1)*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t232*p->cam_omega + 0.2e1*_t12*_t13*_t15*_t18*_t231*_t358*_t359*_t79*p->cam_omega + 0.2e1*_t12*_t13*_t15*_t18*_t358*_t359*_t518*_t79*p->cam_omega - _t1314 - _t1315*_t732 - _t1316*_t231 - _t1316*_t518 - _t506*_t741 - 0.7e1 / 0.12e2*_t727 - _t728*_t744 - _t736) + _t518*_t950*_t953 + _t58*((0.3776e4 / 0.9e1)*_hc10[0]*_hc14[1]*_t112*_t140*_t224*_t3*nb + (0.320e3 / 0.3e1)*_hc10[0]*_t134*_t540*_t578*nb + 0.192e3*M_PI*_hc10[0]*_t213*_t38*nb + (0.560e3 / 0.3e1)*_hc10[0]*_t216*_t217*_t248*_t4*_t59*nb + (0.224e3 / 0.3e1)*_hc10[1]*_hc14[1]*_t112*_t216*_t217*_t4*nb + (0.1888e4 / 0.27e2)*_hc10[1]*_t140*_t224*_t3*_t38*nb + 0.80e2*_hc10[1]*_t248*_t540*_t59*nb + 0.16e2*_hc10[2]*_hc14[1]*_t112*_t540*nb + (0.56e2 / 0.9e1)*_hc10[2]*_t216*_t217*_t38*_t4*nb + (0.8e1 / 0.9e1)*_hc10[3]*_t38*_t540*nb + 0.32e2*_hc14[1]*_t109*_t134*_t283*_t3*_t5 + _hc14[1]*_t118*_t140*_t295*_t3*_t99 + _hc14[1]*_t140*_t2*_t3*_t636*_t99 + 0.7e1*_t112*_t132*_t578*_t87 + 0.6e1*_t1183*_t59 - _t1184*_t636 - 0.16e2*_t1198 - _t1199*_t616 - 0.32e2*_t1201 - 0.7e1 / 0.4e1*_t1202 - _t1203*_t1204 - _t1206*_t135 - _t1239 + (0.7e1 / 0.6e1)*_t132*_t217*_t248*_t299*_t38*_t4 + 0.12e2*_t20*_t217*_t218*_t248*_t283*_t299 - _t443*(-_t1005*_t1095 - _t1008*_t1097 - _t1096*_t628 - _t1112*_t1185 - _t1116*_t124 - _t1117*_t440 - _t1119*_t1195 - _t1123*_t623 - _t1127*_t1191 - _t1130*_t1191 - _t1132*_t1191 + _t1143 - 0.32e2 / 0.135e3*_t1186 - _t1187*_t1190 - _t1188*_t506 + _t1192*_t853 - _t1194*_t231 - _t1194*_t518 - _t1196*_t518 + _t1197 - _t310*_t631 + _t622*_t853)) + 0.36e2*_t756*_t767 + _t932*(_t1279*_t758 - _t1321 + _t746) + _t932*(_t1318 + _t1319*_t1320 - 0.3e1 / 0.2e1*_t1321 + 0.3e1*_t362 - 0.3e1 / 0.2e1*_t745));
  const double d4F_dna3_dnb = -0.2e1 / 0.3e1*_t1372 + (0.2e1 / 0.3e1)*_t1374 - 0.32e2 / 0.9e1*_t1377 + (0.8e1 / 0.3e1)*_t1379 + _t1380*_t188 + 0.3e1*_t1389 - 0.20e2*_t1587 + 0.80e2*_t1588 - _t1589*_t804 + _t1589*_t808 + (0.2e1 / 0.9e1)*_t1590 + _t1591*_t796 - _t1592*_t181 - 0.20e2 / 0.9e1*_t1593 + _t1594*_t402 + _t1597 - _t472*_t809 + _t792 + _t975*(_hc13[1]*_t1340*_t839 + _t1039*_t748 + _t1283*_t765*_t938 + _t1307*_t1560 + _t1311*_t1534 + _t1313*_t739*_t931 + _t1317*_t456 + _t1323*_t1395 + _t1326*_t942 + _t1328*_t1395 + _t1336*_t936 + _t1341*_t839 + _t1342*_t1531*_t762 + _t1344*_t1510*_t960 + _t1347*_t1536 + _t1349*_t1536 + _t1350*_t1537*_t371 + (0.28e2 / 0.9e1)*_t1358 + (0.224e3 / 0.3e1)*_t1361 + (0.472e3 / 0.27e2)*_t1362 + (0.448e3 / 0.9e1)*_t1363 + (0.1568e4 / 0.9e1)*_t1365 + (0.3776e4 / 0.27e2)*_t1366 + _t1368 + _t1391*_t205 + _t1395*_t1532 + _t1397*_t462 + _t1397*_t463 + 0.36e2*_t1425*_t1563 + _t1525*_t456 + _t1528*_t366 + _t1528*_t747 + _t1529*_t231 + _t1529*_t518 + _t1530*_t755 + 0.18e2*_t1531*_t943 + _t1538*_t750 + _t1539*_t1541 + _t1539*_t1562 + _t1542*_t750 + _t1544*_t231 + _t1544*_t518 + _t1546*_t231 + _t1546*_t518 + _t1547*_t752*_t929 + _t1548*_t753 + _t1549*_t759*_t931 + _t1550*_t1552 + _t1550*_t1557 + _t1551*_t1554 + _t1551*_t754*_t917 + _t1553*_t363*_t762 + 0.18e2*_t1553*_t767 + _t1554*_t1558 + _t1556*_t231 + _t1556*_t518 + _t1557*_t231*_t754 + 0.16e2*_t1561 + _t1562*_t917 + _t1564*nb + 0.54e2*_t1565*_t761 + 0.72e2*_t1566*_t754 + _t1567*_t373 + _t1568*_t827 + (0.2e1 / 0.27e2)*_t1569 + (0.16e2 / 0.3e1)*_t1570 + _t1571*_t1572 + (0.28e2 / 0.27e2)*_t1573 + (0.112e3 / 0.3e1)*_t1574 + (0.112e3 / 0.9e1)*_t1577 + (0.224e3 / 0.9e1)*_t1578 + (0.472e3 / 0.81e2)*_t1580 + (0.448e3 / 0.27e2)*_t1582 + (0.1568e4 / 0.27e2)*_t1583 + (0.3776e4 / 0.81e2)*_t1584 + _t1586 + _t166*((0.91e2 / 0.144e3)*_t1276 - _t1277*_t1481 + _t1278*_t1292 - _t1280*_t1395 - _t1281*_t1481 + _t1282*_t158 - 0.1e1 / 0.2e1*_t1285 + _t1287*_t1510*_t357 + (0.1e1 / 0.2e1)*_t1290 - _t1299*_t1499 + _t1299*_t1502 - _t1301*_t1499 + _t1301*_t1502 + _t1302*_t1397 + _t1302*_t814 - _t1311*_t1491 - _t1391*_t164 + _t1395*_t1496 + _t1395*_t1497 - _t1395*_t1505 - _t1397*_t737 + 0.2e1*_t1441*_t1495 - _t1441*_t921 - _t1443*_t921 - _t1447*_t1493 - _t1453*_t1506 - _t1453*_t1515 + _t1453*_t1517 - 0.7e1 / 0.12e2*_t1480 + _t1482*_t1500 + _t1482*_t1501 + _t1483*_t814 + _t1484*_t506 + (0.91e2 / 0.432e3)*_t1485 + _t1487 + _t1488*_t361 - _t1488*_t451 - 0.2e1*_t1494 + _t1495*_t605*_t9 - 0.1e1 / 0.2e1*_t1498 + (0.3e1 / 0.2e1)*_t1504 - _t1507*_t1509 + _t1509*_t1518 + _t1511*_t363 - 0.3e1 / 0.2e1*_t1514 - _t1516*_t231 + _t1521 - _t737*_t814) + _t24*(_hc11[1]*_t1391 - 0.28e2 / 0.27e2*_t1260 + _t1436*_t350 + _t1479 - _t155*(_hc11[4]*_t814 + _t1262 + _t1475*_t79 - _t155*(_hc11[8]*_t230 + _t1473*_t79 + _t1478) + _t230*_t719 + _t231*_t907 + _t345*_t717 + _t345*_t908) + _t230*_t724 + _t345*_t720 + _t446*_t506 - _t447*_t711 + _t605*_t913 + _t79*(_hc11[3]*_t814 + _t1272 - _t1475*_t155 + _t230*_t723 + _t231*_t911 + _t345*_t719 + _t345*_t907 + _t79*(_hc11[6]*_t230 + _t1476*_t79 + _t1477))) + _t37*((0.944e3 / 0.27e2)*_hc10[0]*_hc14[1]*_t140*_t224*_t3*_t99*na + (0.944e3 / 0.9e1)*_hc10[0]*_hc14[1]*_t140*_t224*_t3*_t99*nb + (0.56e2 / 0.3e1)*_hc10[0]*_t112*_t540*_t578*na + 0.56e2*_hc10[0]*_t112*_t540*_t578*nb + 0.12e2*M_PI*_hc10[0]*_t213*_t29*na + 0.36e2*M_PI*_hc10[0]*_t213*_t29*nb + (0.196e3 / 0.9e1)*_hc10[0]*_t216*_t217*_t248*_t38*_t4*na + (0.196e3 / 0.3e1)*_hc10[0]*_t216*_t217*_t248*_t38*_t4*nb + (0.56e2 / 0.9e1)*_hc10[1]*_hc14[1]*_t216*_t217*_t4*_t99*na + (0.56e2 / 0.3e1)*_hc10[1]*_hc14[1]*_t216*_t217*_t4*_t99*nb + (0.118e3 / 0.27e2)*_hc10[1]*_t140*_t224*_t29*_t3*na + (0.118e3 / 0.9e1)*_hc10[1]*_t140*_t224*_t29*_t3*nb + (0.28e2 / 0.3e1)*_hc10[1]*_t248*_t38*_t540*na + 0.28e2*_hc10[1]*_t248*_t38*_t540*nb + (0.4e1 / 0.3e1)*_hc10[2]*_hc14[1]*_t540*_t99*na + 0.4e1*_hc10[2]*_hc14[1]*_t540*_t99*nb + (0.7e1 / 0.18e2)*_hc10[2]*_t216*_t217*_t29*_t4*na + (0.7e1 / 0.6e1)*_hc10[2]*_t216*_t217*_t29*_t4*nb + (0.1e1 / 0.18e2)*_hc10[3]*_t29*_t540*na + (0.1e1 / 0.6e1)*_hc10[3]*_t29*_t540*nb + 0.16e2*_hc14[1]*_t109*_t112*_t283*_t3*_t5 - _t113*_t1460 - _t113*_t1461 - 0.40e2*_t1240 - 0.40e2*_t1242 + 0.4e1*_t1439*_t38 - _t1458*_t326 - 0.40e2 / 0.3e1*_t1467 - 0.40e2 / 0.3e1*_t1468 - _t1471 + 0.10e2*_t217*_t218*_t248*_t283*_t299*_t59 - _t445*_t616) + _t44*((0.3776e4 / 0.27e2)*_hc14[1]*_hc6[0]*_t101*_t102*_t112*_t14*_t224*na + (0.3776e4 / 0.9e1)*_hc14[1]*_hc6[0]*_t101*_t102*_t112*_t14*_t224*nb + (0.448e3 / 0.9e1)*_hc14[1]*_hc6[1]*_t112*_t15*_t216*_t250*_t64*na + (0.448e3 / 0.3e1)*_hc14[1]*_hc6[1]*_t112*_t15*_t216*_t250*_t64*nb + (0.16e2 / 0.3e1)*_hc14[1]*_hc6[2]*_t112*_t30*_t540*_t575*na + 0.16e2*_hc14[1]*_hc6[2]*_t112*_t30*_t540*_t575*nb + (0.2e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t118*_t14*_t246*_t99 + (0.1e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t2*_t556*_t99 + (0.3e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t2*_t845*_t99 + (0.320e3 / 0.9e1)*_hc6[0]*_t134*_t30*_t540*_t575*_t578*na + (0.320e3 / 0.3e1)*_hc6[0]*_t134*_t30*_t540*_t575*_t578*nb + (0.1120e4 / 0.9e1)*_hc6[0]*_t15*_t216*_t248*_t250*_t59*_t64*na + (0.1120e4 / 0.3e1)*_hc6[0]*_t15*_t216*_t248*_t250*_t59*_t64*nb + 0.64e2*_hc6[0]*_t213*_t30*_t31*_t38*na + 0.192e3*_hc6[0]*_t213*_t30*_t31*_t38*nb + (0.1888e4 / 0.81e2)*_hc6[1]*_t101*_t102*_t14*_t224*_t38*na + (0.1888e4 / 0.27e2)*_hc6[1]*_t101*_t102*_t14*_t224*_t38*nb + (0.80e2 / 0.3e1)*_hc6[1]*_t248*_t30*_t540*_t575*_t59*na + 0.80e2*_hc6[1]*_t248*_t30*_t540*_t575*_t59*nb + (0.112e3 / 0.27e2)*_hc6[2]*_t15*_t216*_t250*_t38*_t64*na + (0.112e3 / 0.9e1)*_hc6[2]*_t15*_t216*_t250*_t38*_t64*nb + (0.8e1 / 0.27e2)*_hc6[3]*_t30*_t38*_t540*_t575*na + (0.8e1 / 0.9e1)*_hc6[3]*_t30*_t38*_t540*_t575*nb + (0.7e1 / 0.5e1)*_t112*_t198*_t30*_t575*_t578*_t87 + (0.21e2 / 0.5e1)*_t112*_t30*_t575*_t578*_t87*_t97 - 0.7e1 / 0.5e1*_t1144 - 0.8e1 / 0.15e2*_t1145 - _t1429 + (0.7e1 / 0.15e2)*_t15*_t198*_t248*_t250*_t299*_t38*_t64 + (0.7e1 / 0.5e1)*_t15*_t248*_t250*_t299*_t38*_t64*_t97 - _t198*_t582 - _t431*(_hc2[2]*_t539*_t842 + _t1111 + _t1113*_t1395 + _t1118*_t190*_t509 + _t1138*_t1424 + _t1140*_t1424 - _t1390*_t812 + _t1391*_t192 + _t1392*_t193 - _t1393*_t545 - _t1394*_t546 + _t1396*_t422 + _t1397*_t421 + _t1399*_t231 + _t1399*_t518 - _t1400*_t828 + _t1401*_t1412*_t232 - _t1404 - _t1406 - _t1407 - _t1409 + _t1410*_t231 + _t1410*_t518 + _t1411*_t234 + _t1411*_t519 - _t1413 - _t1414 - _t1415 - _t1416 - _t1417 - _t1418 - _t1419 - _t1422 - _t1423 - _t1427 + _t421*_t814 + _t422*_t813 + _t502 + _t505*_t818 + _t506*_t815 + _t529 + _t530 + _t536*_t842 - _t542 - _t551 - _t554*_t694 - _t554*_t900) - _t501*_t845 - _t557) + _t457*_t927 + _t457*(0.6e1*_hc12[1]*_hc12[3]*_t12*_t13*_t15*_t18*_t232*_t359*_t816*p->cam_omega + (0.1e1 / 0.6e1)*_hc12[1]*_t12*_t13*_t15*_t157*_t161*_t231*p->cam_omega + (0.2e1 / 0.3e1)*_hc12[1]*_t12*_t13*_t15*_t161*_t9*_t914*p->cam_omega + (0.1e1 / 0.6e1)*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t232*p->cam_omega - _t1023 + 0.2e1*_t12*_t13*_t15*_t18*_t191*_t231*_t358*_t359*p->cam_omega + 0.8e1*_t12*_t13*_t15*_t358*_t359*_t452*_t79*_t9*p->cam_omega - _t1522*_t919 - _t1523*_t923 - _t1524 - 0.7e1 / 0.18e2*_t727 - 0.1e1 / 0.3e1*_t736 - _t741*_t814 - _t744*_t918 - _t917*_t928) + _t460*_t738 + _t462*_t814 + _t463*_t814 + _t506*_t941 + _t58*((0.944e3 / 0.9e1)*_hc10[0]*_hc14[1]*_t112*_t140*_t224*_t3*na + (0.944e3 / 0.3e1)*_hc10[0]*_hc14[1]*_t112*_t140*_t224*_t3*nb + (0.80e2 / 0.3e1)*_hc10[0]*_t134*_t540*_t578*na + 0.80e2*_hc10[0]*_t134*_t540*_t578*nb + 0.48e2*M_PI*_hc10[0]*_t213*_t38*na + 0.144e3*M_PI*_hc10[0]*_t213*_t38*nb + (0.140e3 / 0.3e1)*_hc10[0]*_t216*_t217*_t248*_t4*_t59*na + 0.140e3*_hc10[0]*_t216*_t217*_t248*_t4*_t59*nb + (0.56e2 / 0.3e1)*_hc10[1]*_hc14[1]*_t112*_t216*_t217*_t4*na + 0.56e2*_hc10[1]*_hc14[1]*_t112*_t216*_t217*_t4*nb + (0.472e3 / 0.27e2)*_hc10[1]*_t140*_t224*_t3*_t38*na + (0.472e3 / 0.9e1)*_hc10[1]*_t140*_t224*_t3*_t38*nb + 0.20e2*_hc10[1]*_t248*_t540*_t59*na + 0.60e2*_hc10[1]*_t248*_t540*_t59*nb + 0.4e1*_hc10[2]*_hc14[1]*_t112*_t540*na + 0.12e2*_hc10[2]*_hc14[1]*_t112*_t540*nb + (0.14e2 / 0.9e1)*_hc10[2]*_t216*_t217*_t38*_t4*na + (0.14e2 / 0.3e1)*_hc10[2]*_t216*_t217*_t38*_t4*nb + (0.2e1 / 0.9e1)*_hc10[3]*_t38*_t540*na + (0.2e1 / 0.3e1)*_hc10[3]*_t38*_t540*nb + 0.16e2*_hc14[1]*_t109*_t134*_t283*_t3*_t5 + (0.1e1 / 0.2e1)*_hc14[1]*_t118*_t140*_t295*_t3*_t99 + (0.1e1 / 0.4e1)*_hc14[1]*_t140*_t2*_t3*_t636*_t99 + (0.3e1 / 0.4e1)*_hc14[1]*_t140*_t2*_t3*_t880*_t99 + (0.21e2 / 0.4e1)*_t112*_t132*_t578*_t87 + (0.7e1 / 0.4e1)*_t112*_t201*_t578*_t87 - 0.24e2*_t1201 - 0.7e1 / 0.8e1*_t1202 - _t1203*_t905 - _t121*_t1457 + (0.7e1 / 0.8e1)*_t132*_t217*_t248*_t299*_t38*_t4 - _t135*_t1460 - _t135*_t1461 - _t1387*_t489 + 0.6e1*_t1439*_t59 - 0.4e1*_t1456 - _t1458*_t297 - _t1459*_t277 - _t1466 + 0.6e1*_t20*_t217*_t218*_t248*_t283*_t299 + (0.7e1 / 0.24e2)*_t201*_t217*_t248*_t299*_t38*_t4 - _t443*((0.1e1 / 0.4e1)*_hc1[14]*_hc2[0]*_t507*_t816 + (0.1e1 / 0.4e1)*_hc1[2]*_hc2[0]*_t1391 + (0.1e1 / 0.3e1)*_hc1[2]*_hc2[1]*_t241*_t3*_t5*_t87*_t9 + (0.1e1 / 0.24e2)*_hc1[2]*_hc2[2]*_t217*_t218*_t237*_t87*_t9 + (0.1e1 / 0.4e1)*_hc1[5]*_hc2[0]*_t1397*_t79 + (0.1e1 / 0.4e1)*_hc1[5]*_hc2[0]*_t191*_t506 + (0.1e1 / 0.2e1)*_hc1[5]*_hc2[0]*_t231*_t87*_t9 + (0.1e1 / 0.2e1)*_hc1[5]*_hc2[0]*_t518*_t87*_t9 + (0.1e1 / 0.4e1)*_hc1[5]*_hc2[0]*_t79*_t814 + (0.1e1 / 0.6e1)*_hc1[5]*_hc2[1]*_t191*_t241*_t3*_t5*_t79 + (0.1e1 / 0.48e2)*_hc1[5]*_hc2[2]*_t191*_t217*_t218*_t237*_t79 + (0.1e1 / 0.4e1)*_hc1[9]*_hc2[0]*_t191*_t231*_t79 + (0.1e1 / 0.4e1)*_hc1[9]*_hc2[0]*_t191*_t518*_t79 + (0.3e1 / 0.2e1)*_hc1[9]*_hc2[0]*_t232*_t87*_t9 + (0.1e1 / 0.4e1)*_hc3[14]*_hc4[0]*_t190*_t509 + (0.1e1 / 0.4e1)*_hc3[2]*_hc4[0]*_t1392 + (0.1e1 / 0.4e1)*_hc3[5]*_hc4[0]*_t1396*_t78 + (0.1e1 / 0.4e1)*_hc3[5]*_hc4[0]*_t190*_t505 + (0.1e1 / 0.4e1)*_hc3[5]*_hc4[0]*_t78*_t813 + (0.1e1 / 0.4e1)*_hc3[9]*_hc4[0]*_t190*_t234*_t78 + (0.1e1 / 0.4e1)*_hc3[9]*_hc4[0]*_t190*_t519*_t78 + (0.2e1 / 0.15e2)*_hc9[1]*_t118*_t231*_t64*_t67 + (0.4e1 / 0.15e2)*_hc9[1]*_t224*_t64*_t67*_t9 + (0.2e1 / 0.15e2)*_hc9[3]*_t118*_t232*_t64*_t67 - _t1005*_t1390 - _t1008*_t1400 - _t1185*_t1395 - 0.8e1 / 0.45e2*_t1186 - _t1190*_t128 - _t124*_t1391 - _t1393*_t628 - _t1397*_t623 - _t1404 - _t1406 - _t1407 - _t1409 - _t1413 - _t1414 - _t1415 - _t1416 - _t1417 - _t1418 - _t1419 - _t1422 - _t1423 - _t1427 - 0.1e1 / 0.9e1*_t1440 - _t1441*_t1442 - _t1442*_t1443 - _t1444*_t620 - _t1445*_t620 - _t1446*_t231 - _t1446*_t518 - _t1447*_t1449 - _t1450*_t1451*_t79 - _t1452*_t1453 - _t1454*_t231 - _t1455 - _t438*_t626 - _t506*_t870 - _t506*_t873 - _t619*_t814 - _t623*_t814 - _t624 - _t631*_t694 - _t631*_t900 - _t633) - _t444*_t616 - _t617*_t880 - _t637) + _t728*_t939 + _t738*_t930 + _t748*_t935 + _t751*_t752*_t927 + _t752*_t754*_t814 + _t755*_t946 + _t763*_t918 + _t768*_t923 + _t932*(_t1318 + _t1320*_t1482 + _t1483*_t816 - 0.3e1 / 0.2e1*_t1526*_t928 + 0.3e1*_t1527 - 0.3e1*_t454));
  const double d4F_dna2_dnb2 = _t1042*_t409 - 0.2e1 / 0.9e1*_t1372 + (0.4e1 / 0.9e1)*_t1374 - 0.64e2 / 0.27e2*_t1377 - 0.40e2 / 0.9e1*_t1378 - _t1382*_t1711 + _t1388 + 0.2e1*_t1389 - 0.40e2 / 0.3e1*_t1587 + (0.160e3 / 0.3e1)*_t1588 + (0.4e1 / 0.9e1)*_t1590 + _t1591*_t406 - 0.40e2 / 0.9e1*_t1593 - 0.8e1 / 0.9e1*_t1595 + (0.32e2 / 0.9e1)*_t1596 + 0.2e1*_t1598 - 0.2e1 / 0.9e1*_t1712 + (0.160e3 / 0.3e1)*_t1714 - 0.64e2 / 0.27e2*_t1715 + _t1716*_t406 + _t1717*_t402 + _t1717*_t499 + _t409*_t795 + (0.80e2 / 0.9e1)*_t410*_t413*_t470 + _t975*(0.48e2*_hc13[0]*_t1702*_t730 + _hc13[1]*_t1322*_t1689 + _hc13[1]*_t160*_t918*_t942 + _hc13[1]*_t1688*_t496 + _hc13[2]*_t1535*_t929*_t947 + _t1024*_t1035*_t160 + _t1025*_t1337 + _t1026*_t944 + _t1027*_t1322 + _t1028*_t927 + _t1031*_t1132*_t169 + _t1031*_t363*_t371 + 0.6e1*_t1031*_t767 + _t1036*_t1322*_t377 + 0.6e1*_t1036*_t756 + _t1037*_t204*_t231 + 0.24e2*_t1040*_t1563 + _t1086*_t168*_t369 + _t1313*_t367*_t495 + _t1323*_t1612 + _t1324*_t1613 + _t1327*_t373*_t474 + _t1329*_t473 + _t1330*_t1613 + _t1331*_t473 + _t1332*_t1657 - 0.72e2*_t1334*_t503 + _t1335*_t1548*_t456 + _t1342*_t1687*_t371 + 0.144e3*_t1344*_t1425*_t937 + _t1345*_t160*_t1702 + _t1346*_t1612 + _t1351*_t473*_t953 + 0.32e2*_t1354 + (0.4e1 / 0.27e2)*_t1355 + (0.56e2 / 0.27e2)*_t1358 + (0.448e3 / 0.9e1)*_t1361 + (0.944e3 / 0.81e2)*_t1362 + (0.896e3 / 0.27e2)*_t1363 + (0.3136e4 / 0.27e2)*_t1365 + (0.7552e4 / 0.81e2)*_t1366 + 0.24e2*_t1425*_t1705 + _t1525*_t494 + 0.2e1*_t1528*_t929 + _t1530*_t1701 + _t1532*_t1612 + 0.24e2*_t1545*_t1610 + _t1547*_t494*_t947 + _t1549*_t168*_t816*_t942 + 0.48e2*_t1555*_t1610 + 0.32e2*_t1561 + 0.36e2*_t1565*_t938 + 0.48e2*_t1566*_t934 + (0.4e1 / 0.27e2)*_t1569 + (0.32e2 / 0.9e1)*_t1570 + (0.56e2 / 0.27e2)*_t1573 + (0.224e3 / 0.9e1)*_t1574 + (0.224e3 / 0.9e1)*_t1577 + (0.448e3 / 0.9e1)*_t1578 + (0.944e3 / 0.81e2)*_t1580 + (0.896e3 / 0.27e2)*_t1582 + (0.3136e4 / 0.27e2)*_t1583 + (0.7552e4 / 0.81e2)*_t1584 - 0.16e2 / 0.27e2*_t1585 + _t1613*_t169*_t756 + _t1613*_t959 + _t1614*_t766 + _t1614*_t933 + _t1614*_t940 + _t1657*_t1690 + _t166*(_t1007*_t191*_t914*_t920 + _t1275 + (0.91e2 / 0.216e3)*_t1276 - _t1277*_t1669 - _t1280*_t1612 - _t1281*_t1669 + 0.8e1*_t1291*_t1668 + (0.7e1 / 0.36e2)*_t1293 - _t1305*_t473 + _t1306*_t473 - _t1308*_t1613 + _t1310*_t1613 - _t1312*_t1613 + _t1436*_t191*_t361 - 0.124e3 / 0.9e1*_t1480 + (0.91e2 / 0.216e3)*_t1485 + (0.20e2 / 0.3e1)*_t1487 - 0.4e1*_t1492*_t1658 - 0.40e2 / 0.3e1*_t1494 - 0.4e1*_t1495*_t79 + _t1496*_t1612 + _t1497*_t1612 - 0.1e1 / 0.3e1*_t1498 + _t1500*_t352 + _t1501*_t352 + _t1504 - _t1505*_t1612 - _t1506*_t1614 - _t1507*_t1685 - _t1514 - _t1515*_t1614 + _t1517*_t1614 + _t1518*_t1685 - 0.7e1 / 0.18e2*_t1519*_t354 + (0.7e1 / 0.9e1)*_t1520*_t354 + _t1612*_t1684 - _t1657*_t928 - 0.1e1 / 0.3e1*_t1667 - 0.4e1*_t1668*_t920 - _t1669*_t1670 - _t1669*_t1672 + _t1671*_t814 + (0.7e1 / 0.36e2)*_t1674 - 0.4e1 / 0.3e1*_t1676 + _t1678*_t352 + _t1679*_t352 + _t1680 - 0.1e1 / 0.3e1*_t1681 - _t1683 + _t79*_t922) + _t1686*_t929 + _t1687*_t377*_t767 + _t1687*_t932 + _t1688*_t1693*_t1694 + _t1689*_t756 + _t1691*_t923 - _t1692*_t955 - _t1692*_t957 + _t1695*_t758*_t947 + _t1696*_t950 + _t1697*_t231*_t952 + 0.12e2*_t1698*_t1699 + _t1698*_t1700 + _t1701*_t946 + _t1703*_t1704 + 0.12e2*_t1703*_t949 + 0.36e2*_t1706*_t761 + 0.48e2*_t1707*_t754 + (0.32e2 / 0.9e1)*_t1709 + _t1710 + _t204*_t378*_t814 + _t24*(_t1019*_t345 + _t1021*_t231 + _t1436*_t446 + _t1479 - _t155*(-_hc11[4]*_t229 - _hc11[4]*_t504 + (0.4e1 / 0.9e1)*_t109*_t3*_t5*_t908 - _t1261 + _t1663*_t79 - _t1666 + 0.4e1*_t87*_t9*_t907) - _t1647*_t447 + _t1662 - _t229*_t350 - _t348*_t711 - _t350*_t504 + _t517*_t913 + _t79*(-_hc11[3]*_t229 - _hc11[3]*_t504 + (0.4e1 / 0.9e1)*_t109*_t3*_t5*_t907 - _t1271 - _t1664 + _t1665*_t79 + 0.4e1*_t87*_t9*_t911)) + _t37*((0.1600e4 / 0.27e2)*_hc7[0]*_t220*_t269 + (0.8e1 / 0.3e1)*_t100*_t1623 - _t1004*_t1661 + _t113*_t1638*_t646 - _t1205*_t1659 - 0.80e2 / 0.3e1*_t1240 - 0.80e2 / 0.3e1*_t1242 - _t1243 - _t1244 - _t1245 - _t1246 - _t1247 - _t1248 - _t1249 - _t1250 - _t1251 - _t1252 - _t1253 - _t1254 - _t1255 - _t1256 - _t1257 + _t1375*_t1624 + (0.1888e4 / 0.27e2)*_t142*_t1631 + (0.1888e4 / 0.27e2)*_t142*_t1632 - 0.80e2 / 0.3e1*_t1467 - 0.80e2 / 0.3e1*_t1468 - 0.112e3 / 0.9e1*_t1469 - 0.320e3 / 0.9e1*_t1470 + _t151*_t1649 - _t153*_t209 + _t153*_t214*nb + (0.236e3 / 0.27e2)*_t1579*_t332 + (0.112e3 / 0.9e1)*_t1581*_t708 + (0.1e1 / 0.9e1)*_t1622*_t29 + (0.112e3 / 0.3e1)*_t1625*_t579 + (0.112e3 / 0.3e1)*_t1626*_t579 + (0.56e2 / 0.3e1)*_t1627*_t38 + (0.56e2 / 0.3e1)*_t1628*_t38 + _t1629*_t799 + _t1630*_t704 + (0.392e3 / 0.9e1)*_t1633*_t709 + (0.392e3 / 0.9e1)*_t1634*_t709 - _t1636*_t1659 + _t1660*_t283 + _t1660*_t485 - _t1661*_t869 + _t214*_t703 + _t283*_t902 - 0.2e1 / 0.9e1*_t330 + (0.236e3 / 0.27e2)*_t332*_t686 - 0.40e2 / 0.9e1*_t333 - 0.32e2 / 0.9e1*_t336 + (0.7e1 / 0.9e1)*_t383*_t683 + (0.40e2 / 0.3e1)*_t435*_t691 + (0.7e1 / 0.9e1)*_t466*_t683 + _t485*_t902 + (0.112e3 / 0.9e1)*_t684*_t708 + (0.1e1 / 0.9e1)*_t701 + (0.8e1 / 0.3e1)*_t707*na) - 0.1280e4 / 0.27e2*_t394 - 0.896e3 / 0.27e2*_t397 - 0.256e3 / 0.27e2*_t399 + _t44*((0.7552e4 / 0.27e2)*_hc14[1]*_hc6[0]*_t101*_t102*_t112*_t14*_t224*na + (0.7552e4 / 0.27e2)*_hc14[1]*_hc6[0]*_t101*_t102*_t112*_t14*_t224*nb + (0.896e3 / 0.9e1)*_hc14[1]*_hc6[1]*_t112*_t15*_t216*_t250*_t64*na + (0.896e3 / 0.9e1)*_hc14[1]*_hc6[1]*_t112*_t15*_t216*_t250*_t64*nb + (0.32e2 / 0.3e1)*_hc14[1]*_hc6[2]*_t112*_t30*_t540*_t575*na + (0.32e2 / 0.3e1)*_hc14[1]*_hc6[2]*_t112*_t30*_t540*_t575*nb + (0.2e1 / 0.15e2)*_hc14[1]*_t101*_t102*_t118*_t14*_t246*_t99 + (0.8e1 / 0.15e2)*_hc14[1]*_t101*_t102*_t118*_t14*_t430*_t99 + (0.2e1 / 0.15e2)*_hc14[1]*_t101*_t102*_t118*_t14*_t483*_t99 + (0.2e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t2*_t845*_t99 + (0.2e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t2*_t99*_t998 + (0.640e3 / 0.9e1)*_hc6[0]*_t134*_t30*_t540*_t575*_t578*na + (0.640e3 / 0.9e1)*_hc6[0]*_t134*_t30*_t540*_t575*_t578*nb + (0.2240e4 / 0.9e1)*_hc6[0]*_t15*_t216*_t248*_t250*_t59*_t64*na + (0.2240e4 / 0.9e1)*_hc6[0]*_t15*_t216*_t248*_t250*_t59*_t64*nb + 0.128e3*_hc6[0]*_t213*_t30*_t31*_t38*na + 0.128e3*_hc6[0]*_t213*_t30*_t31*_t38*nb + (0.3776e4 / 0.81e2)*_hc6[1]*_t101*_t102*_t14*_t224*_t38*na + (0.3776e4 / 0.81e2)*_hc6[1]*_t101*_t102*_t14*_t224*_t38*nb + (0.160e3 / 0.3e1)*_hc6[1]*_t248*_t30*_t540*_t575*_t59*na + (0.160e3 / 0.3e1)*_hc6[1]*_t248*_t30*_t540*_t575*_t59*nb + (0.224e3 / 0.27e2)*_hc6[2]*_t15*_t216*_t250*_t38*_t64*na + (0.224e3 / 0.27e2)*_hc6[2]*_t15*_t216*_t250*_t38*_t64*nb + (0.16e2 / 0.27e2)*_hc6[3]*_t30*_t38*_t540*_t575*na + (0.16e2 / 0.27e2)*_hc6[3]*_t30*_t38*_t540*_t575*nb + (0.14e2 / 0.5e1)*_t112*_t198*_t30*_t575*_t578*_t87 + (0.14e2 / 0.5e1)*_t112*_t30*_t575*_t578*_t87*_t97 - 0.7e1 / 0.15e2*_t1144 - 0.16e2 / 0.45e2*_t1145 - _t1164 - 0.28e2 / 0.15e2*_t1428 + (0.14e2 / 0.15e2)*_t15*_t198*_t248*_t250*_t299*_t38*_t64 + (0.14e2 / 0.15e2)*_t15*_t248*_t250*_t299*_t38*_t64*_t97 - 0.7e1 / 0.15e2*_t1620 - 0.16e2 / 0.45e2*_t1621 - _t208*_t845 - _t208*_t998 - 0.64e2 / 0.27e2*_t261 - 0.640e3 / 0.27e2*_t264 - 0.256e3 / 0.9e1*_t267 - 0.640e3 / 0.9e1*_t271 - 0.1280e4 / 0.9e1*_t275 - _t431*(_hc5[0]*_t1599 + _hc5[1]*_t1602 + _hc5[2]*_t1601 + _t1111 - _t1212*_t812 - _t1212*_t89 - _t1394*_t1600 - _t1600*_t544 - _t1603*_t828 - _t1603*_t94 - _t1604*na - _t1604*nb + _t1619) - 0.256e3 / 0.3e1*_t558) + _t457*(0.6e1*_hc12[1]*_hc12[3]*_t12*_t13*_t15*_t18*_t359*_t474*_t758*p->cam_omega + (0.1e1 / 0.6e1)*_hc12[1]*_t12*_t13*_t15*_t157*_t161*_t473*p->cam_omega + 0.2e1*_hc12[1]*_t12*_t13*_t15*_t161*_t452*p->cam_omega + (0.20e2 / 0.3e1)*_hc12[1]*_t12*_t13*_t15*_t161*_t9*_t914*p->cam_omega + (0.1e1 / 0.6e1)*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t474*p->cam_omega - _t1009*_t1522 - 0.1e1 / 0.3e1*_t1022 - _t1024*_t744 - _t1025*_t1523 + 0.2e1*_t12*_t13*_t15*_t18*_t358*_t359*_t473*_t79*p->cam_omega + 0.8e1*_t12*_t13*_t15*_t191*_t358*_t359*_t452*_t9*p->cam_omega - _t1316*_t473 - _t1524 - _t915 - 0.7e1 / 0.18e2*_t916) + _t498*_t927 + _t58*(-_t1004*_t1642 - _t1010*_t284 + _t1010*_t894 + 0.8e1*_t113*_t1623 - _t114*_t335 - 0.8e1*_t1198 - 0.16e2*_t1201 - _t1203*_t171 - _t1205*_t1635 - _t1207 - _t1209 - _t1211 - _t1213 - _t1215 - _t1217 - _t1218 - _t1219 + _t122*_t1649 - _t1221 - _t1223 - _t1224 - _t1227 - _t1228 - _t1230 - _t1232 - _t1233 - _t1236 - _t1238 + (0.7e1 / 0.12e2)*_t132*_t1641 + (0.7e1 / 0.2e1)*_t132*_t580 + _t135*_t1638*_t646 - 0.8e1*_t1456 - _t1459*_t171 - 0.80e2 / 0.3e1*_t1462*_t319 - 0.320e3 / 0.3e1*_t1464 - 0.7e1 / 0.6e1*_t1465 + (0.1888e4 / 0.9e1)*_t148*_t1631 + (0.1888e4 / 0.9e1)*_t148*_t1632 + (0.28e2 / 0.9e1)*_t1575*_t683 + (0.944e3 / 0.27e2)*_t1579*_t311 + (0.112e3 / 0.3e1)*_t1581*_t315 + _t1599*_t300*na + _t1599*_t300*nb + (0.4e1 / 0.9e1)*_t1622*_t38 + 0.32e2*_t1624*_t802 + (0.160e3 / 0.3e1)*_t1625*_t594 + (0.160e3 / 0.3e1)*_t1626*_t594 + 0.40e2*_t1627*_t59 + 0.40e2*_t1628*_t59 + (0.2e1 / 0.3e1)*_t1629 + _t1630*_t678 + (0.280e3 / 0.3e1)*_t1633*_t319 + (0.280e3 / 0.3e1)*_t1634*_t319 - _t1635*_t1636 - 0.16e2*_t1637 + _t1639*_t283 + _t1639*_t485 + _t1640*_t283 + _t1640*_t485 + (0.7e1 / 0.12e2)*_t1641*_t201 - _t1642*_t869 + (0.7e1 / 0.2e1)*_t201*_t580 + (0.320e3 / 0.9e1)*_t220*_t670 - _t284*_t880 - _t295*_t886 + _t295*_t888 - 0.8e1 / 0.9e1*_t308*_t38 + (0.944e3 / 0.27e2)*_t311*_t686 - 0.160e3 / 0.9e1*_t312 + (0.112e3 / 0.3e1)*_t315*_t684 + (0.2e1 / 0.3e1)*_t442*_t640 - _t443*(_hc8[0]*_t1599 + _hc8[1]*_t1602 + _hc8[2]*_t1601 - _t1005*_t1212 + _t1006*_t292 - _t1008*_t1603 - 0.16e2 / 0.15e2*_t1009*_t874*_t91 + (0.8e1 / 0.45e2)*_t118*_t878 - _t1185*_t1612 - 0.16e2 / 0.135e3*_t1186 - _t1191*_t1613 + _t1192*_t292 + (0.4e1 / 0.3e1)*_t1193*_t1451 - _t1195*_t1657 - _t1196*_t473 + _t1197 - _t1212*_t126 - _t130*_t1603 - _t1394*_t1650 - _t1444*_t291 - _t1445*_t291 - 0.8e1 / 0.5e1*_t1448*_t1658 - _t1450*_t1609*_t548 - _t1614*_t618 + _t1619 - _t1650*_t544 - 0.128e3 / 0.45e2*_t1651 - _t1652*na - _t1652*nb - 0.16e2 / 0.135e3*_t1653 + _t1654*_t292 - _t1655*_t291 - _t1656*_t291 - _t289*_t291*_t814 + _t292*_t622 + _t872 + _t877) - _t487*_t886 + _t487*_t888 + (0.28e2 / 0.9e1)*_t561*_t683 + _t601*_t680 - 0.64e2*_t638 + (0.4e1 / 0.9e1)*_t669 + 0.8e1*_t672 + _t810*_t895 + _t880*_t894) - 0.160e3 / 0.27e2*_t772 - _t956 - _t958 - _t962 - 0.64e2 / 0.3e1*_t963);
  const double d4F_dna_dnb3 = _t1093 - _t1370*_t804 + _t1370*_t808 + (0.2e1 / 0.9e1)*_t1374 - 0.20e2 / 0.9e1*_t1378 + (0.2e1 / 0.3e1)*_t1590 - _t1592*_t206 + _t1594*_t499 + _t1597 + 0.3e1*_t1598 - 0.20e2*_t1711*_t410 - 0.2e1 / 0.3e1*_t1712 + 0.80e2*_t1714 - 0.32e2 / 0.9e1*_t1715 + _t1716*_t796 + _t1758*_t188 + (0.8e1 / 0.3e1)*_t1759 - _t405*_t809 + _t975*(_hc13[1]*_t1026*_t1087 + _hc13[1]*_t1558*_t459*_t473 + _hc13[2]*_t1087*_t165*_t494 + _t1024*_t762*_t938 + 0.18e2*_t1025*_t938 + 0.3e1*_t1026*_t930 + 0.3e1*_t1027*_t1531 + _t1030*_t1080 + _t1032*_t1748 + _t1033*_t1542 + _t1033*_t1752*_t191 + _t1034*_t1076 + _t1035*_t1077 - _t1039*_t1750 + 0.36e2*_t1040*_t1705 + _t1045*_t463 + _t1071*_t1541 + _t1071*_t1543*_t165 + _t1071*_t1562 + _t1071*_t1752*_t371 + _t1079*_t1562 + _t1080*_t457 + _t1081*_t1313*_t760 + _t1084*_t1528 + _t1084*_t1751 + _t1085*_t955 + _t1085*_t957 + _t1088*_t1530 + _t1088*_t946 + _t1089*_t1695 + _t1090*_t1553 + _t1090*_t1749 + _t1091*_t1553 + _t1091*_t1749 + _t1323*_t1730 + _t1328*_t1730 + _t1339*_t1693*_t191*_t456 - _t1343*_t87*_t937 + _t1346*_t1730 + 0.16e2*_t1354 + (0.2e1 / 0.27e2)*_t1355 + _t1356*_t1572 + (0.28e2 / 0.27e2)*_t1358 + (0.224e3 / 0.9e1)*_t1361 + (0.472e3 / 0.81e2)*_t1362 + (0.448e3 / 0.27e2)*_t1363 + (0.1568e4 / 0.27e2)*_t1365 + (0.3776e4 / 0.81e2)*_t1366 + _t1528*_t494 + _t1529*_t473 + _t1532*_t1730 - _t1533*_t87*_t952 + _t1534*_t1744 + _t1534*_t375*_t473 + _t1538*_t473*_t762 + _t1551*_t1754 + _t1552*_t1753 - 0.108e3*_t1555*_t191*_t503 + _t1557*_t1753 + _t1558*_t1754 + _t1559*_t372*_t473 + _t1560*_t1757 + _t1564*na + _t1567*_t372*_t474 + _t1568*_t982 + (0.28e2 / 0.9e1)*_t1573 + (0.112e3 / 0.9e1)*_t1574 + (0.112e3 / 0.3e1)*_t1577 + (0.224e3 / 0.3e1)*_t1578 + (0.472e3 / 0.27e2)*_t1580 + (0.448e3 / 0.9e1)*_t1582 + (0.1568e4 / 0.9e1)*_t1583 + (0.3776e4 / 0.27e2)*_t1584 + _t1586 + _t165*_t1696*_t952 + _t166*(_t1045*_t1302 + _t1045*_t1484 - _t1045*_t737 - _t1071*_t1499 + _t1071*_t1502 - _t1079*_t1499 + _t1079*_t1502 + (0.91e2 / 0.432e3)*_t1276 + _t1278*_t1673 - _t1280*_t1730 - 0.169e3 / 0.12e2*_t1480 - _t1481*_t1670 - _t1481*_t1672 + _t1482*_t1678 + _t1482*_t1679 + (0.91e2 / 0.144e3)*_t1485 - _t1491*_t1744 - _t1493*_t1734 - _t1495*_t1694 + 0.6e1*_t1495*_t1733 + _t1496*_t1730 + _t1497*_t1730 - _t1505*_t1730 - _t1506*_t1735 - _t1507*_t1747 + _t1511*_t492 - _t1515*_t1735 - _t1516*_t473 + _t1517*_t1735 + _t1518*_t1747 + _t1521 + _t158*_t1743 - 0.13e2 / 0.2e1*_t1667 + 0.10e2*_t1675*_t920 - 0.20e2*_t1676 + (0.3e1 / 0.2e1)*_t1680 - 0.1e1 / 0.2e1*_t1681 - 0.3e1 / 0.2e1*_t1683 + _t1684*_t1730 + (0.1e1 / 0.2e1)*_t1742 - 0.1e1 / 0.2e1*_t1746 + 0.3e1*_t191*_t921 - _t496*_t9*_t921) + 0.3e1*_t1686*_t494 + 0.54e2*_t1706*_t938 + 0.72e2*_t1707*_t934 + (0.16e2 / 0.3e1)*_t1709 + _t1710 + _t1735*_t933 + _t1745*_t761*_t765 - _t1750*_t935 + _t1751*_t494 + _t1755*_t839 + _t1756*_t839 + 0.36e2*_t213*_t370 + _t24*(_hc11[1]*_t702 + _t1021*_t465 - _t1029*_t446 + _t1662 + _t1740*_t79 + _t1741 - _t446*_t464) + _t37*((0.944e3 / 0.9e1)*_hc10[0]*_hc14[1]*_t140*_t224*_t3*_t99*na + (0.944e3 / 0.27e2)*_hc10[0]*_hc14[1]*_t140*_t224*_t3*_t99*nb + 0.56e2*_hc10[0]*_t112*_t540*_t578*na + (0.56e2 / 0.3e1)*_hc10[0]*_t112*_t540*_t578*nb + 0.36e2*M_PI*_hc10[0]*_t213*_t29*na + 0.12e2*M_PI*_hc10[0]*_t213*_t29*nb + (0.196e3 / 0.3e1)*_hc10[0]*_t216*_t217*_t248*_t38*_t4*na + (0.196e3 / 0.9e1)*_hc10[0]*_t216*_t217*_t248*_t38*_t4*nb + (0.56e2 / 0.3e1)*_hc10[1]*_hc14[1]*_t216*_t217*_t4*_t99*na + (0.56e2 / 0.9e1)*_hc10[1]*_hc14[1]*_t216*_t217*_t4*_t99*nb + (0.118e3 / 0.9e1)*_hc10[1]*_t140*_t224*_t29*_t3*na + (0.118e3 / 0.27e2)*_hc10[1]*_t140*_t224*_t29*_t3*nb + 0.28e2*_hc10[1]*_t248*_t38*_t540*na + (0.28e2 / 0.3e1)*_hc10[1]*_t248*_t38*_t540*nb + 0.4e1*_hc10[2]*_hc14[1]*_t540*_t99*na + (0.4e1 / 0.3e1)*_hc10[2]*_hc14[1]*_t540*_t99*nb + (0.7e1 / 0.6e1)*_hc10[2]*_t216*_t217*_t29*_t4*na + (0.7e1 / 0.18e2)*_hc10[2]*_t216*_t217*_t29*_t4*nb + (0.1e1 / 0.6e1)*_hc10[3]*_t29*_t540*na + (0.1e1 / 0.18e2)*_hc10[3]*_t29*_t540*nb + 0.16e2*_hc14[1]*_t109*_t112*_t3*_t485*_t5 - _t1070*_t445 - _t113*_t1738 - _t113*_t1739 - 0.40e2 / 0.3e1*_t1240 - 0.40e2 / 0.3e1*_t1242 - 0.40e2*_t1467 - 0.40e2*_t1468 - _t1471 + 0.4e1*_t1729*_t38 - _t1736*_t326 + 0.10e2*_t217*_t218*_t248*_t299*_t485*_t59) + _t44*((0.3776e4 / 0.9e1)*_hc14[1]*_hc6[0]*_t101*_t102*_t112*_t14*_t224*na + (0.3776e4 / 0.27e2)*_hc14[1]*_hc6[0]*_t101*_t102*_t112*_t14*_t224*nb + (0.448e3 / 0.3e1)*_hc14[1]*_hc6[1]*_t112*_t15*_t216*_t250*_t64*na + (0.448e3 / 0.9e1)*_hc14[1]*_hc6[1]*_t112*_t15*_t216*_t250*_t64*nb + 0.16e2*_hc14[1]*_hc6[2]*_t112*_t30*_t540*_t575*na + (0.16e2 / 0.3e1)*_hc14[1]*_hc6[2]*_t112*_t30*_t540*_t575*nb + (0.1e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t1066*_t14*_t2*_t99 + (0.2e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t118*_t14*_t483*_t99 + (0.3e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t14*_t2*_t99*_t998 + (0.320e3 / 0.3e1)*_hc6[0]*_t134*_t30*_t540*_t575*_t578*na + (0.320e3 / 0.9e1)*_hc6[0]*_t134*_t30*_t540*_t575*_t578*nb + (0.1120e4 / 0.3e1)*_hc6[0]*_t15*_t216*_t248*_t250*_t59*_t64*na + (0.1120e4 / 0.9e1)*_hc6[0]*_t15*_t216*_t248*_t250*_t59*_t64*nb + 0.192e3*_hc6[0]*_t213*_t30*_t31*_t38*na + 0.64e2*_hc6[0]*_t213*_t30*_t31*_t38*nb + (0.1888e4 / 0.27e2)*_hc6[1]*_t101*_t102*_t14*_t224*_t38*na + (0.1888e4 / 0.81e2)*_hc6[1]*_t101*_t102*_t14*_t224*_t38*nb + 0.80e2*_hc6[1]*_t248*_t30*_t540*_t575*_t59*na + (0.80e2 / 0.3e1)*_hc6[1]*_t248*_t30*_t540*_t575*_t59*nb + (0.112e3 / 0.9e1)*_hc6[2]*_t15*_t216*_t250*_t38*_t64*na + (0.112e3 / 0.27e2)*_hc6[2]*_t15*_t216*_t250*_t38*_t64*nb + (0.8e1 / 0.9e1)*_hc6[3]*_t30*_t38*_t540*_t575*na + (0.8e1 / 0.27e2)*_hc6[3]*_t30*_t38*_t540*_t575*nb - _t1067 + (0.21e2 / 0.5e1)*_t112*_t198*_t30*_t575*_t578*_t87 + (0.7e1 / 0.5e1)*_t112*_t30*_t575*_t578*_t87*_t97 - _t1429 + (0.7e1 / 0.5e1)*_t15*_t198*_t248*_t250*_t299*_t38*_t64 + (0.7e1 / 0.15e2)*_t15*_t248*_t250*_t299*_t38*_t64*_t97 - 0.7e1 / 0.5e1*_t1620 - 0.8e1 / 0.15e2*_t1621 - _t431*(0.72e2*_hc5[0]*_t213 + 0.480e3*_hc5[0]*_t543*na*nb + (0.9680e4 / 0.81e2)*_hc5[1]*_t1107*_t3*_t5*na*nb + (0.32e2 / 0.3e1)*_hc5[1]*_t224*_t3*_t5 + (0.772e3 / 0.81e2)*_hc5[2]*_t1105*_t217*_t218*na*nb + (0.1e1 / 0.3e1)*_hc5[2]*_t216*_t217*_t218 + (0.16e2 / 0.9e1)*_hc5[3]*_t1099*_t513*na*nb + (0.1e1 / 0.54e2)*_hc5[4]*_t1101*_t1102*_t3*na*nb - _t1017*_t554 - _t1390*_t89 - _t1400*_t94 - 0.1e1 / 0.3e1*_t1718 - _t1719*_t554 - _t1725 - _t541*_t812 - _t547 - _t550*_t828) - _t501*_t998 - _t582*_t97) + _t58*((0.944e3 / 0.3e1)*_hc10[0]*_hc14[1]*_t112*_t140*_t224*_t3*na + (0.944e3 / 0.9e1)*_hc10[0]*_hc14[1]*_t112*_t140*_t224*_t3*nb + 0.80e2*_hc10[0]*_t134*_t540*_t578*na + (0.80e2 / 0.3e1)*_hc10[0]*_t134*_t540*_t578*nb + 0.144e3*M_PI*_hc10[0]*_t213*_t38*na + 0.48e2*M_PI*_hc10[0]*_t213*_t38*nb + 0.140e3*_hc10[0]*_t216*_t217*_t248*_t4*_t59*na + (0.140e3 / 0.3e1)*_hc10[0]*_t216*_t217*_t248*_t4*_t59*nb + 0.56e2*_hc10[1]*_hc14[1]*_t112*_t216*_t217*_t4*na + (0.56e2 / 0.3e1)*_hc10[1]*_hc14[1]*_t112*_t216*_t217*_t4*nb + (0.472e3 / 0.9e1)*_hc10[1]*_t140*_t224*_t3*_t38*na + (0.472e3 / 0.27e2)*_hc10[1]*_t140*_t224*_t3*_t38*nb + 0.60e2*_hc10[1]*_t248*_t540*_t59*na + 0.20e2*_hc10[1]*_t248*_t540*_t59*nb + 0.12e2*_hc10[2]*_hc14[1]*_t112*_t540*na + 0.4e1*_hc10[2]*_hc14[1]*_t112*_t540*nb + (0.14e2 / 0.3e1)*_hc10[2]*_t216*_t217*_t38*_t4*na + (0.14e2 / 0.9e1)*_hc10[2]*_t216*_t217*_t38*_t4*nb + (0.2e1 / 0.3e1)*_hc10[3]*_t38*_t540*na + (0.2e1 / 0.9e1)*_hc10[3]*_t38*_t540*nb + (0.3e1 / 0.4e1)*_hc14[1]*_t1010*_t140*_t2*_t3*_t99 + (0.1e1 / 0.4e1)*_hc14[1]*_t1072*_t140*_t2*_t3*_t99 + 0.16e2*_hc14[1]*_t109*_t134*_t3*_t485*_t5 + (0.1e1 / 0.2e1)*_hc14[1]*_t118*_t140*_t3*_t487*_t99 - _t1010*_t617 - _t1070*_t444 - _t1073 + (0.7e1 / 0.4e1)*_t112*_t132*_t578*_t87 + (0.21e2 / 0.4e1)*_t112*_t201*_t578*_t87 - 0.4e1*_t1198 - _t1203*_t277 + (0.7e1 / 0.24e2)*_t132*_t217*_t248*_t299*_t38*_t4 - _t135*_t1738 - _t135*_t1739 - _t1387*_t298 - _t1457*_t200 - _t1459*_t905 - _t1466 - 0.24e2*_t1637 + 0.6e1*_t1729*_t59 - _t1736*_t297 - 0.7e1 / 0.8e1*_t1737 + 0.6e1*_t20*_t217*_t218*_t248*_t299*_t485 + (0.7e1 / 0.8e1)*_t201*_t217*_t248*_t299*_t38*_t4 - _t443*((0.2e1 / 0.15e2)*_hc9[1]*_t118*_t473*_t64*_t67 + (0.6e1 / 0.5e1)*_hc9[3]*_t109*_t191*_t64*_t67 + (0.2e1 / 0.15e2)*_hc9[3]*_t118*_t474*_t64*_t67 + 0.2e1*_hc9[3]*_t191*_t64*_t67*_t9*_t91 - _t1005*_t541 - _t1008*_t550 - _t1017*_t631 - _t1045*_t623 - _t1045*_t870 - _t1071*_t1732 - _t1079*_t1732 - _t1185*_t1730 - _t126*_t1390 - _t128*_t1731 - _t130*_t1400 - 0.1e1 / 0.3e1*_t1440 - _t1449*_t1734 - _t1452*_t1735 - _t1454*_t473 - _t1455 - 0.32e2 / 0.15e2*_t1651 - 0.8e1 / 0.45e2*_t1653 - _t1655*_t620 - _t1656*_t620 - _t1719*_t631 - _t1725 - 0.6e1 / 0.5e1*_t1733*_t875 - _t290*_t626 - _t629 - 0.8e1 / 0.5e1*_t871)) - 0.18e2*_t87*_t935);
  const double d4F_dnb4 = 0.4e1*_t1093 - _t1369*_t1711 + _t1375*_t1713 + _t1381*_t1758 + _t1383*_t499 + _t1388 + (0.8e1 / 0.9e1)*_t1590 - 0.80e2 / 0.9e1*_t1593 - 0.4e1 / 0.3e1*_t1712 - 0.128e3 / 0.27e2*_t1715 + (0.16e2 / 0.3e1)*_t1759 + _t975*(_hc13[1]*_t1080*_t1784 + _hc6[1]*_t1359*_t1576 + _t1027*_t1687 + _t1027*(_t1083 + _t1279*_t816 - _t1781) + _t1027*(-0.3e1 / 0.2e1*_t1082 + _t1318 + _t1319*_t163*_t816 - 0.3e1 / 0.2e1*_t1781 + 0.3e1*_t491) + _t1028*_t1080 + _t1031*_t1785 + _t1031*_t1787 + _t1033*_t1052*_t372 + 0.12e2*_t1045*_t935 + _t1071*_t1697*_t949 + _t1071*_t1704*_t934 + _t1076*_t160*_t1691 + 0.24e2*_t1077*_t938 + _t1084*_t1788 + _t1084*_t368*_t494 + _t1313*(_t204 * _t204 * _t204 * _t204) + _t1323*_t1760 + _t1328*_t1760 + _t1332*_t1774 + _t1335*_t1748*_t816 + _t1346*_t1760 + _t1353*_t1745*_t938 + _t1368 + _t1532*_t1760 + 0.64e2*_t1561 + (0.112e3 / 0.27e2)*_t1573 + (0.896e3 / 0.9e1)*_t1578 + (0.1888e4 / 0.81e2)*_t1580 + (0.1792e4 / 0.27e2)*_t1582 + (0.6272e4 / 0.27e2)*_t1583 + (0.15104e5 / 0.81e2)*_t1584 + _t1613*_t1756 + _t1613*_t1782 + _t1613*_t1783 + _t1613*_t1789 + _t166*(_t1045*_t1279 + _t1071*_t1300 - _t1071*_t1303 + _t1079*_t1300 - _t1079*_t1303 + _t1275 - _t1278*_t1670 - _t1278*_t1672 - _t1280*_t1760 + _t1288*_t1777 - _t1298*_t1777 + _t1304*_t1774 + (0.91e2 / 0.108e3)*_t1485 + _t1496*_t1760 + _t1497*_t1760 - _t1613*_t1778 + _t1613*_t1779 - _t1613*_t1780 - _t164*_t1761 + (0.7e1 / 0.6e1)*_t1674 + 0.2e1*_t1742 + _t1743*_t742 - 0.2e1*_t1746 + _t1762*_t361 - _t1762*_t451 + _t1765*_t361 - _t1765*_t451 - _t1767*_t1778 + _t1767*_t1779 - _t1767*_t1780 - _t1768*_t1778 + _t1768*_t1779 - _t1768*_t1780 - _t1774*_t928 + _t1775*_t361 - _t1775*_t451) + _t1690*_t1774 + _t1697*_t1699*_t473 + _t1700*_t473*_t934 + _t1708*_t776 + _t1755*_t473 + _t1761*_t205 + _t1762*_t376 + _t1762*_t497 + _t1764*_t941 + _t1765*_t376 + _t1767*_t1782 + _t1767*_t1783 + _t1767*_t1789 + _t1768*_t1782 + _t1768*_t1783 + _t1768*_t1789 + _t1775*_t497 + _t1785*_t1786 + _t1786*_t1787 + _t1788*_t494 + _t24*(_hc11[1]*_t1761 + _t1021*_t496 + _t1085*_t446 + _t1740*_t191 + _t1741) + _t368*(_t494 * _t494) + _t37*((0.3776e4 / 0.27e2)*_hc10[0]*_hc14[1]*_t140*_t224*_t3*_t99*na + (0.224e3 / 0.3e1)*_hc10[0]*_t112*_t540*_t578*na + 0.48e2*M_PI*_hc10[0]*_t213*_t29*na + (0.784e3 / 0.9e1)*_hc10[0]*_t216*_t217*_t248*_t38*_t4*na + (0.224e3 / 0.9e1)*_hc10[1]*_hc14[1]*_t216*_t217*_t4*_t99*na + (0.472e3 / 0.27e2)*_hc10[1]*_t140*_t224*_t29*_t3*na + (0.112e3 / 0.3e1)*_hc10[1]*_t248*_t38*_t540*na + (0.16e2 / 0.3e1)*_hc10[2]*_hc14[1]*_t540*_t99*na + (0.14e2 / 0.9e1)*_hc10[2]*_t216*_t217*_t29*_t4*na + (0.2e1 / 0.9e1)*_hc10[3]*_t29*_t540*na + 0.32e2*_hc14[1]*_t109*_t112*_t3*_t485*_t5 - _t1070*_t1241 - _t113*_t1776 - _t1258 - 0.160e3 / 0.3e1*_t1467 - 0.160e3 / 0.3e1*_t1468 + 0.4e1*_t1771*_t38 + 0.20e2*_t217*_t218*_t248*_t299*_t485*_t59) + _t44*((0.15104e5 / 0.27e2)*_hc14[1]*_hc6[0]*_t101*_t102*_t112*_t14*_t224*na + (0.1792e4 / 0.9e1)*_hc14[1]*_hc6[1]*_t112*_t15*_t216*_t250*_t64*na + (0.64e2 / 0.3e1)*_hc14[1]*_hc6[2]*_t112*_t30*_t540*_t575*na + (0.4e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t1066*_t14*_t2*_t99 + (0.4e1 / 0.5e1)*_hc14[1]*_t101*_t102*_t118*_t14*_t483*_t99 + (0.1280e4 / 0.9e1)*_hc6[0]*_t134*_t30*_t540*_t575*_t578*na + (0.4480e4 / 0.9e1)*_hc6[0]*_t15*_t216*_t248*_t250*_t59*_t64*na + 0.256e3*_hc6[0]*_t213*_t30*_t31*_t38*na + (0.7552e4 / 0.81e2)*_hc6[1]*_t101*_t102*_t14*_t224*_t38*na + (0.320e3 / 0.3e1)*_hc6[1]*_t248*_t30*_t540*_t575*_t59*na + (0.448e3 / 0.27e2)*_hc6[2]*_t15*_t216*_t250*_t38*_t64*na + (0.32e2 / 0.27e2)*_hc6[3]*_t30*_t38*_t540*_t575*na - _t1066*_t1094 + (0.28e2 / 0.5e1)*_t112*_t198*_t30*_t575*_t578*_t87 - _t1164 + (0.28e2 / 0.15e2)*_t15*_t198*_t248*_t250*_t299*_t38*_t64 - 0.14e2 / 0.5e1*_t1620 - 0.32e2 / 0.45e2*_t1621 - _t431*(-_t1095*_t89 - _t1097*_t94 + _t1111 - 0.4e1 / 0.9e1*_t1718 + _t1770 - _t554*_t885)) + _t467*_t587 + _t58*((0.3776e4 / 0.9e1)*_hc10[0]*_hc14[1]*_t112*_t140*_t224*_t3*na + (0.320e3 / 0.3e1)*_hc10[0]*_t134*_t540*_t578*na + 0.192e3*M_PI*_hc10[0]*_t213*_t38*na + (0.560e3 / 0.3e1)*_hc10[0]*_t216*_t217*_t248*_t4*_t59*na + (0.224e3 / 0.3e1)*_hc10[1]*_hc14[1]*_t112*_t216*_t217*_t4*na + (0.1888e4 / 0.27e2)*_hc10[1]*_t140*_t224*_t3*_t38*na + 0.80e2*_hc10[1]*_t248*_t540*_t59*na + 0.16e2*_hc10[2]*_hc14[1]*_t112*_t540*na + (0.56e2 / 0.9e1)*_hc10[2]*_t216*_t217*_t38*_t4*na + (0.8e1 / 0.9e1)*_hc10[3]*_t38*_t540*na + _hc14[1]*_t1072*_t140*_t2*_t3*_t99 + 0.32e2*_hc14[1]*_t109*_t134*_t3*_t485*_t5 + _hc14[1]*_t118*_t140*_t3*_t487*_t99 - _t1070*_t1199 - _t1072*_t1184 + 0.7e1*_t112*_t201*_t578*_t87 - _t1204*_t1459 - _t1239 - _t135*_t1776 - 0.16e2*_t1456 - 0.32e2*_t1637 - 0.7e1 / 0.4e1*_t1737 + 0.6e1*_t1771*_t59 + 0.12e2*_t20*_t217*_t218*_t248*_t299*_t485 + (0.7e1 / 0.6e1)*_t201*_t217*_t248*_t299*_t38*_t4 - _t443*(_t1006*_t853 - _t1045*_t1188 - _t1071*_t1773 - _t1079*_t1773 - _t1095*_t126 - _t1097*_t130 - _t1185*_t1760 - _t1187*_t1731 - _t1195*_t1774 + _t1197 - _t124*_t1761 - 0.4e1 / 0.9e1*_t1440 - _t1613*_t1772 - 0.32e2 / 0.135e3*_t1653 + _t1654*_t853 - _t1762*_t440 - _t1765*_t440 - _t1767*_t1772 - _t1768*_t1772 + _t1770 - _t1775*_t440 - _t631*_t885)) + _t930*(0.6e1*_hc12[1]*_hc12[3]*_t1046*_t12*_t13*_t15*_t18*_t359*p->cam_omega + (0.1e1 / 0.2e1)*_hc12[1]*_t12*_t13*_t15*_t157*_t161*_t473*p->cam_omega + (0.1e1 / 0.2e1)*_hc12[3]*_t12*_t13*_t15*_t157*_t161*_t474*p->cam_omega - _t1022 - _t1045*_t741 + 0.2e1*_t1052*_t12*_t13*_t15*_t18*_t191*_t358*_t359*p->cam_omega - _t1071*_t928 - _t1076*_t744 - _t1078*_t1315 - _t1079*_t928 + 0.2e1*_t12*_t13*_t15*_t18*_t191*_t358*_t359*_t473*p->cam_omega - _t1314 - 0.7e1 / 0.12e2*_t916));
  if(out->v4rho4 != NULL) out->v4rho4[ip*p->dim.v4rho4 + 0] += d4F_dna4;
  if(out->v4rho4 != NULL) out->v4rho4[ip*p->dim.v4rho4 + 1] += d4F_dna3_dnb;
  if(out->v4rho4 != NULL) out->v4rho4[ip*p->dim.v4rho4 + 2] += d4F_dna2_dnb2;
  if(out->v4rho4 != NULL) out->v4rho4[ip*p->dim.v4rho4 + 3] += d4F_dna_dnb3;
  if(out->v4rho4 != NULL) out->v4rho4[ip*p->dim.v4rho4 + 4] += d4F_dnb4;
#endif
#endif
}
#endif