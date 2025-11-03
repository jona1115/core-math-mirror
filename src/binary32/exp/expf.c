/* Correctly-rounded natural exponential function for binary32 value
   with internal binary32 only calculations. This version works only
   for the round-to-nearest mode.

Copyright (c) 2023-2025 Alexei Sibidanov <sibid@uvic.ca>

This file is part of the CORE-MATH project
(https://core-math.gitlabpages.inria.fr/).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <stdint.h>
typedef int32_t i32;
typedef uint32_t u32;

typedef union {float f; uint32_t u;} b32u32_u;

#ifndef __CUDACC__
#include <x86intrin.h>
#include <fenv.h> // for feraiseexcept

# define DVCB static __attribute__((noinline))
# define DVCFI static inline
# define DVC 

#else
# define DVCB __device__ __forceinline__
# define DVCFI __device__ __forceinline__
# define DVC __device__

#endif

DVCFI float fasttwosum(float x, float y, float *e){
  float s = x + y, z = s - x;
  *e = y - z;
  return s;
}

DVCFI float fastsum(float xh, float xl, float yh, float yl, float *e){
  float sl, sh = fasttwosum(xh, yh, &sl);
  *e = (xl + yl) + sl;
  return sh;
}

DVCFI float mulff(float xh, float xl, float ch, float cl, float *l){
  float ahhh = ch*xh;
  *l = (ch*xl + cl*xh) + __builtin_fmaf(ch, xh, -ahhh);
  return ahhh;
}

#ifdef __CUDACC__

DVCFI float as_ldexp(float x, int i){
  return __int_as_float ((i << 23) + __float_as_int(x));
}

// sets the exponent of a binary32 number to 0 (subnormal range)
DVCFI float as_todenormal(float x){
  return __int_as_float ((~0u>>9)& __float_as_int(x));
}

#else

DVCFI float as_ldexp(float x, i32 i){
#ifdef __x86_64__
  __m128i sb = _mm_set_epi32 (0, 0, 0, (u32)i<<23);
#if defined(__clang__)
  __m128 r = _mm_set_ss(x);
#else
  __m128 r; asm("":"=x"(r):"0"(x));
#endif
  r = (__m128)_mm_add_epi32(sb, (__m128i)r);
  return r[0];
#else
  b32u32_u ix = {.f = x};
  ix.u += i<<23;
  return ix.f;
#endif
}

// sets the exponent of a binary32 number to 0 (subnormal range)
DVCFI float as_todenormal(float x){
#ifdef __x86_64__
  __m128i sb = _mm_set_epi32 (0, 0, 0, ~0u>>9);
#if defined(__clang__)
  __m128 r = _mm_set_ss(x);
#else
  __m128 r; asm("":"=x"(r):"0"(x));
#endif
  r = _mm_and_ps(r, (__m128)sb);
  // forces the underflow exception
  _mm_setcsr (_mm_getcsr () | _MM_EXCEPT_UNDERFLOW);
  return r[0];
#else
  b32u32_u ix = {.f = x};
  ix.u &= ~0u>>9;
  // forces the underflow exception
  feraiseexcept (FE_UNDERFLOW);
  return ix.f;
#endif
}

DVCFI int __float_as_int(float x){
  b32u32_u f = {.f = x};
  return f.u;
}

DVCFI float __int_as_float(int x){
  b32u32_u f = {.u = x};
  return f.f;
}
#endif

DVC static const struct { b32u32_u x; float y, d;} db[] = {
  {{.f = 0x1p-24}, 0x1.000002p+0, -0x1p-25},
  {{.f = 0x1.747de2p-15}, 0x1.0002eap+0, -0x1p-25},
  {{.f = 0x1.8d7cb6p-12}, 0x1.0018dap+0, -0x1p-25},
  {{.f = 0x1.cb763ap-12}, 0x1.001cbap+0, -0x1p-25},
  {{.f = 0x1.192e5cp-8}, 0x1.0119cap+0, -0x1p-25},
  {{.f = 0x1.62b666p+1}, 0x1.ff48fap+3, -0x1p-22},
  {{.f = 0x1.f12cdcp+3}, 0x1.554462p+22, -0x1p-3},
  {{.f = 0x1.112856p+6}, 0x1.6f498ap+98, 0x1p+73},
  {{.f = -0x1.c1c4b8p-10}, 0x1.ff1f4ep-1, 0x1p-26},
  {{.f = -0x1.e1dbe2p-8}, 0x1.fc3fd2p-1, -0x1p-26},
  {{.f = -0x1.03d5bep+0}, 0x1.731b82p-2,  -0x1p-27},  
  {{.f = -0x1.7acc62p+3}, 0x1.e51c66p-18, 0x1p-43},
  {{.f = -0x1.d2259ap+3}, 0x1.fa6636p-22, -0x1p-57},
};

DVCB float as_exp_database(float x, float f){
  b32u32_u ix = {.f = x};
  int a = 0, b = sizeof(db)/sizeof(db[0]) - 1, m;
  while(a <= b) {
    m = (a + b)>>1;
    if(db[m].x.u < ix.u){
      a = m + 1;
    } else if(db[m].x.u == ix.u) {
      return db[m].y + db[m].d;
    } else {
      b = m - 1;
    }
  }
  return f;
}

// for 0 <= i < 2^7, t0[i] is a float-float approximation of 2^(i/2^7)
DVC static const float t0[][2] = {
  {0x0p+0, 0x1p+0}, {0x1.3f6666p-25, 0x1.0163dap+0}, {-0x1.887fap-28, 0x1.02c9a4p+0},
  {0x1.0dcffp-25, 0x1.04315ep+0}, {-0x1.9d4f52p-25, 0x1.059b0ep+0}, {0x1.3bbedcp-25, 0x1.0706b2p+0},
  {-0x1.e2990ep-26, 0x1.087452p+0}, {0x1.58de7p-25, 0x1.09e3ecp+0}, {0x1.9f3122p-25, 0x1.0b5586p+0},
  {0x1.6e48fep-25, 0x1.0cc922p+0}, {-0x1.a585ccp-25, 0x1.0e3ec4p+0}, {0x1.ffda64p-25, 0x1.0fb66ap+0},
  {-0x1.fdb496p-25, 0x1.11301ep+0}, {0x1.b0c73p-30, 0x1.12abdcp+0}, {0x1.d525bcp-25, 0x1.1429aap+0},
  {0x1.14b1cap-25, 0x1.15a98cp+0}, {-0x1.c15742p-27, 0x1.172b84p+0}, {-0x1.dcdc86p-26, 0x1.18af94p+0},
  {0x1.6df96ep-25, 0x1.1a35bep+0}, {0x1.011734p-26, 0x1.1bbe08p+0}, {-0x1.d2e8cap-25, 0x1.1d4874p+0},
  {0x1.7e6c8ep-27, 0x1.1ed502p+0}, {0x1.0c519ap-25, 0x1.2063b8p+0}, {-0x1.d0446ep-25, 0x1.21f49ap+0},
  {0x1.ceac48p-25, 0x1.2387a6p+0}, {0x1.f654c8p-25, 0x1.251ce4p+0}, {0x1.789f38p-26, 0x1.26b456p+0},
  {0x1.f5638p-28, 0x1.284dfep+0}, {-0x1.5c0424p-25, 0x1.29e9ep+0}, {-0x1.e4a4cep-25, 0x1.2b87fep+0},
  {0x1.b900c2p-26, 0x1.2d285ap+0}, {0x1.27c5eap-25, 0x1.2ecafap+0}, {0x1.4636e2p-25, 0x1.306fep+0},
  {-0x1.d993e8p-27, 0x1.32171p+0}, {-0x1.b37d2p-25, 0x1.33c08cp+0}, {-0x1.b5803cp-30, 0x1.356c56p+0},
  {-0x1.18aac6p-25, 0x1.371a74p+0}, {0x1.a0bb0cp-25, 0x1.38cae6p+0}, {-0x1.634c02p-25, 0x1.3a7db4p+0},
  {0x1.89d472p-27, 0x1.3c32dcp+0}, {0x1.824684p-25, 0x1.3dea64p+0}, {0x1.2b2006p-26, 0x1.3fa45p+0},
  {0x1.f72e2ap-28, 0x1.4160a2p+0}, {-0x1.abd5dap-26, 0x1.431f5ep+0}, {0x1.8624b4p-30, 0x1.44e086p+0},
  {0x1.a3a00ap-25, 0x1.46a41ep+0}, {-0x1.47d866p-25, 0x1.486a2cp+0}, {-0x1.e50584p-25, 0x1.4a32bp+0},
  {-0x1.593abcp-25, 0x1.4bfdaep+0}, {-0x1.8088bcp-26, 0x1.4dcb2ap+0}, {-0x1.2c5a6cp-25, 0x1.4f9b28p+0},
  {0x1.67b32p-27, 0x1.516daap+0}, {-0x1.2c561p-25, 0x1.5342b6p+0}, {0x1.4bb242p-25, 0x1.551a4cp+0},
  {-0x1.295b04p-25, 0x1.56f474p+0}, {-0x1.6d07p-25, 0x1.58d12ep+0}, {-0x1.5bd5ecp-27, 0x1.5ab07ep+0},
  {0x1.4b28d6p-25, 0x1.5c9268p+0}, {-0x1.4a5bd6p-25, 0x1.5e76f2p+0}, {-0x1.a248fep-26, 0x1.605e1cp+0},
  {-0x1.f8b55p-25, 0x1.6247ecp+0}, {-0x1.66679cp-25, 0x1.643464p+0}, {0x1.2a9112p-27, 0x1.662388p+0},
  {-0x1.766ad2p-25, 0x1.68155ep+0}, {0x1.9fcef4p-26, 0x1.6a09e6p+0}, {-0x1.5e84a8p-25, 0x1.6c0128p+0},
  {-0x1.cd72e8p-27, 0x1.6dfb24p+0}, {-0x1.ab9aep-26, 0x1.6ff7ep+0}, {0x1.1d8beep-25, 0x1.71f75ep+0},
  {0x1.14b02ep-25, 0x1.73f9a4p+0}, {-0x1.37b306p-25, 0x1.75feb6p+0}, {0x1.fbcba8p-25, 0x1.780694p+0},
  {-0x1.829fdp-25, 0x1.7a1148p+0}, {0x1.30c132p-28, 0x1.7c1edp+0}, {-0x1.261634p-25, 0x1.7e2f34p+0},
  {-0x1.783cbep-25, 0x1.804276p+0}, {-0x1.accc7cp-26, 0x1.82589ap+0}, {0x1.88f1ecp-26, 0x1.8471a4p+0},
  {-0x1.2edb44p-26, 0x1.868d9ap+0}, {-0x1.9d665ap-26, 0x1.88ac7ep+0}, {0x1.15506ep-27, 0x1.8ace54p+0},
  {-0x1.29576ep-25, 0x1.8cf322p+0}, {-0x1.baa232p-26, 0x1.8f1aeap+0}, {0x1.723ff8p-25, 0x1.9145bp+0},
  {-0x1.e64744p-25, 0x1.93737cp+0}, {0x1.790a42p-25, 0x1.95a44cp+0}, {-0x1.0d8d84p-31, 0x1.97d82ap+0},
  {-0x1.e6bf08p-25, 0x1.9a0f18p+0}, {0x1.51f848p-27, 0x1.9c4918p+0}, {-0x1.873738p-26, 0x1.9e8632p+0},
  {-0x1.2886a6p-26, 0x1.a0c668p+0}, {0x1.8945a6p-25, 0x1.a309bep+0}, {-0x1.b83b54p-25, 0x1.a5503cp+0},
  {-0x1.99e994p-25, 0x1.a799e2p+0}, {-0x1.50c048p-25, 0x1.a9e6b6p+0}, {-0x1.606432p-31, 0x1.ac36bcp+0},
  {-0x1.a94b14p-26, 0x1.ae89fap+0}, {0x1.31b6ccp-25, 0x1.b0e072p+0}, {-0x1.ec3a82p-26, 0x1.b33a2cp+0},
  {0x1.bcab28p-25, 0x1.b59728p+0}, {-0x1.a09438p-25, 0x1.b7f77p+0}, {-0x1.ebdf36p-25, 0x1.ba5b04p+0},
  {-0x1.f687c6p-25, 0x1.bcc1eap+0}, {-0x1.0a387ep-26, 0x1.bf2c26p+0}, {-0x1.3d56b2p-27, 0x1.c199bep+0},
  {-0x1.7c2c98p-39, 0x1.c40ab6p+0}, {0x1.cafa2ap-25, 0x1.c67f12p+0}, {-0x1.7f230ap-25, 0x1.c8f6dap+0},
  {-0x1.8837ccp-27, 0x1.cb720ep+0}, {-0x1.54478p-25, 0x1.cdf0b6p+0}, {0x1.40f13p-25, 0x1.d072d4p+0},
  {0x1.01b13ep-25, 0x1.d2f87p+0}, {-0x1.822dbcp-27, 0x1.d5818ep+0}, {-0x1.26cf8ep-25, 0x1.d80e32p+0},
  {0x1.ed9942p-27, 0x1.da9e6p+0}, {-0x1.9fc974p-25, 0x1.dd322p+0}, {-0x1.908c94p-25, 0x1.dfc974p+0},
  {-0x1.614bdap-25, 0x1.e26462p+0}, {0x1.e2cffep-26, 0x1.e502eep+0}, {-0x1.0e2cep-26, 0x1.e7a52p+0},
  {0x1.52486cp-27, 0x1.ea4afap+0}, {0x1.b1ccfep-25, 0x1.ecf482p+0}, {0x1.cc2b44p-25, 0x1.efa1bep+0},
  {-0x1.1288aep-25, 0x1.f252b4p+0}, {-0x1.246ebp-26, 0x1.f50766p+0}, {0x1.b397c2p-25, 0x1.f7bfdap+0},
  {0x1.9e90d8p-28, 0x1.fa7c18p+0}, {0x1.71ee3ep-25, 0x1.fd3c22p+0}
};

DVCB float as_expf_accurate(float x){
  static const float ch[][2] = {
    {0x1p+0f, -0x1.40fa0cp-43f}, {0x1p-1f, 0x1.7615c6p-43f},
    {0x1.55556p-3f, -0x1.4ab53p-29f}, {0x1.55554ep-5f, 0x1.caa08cp-31f}};
  const float s = 0x1.715476p+7f;
  float t = (__builtin_fmaf(x,s,x*0x1.4ae0cp-19f) + 0x1.8p23f) - 0x1.8p23f;
  i32 jt = t, i0 = jt&0x7f, ie = jt>>7;
  float th = t0[i0][1], tl = t0[i0][0];
  const float l2h = -0x1.62e43p-8f, l2l = 0x1.05c61p-36f, l2ll = 0x1.950d88p-61f;
  float dxh = __builtin_fmaf(l2h,t,x), dxl = __builtin_fmaf(l2l,t,0.0f), dxll = l2ll*t + __builtin_fmaf(l2l,t,-dxl);
  dxh = fasttwosum(dxh, dxl, &dxl); dxl += dxll;
  float fh, fl;
  fh = dxh*__builtin_fmaf(dxh, ch[3][0], ch[2][0]);
  fh = fasttwosum(ch[1][0], fh, &fl); fl += ch[1][1];
  fh = mulff(dxh,dxl, fh,fl, &fl);
  fh = fastsum(ch[0][0],ch[0][1], fh,fl, &fl);
  fh = mulff(dxh,dxl, fh,fl, &fl);
  fh = mulff(fh,fl, th,tl, &fl);
  fh = fastsum(th,tl, fh,fl, &fl);
  if(__builtin_expect((unsigned)__float_as_int(x)>=0xc2aeac50, 0)){
    float e;
    fh = fasttwosum(__int_as_float((1-ie)<<23), fh, &e);
    fl += e;
    fh = as_todenormal(fh + fl);
  } else {
    fh = fasttwosum(fh,fl, &fl);
    float e; fasttwosum(fh, 2*fl, &e);
    fh = as_ldexp(fh + fl, ie);
    if(__builtin_expect(e==0.0f, 0)) fh = as_exp_database(x, fh);
  }
  return fh;
}

DVCB float as_expf_special(float x){
  unsigned ix = __float_as_int(x), aix = ix & (~0u>>1);
  if(aix > 0xffu<<23) return x + x; // x = nan
  if(aix == 0xffu<<23) return (ix>>31)?0.0f:__builtin_inff(); // x = +-inf
  if(ix>0xc2cff1b4u){ // x < -0x1.9fe368p+6 so exp(x)<2^-150
    float r = __builtin_fmaf(0x1p-49f, 0x1p-102f, 0.0f);
    return r;
  }
  // x > 0x1.62e42ep+6 so exp(x)>2^128
  float r = __builtin_fmaf(0x1p127f, 0x1p127f, 0.0f);
  return r;
}

DVC float cr_expf(float x){
  int ix = __float_as_int(x);
  if((ix>=0 && ix>0x42b17217) || (ix<0 && (unsigned)ix>0xc2cff1b4)) return as_expf_special(x);
  const float s = 0x1.715476p+7f;
  float t = __builtin_fmaf(s, x, 0x1.8p+23f) - 0x1.8p+23f;
  int jt = t, i0 = jt&0x7f, ie = jt>>7;
  float th = t0[i0][1], tl = t0[i0][0];
  const float l2h = -0x1.62e43p-8f, l2l = 0x1.05c61p-36f;
  float tt = __builtin_fmaf(l2h,t,x), dx = __builtin_fmaf(l2l,t,tt), dxl = __builtin_fmaf(l2l,t,tt-dx);
  float p = (dx*dx)*__builtin_fmaf(dx, 0x1.55554ep-3f, 0x1.00000ap-1f);
  float fh = __builtin_fmaf(th,dx,th), fl = __builtin_fmaf(th,dx,th-fh);
  fl += __builtin_fmaf(dx,tl,tl);
  fl += (p + dxl)*th;
  float eps = 0x1.2ep-40f*fh;
  if(__builtin_expect((unsigned)ix>=0xc2aeac50, 0)){
    // subnormal case: x <= -0x1.5d58ap+6
    float e;
    fh = fasttwosum(__int_as_float((1-ie)<<23), fh, &e);
    fl += e;
    float ub = fh + (fl + eps), lb = fh + (fl - eps);
    if (__builtin_expect(ub != lb, 0)) return as_expf_accurate(x);
    fh = as_todenormal(lb);
  } else {
    float ub = fh + (fl + eps), lb = fh + (fl - eps);
    if(__builtin_expect( ub != lb, 0)) return as_expf_accurate(x);
    fh = as_ldexp(lb, ie);
  }
  return fh;
}
