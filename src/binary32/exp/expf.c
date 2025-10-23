/* Correctly-rounded natural exponential function for binary32 value with internal
   binary32 only calculations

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
#ifdef CORE_MATH_SUPPORT_ERRNO
#  include <errno.h>
#endif
#include <x86intrin.h>
#include <fenv.h> // for feraiseexcept

// Warning: clang also defines __GNUC__
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif

#pragma STDC FENV_ACCESS ON

typedef int32_t i32;
typedef uint32_t u32;

typedef union {float f; uint32_t u;} b32u32_u;

static inline float fasttwosum(float x, float y, float *e){
  float s = x + y, z = s - x;
  *e = y - z;
  return s;
}

static inline float fastsum(float xh, float xl, float yh, float yl, float *e){
  float sl, sh = fasttwosum(xh, yh, &sl);
  *e = (xl + yl) + sl;
  return sh;
}

static inline float mulff(float xh, float xl, float ch, float cl, float *l){
  float ahhh = ch*xh;
  *l = (ch*xl + cl*xh) + __builtin_fmaf(ch, xh, -ahhh);
  return ahhh;
}

static inline float opolyff(float xh, float xl, int n, const float c[][2], float *l){
  int i = n-1;
  float ch = c[i][0], cl = c[i][1];
  while(--i>=0){
    ch = mulff(xh,xl, ch,cl, &cl);
    ch = fastsum(c[i][0],c[i][1], ch,cl, &cl);
  }
  *l = cl;
  return ch;
}

static inline float as_ldexp(float x, i32 i){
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
static inline float as_todenormal(float x){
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

static const struct { b32u32_u x; float y, d;} db[] = {
  {{.f = 0x1p-24}, 0x1.000002p+0, -0x1p-25},
  {{.f = 0x1.747de2p-15}, 0x1.0002eap+0, -0x1p-25},
  {{.f = 0x1.8d7cb6p-12}, 0x1.0018dap+0, -0x1p-25},
  {{.f = 0x1.cb763ap-12}, 0x1.001cbap+0, -0x1p-25},
  {{.f = 0x1.1d7336p-6}, 0x1.047fcep+0, -0x1p-48},
  {{.f = 0x1.db56cap-5}, 0x1.0f4b34p+0, 0x1p-49},
  {{.f = 0x1.62b666p+1}, 0x1.ff48fap+3, -0x1p-22},
  {{.f = 0x1.f12cdcp+3}, 0x1.554462p+22, -0x1p-3},
  {{.f = 0x1.6fdd34p+4}, 0x1.1ff606p+33, -0x1p-17},
  {{.f = 0x1.112856p+6}, 0x1.6f498ap+98, 0x1p+73},
  {{.f = 0x1.451436p+6}, 0x1.2fe614p+117, -0x1p+67},
  {{.f = -0x1.c1c4b8p-10}, 0x1.ff1f4ep-1, 0x1p-26},
  {{.f = -0x1.659ec8p-9}, 0x1.fe9adep-1, -0x1p-52},
  {{.f = -0x1.47d894p-8}, 0x1.fd71f2p-1, -0x1p-50},
  {{.f = -0x1.87283ep-8}, 0x1.fcf404p-1, -0x1p-50},
  {{.f = -0x1.a02586p-8}, 0x1.fcc258p-1, -0x1p-48},
  {{.f = -0x1.8ee018p+2}, 0x1.01839cp-9, -0x1p-57},
  {{.f = -0x1.7acc62p+3}, 0x1.e51c66p-18, 0x1p-43},
  {{.f = -0x1.d2259ap+3}, 0x1.fa6636p-22, -0x1p-57},
  {{.f = -0x1.8f8e5ap+5}, 0x1.ecf3fep-73, -0x1p-121},
};

static float __attribute__((noinline)) as_exp_database(float x, float f){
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
static const float t0[][2] = {
  {0x0p+0, 0x1p+0}, {-0x1.604cccp-24, 0x1.0163dcp+0}, {-0x1.887fap-28, 0x1.02c9a4p+0},
  {-0x1.791808p-24, 0x1.04316p+0}, {0x1.315858p-24, 0x1.059b0cp+0}, {-0x1.622094p-24, 0x1.0706b4p+0},
  {0x1.8759bcp-24, 0x1.08745p+0}, {0x1.58de7p-25, 0x1.09e3ecp+0}, {-0x1.30677p-24, 0x1.0b5588p+0},
  {-0x1.48db8p-24, 0x1.0cc924p+0}, {-0x1.a585ccp-25, 0x1.0e3ec4p+0}, {-0x1.0012dp-24, 0x1.0fb66cp+0},
  {0x1.0125b4p-24, 0x1.11301cp+0}, {0x1.b0c73p-30, 0x1.12abdcp+0}, {-0x1.156d24p-24, 0x1.1429acp+0},
  {0x1.14b1ccp-25, 0x1.15a98cp+0}, {-0x1.c15744p-27, 0x1.172b84p+0}, {-0x1.dcdc84p-26, 0x1.18af94p+0},
  {-0x1.490348p-24, 0x1.1a35cp+0}, {0x1.011734p-26, 0x1.1bbe08p+0}, {-0x1.d2e8ccp-25, 0x1.1d4874p+0},
  {-0x1.d0327p-24, 0x1.1ed504p+0}, {0x1.0c519cp-25, 0x1.2063b8p+0}, {0x1.17ddc8p-24, 0x1.21f498p+0},
  {-0x1.18a9dcp-24, 0x1.2387a8p+0}, {0x1.f654c8p-25, 0x1.251ce4p+0}, {-0x1.a1d834p-24, 0x1.26b458p+0},
  {-0x1.e0a9c8p-24, 0x1.284ep+0}, {-0x1.5c0424p-25, 0x1.29e9ep+0}, {0x1.0dad98p-24, 0x1.2b87fcp+0},
  {-0x1.91bfdp-24, 0x1.2d285cp+0}, {-0x1.6c1d0cp-24, 0x1.2ecafcp+0}, {0x1.4636e4p-25, 0x1.306fep+0},
  {-0x1.d993e8p-27, 0x1.32171p+0}, {-0x1.b37d2p-25, 0x1.33c08cp+0}, {0x1.f92ap-24, 0x1.356c54p+0},
  {-0x1.18aac8p-25, 0x1.371a74p+0}, {-0x1.2fa278p-24, 0x1.38cae8p+0}, {-0x1.634cp-25, 0x1.3a7db4p+0},
  {0x1.89d474p-27, 0x1.3c32dcp+0}, {0x1.824684p-25, 0x1.3dea64p+0}, {0x1.2b2008p-26, 0x1.3fa45p+0},
  {-0x1.e08d1cp-24, 0x1.4160a4p+0}, {0x1.950a88p-24, 0x1.431f5cp+0}, {-0x1.f9e76cp-24, 0x1.44e088p+0},
  {-0x1.2e2ffcp-24, 0x1.46a42p+0}, {-0x1.47d864p-25, 0x1.486a2cp+0}, {-0x1.e50584p-25, 0x1.4a32bp+0},
  {0x1.5362a4p-24, 0x1.4bfdacp+0}, {0x1.9fdddp-24, 0x1.4dcb28p+0}, {-0x1.2c5a6cp-25, 0x1.4f9b28p+0},
  {-0x1.d3099cp-24, 0x1.516dacp+0}, {0x1.69d4f8p-24, 0x1.5342b4p+0}, {0x1.4bb24p-25, 0x1.551a4cp+0},
  {-0x1.295b04p-25, 0x1.56f474p+0}, {0x1.497c8p-24, 0x1.58d12cp+0}, {0x1.d48544p-24, 0x1.5ab07cp+0},
  {0x1.4b28d8p-25, 0x1.5c9268p+0}, {0x1.5ad214p-24, 0x1.5e76fp+0}, {-0x1.a248fcp-26, 0x1.605e1cp+0},
  {-0x1.f8b55p-25, 0x1.6247ecp+0}, {-0x1.66679cp-25, 0x1.643464p+0}, {0x1.2a9114p-27, 0x1.662388p+0},
  {0x1.44ca98p-24, 0x1.68155cp+0}, {-0x1.980c44p-24, 0x1.6a09e8p+0}, {-0x1.5e84a8p-25, 0x1.6c0128p+0},
  {-0x1.cd72e8p-27, 0x1.6dfb24p+0}, {-0x1.ab9aep-26, 0x1.6ff7ep+0}, {-0x1.713a08p-24, 0x1.71f76p+0},
  {0x1.14b03p-25, 0x1.73f9a4p+0}, {0x1.64267cp-24, 0x1.75feb4p+0}, {0x1.fbcba8p-25, 0x1.780694p+0},
  {-0x1.829fdp-25, 0x1.7a1148p+0}, {0x1.30c134p-28, 0x1.7c1edp+0}, {-0x1.261634p-25, 0x1.7e2f34p+0},
  {0x1.43e1ap-24, 0x1.804274p+0}, {0x1.94ccep-24, 0x1.825898p+0}, {0x1.88f1ecp-26, 0x1.8471a4p+0},
  {0x1.b4493p-24, 0x1.868d98p+0}, {0x1.98a668p-24, 0x1.88ac7cp+0}, {0x1.15506cp-27, 0x1.8ace54p+0},
  {0x1.6b5448p-24, 0x1.8cf32p+0}, {0x1.915774p-24, 0x1.8f1ae8p+0}, {0x1.723ff8p-25, 0x1.9145bp+0},
  {-0x1.e64744p-25, 0x1.93737cp+0}, {0x1.790a4p-25, 0x1.95a44cp+0}, {0x1.fde4e4p-24, 0x1.97d828p+0},
  {-0x1.e6bf08p-25, 0x1.9a0f18p+0}, {0x1.51f848p-27, 0x1.9c4918p+0}, {0x1.9e3234p-24, 0x1.9e863p+0},
  {-0x1.2886a8p-26, 0x1.a0c668p+0}, {-0x1.3b5d2cp-24, 0x1.a309cp+0}, {-0x1.b83b54p-25, 0x1.a5503cp+0},
  {0x1.330b34p-24, 0x1.a799ep+0}, {0x1.579fdcp-24, 0x1.a9e6b4p+0}, {-0x1.60643p-31, 0x1.ac36bcp+0},
  {0x1.95ad3cp-24, 0x1.ae89f8p+0}, {-0x1.672498p-24, 0x1.b0e074p+0}, {-0x1.ec3a8p-26, 0x1.b33a2cp+0},
  {0x1.bcab28p-25, 0x1.b59728p+0}, {-0x1.a09438p-25, 0x1.b7f77p+0}, {-0x1.ebdf38p-25, 0x1.ba5b04p+0},
  {0x1.04bc1cp-24, 0x1.bcc1e8p+0}, {0x1.bd71ep-24, 0x1.bf2c24p+0}, {0x1.d85528p-24, 0x1.c199bcp+0},
  {0x1.fffd08p-24, 0x1.c40ab4p+0}, {-0x1.1a82ecp-24, 0x1.c67f14p+0}, {0x1.406e7cp-24, 0x1.c8f6d8p+0},
  {0x1.cef908p-24, 0x1.cb720cp+0}, {0x1.55dc4p-24, 0x1.cdf0b4p+0}, {0x1.40f13p-25, 0x1.d072d4p+0},
  {0x1.01b14p-25, 0x1.d2f87p+0}, {0x1.cfba48p-24, 0x1.d5818cp+0}, {0x1.6c9838p-24, 0x1.d80e3p+0},
  {0x1.ed9944p-27, 0x1.da9e6p+0}, {-0x1.9fc974p-25, 0x1.dd322p+0}, {-0x1.908c94p-25, 0x1.dfc974p+0},
  {0x1.4f5a14p-24, 0x1.e2646p+0}, {-0x1.874cp-24, 0x1.e502fp+0}, {-0x1.0e2cep-26, 0x1.e7a52p+0},
  {-0x1.d5b6f4p-24, 0x1.ea4afcp+0}, {-0x1.27198p-24, 0x1.ecf484p+0}, {-0x1.19ea5cp-24, 0x1.efa1cp+0},
  {-0x1.1288acp-25, 0x1.f252b4p+0}, {0x1.b6e454p-24, 0x1.f50764p+0}, {-0x1.26342p-24, 0x1.f7bfdcp+0},
  {0x1.9e90d8p-28, 0x1.fa7c18p+0}, {-0x1.4708ep-24, 0x1.fd3c24p+0},
};

#if 0
/* For 0 <= i < 2^7, t1[i] = {l,h,x} where x is near i/2^7,
   h is an approximation of 2^x accurate to 36 bits,
   and h+l is an approximation of 2^x accurate to 60 bits.
   This table uses "Gal's accurate table" technique,
   generated using t1() from exp.sage. */
static const float t1[][3] = {
  {0x0p+0, 0x1p+0, 0x0p+0}, /* i=0 */
  {-0x1.eff9eep-37, 0x1.0163b4p+0, 0x1.ffc894p-8}, /* i=1 */
  {-0x1.f0660ep-37, 0x1.02c996p+0, 0x1.fff614p-7}, /* i=2 */
  {0x1.8f90d4p-38, 0x1.043152p+0, 0x1.7ffb8ep-6}, /* i=3 */
  {-0x1.7ecbdep-37, 0x1.059b22p+0, 0x1.0003acp-5}, /* i=4 */
  {0x1.9ea3eep-39, 0x1.0706f2p+0, 0x1.400b2p-5}, /* i=5 */
  {0x1.2ebd9ep-41, 0x1.087496p+0, 0x1.800bf4p-5}, /* i=6 */
  {0x1.cbc35p-39, 0x1.09e476p+0, 0x1.c017d8p-5}, /* i=7 */
  {0x1.459378p-39, 0x1.0b5752p+0, 0x1.0027a6p-4}, /* i=8 */
  {-0x1.41f1acp-37, 0x1.0cc934p+0, 0x1.20017cp-4}, /* i=9 */
  {-0x1.b5253ep-38, 0x1.0e3ec4p+0, 0x1.400012p-4}, /* i=10 */
  {0x1.42d7c2p-37, 0x1.0fb6fap+0, 0x1.600c26p-4}, /* i=11 */
  {0x1.bc1044p-37, 0x1.11306ep+0, 0x1.8006d8p-4}, /* i=12 */
  {-0x1.7e9d2ep-37, 0x1.12acdep+0, 0x1.a015aep-4}, /* i=13 */
  {-0x1.9f1a4ap-37, 0x1.142a54p+0, 0x1.c00e22p-4}, /* i=14 */
  {0x1.859ap-37, 0x1.15a9cap+0, 0x1.e0051cp-4}, /* i=15 */
  {-0x1.e91026p-37, 0x1.172bbp+0, 0x1.0001d4p-3}, /* i=16 */
  {0x1.253a12p-41, 0x1.18b304p+0, 0x1.102434p-3}, /* i=17 */
  {0x1.6950dep-37, 0x1.1a35fp+0, 0x1.200204p-3}, /* i=18 */
  {0x1.82bea8p-37, 0x1.1bbe74p+0, 0x1.300462p-3}, /* i=19 */
  {-0x1.093bf6p-37, 0x1.1d48a8p+0, 0x1.400224p-3}, /* i=20 */
  {0x1.12a0b2p-39, 0x1.1ed4b2p+0, 0x1.4ffcc6p-3}, /* i=21 */
  {0x1.916faep-37, 0x1.2065d8p+0, 0x1.6015cp-3}, /* i=22 */
  {0x1.73043ap-41, 0x1.21f49ep+0, 0x1.700032p-3}, /* i=23 */
  {0x1.4a8beep-37, 0x1.238834p+0, 0x1.800596p-3}, /* i=24 */
  {0x1.002b66p-38, 0x1.251c66p+0, 0x1.8ffbp-3}, /* i=25 */
  {-0x1.2baf14p-38, 0x1.26b66cp+0, 0x1.a014e6p-3}, /* i=26 */
  {-0x1.74ad4ep-37, 0x1.284cb8p+0, 0x1.aff34cp-3}, /* i=27 */
  {0x1.fb9c6p-37, 0x1.29e90ep+0, 0x1.bff7e4p-3}, /* i=28 */
  {0x1.180232p-38, 0x1.2b8792p+0, 0x1.cffbep-3}, /* i=29 */
  {-0x1.911b7cp-38, 0x1.2d28b8p+0, 0x1.e00396p-3}, /* i=30 */
  {-0x1.397e36p-37, 0x1.2ecccap+0, 0x1.f011aap-3}, /* i=31 */
  {-0x1.8b7f58p-38, 0x1.306e8cp+0, 0x1.fff316p-3}, /* i=32 */
  {0x1.a9d55cp-37, 0x1.321a1ap+0, 0x1.080eacp-2}, /* i=33 */
  {0x1.b6c6cap-37, 0x1.33bfbp+0, 0x1.0ffbe4p-2}, /* i=34 */
  {0x1.a19ee6p-38, 0x1.35694ap+0, 0x1.17f174p-2}, /* i=35 */
  {-0x1.328e0ep-37, 0x1.3717b2p+0, 0x1.1ff2eap-2}, /* i=36 */
  {0x1.2d2afep-41, 0x1.38d3cep+0, 0x1.282a0cp-2}, /* i=37 */
  {0x1.834254p-38, 0x1.3a7dccp+0, 0x1.300074p-2}, /* i=38 */
  {-0x1.d0b586p-39, 0x1.3c3122p+0, 0x1.37f7eep-2}, /* i=39 */
  {-0x1.a1cf6cp-37, 0x1.3deae2p+0, 0x1.400246p-2}, /* i=40 */
  {-0x1.60cb5ep-38, 0x1.3fa344p+0, 0x1.47fb28p-2}, /* i=41 */
  {0x1.f230a6p-41, 0x1.415eecp+0, 0x1.4ff822p-2}, /* i=42 */
  {0x1.289c16p-39, 0x1.431e2p+0, 0x1.57fa54p-2}, /* i=43 */
  {-0x1.f7f00cp-38, 0x1.44dddp+0, 0x1.5ff3acp-2}, /* i=44 */
  {0x1.e92fd8p-38, 0x1.46978ep+0, 0x1.67c72ap-2}, /* i=45 */
  {-0x1.967b2ep-37, 0x1.486c2cp+0, 0x1.700902p-2}, /* i=46 */
  {-0x1.04972ap-38, 0x1.4a315ep+0, 0x1.77fa1cp-2}, /* i=47 */
  {-0x1.bd759p-42, 0x1.4bf912p+0, 0x1.7feb8p-2}, /* i=48 */
  {-0x1.be49cep-37, 0x1.4dcc4ep+0, 0x1.88050ep-2}, /* i=49 */
  {0x1.e7af16p-41, 0x1.4f9fp+0, 0x1.9010eep-2}, /* i=50 */
  {-0x1.bae80ep-38, 0x1.517086p+0, 0x1.980c84p-2}, /* i=51 */
  {-0x1.f47682p-41, 0x1.534048p+0, 0x1.9ff56ep-2}, /* i=52 */
  {0x1.729f9ap-37, 0x1.551c44p+0, 0x1.a80884p-2}, /* i=53 */
  {0x1.e5bdcap-37, 0x1.56f5f2p+0, 0x1.b0067p-2}, /* i=54 */
  {-0x1.ff745ep-45, 0x1.58d1bep+0, 0x1.b8026cp-2}, /* i=55 */
  {-0x1.165bap-41, 0x1.5aae82p+0, 0x1.bff78cp-2}, /* i=56 */
  {0x1.5a2d9cp-41, 0x1.5c97bcp+0, 0x1.c81692p-2}, /* i=57 */
  {-0x1.4010e2p-37, 0x1.5e7282p+0, 0x1.cfed4ep-2}, /* i=58 */
  {-0x1.62a01ap-41, 0x1.606114p+0, 0x1.d80c74p-2}, /* i=59 */
  {-0x1.5accb8p-40, 0x1.623898p+0, 0x1.dfc018p-2}, /* i=60 */
  {0x1.652daep-37, 0x1.6434d8p+0, 0x1.e801e4p-2}, /* i=61 */
  {-0x1.488566p-37, 0x1.66286ep+0, 0x1.f01434p-2}, /* i=62 */
  {-0x1.49b59ap-37, 0x1.681064p+0, 0x1.f7eb98p-2}, /* i=63 */
  {0x1.9b732p-40, 0x1.6a0ce4p+0, 0x1.00061ap-1}, /* i=64 */
  {0x1.15ff94p-38, 0x1.6c020ap+0, 0x1.0401ccp-1}, /* i=65 */
  {-0x1.685b4ep-40, 0x1.6e0d2ap+0, 0x1.08246p-1}, /* i=66 */
  {-0x1.e7350cp-37, 0x1.6ff12ap+0, 0x1.0bf288p-1}, /* i=67 */
  {-0x1.587fa4p-37, 0x1.71f174p+0, 0x1.0ff43p-1}, /* i=68 */
  {0x1.8702c8p-37, 0x1.73f7b2p+0, 0x1.13fc22p-1}, /* i=69 */
  {0x1.a1e00ap-37, 0x1.75f94p+0, 0x1.17f538p-1}, /* i=70 */
  {-0x1.97d2eep-37, 0x1.780312p+0, 0x1.1bf91ap-1}, /* i=71 */
  {0x1.662c7p-38, 0x1.7a091cp+0, 0x1.1ff00ap-1}, /* i=72 */
  {-0x1.42a2ap-37, 0x1.7c1fc4p+0, 0x1.2401dap-1}, /* i=73 */
  {-0x1.3b53bep-37, 0x1.7e3442p+0, 0x1.2809c6p-1}, /* i=74 */
  {0x1.2f10b2p-41, 0x1.8041d4p+0, 0x1.2bfecap-1}, /* i=75 */
  {0x1.0f000cp-40, 0x1.825544p+0, 0x1.2ff9ap-1}, /* i=76 */
  {0x1.7b1514p-37, 0x1.847478p+0, 0x1.34056p-1}, /* i=77 */
  {-0x1.d8e354p-37, 0x1.869966p+0, 0x1.38165p-1}, /* i=78 */
  {-0x1.6ac562p-39, 0x1.88b69p+0, 0x1.3c12f2p-1}, /* i=79 */
  {-0x1.50c57cp-37, 0x1.8acb2cp+0, 0x1.3ffa18p-1}, /* i=80 */
  {-0x1.0d774ap-38, 0x1.8d0e66p+0, 0x1.4432bcp-1}, /* i=81 */
  {-0x1.23a9b2p-40, 0x1.8f27a6p+0, 0x1.481792p-1}, /* i=82 */
  {0x1.a3107cp-37, 0x1.9147f6p+0, 0x1.4c042ep-1}, /* i=83 */
  {-0x1.e0e77p-38, 0x1.9376b6p+0, 0x1.5005eap-1}, /* i=84 */
  {-0x1.ae1976p-41, 0x1.95bf76p+0, 0x1.543174p-1}, /* i=85 */
  {-0x1.52037p-39, 0x1.97f056p+0, 0x1.582bc6p-1}, /* i=86 */
  {-0x1.1898d2p-39, 0x1.9a25aep+0, 0x1.5c28bp-1}, /* i=87 */
  {-0x1.97bd7ep-37, 0x1.9c4b6p+0, 0x1.600416p-1}, /* i=88 */
  {0x1.3f5408p-37, 0x1.9e7cc8p+0, 0x1.63ef3ap-1}, /* i=89 */
  {-0x1.3324d4p-44, 0x1.a0c342p+0, 0x1.67fa6cp-1}, /* i=90 */
  {0x1.7a2278p-37, 0x1.a310eep+0, 0x1.6c0caap-1}, /* i=91 */
  {0x1.275536p-38, 0x1.a53e4cp+0, 0x1.6fe08ep-1}, /* i=92 */
  {-0x1.450ea4p-37, 0x1.a789d4p+0, 0x1.73e402p-1}, /* i=93 */
  {0x1.ab6e92p-37, 0x1.a9e17ep+0, 0x1.77f6f4p-1}, /* i=94 */
  {-0x1.7dcd4ap-39, 0x1.ac2c2ap+0, 0x1.7bedc4p-1}, /* i=95 */
  {0x1.018d8p-37, 0x1.aea42p+0, 0x1.802cdcp-1}, /* i=96 */
  {0x1.631814p-37, 0x1.b0e2e8p+0, 0x1.840432p-1}, /* i=97 */
  {0x1.9f537ep-38, 0x1.b34364p+0, 0x1.880fa6p-1}, /* i=98 */
  {0x1.82e704p-37, 0x1.b588dcp+0, 0x1.8be7dcp-1}, /* i=99 */
  {0x1.0502e6p-38, 0x1.b80b78p+0, 0x1.9021a2p-1}, /* i=100 */
  {-0x1.0866a4p-37, 0x1.ba5dfep+0, 0x1.9404fap-1}, /* i=101 */
  {0x1.72c3eap-37, 0x1.bca1aap+0, 0x1.97ca7p-1}, /* i=102 */
  {0x1.c1323p-39, 0x1.bf2c16p+0, 0x1.9bffe6p-1}, /* i=103 */
  {-0x1.765ca2p-37, 0x1.c19c32p+0, 0x1.a00408p-1}, /* i=104 */
  {-0x1.7c2c98p-39, 0x1.c40ab6p+0, 0x1.a4p-1}, /* i=105 */
  {-0x1.081a64p-37, 0x1.c68324p+0, 0x1.a8069cp-1}, /* i=106 */
  {-0x1.adc558p-46, 0x1.c90bd6p+0, 0x1.ac21ecp-1}, /* i=107 */
  {-0x1.2a3aaap-39, 0x1.cb707cp+0, 0x1.affd7ap-1}, /* i=108 */
  {-0x1.5b1f2ap-39, 0x1.cdf35ap+0, 0x1.b4043ap-1}, /* i=109 */
  {0x1.13a51cp-37, 0x1.d06b0ep+0, 0x1.b7f3a2p-1}, /* i=110 */
  {0x1.5e7dc6p-37, 0x1.d2fec8p+0, 0x1.bc0a08p-1}, /* i=111 */
  {0x1.dfa69ep-37, 0x1.d54e46p+0, 0x1.bfaf4ep-1}, /* i=112 */
  {-0x1.93f40ep-37, 0x1.d81902p+0, 0x1.c410ecp-1}, /* i=113 */
  {0x1.933c7ep-39, 0x1.daa2b4p+0, 0x1.c806bcp-1}, /* i=114 */
  {-0x1.ef01dp-37, 0x1.dd17f2p+0, 0x1.cbd77ap-1}, /* i=115 */
  {-0x1.995ddap-39, 0x1.dfb6bap+0, 0x1.cfe32cp-1}, /* i=116 */
  {0x1.499cf4p-37, 0x1.e28332p+0, 0x1.d42f2ep-1}, /* i=117 */
  {-0x1.86995ep-38, 0x1.e4ff7cp+0, 0x1.d7facp-1}, /* i=118 */
  {-0x1.89aee4p-37, 0x1.e7aadcp+0, 0x1.dc08bp-1}, /* i=119 */
  {0x1.35b31ap-39, 0x1.ea45ccp+0, 0x1.dff832p-1}, /* i=120 */
  {-0x1.de0cdp-37, 0x1.ecf14ep+0, 0x1.e3fb32p-1}, /* i=121 */
  {0x1.c269cap-41, 0x1.efaa0ep+0, 0x1.e80c62p-1}, /* i=122 */
  {-0x1.a4ddbcp-40, 0x1.f25e86p+0, 0x1.ec1186p-1}, /* i=123 */
  {-0x1.3ba124p-37, 0x1.f4f8fcp+0, 0x1.efeacp-1}, /* i=124 */
  {0x1.f17954p-37, 0x1.f7c242p+0, 0x1.f40386p-1}, /* i=125 */
  {-0x1.8762bap-37, 0x1.fa7b24p+0, 0x1.f7fe9cp-1}, /* i=126 */
  {-0x1.99b514p-37, 0x1.fd2438p+0, 0x1.fbdd4ep-1}, /* i=127 */
};
#endif

static float __attribute__((noinline)) as_exp_accurate(float x){
  static const float ch[][2] = {
    {0x1p+0f, -0x1.40fa0cp-43f}, {0x1p-1f, 0x1.7615c6p-43f},
    {0x1.55556p-3f, -0x1.4ab53p-29f}, {0x1.55554ep-5f, 0x1.caa08cp-31f}};
  const float s = 0x1.715476p+7f;
  float t = __builtin_roundevenf(__builtin_fmaf(x,s,x*0x1.4ae0cp-19));
  i32 jt = t, i0 = jt&0x7f, ie = jt>>7;
  float th = t0[i0][1], tl = t0[i0][0];
  const float l2h = -0x1.62e8p-8f, l2l = 0x1.e8083p-23f, l2ll = -0x1.cf79acp-47f;
  float dxh = x + l2h*t, dxl = l2l*t, dxll = l2ll*t + __builtin_fmaf(l2l,t,-dxl);
  dxh = fasttwosum(dxh, dxl, &dxl); dxl += dxll;
  float fl, fh = opolyff(dxh,dxl, 4,ch, &fl);
  fh = mulff(dxh,dxl, fh,fl, &fl);
  fh = mulff(fh,fl, th,tl, &fl);
  fh = fastsum(th,tl, fh,fl, &fl);

  b32u32_u ix = {.f = x};
  if(__builtin_expect(ix.u>=0xc2aeac50u, 0)){
    ix.u = (1-ie)<<23;
    float e; fh = fasttwosum(ix.f, fh, &e);
    fl += e;
    fh = as_todenormal(fh + fl);
  } else {
    fh = fasttwosum(fh,fl, &fl);
    float e; fasttwosum(fh,2*fl, &e);
    int tiny = __builtin_fabsf(fl)<fh*0x1p-23;
    fh = as_ldexp(fh, ie);
    if(__builtin_expect(tiny || e==0, 0)) fh = as_exp_database(x, fh);
  }
  return fh;
}

float cr_expf(float x){
  b32u32_u ix = {.f = x};
  unsigned aix = ix.u & (~0u>>1);
  // exp(x) rounds to 1 to nearest for |x| <= 0x1p-25
  if(__builtin_expect(aix <= 0x33000000u, 0)) // |x| <= 0x1p-25
    return 1.0f + x;
  if (__builtin_expect(aix>0x42b17217u, 0)){
    // |x| > 0x1.62e42ep+6 or x=nan
    if(aix >= 0xffu<<23) { // x is inf or nan
      if(aix > 0xffu<<23) return x + x; // x = nan
      return (ix.u>>31)?0.0f:__builtin_inff(); // x = +-inf
    }
    if(ix.u>0xc2cff1b4u){ // x < -0x1.9fe368p+6 so exp(x)<2^-150
      float r = 0x1p-49f*0x1p-102f;
#ifdef CORE_MATH_SUPPORT_ERRNO
      errno = ERANGE;
#endif
      return r;
    }
    if(!(ix.u>>31) && ix.u>0x42b17217u){ // x > 0x1.62e42ep+6 so exp(x)>2^128
      float r = 0x1p127f * 0x1p127f;
#ifdef CORE_MATH_SUPPORT_ERRNO
      errno = ERANGE; // overflow
#endif
      return r;
    }
  }

  const float s = 0x1.715476p+7f;
  float t = __builtin_roundevenf(x*s);
  int jt = t, i0 = jt&0x7f, ie = jt>>7;
  float th = t0[i0][1], tl = t0[i0][0];
  const float l2h = -0x1.62e8p-8f, l2l = 0x1.e8083p-23f, l2ll = -0x1.cf79acp-47f;
  float dx = x + l2h*t, dxl = l2l*t, dxll = l2ll*t + __builtin_fmaf(l2l,t,-dxl);
  dx = fasttwosum(dx, dxl, &dxl);
  dxl += dxll;
  static const float ch[] = {0x1p-1, 0x1.555652p-3, 0x1.558d7cp-5};
  float p =  (dx*dx)*(ch[0] + dx*(ch[1] + dx*ch[2]));
  float fh = th, tx = th*dx, fl = __builtin_fmaf(th,dx,-tx) + tl + tl*dx + th*dxl + th*p;
  float e; fh = fasttwosum(fh,tx, &e);
  fl += e;
  float eps = 3.9e-12f;
  if(__builtin_expect(ix.u>=0xc2aeac50u, 0)){
    // subnormal case: x <= -0x1.5d58ap+6
#ifdef CORE_MATH_SUPPORT_ERRNO
    errno = ERANGE; // underflow
#endif
    ix.u = (1-ie)<<23;
    fh = fasttwosum(ix.f, fh, &e);
    fl += e;
    float ub = fh + (fl + eps), lb = fh + (fl - eps);
    if (__builtin_expect(ub != lb, 0)) return as_exp_accurate(x);
    fh = as_todenormal(lb);
  } else {
    float ub = fh + (fl + eps), lb = fh + (fl - eps);
    if(__builtin_expect( ub != lb, 0)){
      return as_exp_accurate(x);
    }
    fh = as_ldexp(lb, ie);
  }
  return fh;
}
