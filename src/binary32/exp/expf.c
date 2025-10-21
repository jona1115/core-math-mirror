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
  __m128i sb = _mm_set_epi32 (0, 0, 0, i<<23);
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
  ix.u &= ~0u>>12;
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
   This table uses "Gal's accurate table" technique. */
static const float t1[][3] = {
  {0x0p+0, 0x1p+0, 0x0p+0}, /* i=0 */
  {-0x1.e6ed54p-38, 0x1.0032b8p+0, 0x1.00007ap-7}, /* i=1 */
  {0x1.6f66a6p-38, 0x1.006574p+0, 0x1.ffe276p-7}, /* i=2 */
  {0x1.6b5dd8p-37, 0x1.00984ap+0, 0x1.800a68p-6}, /* i=3 */
  {0x1.dc7b46p-37, 0x1.00cbp+0, 0x1.ffb9acp-6}, /* i=4 */
  {0x1.1be56cp-39, 0x1.00fdfap+0, 0x1.3ffd6p-5}, /* i=5 */
  {-0x1.f57e68p-37, 0x1.01306cp+0, 0x1.7f665p-5}, /* i=6 */
  {-0x1.424ca8p-44, 0x1.0163ep+0, 0x1.c006cp-5}, /* i=7 */
  {-0x1.6101e6p-38, 0x1.0196dep+0, 0x1.00031ep-4}, /* i=8 */
  {0x1.84f468p-37, 0x1.01c9aap+0, 0x1.1fdd3p-4}, /* i=9 */
  {-0x1.278002p-37, 0x1.01fcacp+0, 0x1.3fd2cep-4}, /* i=10 */
  {0x1.eddb2ap-37, 0x1.02301p+0, 0x1.5fff7p-4}, /* i=11 */
  {-0x1.be4864p-41, 0x1.026324p+0, 0x1.7ff3a4p-4}, /* i=12 */
  {0x1.827e24p-45, 0x1.029666p+0, 0x1.9ffe46p-4}, /* i=13 */
  {0x1.4f727cp-37, 0x1.02c97ap+0, 0x1.bfe5d6p-4}, /* i=14 */
  {0x1.144e86p-40, 0x1.02fcecp+0, 0x1.e001cp-4}, /* i=15 */
  {-0x1.d8894ap-37, 0x1.03308p+0, 0x1.00163ep-3}, /* i=16 */
  {-0x1.c12592p-42, 0x1.036326p+0, 0x1.0fde48p-3}, /* i=17 */
  {0x1.8aa3a8p-38, 0x1.03971cp+0, 0x1.200bdp-3}, /* i=18 */
  {0x1.880fe6p-37, 0x1.03ca5cp+0, 0x1.2ffd82p-3}, /* i=19 */
  {-0x1.0dbef6p-39, 0x1.03fdc2p+0, 0x1.3ff7dep-3}, /* i=20 */
  {0x1.02915ap-38, 0x1.04310cp+0, 0x1.4fe66p-3}, /* i=21 */
  {0x1.7762a6p-37, 0x1.0464cap+0, 0x1.5ff5bcp-3}, /* i=22 */
  {-0x1.43803cp-37, 0x1.049874p+0, 0x1.6ffbb4p-3}, /* i=23 */
  {0x1.6ec15ep-40, 0x1.04cc2ep+0, 0x1.800374p-3}, /* i=24 */
  {0x1.e52766p-37, 0x1.04ffd6p+0, 0x1.900274p-3}, /* i=25 */
  {0x1.643aap-38, 0x1.05338ap+0, 0x1.a002p-3}, /* i=26 */
  {0x1.dc94d8p-37, 0x1.056762p+0, 0x1.b00982p-3}, /* i=27 */
  {0x1.3b6396p-37, 0x1.059acep+0, 0x1.bfec7cp-3}, /* i=28 */
  {-0x1.c41beap-37, 0x1.05d026p+0, 0x1.d0642ap-3}, /* i=29 */
  {-0x1.b411e6p-37, 0x1.060366p+0, 0x1.e03338p-3}, /* i=30 */
  {0x1.8fcaf4p-38, 0x1.0636bcp+0, 0x1.f005f6p-3}, /* i=31 */
  {-0x1.843474p-37, 0x1.066a9p+0, 0x1.fffc66p-3}, /* i=32 */
  {-0x1.5b0a62p-37, 0x1.069e9ap+0, 0x1.080026p-2}, /* i=33 */
  {-0x1.32142p-39, 0x1.06d2f2p+0, 0x1.100c8p-2}, /* i=34 */
  {0x1.9ea3eep-39, 0x1.0706f2p+0, 0x1.1809bcp-2}, /* i=35 */
  {-0x1.7393e2p-38, 0x1.073a1ap+0, 0x1.1fe43ep-2}, /* i=36 */
  {0x1.b50a16p-38, 0x1.076f4p+0, 0x1.280b6ep-2}, /* i=37 */
  {0x1.689cdap-39, 0x1.07a32ap+0, 0x1.30008ep-2}, /* i=38 */
  {0x1.ff57a2p-37, 0x1.07d6fp+0, 0x1.37ee9ap-2}, /* i=39 */
  {-0x1.623332p-37, 0x1.080baap+0, 0x1.40006cp-2}, /* i=40 */
  {-0x1.5477eep-37, 0x1.08401cp+0, 0x1.4805ap-2}, /* i=41 */
  {0x1.8d0544p-37, 0x1.0874aep+0, 0x1.500e2p-2}, /* i=42 */
  {0x1.1b4348p-37, 0x1.08a87p+0, 0x1.57f548p-2}, /* i=43 */
  {-0x1.2c1704p-40, 0x1.08de4ep+0, 0x1.602d4p-2}, /* i=44 */
  {0x1.8e2b02p-38, 0x1.09119ep+0, 0x1.67ffe2p-2}, /* i=45 */
  {0x1.6a50dep-37, 0x1.094676p+0, 0x1.700cb2p-2}, /* i=46 */
  {-0x1.2f760cp-37, 0x1.097a9cp+0, 0x1.77fcd2p-2}, /* i=47 */
  {-0x1.437036p-37, 0x1.09b02p+0, 0x1.80209ap-2}, /* i=48 */
  {-0x1.192d1ep-37, 0x1.09e45ap+0, 0x1.88109cp-2}, /* i=49 */
  {0x1.733186p-39, 0x1.0a1844p+0, 0x1.8ff2eap-2}, /* i=50 */
  {0x1.61a054p-37, 0x1.0a4d2p+0, 0x1.97f864p-2}, /* i=51 */
  {0x1.8b14fcp-37, 0x1.0a825ap+0, 0x1.a00a86p-2}, /* i=52 */
  {-0x1.7fd8e4p-38, 0x1.0ab6e2p+0, 0x1.a80016p-2}, /* i=53 */
  {0x1.1d7edp-39, 0x1.0aeb9cp+0, 0x1.affba6p-2}, /* i=54 */
  {-0x1.fc5d6ap-38, 0x1.0b20cep+0, 0x1.b807c8p-2}, /* i=55 */
  {0x1.4f6afap-38, 0x1.0b5588p+0, 0x1.c0002ep-2}, /* i=56 */
  {0x1.2030acp-39, 0x1.0b8a5ep+0, 0x1.c7fb3cp-2}, /* i=57 */
  {-0x1.8b6edp-39, 0x1.0bbf9p+0, 0x1.d00298p-2}, /* i=58 */
  {-0x1.696338p-43, 0x1.0bf55p+0, 0x1.d81dc4p-2}, /* i=59 */
  {0x1.c9d70ap-37, 0x1.0c2a62p+0, 0x1.e01d1ap-2}, /* i=60 */
  {-0x1.cadff6p-37, 0x1.0c5e4ap+0, 0x1.e7eep-2}, /* i=61 */
  {-0x1.eef99ep-41, 0x1.0c93e8p+0, 0x1.efff44p-2}, /* i=62 */
  {-0x1.232d6ep-38, 0x1.0cc89ap+0, 0x1.f7eb74p-2}, /* i=63 */
  {0x1.109f8ap-37, 0x1.0d000ep+0, 0x1.00200ep-1}, /* i=64 */
  {-0x1.4a402ep-39, 0x1.0d33d6p+0, 0x1.0403p-1}, /* i=65 */
  {0x1.6e5ef6p-37, 0x1.0d686ap+0, 0x1.07f47ep-1}, /* i=66 */
  {-0x1.043194p-38, 0x1.0d9e82p+0, 0x1.0c0248p-1}, /* i=67 */
  {0x1.5216bcp-37, 0x1.0dd42cp+0, 0x1.100706p-1}, /* i=68 */
  {0x1.6f3e64p-37, 0x1.0e09ccp+0, 0x1.140a38p-1}, /* i=69 */
  {-0x1.7f16d4p-43, 0x1.0e3f02p+0, 0x1.1804b2p-1}, /* i=70 */
  {-0x1.e0af0ap-39, 0x1.0e74f6p+0, 0x1.1c0c94p-1}, /* i=71 */
  {-0x1.eaa8e4p-40, 0x1.0eabe4p+0, 0x1.20265p-1}, /* i=72 */
  {0x1.a0b79p-37, 0x1.0edf3cp+0, 0x1.23fac4p-1}, /* i=73 */
  {-0x1.88668p-38, 0x1.0f1532p+0, 0x1.28006ap-1}, /* i=74 */
  {0x1.b2862ep-38, 0x1.0f491cp+0, 0x1.2bde4p-1}, /* i=75 */
  {-0x1.c7cdb4p-37, 0x1.0f8044p+0, 0x1.2ff918p-1}, /* i=76 */
  {0x1.84fd9cp-37, 0x1.0fb606p+0, 0x1.33f87ep-1}, /* i=77 */
  {0x1.0b336ap-38, 0x1.0fec68p+0, 0x1.3802fcp-1}, /* i=78 */
  {-0x1.e0fb7cp-37, 0x1.101d7p+0, 0x1.3ba6fcp-1}, /* i=79 */
  {0x1.78d2e6p-37, 0x1.105786p+0, 0x1.3ff64p-1}, /* i=80 */
  {0x1.e6b738p-38, 0x1.108dbep+0, 0x1.43fb3cp-1}, /* i=81 */
  {0x1.c39dc2p-37, 0x1.10c3e8p+0, 0x1.47fe62p-1}, /* i=82 */
  {0x1.9f4036p-39, 0x1.10f946p+0, 0x1.4bf1a4p-1}, /* i=83 */
  {-0x1.afc19ep-37, 0x1.113156p+0, 0x1.501724p-1}, /* i=84 */
  {-0x1.86a7a8p-37, 0x1.11660ap+0, 0x1.53fc42p-1}, /* i=85 */
  {0x1.fbb8cap-38, 0x1.119d08p+0, 0x1.580be2p-1}, /* i=86 */
  {-0x1.5b9a34p-37, 0x1.11d22p+0, 0x1.5bf6d8p-1}, /* i=87 */
  {0x1.f7d272p-39, 0x1.1207ecp+0, 0x1.5fee5p-1}, /* i=88 */
  {-0x1.b9868ep-38, 0x1.123d86p+0, 0x1.63e152p-1}, /* i=89 */
  {0x1.040186p-37, 0x1.127516p+0, 0x1.67f88p-1}, /* i=90 */
  {0x1.120536p-37, 0x1.12abfp+0, 0x1.6c0178p-1}, /* i=91 */
  {0x1.02db38p-37, 0x1.12e24p+0, 0x1.6fff7ep-1}, /* i=92 */
  {0x1.55310ep-42, 0x1.1317f4p+0, 0x1.73f146p-1}, /* i=93 */
  {-0x1.9bc8b8p-41, 0x1.1350fep+0, 0x1.7820fp-1}, /* i=94 */
  {-0x1.bfdf6cp-37, 0x1.138676p+0, 0x1.7c0cbcp-1}, /* i=95 */
  {-0x1.9cfb5p-38, 0x1.13bc54p+0, 0x1.7fff3ep-1}, /* i=96 */
  {-0x1.d86c0cp-38, 0x1.13f30ap+0, 0x1.8400cap-1}, /* i=97 */
  {0x1.d30bccp-39, 0x1.14288cp+0, 0x1.87eb04p-1}, /* i=98 */
  {-0x1.1ae606p-38, 0x1.1460d8p+0, 0x1.8c08aap-1}, /* i=99 */
  {0x1.aa8ce8p-37, 0x1.14950cp+0, 0x1.8fd8f2p-1}, /* i=100 */
  {0x1.c63694p-37, 0x1.14cde4p+0, 0x1.93ff32p-1}, /* i=101 */
  {0x1.1076bp-38, 0x1.15051ap+0, 0x1.98061ep-1}, /* i=102 */
  {0x1.2a0438p-39, 0x1.153ad2p+0, 0x1.9bf068p-1}, /* i=103 */
  {-0x1.f6ee3ap-37, 0x1.157242p+0, 0x1.9ff9f8p-1}, /* i=104 */
  {-0x1.811ec8p-38, 0x1.15a922p+0, 0x1.a3f84p-1}, /* i=105 */
  {0x1.99893cp-43, 0x1.15defep+0, 0x1.a7e2d8p-1}, /* i=106 */
  {0x1.697cbap-37, 0x1.1617d4p+0, 0x1.ac0406p-1}, /* i=107 */
  {-0x1.9f9bb2p-37, 0x1.164ec6p+0, 0x1.b0013cp-1}, /* i=108 */
  {-0x1.e40942p-37, 0x1.16864cp+0, 0x1.b40864p-1}, /* i=109 */
  {0x1.c6218p-38, 0x1.16bc4cp+0, 0x1.b7f27cp-1}, /* i=110 */
  {-0x1.725156p-38, 0x1.16f2f4p+0, 0x1.bbe7fcp-1}, /* i=111 */
  {-0x1.fdcd9p-37, 0x1.172d2ap+0, 0x1.c01e8cp-1}, /* i=112 */
  {-0x1.80992ep-37, 0x1.176428p+0, 0x1.c418aap-1}, /* i=113 */
  {0x1.78f2b8p-40, 0x1.1799eap+0, 0x1.c7fb2cp-1}, /* i=114 */
  {-0x1.c8edb8p-38, 0x1.17d11ep+0, 0x1.cbf7a4p-1}, /* i=115 */
  {-0x1.48bd02p-37, 0x1.180a78p+0, 0x1.d01afep-1}, /* i=116 */
  {0x1.d19dc6p-37, 0x1.184032p+0, 0x1.d3fa9ep-1}, /* i=117 */
  {0x1.007128p-38, 0x1.1875ccp+0, 0x1.d7d732p-1}, /* i=118 */
  {0x1.26a542p-37, 0x1.18b0a6p+0, 0x1.dc13cp-1}, /* i=119 */
  {-0x1.46e79ep-38, 0x1.18e6d8p+0, 0x1.dff9b6p-1}, /* i=120 */
  {0x1.88f394p-37, 0x1.191e28p+0, 0x1.e3f378p-1}, /* i=121 */
  {0x1.481804p-37, 0x1.1956bp+0, 0x1.e802d8p-1}, /* i=122 */
  {0x1.fc71bp-37, 0x1.198f7cp+0, 0x1.ec1648p-1}, /* i=123 */
  {0x1.91afdap-37, 0x1.19c4f6p+0, 0x1.efebf8p-1}, /* i=124 */
  {0x1.83d672p-37, 0x1.19ff1p+0, 0x1.f415bcp-1}, /* i=125 */
  {0x1.050d8cp-37, 0x1.1a355ep+0, 0x1.f7f914p-1}, /* i=126 */
  {-0x1.6e776ep-37, 0x1.1a6c6p+0, 0x1.fbe88cp-1}, /* i=127 */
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
