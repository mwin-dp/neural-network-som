// math.c
// Basic numeric kernels: dot, axpy, scale, gemv.
// Scalar fallbacks and AVX-accelerated variants when available.
//
// Compile with:    clang -O3 -mavx -mfma -o prog ... math.c
// Or without AVX for scalar-only builds.

#include "math.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
  #define MATH_HAVE_AVX 1
#else
  #define MATH_HAVE_AVX 0
#endif

/* Function pointer typedefs so math_init can select implementations */
typedef float (*dot_fn)(size_t, const float*, const float*);
typedef void  (*axpy_fn)(size_t, float, const float*, float*);
typedef void  (*scale_fn)(size_t, float, float*);
typedef void  (*copy_fn)(size_t, const float*, float*);
typedef void  (*add_fn)(size_t, const float*, const float*, float*);
typedef void  (*gemv_fn)(size_t, size_t, const float*, const float*, float*);
typedef void  (*zero_fn)(size_t, float*);

/* Forward declarations (scalar impl) */
static float dot_scalar(size_t n, const float *a, const float *b);
static void  axpy_scalar(size_t n, float alpha, const float *x, float *y);
static void  scale_scalar(size_t n, float alpha, float *x);
static void  copy_scalar(size_t n, const float *src, float *dst);
static void  add_scalar(size_t n, const float *a, const float *b, float *out);
static void  gemv_scalar(size_t rows, size_t cols, const float *A, const float *x, float *y);
static void  zero_scalar(size_t n, float *x);

#if MATH_HAVE_AVX
/* AVX implementations (require -mavx and preferably -mfma) */
static float dot_avx(size_t n, const float *a, const float *b);
static void  axpy_avx(size_t n, float alpha, const float *x, float *y);
static void  scale_avx(size_t n, float alpha, float *x);
static void  copy_avx(size_t n, const float *src, float *dst);
static void  add_avx(size_t n, const float *a, const float *b, float *out);
static void  gemv_avx(size_t rows, size_t cols, const float *A, const float *x, float *y);
static void  zero_avx(size_t n, float *x);
#endif

/* Active pointers (default to scalar) */
static dot_fn  p_dot  = dot_scalar;
static axpy_fn p_axpy = axpy_scalar;
static scale_fn p_scale = scale_scalar;
static copy_fn p_copy = copy_scalar;
static add_fn  p_add = add_scalar;
static gemv_fn p_gemv = gemv_scalar;
static zero_fn p_zero = zero_scalar;

/* math_init: switch to AVX implementations if available at compile-time.
   (For simplicity we choose compile-time availability rather than runtime CPUID) */
void math_init(void)
{
#if MATH_HAVE_AVX
    p_dot  = dot_avx;
    p_axpy = axpy_avx;
    p_scale = scale_avx;
    p_copy = copy_avx;
    p_add  = add_avx;
    p_gemv = gemv_avx;
    p_zero = zero_avx;
#else
    /* scalar functions already assigned */
    (void)0;
#endif
}

/* Public thin wrappers */
float math_dot(size_t n, const float *a, const float *b) { return p_dot(n,a,b); }
void  math_axpy(size_t n, float alpha, const float *x, float *y) { p_axpy(n,alpha,x,y); }
void  math_scale(size_t n, float alpha, float *x) { p_scale(n,alpha,x); }
void  math_copy(size_t n, const float *src, float *dst) { p_copy(n,src,dst); }
void  math_add(size_t n, const float *a, const float *b, float *out) { p_add(n,a,b,out); }
void  math_gemv(size_t rows, size_t cols, const float *A, const float *x, float *y) { p_gemv(rows,cols,A,x,y); }
void  math_zero(size_t n, float *x) { p_zero(n,x); }

/* ---------------------------
   Scalar implementations
   --------------------------- */

static float dot_scalar(size_t n, const float *a, const float *b)
{
    double acc = 0.0; /* use double accumulator for better precision */
    for(size_t i=0;i<n;++i) acc += (double)a[i] * (double)b[i];
    return (float)acc;
}

static void axpy_scalar(size_t n, float alpha, const float *x, float *y)
{
    for(size_t i=0;i<n;++i) y[i] += alpha * x[i];
}

static void scale_scalar(size_t n, float alpha, float *x)
{
    for(size_t i=0;i<n;++i) x[i] *= alpha;
}

static void copy_scalar(size_t n, const float *src, float *dst)
{
    memcpy(dst, src, n * sizeof(float));
}

static void add_scalar(size_t n, const float *a, const float *b, float *out)
{
    for(size_t i=0;i<n;++i) out[i] = a[i] + b[i];
}

static void zero_scalar(size_t n, float *x)
{
    memset(x, 0, n * sizeof(float));
}

static void gemv_scalar(size_t rows, size_t cols, const float *A, const float *x, float *y)
{
    for(size_t r=0;r<rows;++r){
        const float *row = A + r * cols;
        double acc = 0.0;
        for(size_t c=0;c<cols;++c) acc += (double)row[c] * (double)x[c];
        y[r] = (float)acc;
    }
}

/* ---------------------------
   AVX implementations
   --------------------------- */
#if MATH_HAVE_AVX

/* Helper: horizontal add of __m256 -> float[8] then sum */
static inline float hadd256_ps(__m256 v)
{
    float tmp[8];
    _mm256_storeu_ps(tmp, v);
    float s = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    return s;
}

static float dot_avx(size_t n, const float *a, const float *b)
{
    size_t i = 0;
    __m256 vsum = _mm256_setzero_ps();

    for(; i + 7 < n; i += 8){
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        /* Use FMA if available (compiled with -mfma) */
    #if defined(__FMA__)
        vsum = _mm256_fmadd_ps(va, vb, vsum);
    #else
        vsum = _mm256_add_ps(vsum, _mm256_mul_ps(va, vb));
    #endif
    }

    float acc = hadd256_ps(vsum);
    for(; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

static void axpy_avx(size_t n, float alpha, const float *x, float *y)
{
    size_t i = 0;
    __m256 valpha = _mm256_set1_ps(alpha);
    for(; i + 7 < n; i += 8){
        __m256 vx = _mm256_loadu_ps(&x[i]);
        __m256 vy = _mm256_loadu_ps(&y[i]);
    #if defined(__FMA__)
        __m256 res = _mm256_fmadd_ps(valpha, vx, vy); /* res = alpha*vx + vy */
    #else
        __m256 res = _mm256_add_ps(vy, _mm256_mul_ps(valpha, vx));
    #endif
        _mm256_storeu_ps(&y[i], res);
    }
    for(; i < n; ++i) y[i] += alpha * x[i];
}

static void scale_avx(size_t n, float alpha, float *x)
{
    size_t i = 0;
    __m256 valpha = _mm256_set1_ps(alpha);
    for(; i + 7 < n; i += 8){
        __m256 vx = _mm256_loadu_ps(&x[i]);
        __m256 res = _mm256_mul_ps(vx, valpha);
        _mm256_storeu_ps(&x[i], res);
    }
    for(; i < n; ++i) x[i] *= alpha;
}

static void copy_avx(size_t n, const float *src, float *dst)
{
    size_t i = 0;
    for(; i + 7 < n; i += 8){
        __m256 v = _mm256_loadu_ps(&src[i]);
        _mm256_storeu_ps(&dst[i], v);
    }
    for(; i < n; ++i) dst[i] = src[i];
}

static void add_avx(size_t n, const float *a, const float *b, float *out)
{
    size_t i = 0;
    for(; i + 7 < n; i += 8){
        __m256 va = _mm256_loadu_ps(&a[i]);
        __m256 vb = _mm256_loadu_ps(&b[i]);
        __m256 vr = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(&out[i], vr);
    }
    for(; i < n; ++i) out[i] = a[i] + b[i];
}

static void zero_avx(size_t n, float *x)
{
    size_t i = 0;
    __m256 v0 = _mm256_setzero_ps();
    for(; i + 7 < n; i += 8) _mm256_storeu_ps(&x[i], v0);
    for(; i < n; ++i) x[i] = 0.0f;
}

static void gemv_avx(size_t rows, size_t cols, const float *A, const float *x, float *y)
{
    /* row-major: y[r] = dot(A[r*cols ..], x) */
    for(size_t r=0;r<rows;++r){
        const float *row = A + r * cols;
        y[r] = dot_avx(cols, row, x);
    }
}

#endif /* MATH_HAVE_AVX */

