#ifndef MATHC_H
#define MATHC_H

#include <stddef.h>
#include <stdint.h>

/*
 * math.h
 * Lightweight math primitives for NN (dot, axpy, scale, gemv).
 *
 * Usage:
 *   math_init();                // set up best implementation
 *   float r = math_dot(n, a, b);
 *   math_axpy(n, alpha, x, y);  // y += alpha * x
 *   math_scale(n, alpha, x);    // x *= alpha
 *   math_copy(n, src, dst);
 *   math_gemv(rows, cols, A, x, y); // y = A * x where A is row-major (rows x cols)
 *
 * Build note: to compile AVX paths enable -mavx -mfma (or -march=core-avx2).
 */

#ifdef __cplusplus
extern "C" {
#endif

/* Initialization: picks best implementation available */
/* Must be called once at program start (calls are safe if omitted; scalar fallback used). */
void math_init(void);

/* Basic routines */
float math_dot(size_t n, const float *a, const float *b);       /* dot product */
void  math_axpy(size_t n, float alpha, const float *x, float *y); /* y += alpha * x */
void  math_scale(size_t n, float alpha, float *x);              /* x *= alpha */
void  math_add(size_t n, const float *a, const float *b, float *out); /* out = a + b */
void  math_copy(size_t n, const float *src, float *dst);        /* dst = src */

/* Matrix-vector: row-major A (rows x cols), y must be preallocated with size rows.
   Computes: y[i] = sum_j A[i*cols + j] * x[j]
*/
void math_gemv(size_t rows, size_t cols, const float *A, const float *x, float *y);

/* A small utility to zero a buffer */
void math_zero(size_t n, float *x);

#ifdef __cplusplus
}
#endif

#endif /* MATH_H */


