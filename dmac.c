/*
*   dmac.c
*********************************************************************************
*   Name: Mwin-dagao                                                            *
*       Date: 12/04/2025                                                        *
*                                                                               *
* dmac High speed dense matrix multiply for NN                                  *
*   DGL 11/9/88                                                                 *
*   vl.1 11/13/88 add code for 1st and last part of loop                        *
*   vl.2 11/14/88 just a little more tinkering                                  *
*********************************************************************************
*/
/*
 * dtmac – Dense Transposed Matrix × Vector multiply
 *
 * Computes:
 *    op[j] = sum_i ( weights[i*ocnt + j] * input[i] )
 *
 * icnt : input vector length
 * ocnt : output vector length
 * input: float[icnt]
 * weights: float[icnt * ocnt]   // note: transposed layout
 * op   : float[ocnt]
 */

//
// dmac.c — Modern dense matrix multiply with scalar + SSE2 + AVX
// Designed for Intel MacBooks (x86-64) with clang.
//
// Build:
//   clang -O3 -msse2 -mavx dmac.c -o dmac_test
//

#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>   // SSE2 + AVX
#include <string.h>
#include <time.h>
#include <math.h>

//
// ===========================================================
// 1. Scalar reference version (ground truth)
// ===========================================================
//

void dmac_scalar(int icnt, int ocnt, const float *input, const float *weights, float *output)
{
    for (int j = 0; j < ocnt; j++)
    {
        float sum = 0.0f;
        const float *w = weights + j * icnt;

        for (int i = 0; i < icnt; i++)
            sum += w[i] * input[i];

        output[j] = sum;
    }
}






//
// ===========================================================
// 2. SSE2 version (4 floats at a time)
// ===========================================================
//

void dmac_sse2(int icnt, int ocnt, const float *input, const float *weights, float *output)
{
    for (int j = 0; j < ocnt; j++)
    {
        __m128 vsum = _mm_setzero_ps();
        const float *w = weights + j * icnt;

        int i = 0;
        for (; i + 3 < icnt; i += 4)
        {
            __m128 vin = _mm_loadu_ps(&input[i]);
            __m128 vw  = _mm_loadu_ps(&w[i]);
            vsum = _mm_add_ps(vsum, _mm_mul_ps(vin, vw));
        }

        float tmp[4];
        _mm_storeu_ps(tmp, vsum);
        float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];

        for (; i < icnt; i++)
            sum += w[i] * input[i];

        output[j] = sum;
    }
}

//
// ===========================================================
// 3. AVX version (8 floats at a time)
// ===========================================================
//






void dmac_avx(int icnt, int ocnt, const float *input, const float *weights, float *output)
{
    for (int j = 0; j < ocnt; j++)
    {
        __m256 vsum = _mm256_setzero_ps();
        const float *w = weights + j * icnt;

        int i = 0;
        for (; i + 7 < icnt; i += 8)
        {
            __m256 vin = _mm256_loadu_ps(&input[i]);
            __m256 vw  = _mm256_loadu_ps(&w[i]);
            vsum = _mm256_add_ps(vsum, _mm256_mul_ps(vin, vw));
        }

        float tmp[8];
        _mm256_storeu_ps(tmp, vsum);
        float sum = 0.0f;
        for (int k = 0; k < 8; k++)
            sum += tmp[k];

        for (; i < icnt; i++)
            sum += w[i] * input[i];

        output[j] = sum;
    }
}








//
// ===========================================================
// 4. Auto-select fastest available version
// ===========================================================
//

void dmac_auto(int icnt, int ocnt, const float *inp, const float *wp, float *out)
{
    // For Intel Mac 2020, AVX is always available
    dmac_avx(icnt, ocnt, inp, wp, out);
}








//
// ===========================================================
// 5. Test harness + benchmark
// ===========================================================
//

void rand_fill(float *a, int n)
{
    for(int i=0;i<n;i++)
        a[i] = (float)rand() / RAND_MAX - 0.5f;
}






double now()
{
    return (double)clock() / CLOCKS_PER_SEC;
}








int main()
{
    srand(0);

    int icnt = 1024;  // input size
    int ocnt = 512;   // output neurons

    float *input   = malloc(sizeof(float)*icnt);
    float *weights = malloc(sizeof(float)*icnt*ocnt);

    float *out_scalar = malloc(sizeof(float)*ocnt);
    float *out_sse2   = malloc(sizeof(float)*ocnt);
    float *out_avx    = malloc(sizeof(float)*ocnt);

    rand_fill(input, icnt);
    rand_fill(weights, icnt*ocnt);

    printf("Testing correctness...\n");

    dmac_scalar(icnt, ocnt, input, weights, out_scalar);
    dmac_sse2(icnt, ocnt, input, weights, out_sse2);
    dmac_avx(icnt, ocnt, input, weights, out_avx);

    // compare results
    double maxerr_sse2 = 0, maxerr_avx = 0;

    for(int j=0;j<ocnt;j++) {
        double e1 = fabs(out_scalar[j] - out_sse2[j]);
        double e2 = fabs(out_scalar[j] - out_avx[j]);
        if(e1 > maxerr_sse2) maxerr_sse2 = e1;
        if(e2 > maxerr_avx)  maxerr_avx  = e2;
    }

    printf("Max error SSE2: %.9f\n", maxerr_sse2);
    printf("Max error AVX:  %.9f\n", maxerr_avx);

    //
    // Benchmark
    //
    printf("\nBenchmarking...\n");

    double t0, t1;

    t0 = now();
    dmac_scalar(icnt, ocnt, input, weights, out_scalar);
    t1 = now();
    printf("Scalar: %.3f ms\n", (t1-t0)*1000);

    t0 = now();
    dmac_sse2(icnt, ocnt, input, weights, out_sse2);
    t1 = now();
    printf("SSE2:   %.3f ms\n", (t1-t0)*1000);

    t0 = now();
    dmac_avx(icnt, ocnt, input, weights, out_avx);
    t1 = now();
    printf("AVX:    %.3f ms\n", (t1-t0)*1000);

    free(input);
    free(weights);
    free(out_scalar);
    free(out_sse2);
    free(out_avx);

    return 0;
}
