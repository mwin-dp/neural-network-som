/* 
 mlp_simd.c
 
 Simple MLP with AVX-accelerated dense layers and SGD training
 Beginner-friendly and well-commented.
 Build: clang -O3 -mavx -mfma -o mlp_simd mlp_simd.c -lm


# compile with clang/gcc (enable AVX)
    clang -O3 -mavx -mfma -o mlp_simd mlp_simd.c -lm

# or
    gcc -O3 -mavx -mfma -o mlp_simd mlp_simd.c -lm

*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>








/* ---------- small helpers ---------- */
static float frand_f() 
{ 
    return (float)rand() / (float)RAND_MAX * 2.0f - 1.0f; 
}
static double now_seconds() { return (double)clock() / (double)CLOCKS_PER_SEC; }






/* ---------- Activation functions ---------- */
static inline float sigmoid_f(float x) 
{ 
    return 1.0f / (1.0f + expf(-x)); 
}
static inline float dsigmoid_from_output(float y) 
{ 
    return y * (1.0f - y); 
} 





// derivative using output
static inline float relu_f(float x) 
{ 
    return x > 0.0f ? x : 0.0f; 
}
static inline float drelu_f(float x) 
{ 
    return x > 0.0f ? 1.0f : 0.0f; 
}







/* ---------- Dense layer (forward) ----------
   y = W * x + b
   W layout: row-major: for neuron j, weights W[j * in_dim + i]
   x: length in_dim
   y: length out_dim
   This implementation has:
    - scalar fallback
    - AVX (8 floats at once) implementation for dot product
*/
void dense_forward_avx(int in_dim, int out_dim, const float *W, const float *b, const float *x, float *y) 
{
    int j;
    for (j = 0; j < out_dim; ++j) 
    {
        const float *wj = W + (size_t)j * in_dim;
        int i = 0;
        __m256 vsum = _mm256_setzero_ps();

        for (; i + 7 < in_dim; i += 8) 
        {
            __m256 v_w = _mm256_loadu_ps(&wj[i]);
            __m256 v_x = _mm256_loadu_ps(&x[i]);
            vsum = _mm256_fmadd_ps(v_w, v_x, vsum); // vsum += v_w * v_x
        }
        // horizontally add vsum
        float tmp[8];
        _mm256_storeu_ps(tmp, vsum);
        float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];

        // tail
        for (; i < in_dim; ++i) 
            sum += wj[i] * x[i];

        y[j] = sum + (b ? b[j] : 0.0f);
    }
}

void dense_forward_scalar(int in_dim, int out_dim, const float *W, const float *b, const float *x, float *y) 
{
    for (int j = 0; j < out_dim; ++j) 
    {
        const float *wj = W + (size_t)j * in_dim;
        float sum = 0.0f;

        for (int i = 0; i < in_dim; ++i) 
            sum += wj[i] * x[i];

        y[j] = sum + (b ? b[j] : 0.0f);
    }
}








/* Simple wrapper: call AVX (we compiled with -mavx)
   If you want runtime feature detection, you'd add CPUID checks; for learning simplicity we assume AVX compile.
*/
void dense_forward(int in_dim, int out_dim, const float *W, const float *b, const float *x, float *y) 
{
    dense_forward_avx(in_dim, out_dim, W, b, x, y);
}







/* ---------- Dense layer gradient update (SGD) ----------
   Given:
     - input x (in_dim)
     - output gradient dY (out_dim): dL/dy_j (already includes activation derivative)
   Update:
     W[j*in_dim + i] -= lr * dY[j] * x[i]
     b[j] -= lr * dY[j]
   We'll vectorize inner loop (multiplying x by scalar -lr*dY[j]) and subtract
*/
void dense_update_avx(int in_dim, int out_dim, float *W, float *b, const float *x, const float *dY, float lr) 
{
    for (int j = 0; j < out_dim; ++j) 
    {
        float scale = lr * dY[j]; // we'll subtract scale * x from W row
        __m256 vscale = _mm256_set1_ps(scale);
        float *wj = W + (size_t)j * in_dim;
        int i = 0;
        for (; i + 7 < in_dim; i += 8) 
        {
            __m256 v_w = _mm256_loadu_ps(&wj[i]);
            __m256 v_x = _mm256_loadu_ps(&x[i]);
            __m256 v_sub = _mm256_mul_ps(vscale, v_x);                          // scale * x
            v_w = _mm256_sub_ps(v_w, v_sub);
            _mm256_storeu_ps(&wj[i], v_w);
        }
        for (; i < in_dim; ++i) 
            wj[i] -= scale * x[i];

        if (b) 
            b[j] -= scale;
    }
}

void dense_update_scalar(int in_dim, int out_dim, float *W, float *b, const float *x, const float *dY, float lr) 
{
    for (int j = 0; j < out_dim; ++j) 
    {
        float scale = lr * dY[j];
        float *wj = W + (size_t)j * in_dim;

        for (int i = 0; i < in_dim; ++i) 
            wj[i] -= scale * x[i];

        if (b) 
            b[j] -= scale;
    }
}

void dense_update(int in_dim, int out_dim, float *W, float *b, const float *x, const float *dY, float lr) 
{
    dense_update_avx(in_dim, out_dim, W, b, x, dY, lr);
}

/* ---------- Small MLP structure ---------- */
typedef struct {
    int n_inputs;
    int n_hidden;
    int n_outputs;

    // weights (row-major): hidden_weights: n_hidden x n_inputs
    float *W1; // n_hidden * n_inputs
    float *b1; // n_hidden
    float *W2; // n_outputs * n_hidden
    float *b2; // n_outputs

    // temp buffers for forward/backward
    float *hidden; // n_hidden
    float *hidden_z; // pre-activation values
    float *output; // n_outputs
    float *output_z; // pre-activation
} MLP;



MLP *mlp_create(int in, int hidden, int out) {
    MLP *m = (MLP*)malloc(sizeof(MLP));

    if(!m) 
        return NULL;


    m->n_inputs = in; m->n_hidden = hidden; m->n_outputs = out;
    m->W1 = (float*)malloc(sizeof(float) * hidden * in);
    m->b1 = (float*)malloc(sizeof(float) * hidden);
    m->W2 = (float*)malloc(sizeof(float) * out * hidden);
    m->b2 = (float*)malloc(sizeof(float) * out);
    m->hidden = (float*)malloc(sizeof(float) * hidden);
    m->hidden_z = (float*)malloc(sizeof(float) * hidden);
    m->output = (float*)malloc(sizeof(float) * out);
    m->output_z = (float*)malloc(sizeof(float) * out);


    if(!m->W1 || !m->b1 || !m->W2 || !m->b2 || !m->hidden) 
    { 
        free(m); 
        
        return NULL; 
    }



    // random init
    for (int i = 0; i < hidden * in; ++i) 
        m->W1[i] = frand_f() * 0.5f;

    for (int i = 0; i < hidden; ++i) 
        m->b1[i] = 0.0f;

    for (int i = 0; i < out * hidden; ++i) 
        m->W2[i] = frand_f() * 0.5f;

    for (int i = 0; i < out; ++i) 
        m->b2[i] = 0.0f;

    return m;
}





void mlp_free(MLP *m) {
    if(!m) 
        return;
        
    free(m->W1); 
    free(m->b1); 
    free(m->W2); 
    free(m->b2);
    free(m->hidden); 
    free(m->hidden_z); 
    free(m->output); 
    free(m->output_z);
    free(m);
}





/* Forward pass: compute hidden_z = W1*x + b1, hidden = ReLU(hidden_z),
   output_z = W2*hidden + b2, output = sigmoid(output_z) for binary output
*/
void mlp_forward(MLP *m, const float *x) 
{
    // hidden pre-activation
    dense_forward(m->n_inputs, m->n_hidden, m->W1, m->b1, x, m->hidden_z);

    // apply ReLU
    for (int i = 0; i < m->n_hidden; ++i) 
        m->hidden[i] = relu_f(m->hidden_z[i]);

    // output pre-activation
    dense_forward(m->n_hidden, m->n_outputs, m->W2, m->b2, m->hidden, m->output_z);

    // apply sigmoid (assuming binary output)
    for (int j = 0; j < m->n_outputs; ++j) 
        m->output[j] = sigmoid_f(m->output_z[j]);
}






/* Backward pass for single sample, SGD update immediately (online):
   Loss = 0.5 * (y - t)^2  => dL/dy = y - t
   For output layer with sigmoid:
     dZ2_j = (y_j - t_j)  [since we used derivative of sigmoid via output in chain]
   Update W2 and b2 with gradient: dW2 = dZ2 * hidden
   Then compute hidden error: dHidden_i = sum_j (W2_j_i * dZ2_j)
   For ReLU activation, dZ1_i = dHidden_i * drelu(hidden_z[i])
   Update W1 and b1: dW1 = dZ1 * x
*/
void mlp_backward_sgd(MLP *m, const float *x, const float *target, float lr) 
{
    int H = m->n_hidden;
    int O = m->n_outputs;

    // output deltas (dL/dz2) for MSE: d = (y - t) * sigmoid'(z)
    float *dZ2 = (float*)malloc(sizeof(float) * O);

    for (int j = 0; j < O; ++j) 
    {
        float y = m->output[j];
        float t = target[j];
        float dloss_dy = (y - t);                                                // derivative of 0.5*(y-t)^2
        dZ2[j] = dloss_dy * dsigmoid_from_output(y);
    }

    // update W2, b2: W2 -= lr * dZ2 * hidden^T
    dense_update(H, O, m->W2, m->b2, m->hidden, dZ2, lr);

    // propagate to hidden layer: dHidden = W2^T * dZ2
    float *dHidden = (float*)malloc(sizeof(float) * H);

    for (int i = 0; i < H; ++i) 
        dHidden[i] = 0.0f;

    for (int j = 0; j < O; ++j) 
    {
        const float *wrow = m->W2 + (size_t)j * H;
        float dj = dZ2[j];

        for (int i = 0; i < H; ++i) 
            dHidden[i] += wrow[i] * dj;
    }


    // dZ1 = dHidden * drelu(z1)
    float *dZ1 = (float*)malloc(sizeof(float) * H);

    for (int i = 0; i < H; ++i) 
        dZ1[i] = dHidden[i] * drelu_f(m->hidden_z[i]);

    // update W1, b1
    dense_update(m->n_inputs, H, m->W1, m->b1, x, dZ1, lr);

    free(dZ2);
    free(dHidden);
    free(dZ1);
}

/* ---------- Small dataset: XOR ---------- */
/* We'll train on XOR: inputs -> single output (0 or 1) */
void build_xor_dataset(float **X_out, float **Y_out, int *N_out) 
{
    const int N = 4;
    float *X = (float*)malloc(sizeof(float) * N * 2);
    float *Y = (float*)malloc(sizeof(float) * N * 1);

    // entries: (0,0)->0 ; (0,1)->1 ; (1,0)->1 ; (1,1)->0
    X[0*2+0] = 0.0f; X[0*2+1] = 0.0f; Y[0] = 0.0f;
    X[1*2+0] = 0.0f; X[1*2+1] = 1.0f; Y[1] = 1.0f;
    X[2*2+0] = 1.0f; X[2*2+1] = 0.0f; Y[2] = 1.0f;
    X[3*2+0] = 1.0f; X[3*2+1] = 1.0f; Y[3] = 0.0f;
    *X_out = X; *Y_out = Y; *N_out = N;
}

/* ---------- Training loop (vanilla SGD) ---------- */
void train_mlp(MLP *m, float *X, float *Y, int N, int epochs, float lr) 
{
    printf("Training: epochs=%d lr=%g\n", epochs, lr);

    double t0 = now_seconds();

    for (int ep = 1; ep <= epochs; ++ep) 
    {
        float loss_sum = 0.0f;
        int correct = 0;

        for (int n = 0; n < N; ++n) 
        {
            const float *x = &X[n * m->n_inputs];
            float target_buf[1]; target_buf[0] = Y[n];
            mlp_forward(m, x);
            float y = m->output[0];
            float loss = 0.5f * (y - target_buf[0]) * (y - target_buf[0]);
            loss_sum += loss;
            int pred = y > 0.5f ? 1 : 0;

            if (pred == (int)(target_buf[0] + 0.5f)) 
                ++correct;

            mlp_backward_sgd(m, x, target_buf, lr);
        }
        if (ep % 100 == 0 || ep == 1 || ep == epochs) 
        {
            double tnow = now_seconds();

            printf(" epoch %4d  loss=%.6f  acc=%d/%d  time=%.3fs\n", ep, loss_sum / N, correct, N, tnow - t0);
        }
    }
    double t1 = now_seconds();

    printf("Training finished in %.3f s\n", t1 - t0);
}

/* ---------- Evaluate ---------- */
void evaluate_mlp(MLP *m, float *X, float *Y, int N) 
{
    int ok = 0;

    for (int n = 0; n < N; ++n) 
    {
        const float *x = &X[n * m->n_inputs];
        mlp_forward(m, x);
        int pred = m->output[0] > 0.5f ? 1 : 0;
        int lab = (int)(Y[n] + 0.5f);

        printf("Sample %d: pred=%d prob=%.4f label=%d\n", n, pred, m->output[0], lab);

        if (pred == lab) 
            ++ok;
    }
    printf("Accuracy: %d/%d\n", ok, N);
}






/* ---------- main ---------- */
int main(int argc, char **argv) 
{
    srand(12345);

    // small XOR experiment: 2 -> 8 -> 1
    int in = 2, hidden = 8, out = 1;
    MLP *m = mlp_create(in, hidden, out);

    if(!m) 
    { 
        fprintf(stderr, "OOM\n"); 
        
        return 1; 
    }

    float *X; float *Y; int N;

    build_xor_dataset(&X, &Y, &N);

    printf("Starting training on XOR dataset (%d samples)\n", N);

    train_mlp(m, X, Y, N, 5000, 0.1f);

    printf("\nFinal evaluation:\n");

    evaluate_mlp(m, X, Y, N);



    // cleanup
    mlp_free(m);
    free(X); 
    free(Y);




    return 0;
}
