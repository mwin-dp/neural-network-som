#ifndef NN_CORE_H
#define NN_CORE_H

#include <stdint.h>

/* Basic SIMD-enabled GEMM/GEMV helpers + portable fallbacks */
void dmac_scalar(int icnt, int ocnt, const float *input, const float *weights, float *output);
void dmac_avx(int icnt, int ocnt, const float *input, const float *weights, float *output);
void dmac_auto(int icnt, int ocnt, const float *input, const float *weights, float *output);

/* Transposed layout version (weights assumed icnt x ocnt) */
void dtmac_scalar(int icnt, int ocnt, const float *input, const float *weights, float *output);
void dtmac_auto(int icnt, int ocnt, const float *input, const float *weights, float *output);

/* Small MLP types + constructors */
typedef struct {
    int in_dim, out_dim;
    float *W; /* row-major: out_dim x in_dim */
    float *b;
} DenseLayer;

DenseLayer *dense_create(int in_dim, int out_dim);
void dense_free(DenseLayer *L);
void dense_forward(DenseLayer *L, const float *x, float *y); /* y preallocated out_dim */
void dense_update_sgd(DenseLayer *L, const float *x, const float *dY, float lr); /* in-place update */

/* Simple MLP wrapper for 2-layer net (small, extendable) */
typedef struct {
    int in, hidden, out;
    DenseLayer *L1;
    DenseLayer *L2;
    float *hidden_z;
    float *hidden_a;
    float *out_z;
    float *out_a;
} MLP2;

MLP2 *mlp2_create(int in, int hidden, int out);
void mlp2_free(MLP2 *m);
void mlp2_forward(MLP2 *m, const float *x);
void mlp2_backward_sgd(MLP2 *m, const float *x, const float *t, float lr);

/* Simple SOM (Kohonen) helper */
typedef struct {
    int side;      /* side x side */
    int nodes;     /* side*side */
    int dim;       /* input vector length */
    float *weights;/* nodes * dim */
} SOM;

SOM *som_create(int side, int dim);
void som_free(SOM *s);
void som_train(SOM *s, const float *data, int samples, int epochs, float init_lr);
int som_bmu(const SOM *s, const float *vec);

/* Simple SDL2 visual helpers (optional) */
/* If you don't want SDL2 visuals, ignore these functions. 
   They are small helpers to draw weight grids, BMU maps, and a tile preview. */
int nn_visual_init(void); /* returns 1 on success */
void nn_visual_shutdown(void);
void nn_visual_draw_weights_grid(const float *weights, int nodes, int dim, int tile_w, int tile_h, const char *title);
void nn_visual_draw_som_map(const SOM *s, int tiles_x, int tiles_y, const int *bmus, const char *title);

#endif /* NN_CORE_H */
