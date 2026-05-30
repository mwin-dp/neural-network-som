// nn_core.c
// Integration core for modernized NeuralNetworkPCTools.
// Includes portable dmac/dtmac, simple MLP2, SOM, and optional SDL2 visualization helpers.
//
// Build notes:
//  - For SIMD acceleration compile with: -mavx -mfma (or -march=core-avx2)
//  - To use visual helpers link with SDL2 and SDL2_ttf (optional)
//    e.g. clang -O3 -mavx -mfma ... -lSDL2 -lSDL2_ttf
//
// Drop into your project and call the functions declared in nn_core.h

#include "nn_core.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

/* --- Optional SIMD includes (AVX) --- */
#if defined(__x86_64__) || defined(_M_X64)
  #include <immintrin.h>
  #define NN_HAVE_AVX 1
#else
  #define NN_HAVE_AVX 0
#endif

/* -------------------------
   dmac / dtmac implementations
   ------------------------- */

/* Scalar dmac: output = weights * input  (weights: ocnt x icnt) */
void dmac_scalar(int icnt, int ocnt, const float *input, const float *weights, float *output)
{
    for(int j=0;j<ocnt;++j){
        const float *w = weights + (size_t)j * icnt;
        float s = 0.0f;
        for(int i=0;i<icnt;++i) s += w[i] * input[i];
        output[j] = s;
    }
}

#if NN_HAVE_AVX
void dmac_avx(int icnt, int ocnt, const float *input, const float *weights, float *output)
{
    for(int j=0;j<ocnt;++j){
        const float *w = weights + (size_t)j * icnt;
        __m256 vsum = _mm256_setzero_ps();
        int i=0;
        for(; i+7 < icnt; i+=8){
            __m256 a = _mm256_loadu_ps(&w[i]);
            __m256 b = _mm256_loadu_ps(&input[i]);
            vsum = _mm256_fmadd_ps(a,b,vsum);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, vsum);
        float s = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
        for(;i<icnt;++i) s += w[i] * input[i];
        output[j] = s;
    }
}
#endif

void dmac_auto(int icnt, int ocnt, const float *input, const float *weights, float *output)
{
#if NN_HAVE_AVX
    dmac_avx(icnt, ocnt, input, weights, output);
#else
    dmac_scalar(icnt, ocnt, input, weights, output);
#endif
}

/* dtmac: weights are transposed (icnt x ocnt). Equivalent to output += W^T * input */
void dtmac_scalar(int icnt, int ocnt, const float *input, const float *weights, float *output)
{
    /* initialize output if necessary by caller */
    for(int i=0;i<icnt;++i){
        const float v = input[i];
        const float *wrow = weights + (size_t)i * ocnt;
        for(int j=0;j<ocnt;++j){
            output[j] += wrow[j] * v;
        }
    }
}

void dtmac_auto(int icnt, int ocnt, const float *input, const float *weights, float *output)
{
    dtmac_scalar(icnt, ocnt, input, weights, output);
}

/* -------------------------
   Dense layer object & functions
   ------------------------- */

DenseLayer *dense_create(int in_dim, int out_dim)
{
    DenseLayer *L = (DenseLayer*)malloc(sizeof(DenseLayer));
    if(!L) return NULL;
    L->in_dim = in_dim; L->out_dim = out_dim;
    L->W = (float*)malloc(sizeof(float) * (size_t)out_dim * in_dim);
    L->b = (float*)malloc(sizeof(float) * out_dim);
    if(!L->W || !L->b){ free(L->W); free(L->b); free(L); return NULL; }
    /* small random init (xavier-like) */
    float scale = sqrtf(2.0f / (in_dim + out_dim));
    for(int i=0;i<out_dim*in_dim;++i) L->W[i] = ((float)rand()/RAND_MAX*2.0f - 1.0f) * scale;
    for(int j=0;j<out_dim;++j) L->b[j] = 0.0f;
    return L;
}

void dense_free(DenseLayer *L)
{
    if(!L) return;
    free(L->W); free(L->b);
    free(L);
}

void dense_forward(DenseLayer *L, const float *x, float *y)
{
    /* wrapper uses auto dmac */
    dmac_auto(L->in_dim, L->out_dim, x, L->W, y);
    /* add bias */
    for(int j=0;j<L->out_dim;++j) y[j] += L->b[j];
}

/* SGD update: W[j,i] -= lr * dY[j] * x[i]; b[j] -= lr * dY[j]; */
void dense_update_sgd(DenseLayer *L, const float *x, const float *dY, float lr)
{
    int in = L->in_dim, out = L->out_dim;
#if NN_HAVE_AVX
    for(int j=0;j<out;++j){
        float scale = lr * dY[j];
        int i=0;
        float *row = L->W + (size_t)j * in;
        __m256 vscale = _mm256_set1_ps(scale);
        for(; i+7<in; i+=8){
            __m256 vw = _mm256_loadu_ps(&row[i]);
            __m256 vx = _mm256_loadu_ps(&x[i]);
            __m256 sub = _mm256_mul_ps(vscale, vx);
            vw = _mm256_sub_ps(vw, sub);
            _mm256_storeu_ps(&row[i], vw);
        }
        for(;i<in;++i) row[i] -= scale * x[i];
        L->b[j] -= scale;
    }
#else
    for(int j=0;j<out;++j){
        float scale = lr * dY[j];
        float *row = L->W + (size_t)j * in;
        for(int i=0;i<in;++i) row[i] -= scale * x[i];
        L->b[j] -= scale;
    }
#endif
}

/* -------------------------
   Simple 2-layer MLP (extendable)
   ------------------------- */

MLP2 *mlp2_create(int in, int hidden, int out)
{
    MLP2 *m = (MLP2*)malloc(sizeof(MLP2));
    if(!m) return NULL;
    m->in = in; m->hidden = hidden; m->out = out;
    m->L1 = dense_create(in, hidden);
    m->L2 = dense_create(hidden, out);
    m->hidden_z = (float*)malloc(sizeof(float) * hidden);
    m->hidden_a = (float*)malloc(sizeof(float) * hidden);
    m->out_z = (float*)malloc(sizeof(float) * out);
    m->out_a = (float*)malloc(sizeof(float) * out);
    if(!m->L1 || !m->L2 || !m->hidden_z){ mlp2_free(m); return NULL; }
    return m;
}

void mlp2_free(MLP2 *m)
{
    if(!m) return;
    dense_free(m->L1); dense_free(m->L2);
    free(m->hidden_z); free(m->hidden_a); free(m->out_z); free(m->out_a);
    free(m);
}

/* simple ReLU and sigmoid helpers */
static inline float relu_f(float x){ return x > 0.0f ? x : 0.0f; }
static inline float drelu_f(float x){ return x > 0.0f ? 1.0f : 0.0f; }
static inline float sigmoid_f(float x){ return 1.0f / (1.0f + expf(-x)); }
static inline float dsig_out(float y){ return y * (1.0f - y); }

void mlp2_forward(MLP2 *m, const float *x)
{
    dense_forward(m->L1, x, m->hidden_z);
    for(int i=0;i<m->hidden;++i) m->hidden_a[i] = relu_f(m->hidden_z[i]);
    dense_forward(m->L2, m->hidden_a, m->out_z);
    for(int j=0;j<m->out;++j) m->out_a[j] = sigmoid_f(m->out_z[j]);
}

void mlp2_backward_sgd(MLP2 *m, const float *x, const float *t, float lr)
{
    int H = m->hidden, O = m->out;
    float *dZ2 = (float*)malloc(sizeof(float)*O);
    for(int j=0;j<O;++j){
        float y = m->out_a[j];
        dZ2[j] = (y - t[j]) * dsig_out(y);
    }
    /* update L2 */
    dense_update_sgd(m->L2, m->hidden_a, dZ2, lr);

    /* compute hidden error: dHidden = W2^T * dZ2 */
    float *dHidden = (float*)calloc(H, sizeof(float));
    for(int j=0;j<O;++j){
        float dj = dZ2[j];
        float *row = m->L2->W + (size_t)j * H;
        for(int i=0;i<H;++i) dHidden[i] += row[i] * dj;
    }

    /* dZ1 = dHidden * drelu(hidden_z) */
    float *dZ1 = (float*)malloc(sizeof(float)*H);
    for(int i=0;i<H;++i) dZ1[i] = dHidden[i] * drelu_f(m->hidden_z[i]);

    /* update L1 */
    dense_update_sgd(m->L1, x, dZ1, lr);

    free(dZ2); free(dHidden); free(dZ1);
}

/* -------------------------
   SOM (Kohonen) helper
   ------------------------- */

SOM *som_create(int side, int dim)
{
    SOM *s = (SOM*)malloc(sizeof(SOM));
    if(!s) return NULL;
    s->side = side; s->nodes = side*side; s->dim = dim;
    s->weights = (float*)malloc(sizeof(float) * s->nodes * dim);
    if(!s->weights){ free(s); return NULL; }
    for(int i=0;i<s->nodes * dim;++i) s->weights[i] = ((float)rand()/RAND_MAX);
    return s;
}

void som_free(SOM *s){ if(!s) return; free(s->weights); free(s); }

/* best matching unit */
int som_bmu(const SOM *s, const float *vec)
{
    int best = 0;
    float bestd = 1e30f;
    for(int n=0;n<s->nodes;++n){
        const float *w = s->weights + (size_t)n * s->dim;
        float d = 0.0f;
        for(int k=0;k<s->dim;++k){
            float diff = vec[k] - w[k];
            d += diff*diff;
        }
        if(d < bestd){ bestd = d; best = n; }
    }
    return best;
}

/* simple on-line SOM training, decaying lr and radius */
void som_train(SOM *s, const float *data, int samples, int epochs, float init_lr)
{
    if(!s || samples <= 0) return;
    int dim = s->dim, nodes = s->nodes;
    float init_radius = (float)s->side / 2.0f;
    for(int e=0;e<epochs;++e){
        float t = (float)e / (float)(epochs>1?epochs-1:1);
        float lr = init_lr * (1.0f - t);
        if(lr < 0.001f*init_lr) lr = 0.001f*init_lr;
        float radius = init_radius * (1.0f - t);
        if(radius < 1.0f) radius = 1.0f;
        float radius2 = radius*radius;
        for(int sidx=0;sidx<samples;++sidx){
            const float *vec = data + (size_t)sidx * dim;
            int b = som_bmu(s, vec);
            int bx = b % s->side, by = b / s->side;
            /* update each node with gaussian neighborhood */
            for(int n=0;n<nodes;++n){
                int nx = n % s->side, ny = n / s->side;
                float dx = (float)(nx - bx), dy = (float)(ny - by);
                float gd2 = dx*dx + dy*dy;
                float h = expf(-gd2 / (2.0f * radius2));
                if(h < 1e-6f) continue;
                float *w = s->weights + (size_t)n * dim;
                for(int k=0;k<dim;++k){
                    w[k] += lr * h * (vec[k] - w[k]);
                }
            }
        }
    }
}

/* -------------------------
   Optional SDL2 visuals
   ------------------------- */
/* These functions are lightweight helpers intended to be called
   from your existing netshow.c or kohonen.c code. They create a small SDL window,
   draw a grid of tiles representing weight vectors as small grayscale images, and return.
   If you already have a visualizer, call the draw routines directly.
*/

#ifdef USE_SDL_VISUAL

#include <SDL.h>
#include <SDL_ttf.h>

/* very small helper to draw a weights grid as tiles (assume each weight vector is tile_w*tile_h) */
int nn_visual_init(void)
{
    if(SDL_Init(SDL_INIT_VIDEO) != 0){ fprintf(stderr,"SDL_Init failed: %s\n", SDL_GetError()); return 0; }
    if(TTF_Init() != 0){ fprintf(stderr,"TTF_Init failed: %s\n", TTF_GetError()); /* still continue */ }
    return 1;
}

void nn_visual_shutdown(void)
{
    TTF_Quit();
    SDL_Quit();
}

/* draw weights grid: weights = nodes*dim, where dim == tile_w*tile_h */
void nn_visual_draw_weights_grid(const float *weights, int nodes, int dim, int tile_w, int tile_h, const char *title)
{
    int side = (int)floor(sqrt((double)nodes));
    if(side*side != nodes) side = nodes; /* fallback to 1 row */
    int img_w = side * tile_w;
    int img_h = side * tile_h;
    SDL_Window *win = SDL_CreateWindow(title?title:"Weights", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, img_w, img_h, 0);
    if(!win) return;
    SDL_Renderer *ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED);
    if(!ren){ SDL_DestroyWindow(win); return; }
    SDL_Texture *tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, img_w, img_h);
    if(!tex){ SDL_DestroyRenderer(ren); SDL_DestroyWindow(win); return; }

    /* create an rgba buffer and fill based on weights */
    uint32_t *pixels = (uint32_t*)malloc(sizeof(uint32_t) * img_w * img_h);
    for(int n=0;n<nodes;++n){
        int gx = n % side, gy = n / side;
        const float *w = weights + (size_t)n * dim;
        for(int ty=0; ty<tile_h; ++ty){
            for(int tx=0; tx<tile_w; ++tx){
                int px = gx*tile_w + tx;
                int py = gy*tile_h + ty;
                int outidx = py * img_w + px;
                /* map weight value 0..1 to grayscale */
                float v = w[ty*tile_w + tx];
                if(v < 0.0f) v = 0.0f; if(v > 1.0f) v = 1.0f;
                int g = (int)(v * 255.0f);
                uint32_t c = (255<<24) | (g<<16) | (g<<8) | g;
                pixels[outidx] = c;
            }
        }
    }
    SDL_UpdateTexture(tex, NULL, pixels, img_w * 4);
    free(pixels);

    SDL_Event ev; int quit = 0;
    while(!quit){
        while(SDL_PollEvent(&ev)){
            if(ev.type == SDL_QUIT) quit = 1;
            else if(ev.type == SDL_KEYDOWN && ev.key.keysym.sym == SDLK_ESCAPE) quit = 1;
        }
        SDL_RenderClear(ren);
        SDL_RenderCopy(ren, tex, NULL, NULL);
        SDL_RenderPresent(ren);
        SDL_Delay(16);
    }

    SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
}

void nn_visual_draw_som_map(const SOM *s, int tiles_x, int tiles_y, const int *bmus, const char *title)
{
    /* create a simple window that shows BMU indices as colored cells */
    int win_w = tiles_x * 20;
    int win_h = tiles_y * 20;
    SDL_Window *win = SDL_CreateWindow(title?title:"SOM map", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, win_w, win_h, 0);
    if(!win) return;
    SDL_Renderer *ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED);
    if(!ren){ SDL_DestroyWindow(win); return; }

    SDL_Event ev; int quit=0;
    while(!quit){
        while(SDL_PollEvent(&ev)){
            if(ev.type == SDL_QUIT) quit = 1;
            else if(ev.type == SDL_KEYDOWN && ev.key.keysym.sym == SDLK_ESCAPE) quit = 1;
        }
        SDL_SetRenderDrawColor(ren, 0,0,0,255);
        SDL_RenderClear(ren);
        for(int y=0;y<tiles_y;++y){
            for(int x=0;x<tiles_x;++x){
                int idx = y*tiles_x + x;
                int node = bmus[idx];
                int gx = node % s->side;
                int gy = node / s->side;
                /* color by node coords */
                uint8_t r = (uint8_t)((gx * 255) / (s->side>1? s->side-1:1));
                uint8_t g = (uint8_t)((gy * 255) / (s->side>1? s->side-1:1));
                SDL_SetRenderDrawColor(ren, r, g, 64, 255);
                SDL_Rect rc = { x*20, y*20, 18, 18 };
                SDL_RenderFillRect(ren, &rc);
            }
        }
        SDL_RenderPresent(ren);
        SDL_Delay(16);
    }

    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
}

#endif /* USE_SDL_VISUAL */

