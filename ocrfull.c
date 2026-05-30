/*
 som_ocr_full.c
 Full SOM OCR tool with SDL2 viewer and interactive labeling (tile size 16).
 - Uses stb_image.h for image loading (place it in same dir)
 - Uses SDL2 + SDL2_ttf for visualization and text input
 - Beginner-friendly plain C (no fancy C++ or templates)
 
 Build:
   gcc -O2 -o ocrfull ocrfull.c -lm `sdl2-config --cflags --libs` -lSDL2_ttf
   (or clang)

 Usage examples:
   # Train a new SOM from image tiles
   ./ocrfull --image input.png --tile 16 --train --somside 8 --epochs 200 --somout som_weights.txt

   # Load pre-trained SOM, interactive label, write OCR
   ./ocrfull --image digits.png --tile 16 --somload som_test.txt --label-interactive labels.txt --out ocr.txt

 Notes:
 - Interactive labeling happens inside the SDL window.
 - Labels file maps node index (0..nodes-1) to a string (one per line).
*/

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <SDL2/SDL.h>
#include <SDL2/SDL_ttf.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <ctype.h>
#include <stdarg.h>

/* ---------- Defaults ---------- */
#define DEFAULT_TILE 16
#define DEFAULT_SOM_SIDE 8
#define DEFAULT_EPOCHS 100
#define DEFAULT_OUTFILE "ocr_out.txt"

/* ---------- Utilities ---------- */
static float frand01(void)
{ 
    return (float)rand() / (float)RAND_MAX; 
}


static void die(const char *fmt, ...)
{
    va_list ap; va_start(ap, fmt); 
    vfprintf(stderr, fmt, ap); 
    va_end(ap); 
    
    exit(1);
}

/* ---------- Image loading & tile vectorization ---------- */

unsigned char *load_image(const char *path, int *w, int *h, int *channels)
{
    unsigned char *img = stbi_load(path, w, h, channels, 0);

    if(!img)
    {
        fprintf(stderr, "stb_image failed to load '%s': %s\n", path, stbi_failure_reason());

        return NULL;
    }
    return img;
}

void tile_to_vector(unsigned char *src, int img_w, int img_h, int img_ch,
                    int tile_x, int tile_y, int tile_w, int tile_h,
                    float *out)
{
    int idx = 0;
    for(int y = 0; y < tile_h; ++y)
    {
        int py = tile_y + y;

        for(int x = 0; x < tile_w; ++x)
        {
            int px = tile_x + x;
            int pidx = (py * img_w + px) * img_ch;
            unsigned char r = src[pidx + 0];
            unsigned char g = (img_ch >= 2) ? src[pidx + 1] : r;
            unsigned char b = (img_ch >= 3) ? src[pidx + 2] : r;
            float gray = (0.299f*r + 0.587f*g + 0.114f*b) / 255.0f;
            out[idx++] = gray;
        }
    }
}

/* Create dataset of tiles: returns malloc'ed float array (num_tiles * dim) */
float *create_tile_dataset(unsigned char *img, int img_w, int img_h, int img_ch,
                           int tile_w, int tile_h,
                           int *out_tiles_x, int *out_tiles_y, int *out_num_tiles)
{
    int tiles_x = img_w / tile_w;
    int tiles_y = img_h / tile_h;
    int num_tiles = tiles_x * tiles_y;
    int dim = tile_w * tile_h;
    float *data = (float*)malloc(sizeof(float) * num_tiles * dim);


    if(!data) 
        return NULL;



    int t = 0;
    for(int ty = 0; ty < tiles_y; ++ty)
    {
        for(int tx = 0; tx < tiles_x; ++tx)
        {
            int px = tx * tile_w;
            int py = ty * tile_h;
            float *vec = &data[t * dim];

            tile_to_vector(img, 
                           img_w, 
                           img_h, 
                           img_ch, 
                           px, 
                           py, 
                           tile_w, 
                           tile_h, 
                           vec
            );
            ++t;
        }
    }
    *out_tiles_x = tiles_x;
    *out_tiles_y = tiles_y;
    *out_num_tiles = num_tiles;

    return data;
}




/* ---------- SOM implementation ---------- */

typedef struct {
    int side;
    int nodes;
    int dim;
    float *weights;             /* nodes * dim floats */
} SOM;



SOM *som_create(int side, int dim)
{
    SOM *s = (SOM*)malloc(sizeof(SOM));

    if(!s) 
        return NULL;


    s->side = side; s->nodes = side * side; s->dim = dim;
    s->weights = (float*)malloc(sizeof(float) * s->nodes * dim);


    if(!s->weights)
    { 
        free(s); 
        
        return NULL; 
    }
    for(int i = 0; i < s->nodes * s->dim; ++i) 
        s->weights[i] = frand01();


    return s;
}




void som_free(SOM *s)
{
    if(!s) 
        return;

    if(s->weights) 
        free(s->weights);

    free(s);
}





static float dist2_node(const SOM *s, int n, const float *v)
{
    const float *w = &s->weights[n * s->dim];
    float sum = 0.0f;

    for(int i = 0; i < s->dim; ++i)
    {
        float d = v[i] - w[i];
        sum += d*d;
    }
    return sum;
}





int som_bmu(const SOM *s, const float *v)
{
    int best = 0;
    float bestd = dist2_node(s, 0, v);

    for(int n = 1; n < s->nodes; ++n)
    {
        float d = dist2_node(s, n, v);

        if(d < bestd)
        { 
            bestd = d; best = n; 
        }
    }
    return best;
}





static float grid_dist2(int x1, int y1, int x2, int y2)
{
    float dx = (float)(x1 - x2), 
         dy = (float)(y1 - y2);

    return dx*dx + dy*dy;
}




void som_train(SOM *s, const float *data, int M, int epochs, float init_lr, float init_radius)
{
    if(!s || !data || M <= 0) 
        return;


    int nodes = s->nodes;
    int dim = s->dim;

    for(int ep = 0; ep < epochs; ++ep)
    {
        float t = (float)ep / (float)(epochs > 1 ? (epochs-1) : 1);
        float lr = init_lr * (1.0f - t);

        if(lr < 0.01f*init_lr) 
            lr = 0.01f*init_lr;

        float radius = init_radius * (1.0f - t);

        if(radius < 1.0f) 
            radius = 1.0f;

        float radius2 = radius * radius;

        for(int m = 0; m < M; ++m)
        {
            const float *v = &data[m * dim];
            int bmu = som_bmu(s, v);
            int bx = bmu % s->side;
            int by = bmu / s->side;

            for(int n = 0; n < nodes; ++n)
            {
                int nx = n % s->side, ny = n / s->side;
                float gd2 = grid_dist2(bx,by,nx,ny);
                float h = expf(-gd2 / (2.0f * radius2));

                if(h < 1e-6f) 
                    continue;

                float *w = &s->weights[n * dim];

                for(int d = 0; d < dim; ++d)
                {
                    w[d] += lr * h * (v[d] - w[d]);
                }
            }
        }
    }
}







int som_save(const SOM *s, const char *path)
{
    FILE *f = fopen(path, "w");

    if(!f) 
        return 0;


    fprintf(f, "%d %d\n", s->nodes, s->dim);

    for(int n = 0; n < s->nodes; ++n)
    {
        const float *w = &s->weights[n * s->dim];

        for(int d = 0; d < s->dim; ++d)
        {
            if(d) 
                fputc(' ', f);

            fprintf(f, "%g", w[d]);
        }
        fputc('\n', f);
    }
    fclose(f);

    return 1;
}






SOM *som_load(const char *path)
{
    FILE *f = fopen(path, "r");

    if(!f) 
        return NULL;

    int nodes, dim;

    if(fscanf(f, "%d %d", &nodes, &dim) != 2)
    { 
        fclose(f); 
        
        return NULL; 
    }
    SOM *s = (SOM*)malloc(sizeof(SOM));
    s->side = (int)round(sqrt((double)nodes));


    if(s->side * s->side != nodes) 
        s->side = nodes;

    s->nodes = nodes; s->dim = dim;
    s->weights = (float*)malloc(sizeof(float) * nodes * dim);

    
    if(!s->weights)
    { 
        free(s); 
        fclose(f); 
        
        return NULL; 
    }
    for(int n = 0; n < nodes; ++n)
    {
        for(int d = 0; d < dim; ++d)
        {
            if(fscanf(f, " %f", &s->weights[n * dim + d]) != 1)
            {
                free(s->weights); 
                free(s); 
                fclose(f); 
                
                return NULL;
            }
        }
    }
    fclose(f);


    return s;
}





/* ---------- Labels (node->string) ---------- */

char **labels_alloc(int nodes)
{
    char **L = (char**)malloc(sizeof(char*) * nodes);

    if(!L) 
        return NULL;

    for(int i=0;i<nodes;++i) 
        L[i] = NULL;

    return L;
}



void labels_free(char **L, int nodes)
{
    if(!L) 
        return;

    for(int i=0;i<nodes;++i) 
        if(L[i]) 
            free(L[i]);

    free(L);
}




int labels_save(char **L, int nodes, const char *path)
{
    FILE *f = fopen(path, "w");

    if(!f) 
        return 0;


    for(int i = 0; i < nodes; ++i)
    {
        if(L[i]) 
            fprintf(f, "%s\n", L[i]);
        else 
            fprintf(f, "\n");
    }

    fclose(f);


    return 1;
}




char **labels_load(const char *path, int nodes)
{
    FILE *f = fopen(path, "r");


    if(!f) 
        return NULL;


    char **L = labels_alloc(nodes);
    char buf[1024];
    int i = 0;


    while(i < nodes && fgets(buf, sizeof(buf), f))
    {
        size_t Ls = strlen(buf);

        while(Ls > 0 && (buf[Ls-1] == '\n' || buf[Ls-1] == '\r')) 
            buf[--Ls] = '\0';

        L[i] = strdup(buf);
        ++i;
    }

    fclose(f);


    return L;
}




/* ---------- OCR output ---------- */

int write_ocr_output(const char *path, int tiles_x, int tiles_y, const int *bmu_indices, char **labels)
{
    FILE *f = fopen(path, "w");


    if(!f) 
        return 0;


    for(int y = 0; y < tiles_y; ++y)
    {
        for(int x = 0; x < tiles_x; ++x)
        {
            int idx = y * tiles_x + x;
            int node = bmu_indices[idx];

            if(labels && labels[node] && strlen(labels[node]) > 0)
            {
                fprintf(f, "%s", labels[node]);
            } 
            else 
            {
                fprintf(f, "%d", node);
            }

            if(x < tiles_x - 1) 
                fputc(' ', f);
        }

        fputc('\n', f);
    }

    fclose(f);


    return 1;
}







/* ---------- SDL2 Viewer + Interactive Labeling ---------- */

/*
  Viewer layout:
    - Left: full image (scaled to fit)
    - Right top: enlarged current tile (tile preview)
    - Right bottom: typed label, instructions
*/

typedef struct {
    SDL_Window *win;
    SDL_Renderer *ren;
    TTF_Font *font;

    int drawable_w, 
        drawable_h;
} Viewer;





int viewer_init(Viewer *v, int win_w, int win_h)
{
    if(!v) 
        return 0;


    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");                               /* macOS Sequoia safety */
    v->win = SDL_CreateWindow("SOM OCR - Labeling Viewer",
                              SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                              win_w, win_h, SDL_WINDOW_SHOWN | SDL_WINDOW_ALLOW_HIGHDPI | SDL_WINDOW_RESIZABLE);


    if(!v->win) 
        return 0;


    v->ren = SDL_CreateRenderer(v->win, 
                                -1, 
                                SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC
    );

    
    if(!v->ren)
    { 
        SDL_DestroyWindow(v->win); 
        v->win = NULL; 
        
        return 0; 
    }
    SDL_GetRendererOutputSize(v->ren, 
                              &v->drawable_w, 
                              &v->drawable_h
    );

    v->font = NULL;
    const char *fonts[] = { "/Library/Fonts/Arial.ttf", "/System/Library/Fonts/SFNSText.ttf", NULL };


    for(int i = 0; fonts[i]; ++i)
    {
        v->font = TTF_OpenFont(fonts[i], 18);


        if(v->font) 
            break;
    }
    if(!v->font)
    {
        fprintf(stderr, "Warning: TTF font not found. On-screen text may not render.\n");
    }




    return 1;
}









void viewer_destroy(Viewer *v)
{
    if(!v) 
        return;


    if(v->font) 
        TTF_CloseFont(v->font);


    if(v->ren) 
        SDL_DestroyRenderer(v->ren);


    if(v->win) 
        SDL_DestroyWindow(v->win);


    v->font = NULL; 
    v->ren = NULL; 
    v->win = NULL;
}








SDL_Texture *texture_from_grayscale_tile(SDL_Renderer *ren, const float *vec, int tw, int th, int scale)
{
    /* create an SDL surface with RGB 8-bit and fill */
    int w = tw * scale, h = th * scale;

    SDL_Surface *surf = SDL_CreateRGBSurfaceWithFormat(0, 
                                                       w, 
                                                       h, 
                                                       32, 
                                                       SDL_PIXELFORMAT_RGBA32
    );


    if(!surf) 
        return NULL;


    Uint32 *pixels = (Uint32*)surf->pixels;
    int pitch = surf->pitch / 4;


    for(int y = 0; y < h; ++y)
    {
        for(int x = 0; x < w; ++x)
        {
            int sx = x / scale, sy = y / scale;
            float val = vec[sy * tw + sx];


            int v8 = (int)(255.0f * (1.0f - val));                              /* invert: darker -> black */
            
            if(v8 < 0) 
                v8 = 0; 


            if(v8 > 255) 
                v8 = 255;


            Uint32 c = (255<<24) | (v8<<16) | (v8<<8) | v8;
            pixels[y * pitch + x] = c;
        }
    }
    SDL_Texture *tex = SDL_CreateTextureFromSurface(ren, surf);

    SDL_FreeSurface(surf);



    return tex;
}








SDL_Texture *texture_from_image(SDL_Renderer *ren, unsigned char *img, int img_w, int img_h, int img_ch, float scale)
{
    int out_w = (int)(img_w * scale), out_h = (int)(img_h * scale);

    SDL_Surface *surf = SDL_CreateRGBSurfaceWithFormat(0, 
                                                       out_w, 
                                                       out_h, 
                                                       32, 
                                                       SDL_PIXELFORMAT_RGBA32
    );


    if(!surf) 
        return NULL;


    Uint32 *pixels = (Uint32*)surf->pixels;
    int pitch = surf->pitch / 4;


    for(int y = 0; y < out_h; ++y)
    {
        int sy = (int)(y / scale);

        for(int x = 0; x < out_w; ++x)
        {
            int sx = (int)(x / scale);
            int pidx = (sy * img_w + sx) * img_ch;
            unsigned char r = img[pidx + 0];
            unsigned char g = (img_ch >= 2) ? img[pidx + 1] : r;
            unsigned char b = (img_ch >= 3) ? img[pidx + 2] : r;
            Uint32 c = (255<<24) | (r<<16) | (g<<8) | b;
            pixels[y * pitch + x] = c;
        }
    }
    SDL_Texture *tex = SDL_CreateTextureFromSurface(ren, surf);
    SDL_FreeSurface(surf);


    return tex;
}








/* Render text using TTF; returns texture (must be freed) and sets w/h */
SDL_Texture *render_text(SDL_Renderer *ren, TTF_Font *font, const char *txt, SDL_Color col, int *w_out, int *h_out)
{
    if(!font || !txt)
    { 
        *w_out = *h_out = 0; 
        
        return NULL; 
    }
    SDL_Surface *s = TTF_RenderUTF8_Blended(font, txt, col);


    if(!s)
    { 
        *w_out = *h_out = 0; 
        
        return NULL; 
    }
    SDL_Texture *t = SDL_CreateTextureFromSurface(ren, s);

    *w_out = s->w; *h_out = s->h;


    SDL_FreeSurface(s);


    return t;
}








/* ---------- Interactive labeling loop (SDL) ---------- */
/* Parameters:
   - viewer: initialized viewer
   - img, img_w, img_h, img_ch: original image (for full display)
   - dataset: tile vectors (num_tiles * dim)
   - tiles_x, tiles_y, tile_w, tile_h
   - som: optional SOM pointer (if provided, BMU -> node used for labels); if NULL, we label tiles directly
   - labels: array of strings of size som->nodes (or num_tiles if som==NULL)
   - out_labels_path: path to save labels, or NULL to skip saving
*/
int interactive_labeling_sdl(Viewer *viewer,
                             unsigned char *img, 
                             int img_w, 
                             int img_h, 
                             int img_ch,
                             const float *dataset, 
                             int num_tiles, 
                             int dim,
                             int tiles_x, 
                             int tiles_y, 
                             int tile_w, 
                             int tile_h,
                             SOM *som,
                             char **labels, 
                             const char *out_labels_path
                            )
{
    if(!viewer || !viewer->ren) 
        return 0;


    SDL_Renderer *ren = viewer->ren;
    TTF_Font *font = viewer->font;

    /* scale ratio for full image display */
    int win_w = viewer->drawable_w, win_h = viewer->drawable_h;
    int left_w = win_w * 2 / 3; /* full image area */
    int right_w = win_w - left_w;
    float image_scale = (float)left_w / (float)img_w;


    if(image_scale * img_h > win_h) 
        image_scale = (float)win_h / (float)img_h;


    SDL_Texture *img_tex = texture_from_image(ren, 
                                              img, 
                                              img_w, 
                                              img_h, 
                                              img_ch, 
                                              image_scale
    );


    if(!img_tex) 
    { 
        fprintf(stderr, "Failed to create main image texture\n"); 

        return 0; 
    }


    /* state */
    int cur_tx = 0, cur_ty = 0;
    int cur_tile = 0;
    int quit = 0;
    char textbuf[256] = {0};
    int textlen = 0;
    SDL_StartTextInput();



    /* precompute BMUs if som available */
    int *bmus = (int*)malloc(sizeof(int) * num_tiles);

    if(!bmus)
    { 
        SDL_DestroyTexture(img_tex); 
        
        return 0; 
    }
    for(int t = 0; t < num_tiles; ++t)
    {
        if(som) 
            bmus[t] = som_bmu(som, &dataset[t * dim]);
        else 
            bmus[t] = t;
    }





    /* main loop over tiles */
    while(!quit)
    {
        /* compute cur_tile index and get vector */
        cur_tile = cur_ty * tiles_x + cur_tx;
        const float *cur_vec = &dataset[cur_tile * dim];

        /* create enlarged tile texture (scale 12x for visibility or adapt) */
        int tile_preview_scale = (right_w - 20) / tile_w; 
        
        if(tile_preview_scale < 4) 
            tile_preview_scale = 4;


        if(tile_preview_scale > 64) 
            tile_preview_scale = 64;

        SDL_Texture *tile_tex = texture_from_grayscale_tile(ren, 
                                                            cur_vec, 
                                                            tile_w, 
                                                            tile_h, 
                                                            tile_preview_scale
        );


        /* render frame */
        SDL_SetRenderDrawColor(ren, 18, 18, 18, 255);
        SDL_RenderClear(ren);


        /* left: full image */
        SDL_Rect dst_img = { 0, 
                             0, 
                             (int)(img_w * image_scale), 
                             (int)(img_h * image_scale) 
        };

        SDL_RenderCopy(ren, 
                       img_tex, 
                       NULL, 
                       &dst_img
        );



        /* draw grid lines and highlight current tile in left area */
        float s = image_scale;

        SDL_SetRenderDrawColor(ren, 
                               255, 
                               0, 
                               0, 
                               200
        );


        int cell_w = (int)(tile_w * s), cell_h = (int)(tile_h * s);
        
        SDL_Rect highlight = { (int)(cur_tx * tile_w * s), 
                               (int)(cur_ty * tile_h * s), 
                               cell_w, 
                               cell_h 
        };
        SDL_RenderDrawRect(ren, &highlight);


        for(int gy = 0; gy < tiles_y; ++gy)
        {
            for(int gx=0; gx<tiles_x; ++gx)
            {
                SDL_Rect r = { (int)(gx * tile_w * s), 
                               (int)(gy * tile_h * s), 
                               cell_w, 
                               cell_h 
                };
                SDL_SetRenderDrawColor(ren, 
                                       100, 
                                       100, 
                                       100, 
                                       80
                );

                SDL_RenderDrawRect(ren, &r);
            }
        }

        /* right top: tile preview */
        int preview_x = left_w + 10, preview_y = 10;

        SDL_Rect dst_tile = { preview_x, 
                              preview_y, 
                              tile_w * tile_preview_scale, 
                              tile_h * tile_preview_scale 
        };


        if(tile_tex) 
            SDL_RenderCopy(ren, tile_tex, NULL, &dst_tile);



        /* right bottom: show typed label and BMU */
        char info[256];
        int node_for_tile = bmus[cur_tile];

        if(som)
        {
            snprintf(info, sizeof(info), "Tile %d (grid %d,%d)  BMU=%d", cur_tile, cur_tx, cur_ty, node_for_tile);
        } 
        else 
        {
            snprintf(info, sizeof(info), "Tile %d (grid %d,%d)", cur_tile, cur_tx, cur_ty);
        }
        SDL_Color white = {230,
                           230,
                           230,
                           255
        };


        if(font)
        {
            int tw, th; 
            
            SDL_Texture *tinfo = render_text(ren, 
                                             font, 
                                             info, 
                                             white, 
                                             &tw, 
                                             &th
            );

            if(tinfo)
            { 
                SDL_Rect r = { preview_x, 
                               preview_y + dst_tile.h + 8, 
                               tw, 
                               th 
                }; 
                SDL_RenderCopy(ren, tinfo, NULL, &r); 
                SDL_DestroyTexture(tinfo); }


            /* typed label */
            char typed[300]; 

            snprintf(typed, sizeof(typed), "Typed: %s", textbuf);

            SDL_Texture *ttyp = render_text(ren, 
                                            font, 
                                            typed, 
                                            white, 
                                            &tw, 
                                            &th
            );


            if(ttyp)
            { 
                SDL_Rect r2 = { preview_x, 
                                preview_y + dst_tile.h + 8 + 24, 
                                tw, 
                                th 
                }; 
                SDL_RenderCopy(ren, ttyp, NULL, &r2); 
                SDL_DestroyTexture(ttyp); 
            }

            /* instructions */
            const char *instr = "Type label (ENTER to accept), SPACE skip, arrows move, q quit";

            SDL_Texture *tins = render_text(ren, 
                                            font, 
                                            instr, 
                                            white, 
                                            &tw, 
                                            &th
            );


            if(tins)
            { 
                SDL_Rect r3 = { preview_x, 
                                preview_y + dst_tile.h + 8 + 48, 
                                tw, 
                                th 
                }; 
                SDL_RenderCopy(ren, tins, NULL, &r3); 
                SDL_DestroyTexture(tins); 
            }
        }

        SDL_RenderPresent(ren);

        /* event loop for this tile: collect text until Enter/Space/quit or move command */
        int accept = 0;
        int skip = 0;
        int moved = 0;
        textlen = 0;
        textbuf[0] = '\0';

        while(!accept && !skip && !moved && !quit)
        {
            SDL_Event ev;
            while(SDL_PollEvent(&ev))
            {
                if(ev.type == SDL_QUIT)
                { 
                    quit = 1; 
                    
                    break; 
                }
                else if(ev.type == SDL_KEYDOWN)
                {
                    SDL_Keycode kc = ev.key.keysym.sym;

                    if(kc == SDLK_RETURN || kc == SDLK_KP_ENTER) 
                    { 
                        accept = 1; 
                        
                        break; 
                    }
                    else if(kc == SDLK_SPACE) 
                    { 
                        skip = 1; 
                        
                        break; 
                    }
                    else if(kc == SDLK_q) 
                    { 
                        quit = 1; 
                        
                        break; 
                    }
                    else if(kc == SDLK_BACKSPACE)
                    {
                        if(textlen > 0)
                        { 
                            textbuf[--textlen] = '\0'; 
                        }
                    } 
                    else if(kc == SDLK_LEFT)
                    {
                        if(cur_tx > 0)
                        { 
                            cur_tx--; 
                            moved = 1; 
                            
                            break; 
                        }
                    } 
                    else if(kc == SDLK_RIGHT)
                    {
                        if(cur_tx < tiles_x - 1)
                        { 
                            cur_tx++; 
                            moved = 1; 
                            
                            break; 
                        }
                    } 
                    else if(kc == SDLK_UP)
                    {
                        if(cur_ty > 0)
                        { 
                            cur_ty--; 
                            moved = 1; 
                            
                            break; 
                        }
                    } 
                    else if(kc == SDLK_DOWN)
                    {
                        if(cur_ty < tiles_y - 1)
                        { 
                            cur_ty++; 
                            moved = 1; 
                            
                            break; 
                        }
                    }
                } 
                else if(ev.type == SDL_TEXTINPUT)
                {
                    /* append text */
                    int len = (int)strlen(ev.text.text);

                    if(textlen + len < (int)sizeof(textbuf)-1)
                    {
                        strcat(textbuf, ev.text.text);

                        textlen += len;
                    }
                } 
                else if(ev.type == SDL_WINDOWEVENT)
                {
                    if(ev.window.event == SDL_WINDOWEVENT_RESIZED || ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED)
                    {
                        SDL_GetRendererOutputSize(ren, 
                                                  &viewer->drawable_w, 
                                                  &viewer->drawable_h
                        );

                        win_w = viewer->drawable_w; 
                        win_h = viewer->drawable_h;
                    }
                }
            }
            SDL_Delay(10);
        }




        /* accept/skip/move/quit handling */
        if(accept)
        {
            /* assign to SOM node or tile index */
            int node = bmus[cur_tile];

            if(labels[node]) 
            { 
                free(labels[node]); 

                labels[node] = NULL; 
            }

            labels[node] = strdup(textbuf);

            printf("Assigned node %d -> '%s'\\n", node, textbuf);
        } 
        else if(skip)
        {
            /* leave label empty (blank line) */
            int node = bmus[cur_tile];

            if(labels[node]) 
            { 
                free(labels[node]); 
                
                labels[node] = NULL; 
            }

            labels[node] = strdup("");

            printf("Skipped node %d\\n", node);
        } 
        else if(moved)
        {
            /* move happened; update and continue */
        } 
        else if(quit)
        {
            break;
        }


        if(tile_tex)
        { 
            SDL_DestroyTexture(tile_tex); 
            
            tile_tex = NULL; 
        }

        /* advance to next tile by default (move right, wrap) */
        if(!moved && !quit)
        {
            if(cur_tx + 1 < tiles_x) 
            {
                cur_tx++;
            }
            else if(cur_ty + 1 < tiles_y)
            { 
                cur_tx = 0; 
                cur_ty++;
            }
            else 
            { 
                /* reached end */ 
                break; 
            }
        }
    }

    SDL_StopTextInput();
    free(bmus);

    if(img_tex)
    { 
        SDL_DestroyTexture(img_tex);
    }

    /* Save labels if requested */
    if(out_labels_path)
    {
        if(labels_save(labels, som ? som->nodes : (tiles_x * tiles_y), out_labels_path))
        {
            printf("Saved labels to %s\\n", out_labels_path);
        }
        else
        { 
            fprintf(stderr, "Failed to save labels to %s\\n", out_labels_path);
        }
    }



    return 1;
}







/* ---------- Command-line parsing and main ---------- */

void print_usage(const char *prog)
{
    printf("SOM OCR tool (SDL viewer)\\n");
    printf("Usage: %s --image <file> [options]\\n", prog);
    printf("Options:\\n");
    printf("  --image <file>       input image (png/jpg/bmp)\\n");
    printf("  --tile <n>           tile size (default 16)\\n");
    printf("  --somside <n>        som side length (default %d)\\n", DEFAULT_SOM_SIDE);
    printf("  --train              train a new SOM from image tiles\\n");
    printf("  --epochs <n>         training epochs (default %d)\\n", DEFAULT_EPOCHS);
    printf("  --somout <file>      save learned SOM weights\\n");
    printf("  --somload <file>     load SOM weights from file\\n");
    printf("  --labels <file>      labels file mapping nodes->strings (load)\\n");
    printf("  --label-interactive <file>  interactive labeling (SDL window) and save labels\\n");
    printf("  --out <file>         output OCR text file (default %s)\\n", DEFAULT_OUTFILE);
    printf("\\nExamples:\\n");
    printf("  Train SOM: %s --image font.png --train --somside 8 --epochs 200 --somout som.txt\\n", prog);
    printf("  Label interactive: %s --image input.png --somload som.txt --label-interactive labels.txt\\n", prog);
}





int main(int argc, char **argv)
{
    if(argc < 2)
    { 
        print_usage(argv[0]); 
        
        return 0; 
    }
    srand((unsigned)time(NULL));


    const char *image_path = NULL;
    int tile_size = DEFAULT_TILE;
    int som_side = DEFAULT_SOM_SIDE;
    int do_train = 0;
    int epochs = DEFAULT_EPOCHS;
    const char *som_out = NULL;
    const char *som_load_path = NULL;
    const char *labels_file = NULL;
    const char *label_interactive_out = NULL;
    const char *out_file = DEFAULT_OUTFILE;



    for(int i=1;i<argc;++i)
    {
        if(strcmp(argv[i], "--image") == 0 && i+1 < argc) 
        {
            image_path = argv[++i];
        }
        else if(strcmp(argv[i], "--tile") == 0 && i+1 < argc)
        { 
            tile_size = atoi(argv[++i]);
        }
        else if(strcmp(argv[i], "--somside") == 0 && i+1 < argc) 
        {
            som_side = atoi(argv[++i]);
        }
        else if(strcmp(argv[i], "--train") == 0) 
        {
            do_train = 1;
        }
        else if(strcmp(argv[i], "--epochs") == 0 && i+1 < argc) 
        {
            epochs = atoi(argv[++i]);
        }
        else if(strcmp(argv[i], "--somout") == 0 && i+1 < argc) 
        {
            som_out = argv[++i];
        }
        else if(strcmp(argv[i], "--somload") == 0 && i+1 < argc) 
        {
            som_load_path = argv[++i];
        }
        else if(strcmp(argv[i], "--labels") == 0 && i+1 < argc) 
        {
            labels_file = argv[++i];
        }
        else if(strcmp(argv[i], "--label-interactive") == 0 && i+1 < argc) 
        {
            label_interactive_out = argv[++i];
        }
        else if(strcmp(argv[i], "--out") == 0 && i+1 < argc) 
        {
            out_file = argv[++i];
        }
        else 
        { 
            fprintf(stderr, "Unknown arg: %s\\n", argv[i]); 
            print_usage(argv[0]); 
            
            return 1; 
        }
    }

    if(!image_path)
    { 
        fprintf(stderr, "No image specified.\\n"); 
        print_usage(argv[0]); 
        
        return 1; 
    }

    int img_w, img_h, img_ch;
    unsigned char *img = load_image(image_path, &img_w, &img_h, &img_ch);


    if(!img)
    { 
        return 2;
    }

    printf("Loaded image %s: %dx%d channels=%d\\n", image_path, img_w, img_h, img_ch);

    if(tile_size <= 0) 
    {
        tile_size = DEFAULT_TILE;
    }

    if(tile_size > img_w || tile_size > img_h)
    { 
        fprintf(stderr, "Tile size %d too large for image\\n", tile_size); stbi_image_free(img); 
        
        return 3; 
    }

    int tiles_x, tiles_y, num_tiles;
    float *dataset = create_tile_dataset(img, img_w, img_h, img_ch, tile_size, tile_size, &tiles_x, &tiles_y, &num_tiles);


    if(!dataset)
    { 
        fprintf(stderr, "Failed to create tile dataset\\n"); 
        stbi_image_free(img); 
        
        return 4; 
    }
    printf("Created %d tiles (%d x %d)\\n", num_tiles, tiles_x, tiles_y);

    int dim = tile_size * tile_size;

    SOM *som = NULL;

    if(som_load_path)
    {
        som = som_load(som_load_path);

        if(!som)
        { 
            fprintf(stderr, "Failed to load SOM weights from '%s'\\n", som_load_path); 
            free(dataset); 
            stbi_image_free(img); 

            return 5; 
        }
        if(som->dim != dim)
        { 
            fprintf(stderr, "Loaded SOM dim (%d) != tile dim (%d)\\n", som->dim, dim); 
            som_free(som); 
            free(dataset); 
            stbi_image_free(img); 
            
            return 6; 
        }
        printf("Loaded SOM from '%s' (%d nodes, dim=%d)\\n", som_load_path, som->nodes, som->dim);
    } 
    else 
    {
        som = som_create(som_side, dim);

        if(!som)
        { 
            fprintf(stderr, "Failed to create SOM\\n"); free(dataset); stbi_image_free(img); 

            return 7; 
        }
        printf("Created SOM side=%d nodes=%d dim=%d\\n", som->side, som->nodes, som->dim);
    }



    if(do_train)
    {
        printf("Training SOM for %d epochs...\\n", epochs);
        som_train(som, dataset, num_tiles, epochs, 0.5f, (float)som->side/2.0f);
        printf("Training completed.\\n");


        if(som_out)
        {
            if(som_save(som, som_out)) 
            {
                printf("Saved SOM weights to %s\\n", som_out);
            }
            else 
            {
                fprintf(stderr, "Failed to save SOM to %s\\n", som_out);
            }
        }
    }




    /* labels */
    char **labels = NULL;

    if(labels_file)
    {
        labels = labels_load(labels_file, som->nodes);

        if(!labels)
        { 
            fprintf(stderr, "Warning: couldn't load labels from %s, creating empty labels\\n", labels_file); labels = labels_alloc(som->nodes); 
        }
        else 
        {
            printf("Loaded labels from %s\\n", labels_file);
        }

    } 
    else 
    {
        labels = labels_alloc(som->nodes);
    }




    /* interactive labeling SDL */
    if(label_interactive_out)
    {
        if(SDL_Init(SDL_INIT_VIDEO) != 0) 
        {
            die("SDL_Init failed: %s\\n", SDL_GetError());
        }

        if(TTF_Init() != 0) 
        {
            die("TTF_Init failed: %s\\n", TTF_GetError());
        }

        Viewer v = {0};
        
        if(!viewer_init(&v, 1200, 720)) 
        {
            die("Failed to init viewer\\n");
        }


        interactive_labeling_sdl(&v, img, img_w, img_h, img_ch, dataset, num_tiles, dim, tiles_x, tiles_y, tile_size, tile_size, som, labels, label_interactive_out);
        viewer_destroy(&v);
        TTF_Quit();
        SDL_Quit();
    }



    /* compute BMUs for all tiles */
    int *bmus = (int*)malloc(sizeof(int) * num_tiles);

    if(!bmus) 
    {
        die("OOM\n");
    }


    for(int t = 0; t < num_tiles; ++t) 
    {
        bmus[t] = som_bmu(som, &dataset[t * dim]);
    }




    /* write OCR output */
    if(write_ocr_output(out_file, tiles_x, tiles_y, bmus, labels))
    { 
        printf("Wrote OCR output to %s\\n", out_file);
    }
    else 
    {
        fprintf(stderr, "Failed to write OCR output\\n");
    }





    /* cleanup */
    free(bmus);
    labels_free(labels, som->nodes);
    som_free(som);
    free(dataset);
    stbi_image_free(img);



    return 0;
}








































// // som_ocr_extended.c
// // Extended SOM OCR tool with interactive labeling (Option A)
// // - Loads image (PNG/JPG/BMP) via stb_image
// // - Splits image into 16x16 tiles (configurable)
// // - Builds feature vectors (grayscale 0..1)
// // - Uses a simple SOM for clustering (create/train/load)
// // - Interactive labeling mode: shows ASCII preview of each tile and prompts user
// //   to assign a label to the tile's BMU (or skip). Saves a labels file mapping
// //   SOM node -> label string.
// // - Produces OCR output grid using labels or node indices
// //
// // Build: gcc -O2 -o som_ocr_extended som_ocr_extended.c -lm
// // Requires: stb_image.h in the same directory (https://github.com/nothings/stb)

// #define STB_IMAGE_IMPLEMENTATION
// #include "stb_image.h"

// #include <stdio.h>
// #include <stdlib.h>
// #include <string.h>
// #include <stdarg.h>
// #include <math.h>
// #include <time.h>

// /* --- Defaults --- */
// #define DEFAULT_TILE 16
// #define DEFAULT_SOM_SIDE 8
// #define DEFAULT_EPOCHS 100
// #define DEFAULT_OUTFILE "ocr_out.txt"

// /* --- Utility --- */
// static float frand01(void){ return (float)rand() / (float)RAND_MAX; }
// static void fatal(const char *fmt, ...){ va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap); exit(1); }

// /* --- Image loader (stb_image) --- */
// unsigned char *load_image(const char *path, int *w, int *h, int *channels)
// {
//     unsigned char *img = stbi_load(path, w, h, channels, 0);

//     if(!img) 
//         fprintf(stderr, "stb_image failed: %s", stbi_failure_reason());

//     return img;
// }

// /* Convert tile to grayscale vector normalized 0..1 */
// void tile_to_vector(unsigned char *src, int img_w, int img_h, int img_ch,
//                     int tile_x, int tile_y, int tile_w, int tile_h, float *out)
// {
//     int idx = 0;
//     for(int y=0;y<tile_h;++y){
//         int py = tile_y + y;
//         for(int x=0;x<tile_w;++x){
//             int px = tile_x + x;
//             int pidx = (py * img_w + px) * img_ch;
//             unsigned char r = src[pidx + 0];
//             unsigned char g = (img_ch >= 2) ? src[pidx + 1] : r;
//             unsigned char b = (img_ch >= 3) ? src[pidx + 2] : r;
//             float gray = (0.299f*r + 0.587f*g + 0.114f*b) / 255.0f;
//             out[idx++] = gray;
//         }
//     }
// }

// /* --- Simple SOM implementation --- */
// typedef struct { int side; int nodes; int dim; float *weights; } SOM;
// SOM *som_create(int side, int dim)
// {
//     SOM *s = (SOM*)malloc(sizeof(SOM)); 
    
//     if(!s) 
//         return NULL;

//     s->side = side; 
//     s->nodes = side*side; 
//     s->dim = dim;
//     s->weights = (float*)malloc(sizeof(float) * s->nodes * dim);

//     if(!s->weights)
//     { 
//         free(s); 
        
//         return NULL; 
//     }
//     for(int i=0;i<s->nodes * s->dim;++i) 
//         s->weights[i] = frand01();
//     return s;
// }



// void som_free(SOM *s)
// { 
//     if(!s) 
//         return; 

//     if(s->weights) 
//         free(s->weights); 
//     free(s); 
// }




// static float dist2_node(const SOM *s, int n, const float *v)
// { 
//     const float *w = &s->weights[n*s->dim]; 
//     float sum=0; 
    
//     for(int i=0;i<s->dim;++i)
//     { 
//         float d=v[i]-w[i]; sum+=d*d; 
//     } 
    
//     return sum; 
// }




// int som_bmu(const SOM *s, const float *v)
// { 
//     int best=0; float bestd=dist2_node(s,0,v); 
    
//     for(int n=1;n<s->nodes;++n)
//     { 
//         float d=dist2_node(s,n,v); 
        
//         if(d<bestd)
//         {
//             bestd=d;best=n;
//         } 
//     } 
//     return best; 
// }




// static float grid_dist2(int x1,int y1,int x2,int y2)
// { 
//     float dx=(float)(x1-x2), dy=(float)(y1-y2); 
    
//     return dx*dx+dy*dy; 
// }




// void som_train(SOM *s, const float *data, int M, int epochs, float init_lr, float init_radius)
// { 
//     if(!s||!data||M<=0) 
//         return; 
    
//     int nodes=s->nodes, dim=s->dim; 
    
//     for(int ep=0; ep<epochs; ++ep)
//     { 
//         float t = (float)ep/(float)(epochs>1?epochs-1:1); 
//         float lr = init_lr*(1.0f-t); 
        
//         if(lr<0.01f*init_lr) 
//             lr=0.01f*init_lr; 
            
//         float radius = init_radius*(1.0f-t); 
        
//         if(radius<1.0f) 
//             radius=1.0f; float radius2 = radius*radius; 
        
//         for(int m=0;m<M;++m)
//         {
//              const float *v = &data[m*dim]; 

//              int bmu = som_bmu(s,v); 
//              int bx=bmu % s->side; 
//              int by=bmu / s->side; 
//              for(int n=0;n<nodes;++n)
//              { 
//                 int nx = n % s->side; 
//                 int ny = n / s->side; 
//                 float gd2 = grid_dist2(bx,by,nx,ny); 
//                 float h = expf(-gd2/(2.0f*radius2)); 
                
//                 if(h < 1e-6f) 
//                     continue; 
                    
//                 float *w = &s->weights[n*dim]; 
                
//                 for(int d=0; d<dim; ++d) 
//                     w[d] += lr * h * (v[d] - w[d]); 
//             } 
//         } 
//     } 
// }






// int som_save(const SOM *s, const char *path)
// { 
//     FILE *f=fopen(path,"w"); 
    
//     if(!f) 
//         return 0; 
    
//     fprintf(f, "%d %d", s->nodes, s->dim); 
    
//     for(int n=0;n<s->nodes;++n)
//     { 
//         const float *w = &s->weights[n*s->dim]; 
        
//         for(int d=0; d<s->dim; ++d)
//         {
//             if(d) 
//                 fputc(' ',f); 
            
//             fprintf(f, "%g", w[d]); } fputc(' ', f); 
//         } 
//         fclose(f); 
    
//     return 1; 
// }






// SOM *som_load(const char *path)
// {
//      FILE *f=fopen(path, "r"); 
     
//      if(!f) 
//         return NULL; 
        
//     int nodes, dim; 
    
//     if(fscanf(f, "%d %d", &nodes, &dim) != 2)
//     { 
//         fclose(f); 
        
//         return NULL; 
//     } 
    
//     SOM *s=(SOM*)malloc(sizeof(SOM)); 
//     s->side = (int)round(sqrt((double)nodes)); 
    
//     if(s->side * s->side != nodes) 
//         s->side = nodes; s->nodes = nodes; 
//         s->dim = dim; s->weights = (float*)malloc(sizeof(float)*nodes*dim); 
        
//     if(!s->weights)
//     { 
//         free(s); 
//         fclose(f); 
        
//         return NULL; 
//     } 
    
//     for(int n=0;n<nodes;++n) 
//         for(int d=0; d<dim; ++d) 
//             if(fscanf(f, " %f", &s->weights[n*dim + d]) != 1)
//             {
//                  free(s->weights); free(s); fclose(f); 
                 
//                  return NULL; 
//             }
//             fclose(f); 
            
//     return s; 
// }





// /* --- Labels: mapping node->string --- */
// char **labels_alloc(int nodes)
// { 
//     char **L = (char**)malloc(sizeof(char*)*nodes); 
    
//     for(int i=0;i<nodes;++i) 
//         L[i]=NULL; 
        
//         return L; 
// }



// void labels_free(char **L, int nodes)
// {
//     if(!L) 
//         return; 
        
//     for(int i=0;i<nodes;++i) 
//         if(L[i]) 
//             free(L[i]); 
            
//     free(L); 
// }





// int labels_save(char **L, int nodes, const char *path)
// {
//     FILE *f=fopen(path,"w"); 
    
//     if(!f) 
//         return 0; 
        
        
//     for(int i=0;i<nodes;++i) 
//         fprintf(f, "%s", L[i]?L[i]:""); 
    
//     fclose(f); 

//     return 1; 
// }





// char **labels_load(const char *path, int nodes)
// { 
//     FILE *f=fopen(path,"r"); 
    
//     if(!f) 
//         return NULL; 
        
//     char **L=labels_alloc(nodes); 
//     char buf[1024]; 
//     int i=0; 
    
//     while(i<nodes && fgets(buf, sizeof(buf), f))
//     { 
//         size_t Ls=strlen(buf); 
        
//         while(Ls>0 && (buf[Ls-1]==' '||buf[Ls-1]==' ')) 
//             buf[--Ls]=' '; L[i] = strdup(buf); ++i; 
//     } 
//     fclose(f); 
    
//     return L; 
// }








// /* --- Create dataset of tiles (16x16 default) --- */
// float *create_tile_dataset(unsigned char *img, int w, int h, int ch, int tile_w, int tile_h, int *out_tiles_x, int *out_tiles_y, int *out_num_tiles)
// { 
//     int tiles_x = w / tile_w; 
//     int tiles_y = h / tile_h; 
//     int num = tiles_x * tiles_y; 
//     int dim = tile_w * tile_h; 
//     float *data = (float*)malloc(sizeof(float)*num*dim); 
    
//     if(!data) 
//         return NULL; 
        
//     int t=0; 
    
//     for(int ty=0; ty<tiles_y; ++ty)
//     { 
//         for(int tx=0; tx<tiles_x; ++tx)
//         { 
//             int px = tx*tile_w, py = ty*tile_h; 
//             float *vec = &data[t*dim]; 
            
//             tile_to_vector(img,w,h,ch,px,py,tile_w,tile_h,vec); 
            
//             ++t; 
//         } 
//     } 
//     *out_tiles_x = tiles_x; *out_tiles_y = tiles_y; 
//     *out_num_tiles = num; 
    
//     return data; 
// }







// /* Print ASCII preview of a tile (threshold 0.5 -> '#') */
// void print_tile_ascii(const float *vec, int tw, int th)
// { 
//     for(int y=0;y<th;++y)
//     { 
//         for(int x=0;x<tw;++x)
//         { 
//             float v = vec[y*tw + x]; 
            
//             putchar(v > 0.5f ? '#' : '.'); 
//         } 
//         putchar(' ');
//      } 
// }







// /* Interactive labeling: shows tile ascii and prompts for label. Builds labels per node by first-seen or majority. */
// void interactive_labeling(SOM *som, float *dataset, int num_tiles, int dim, int tiles_x, int tiles_y, int tile_w, int tile_h, char **labels_out, const char *out_labels_path)
// {
//     if(!som || !dataset) 
//         return;

//     printf("Entering interactive labeling mode. For each tile you will be shown a small ASCII preview.");
//     printf("Type a label string and press Enter to assign to this BMU. Empty input skips.");
//     printf("To quit labeling early type :q and Enter.");

//     /* mapping node -> assigned label (first assignment wins) */
//     for(int t=0;t<num_tiles;++t)
//     { 
//         const float *v = &dataset[t*dim]; 
//         int b = som_bmu(som, v);

//         if(labels_out[b]) 
//             continue;                               /* already labeled */
//         int tx = t % tiles_x, 
//             ty = t / tiles_x;

//         printf("Tile %d (grid %d,%d) -> BMU node %d", t, tx, ty, b);
//         print_tile_ascii(v, tile_w, tile_h);
//         printf("Label> ");


//         char line[256]; 
        
//         if(!fgets(line, sizeof(line), stdin))
//         { 
//             printf("EOF"); 
            
//             break; 
//         }
//         /* trim */ 
//         size_t L = strlen(line); 
        
//         while(L>0 && (line[L-1]==' ' || line[L-1]==' ')) 
//             line[--L]=' ';
//         if(strcmp(line, ":q") == 0)
//         { 
//             printf("Quitting labeling early."); 
//                 break; 
//         }
//         if(L == 0)
//         { 
//             /* skip */ 
//             continue; 
//         }
//         labels_out[b] = strdup(line);

//         printf("Assigned label '%s' to node %d", line, b);
//     }
//     /* Save labels */
//     if(out_labels_path)
//     { 
//         if(labels_save(labels_out, som->nodes, out_labels_path)) 
//             printf("Saved labels to %s", out_labels_path); 
//         else 
//             fprintf(stderr, "Failed to save labels to %s", out_labels_path); 
//     }
// }







// /* Write OCR output (labels or node index) */
// int write_ocr_output(const char *path, int tiles_x, int tiles_y, const int *bmu_indices, char **labels)
// { 
//     FILE *f=fopen(path,"w"); 
    
//     if(!f) 
//         return 0; 
    
//     for(int y=0;y<tiles_y;++y)
//     { 
//         for(int x=0;x<tiles_x;++x)
//         { 
//             int idx=y*tiles_x+x; 
//             int node=bmu_indices[idx]; 
            
//             if(labels && labels[node]) 
//                 fprintf(f, "%s", labels[node]); 
//             else 
//                 fprintf(f, "%d", node); 
                
//             if(x<tiles_x-1) 
//                 fputc(' ', f); 
//         } 
//         fputc(' ', f); 
//     } 
//     fclose(f); 

//     return 1; 
// }








// /* --- CLI usage --- */
// void print_usage(const char *p)
// { 
//     printf("SOM OCR Extended (interactive labeling)"); 
//     printf("Usage: %s --image <file> [options]", p); 
//     printf("Options: "); 
//     printf("  --image <file>       input image"); 
//     printf("  --tile <n>           tile size (default 16)"); 
//     printf("  --somside <n>        som side (default %d)", DEFAULT_SOM_SIDE); 
//     printf("  --train              train SOM from tiles"); 
//     printf("  --epochs <n>         training epochs"); 
//     printf("  --somout <file>      save SOM weights"); 
//     printf("  --somload <file>     load SOM weights"); 
//     printf("  --labels <file>      labels file to load (or to save after interactive)"); 
//     printf("  --label-interactive <out_labels.txt>  enter interactive labeling and save labels"); 
//     printf("  --out <file>         OCR output file (default %s)", DEFAULT_OUTFILE); 
// }








// /* --- main --- */
// int main(int argc, char **argv)
// { 
//     if(argc<2)
//     { 
//         print_usage(argv[0]); 
        
//         return 0; 
//     } 
    
//     srand((unsigned)time(NULL)); 
    
//     const char *image_path=NULL; 
    
//     int tile_size=DEFAULT_TILE; 
//     int som_side=DEFAULT_SOM_SIDE; 
//     int do_train=0; 
//     int epochs=DEFAULT_EPOCHS; 
//     const char *som_out=NULL; 
//     const char *som_load_path=NULL; 
//     const char *labels_file=NULL; 
//     const char *interactive_labels_out=NULL; 
//     const char *out_file=DEFAULT_OUTFILE; 
    
//     for(int i=1;i<argc;++i)
//     { 
//         if(strcmp(argv[i], "--image")==0 && i+1<argc) 
//             image_path=argv[++i]; 
//         else if(strcmp(argv[i], "--tile")==0 && i+1<argc) 
//             tile_size=atoi(argv[++i]); 
//         else if(strcmp(argv[i], "--somside")==0 && i+1<argc) 
//             som_side=atoi(argv[++i]); 
//         else if(strcmp(argv[i], "--train")==0) 
//             do_train=1; 
//         else if(strcmp(argv[i], "--epochs")==0 && i+1<argc) 
//             epochs=atoi(argv[++i]); 
//         else if(strcmp(argv[i], "--somout")==0 && i+1<argc) 
//             som_out=argv[++i]; 
//         else if(strcmp(argv[i], "--somload")==0 && i+1<argc)
//         { 
//             som_load_path = argv[++i];
//         }
//         else if(strcmp(argv[i], "--labels")==0 && i+1<argc) 
//             labels_file=argv[++i]; 
//         else if(strcmp(argv[i], "--label-interactive")==0 && i+1<argc) 
//             interactive_labels_out=argv[++i]; 
//         else if(strcmp(argv[i], "--out")==0 && i+1<argc) 
//             out_file=argv[++i]; 
//         else 
//         { 
//             fprintf(stderr, "Unknown arg: %s", argv[i]); 
//             print_usage(argv[0]); 
            
//             return 1; 
//         } 
//     }

//     if(!image_path)
//     { 
//         fprintf(stderr, "No image specified."); 
//         print_usage(argv[0]); 
        
//         return 1; 
//     }
//     int img_w,img_h,img_ch; 
//     unsigned char *img = load_image(image_path, &img_w, &img_h, &img_ch); 
    
//     if(!img) 
//         return 2; 
    
//     printf("Loaded image: %s (%dx%d ch=%d)", image_path, img_w, img_h, img_ch);

//     if(tile_size <= 0) 
//         tile_size = DEFAULT_TILE; 
//     if(tile_size > img_w || tile_size > img_h)
//     { 
//         fprintf(stderr, "Tile size too large"); stbi_image_free(img); 
        
//         return 3; 
//     }
//     int tiles_x, tiles_y, num_tiles; 
//     float *dataset = create_tile_dataset(img, img_w, img_h, img_ch, tile_size, tile_size, &tiles_x, &tiles_y, &num_tiles); 
    
//     if(!dataset)
//     { 
//         fprintf(stderr, "Failed to create tiles"); stbi_image_free(img); 
        
//         return 4; 
//     }

//     printf("Created tiles: %d (%d x %d)", num_tiles, tiles_x, tiles_y);

//     int dim = tile_size * tile_size;
//     SOM *som = NULL;

//     if(som_load)
//     { 
//         som = som_load(som_load); 
        
//     if(!som){ fprintf(stderr, "Failed to load SOM"); 
//         free(dataset); stbi_image_free(img); 
        
//         return 5; 
//     } 
//     if(som->dim != dim)
//     { 
//         fprintf(stderr, "SOM dim mismatch"); 
        
//         som_free(som); free(dataset); 
//         stbi_image_free(img); 
        
//         return 6; 
//     }
//     printf("Loaded SOM (%d nodes)", som->nodes); 
// }
//     else 
//     { 
//         som = som_create(som_side, dim); 
        
//         if(!som)
//         { 
//             fprintf(stderr, "OOM creating SOM"); 
//             free(dataset); stbi_image_free(img); 
            
//             return 7; 
//         } 
//         printf("Created SOM side=%d nodes=%d dim=%d", som->side, som->nodes, som->dim); 
//     }
//     if(do_train)
//     { 
//         printf("Training SOM for %d epochs...", epochs); 
//         som_train(som, dataset, num_tiles, epochs, 0.5f, (float)som->side/2.0f); 
        
//         printf("Training done"); 
        
//         if(som_out)
//         { 
//             if(som_save(som, som_out)) 
//                 printf("Saved SOM to %s", som_out); 
//             else fprintf(stderr, "Failed to save SOM"); 
//         } 
//     }
//     char **labels = NULL; 
    
//     if(labels_file)
//     { 
//         labels = labels_load(labels_file, som->nodes); 
        
//     if(!labels) 
//     { 
//         fprintf(stderr, "Warning: couldn't load labels"); 
        
//         labels = labels_alloc(som->nodes); 
//     } 
//     else 
//         printf("Loaded labels from %s", labels_file); 
//     } 
//     else 
//     { 
//         labels = labels_alloc(som->nodes); 
//     }
//     /* interactive labeling */
//     if(interactive_labels_out)
//     { 
//         interactive_labeling(som, dataset, num_tiles, dim, tiles_x, tiles_y, tile_size, tile_size, labels, interactive_labels_out); 
//     }
//     /* compute BMUs */
//     int *bmus = (int*)malloc(sizeof(int)*num_tiles); if(!bmus) 
//     { 
//         fprintf(stderr, "OOM"); 
        
//         labels_free(labels, som->nodes); 
//         som_free(som); free(dataset); 
//         stbi_image_free(img); 
        
//         return 8; 
//     }
//     for(int t=0;t<num_tiles;++t)
//     { 
//         bmus[t] = som_bmu(som, &dataset[t*dim]); 
//     }
//     if(write_ocr_output(out_file, tiles_x, tiles_y, bmus, labels)) 
//         printf("Wrote OCR output to %s", out_file); 
//     else 
//         fprintf(stderr, "Failed to write OCR output");

//     /* cleanup */
//     free(bmus); labels_free(labels, som->nodes); 
//     som_free(som); free(dataset); 
//     stbi_image_free(img); return 0; 
// }
