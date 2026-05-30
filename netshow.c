/*
 netshow_sdl.c
 Modern SDL2 replacement for the old BGI-based netshow.c
 + Mouse interaction: click activation cells to view weights in a right-side detail panel.
 Target: Intel MacBook Pro running macOS Sequoia (Metal renderer)

 Build:
   clang -O2 -Wall netshow.c -o netshow_sdl `sdl2-config --cflags --libs` -lSDL2_ttf
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

// #include "graphnet.h"
// #include "vector.h"
// #include "kohonen.h"

#include <SDL2/SDL.h>
#include <SDL2/SDL_ttf.h>
#include <dirent.h>
#include <sys/stat.h>

#include "som_bridge.h"
#include "som_shm.h"



/* small macros */
#ifndef MAX
#define MAX(a,b) (( (a) > (b) ) ? (a) : (b))
#endif
#ifndef MIN
#define MIN(a,b) (( (a) < (b) ) ? (a) : (b))
#endif


/* --------
   If you already have your SOM arrays (out0, out2, Weights, and
   the parameters Side, nInputNodes, nOutputNodes, nPatterns),
   compile with -DUSE_REAL_DATA and link these symbols from your project.

   Otherwise the demo will generate synthetic data so the program runs standalone.
   -------- */

#ifdef USE_REAL_DATA
/* expected external symbols from your SOM code */
extern int Side;               /* side length of the 2D output grid */
extern int nInputNodes;
extern int nOutputNodes;
extern int nPatterns;
extern float **out0;           /* out0[pattern][inputDim]  (input patterns) */
extern float **out2;           /* out2[pattern][outputNodes] (activation outputs) */
extern float **Weights;        /* Weights[nodeIndex][inputDim] */
extern int q;                  /* current epoch */
extern int nlterations;
#else
/* Demo/synthesized data for standalone run */
static int Side = 8;
static int nInputNodes = 6;
static int nOutputNodes;
static int nPatterns = 16;
static float **out0;
static float **out2;
static float **Weights;
static int q = 0;



/* Generate synthetic demo data */
static void gen_demo_data(void)
{
    int p, i, node;
    nOutputNodes = Side * Side;

    out0 = (float**)malloc(sizeof(float*) * nPatterns);
    out2 = (float**)malloc(sizeof(float*) * nPatterns);
    Weights = (float**)malloc(sizeof(float*) * nOutputNodes);
    srand((unsigned)time(NULL));

    for (p = 0; p < nPatterns; p++) 
    {
        out0[p] = (float*)malloc(sizeof(float) * nInputNodes);
        out2[p] = (float*)malloc(sizeof(float) * nOutputNodes);

        for (i = 0; i < nInputNodes; i++)
            out0[p][i] = (float)rand() / (float)RAND_MAX;
    }

    for (node = 0; node < nOutputNodes; node++) 
    {
        Weights[node] = (float*)malloc(sizeof(float) * nInputNodes);

        for (i = 0; i < nInputNodes; i++)
            Weights[node][i] = (float)rand() / (float)RAND_MAX;
    }

    /* fake activations: similarity-based softmax */
    for (p = 0; p < nPatterns; p++) 
    {
        float sum = 0.0f;

        for (node = 0; node < nOutputNodes; node++) 
        {
            float d = 0.0f;

            for (i = 0; i < nInputNodes; i++) 
            {
                float diff = out0[p][i] - Weights[node][i];

                d += diff * diff;
            }

            out2[p][node] = expf(-d * 5.0f);

            sum += out2[p][node];
        }
        
        for (node = 0; node < nOutputNodes; node++)
            out2[p][node] /= (sum + 1e-12f);
    }
}
#endif

/* ---------- UI state ---------- */
static int displaypattern = 0;
static int displaymode_tabulate = 0;   /* numeric display ON/OFF */
static int displaymode_winner = 0;     /* winner-only ON/OFF */
static int displaymode_selectpattern = 1; /* selected pattern or aggregate */

/* mouse selection state */
static int selected_node = -1; /* index of node selected via mouse, -1 none */

/* SDL window layout */
#define WINDOW_W 1200
#define WINDOW_H 720

/* Panel rectangles
   We reserve right column for Input Pattern (top) and Detail Panel (bottom).
   Activation map occupies left top. Weights map remains in bottom-left.
*/
static SDL_Rect rect_activation;
static SDL_Rect rect_input;

/* bottom area split: left for weights map, right for detail panel */
static SDL_Rect rect_weights;
static SDL_Rect rect_detail;

/* current window size (updated on resize) */
static int win_w = WINDOW_W;
static int win_h = WINDOW_H;

/* recompute panel rectangles for given window size */
static void update_layout(int w, int h)
{
    win_w = w; win_h = h;
    rect_activation.x = 0;
    rect_activation.y = 0;
    rect_activation.w = w / 2;
    rect_activation.h = h / 2;

    rect_input.x = rect_activation.w;
    rect_input.y = 0;
    rect_input.w = w - rect_input.x;
    rect_input.h = h / 2;

    rect_weights.x = 0;
    rect_weights.y = h / 2;
    rect_weights.w = (w * 2) / 3;
    rect_weights.h = h - rect_weights.y;

    rect_detail.x = rect_weights.w;
    rect_detail.y = h / 2;
    rect_detail.w = w - rect_detail.x;
    rect_detail.h = h - rect_detail.y;
}

/* Try to find a TTF font by scanning a few system directories (non-recursive). */
static char *find_font_ttf(void)
{
    const char *dirs[] = {
        "/Library/Fonts",
        "/System/Library/Fonts",
        "/System/Library/Fonts/Supplemental",
        NULL
    };
    for (int di = 0; dirs[di] != NULL; di++) 
    {
        DIR *d = opendir(dirs[di]);
        if (!d) 
            continue;

        struct dirent *ent;

        while ((ent = readdir(d)) != NULL) 
        {
            const char *name = ent->d_name;

            size_t n = strlen(name);

            if (n > 4) 
            {
                const char *ext = name + n - 4;

                if (strcasecmp(ext, ".ttf") == 0 || strcasecmp(ext, ".otf") == 0) 
                {
                    /* construct full path */
                    size_t len = strlen(dirs[di]) + 1 + n + 1;

                    char *path = (char*)malloc(len);

                    if (!path) 
                    { 
                        closedir(d); 
                        
                        return NULL; 
                    }

                    snprintf(path, len, "%s/%s", dirs[di], name);

                    closedir(d);


                    return path;
                }
            }
        }
        closedir(d);
    }
    return NULL;
}






/* Drawing helper - renders UTF8 text using TTF font */
static void draw_text(SDL_Renderer *r, TTF_Font *font, const char *txt, int x, int y)
{
    if (!font || !txt) 
        return;


    SDL_Color c = { 230, 230, 230, 255 };
    SDL_Surface *s = TTF_RenderUTF8_Blended(font, txt, c);


    if (!s) 
        return;


    SDL_Texture *t = SDL_CreateTextureFromSurface(r, s);

    if (!t) 
    { 
        SDL_FreeSurface(s); 
        
        return; 
    }

    SDL_Rect dst = { x, 
                     y, 
                     s->w, 
                     s->h };

    SDL_FreeSurface(s);
    SDL_RenderCopy(r, t, NULL, &dst);
    SDL_DestroyTexture(t);
}

/* Forward declarations */
static void render_activation(SDL_Renderer *ren, TTF_Font *font);
static void render_input_pattern(SDL_Renderer *ren, TTF_Font *font);
static void render_weights(SDL_Renderer *ren, TTF_Font *font);
static void render_detail_panel(SDL_Renderer *ren, TTF_Font *font);

/* Render activation map (Hinton-like) */
static void render_activation(SDL_Renderer *ren, TTF_Font *font)
{
    int w = rect_activation.w, h = rect_activation.h;
    int left = rect_activation.x, top = rect_activation.y;
    int node_count = Side * Side;

    /* compute activation vector according to modes */
    float *activation = (float*)malloc(sizeof(float) * node_count);

    if (!activation) 
        return;

    float Vmax = 0.0f, 
         Vmin = 0.0f;
    int i;


    if (displaymode_selectpattern) 
    {
        /* single pattern */
        for (i = 0; i < node_count; i++) 
        {
            activation[i] = out2[displaypattern][i];

            if (i == 0 || activation[i] > Vmax) 
                Vmax = activation[i];

            if (i == 0 || activation[i] < Vmin) 
                Vmin = activation[i];
        }
        if (displaymode_winner) 
        {
            int winner = 0;
            for (i = 1; i < node_count; i++)
                if (activation[i] > activation[winner]) 
                    winner = i;

            for (i = 0; i < node_count; i++) 
                activation[i] = (i == winner) ? Vmax : 0.0f;
        }
    } 
    else 
    {
        /* aggregate across patterns */
        for (i = 0; i < node_count; i++) 
            activation[i] = 0.0f;


        if (displaymode_winner) 
        {
            for (int p = 0; p < nPatterns; p++) 
            {
                int widx = 0;

                for (i = 1; i < node_count; i++)
                    if (out2[p][i] > out2[p][widx]) widx = i;

                activation[widx] += 1.0f;
            }
        } 
        else 
        {
            for (int p = 0; p < nPatterns; p++)
                for (i = 0; i < node_count; i++)
                    activation[i] += out2[p][i];
        }
        for (i = 0; i < node_count; i++) 
        {
            if (i == 0 || activation[i] > Vmax) 
                Vmax = activation[i];

            if (i == 0 || activation[i] < Vmin) 
                Vmin = activation[i];
        }
    }


    /* draw background */
    SDL_SetRenderDrawColor(ren, 18, 18, 18, 255);
    SDL_RenderFillRect(ren, &rect_activation);


    /* title */
    char titlebuf[256];
    snprintf(titlebuf, sizeof(titlebuf), "Activations  (Pattern %d)  Epoch %d/%d   Mode: %s %s",
             displaypattern, q, som_bridge_get_nlterations(),
             displaymode_selectpattern ? "Selected" : "All",
             displaymode_winner ? "Winner" : "AllNodes");
    draw_text(ren, font, titlebuf, left + 6, top + 6);


    int margin_top = 30;
    int grid_w = w - 12;
    int grid_h = h - margin_top - 8;
    int cell_w = (Side > 0) ? MAX(1, grid_w / Side) : 1;
    int cell_h = (Side > 0) ? MAX(1, grid_h / Side) : 1;


    for (int gy = 0; gy < Side; gy++) 
    {
        for (int gx = 0; gx < Side; gx++) 
        {
            int idx = gy * Side + gx;
            float v = activation[idx];
            float norm = 0.0f;


            if (Vmax != Vmin) 
                norm = (v - Vmin) / (Vmax - Vmin);
            else 
                norm = (Vmax == 0.0f) ? 0.0f : 1.0f;

            if (norm < 0.0f) 
                norm = 0.0f;

            if (norm > 1.0f) 
                norm = 1.0f;

            int cx = left + 6 + gx * cell_w;
            int cy = top + margin_top + gy * cell_h;
            int box_w = (int)(cell_w * sqrtf(norm));
            int box_h = (int)(cell_h * sqrtf(norm));
            int bx = cx + (cell_w - box_w) / 2;
            int by = cy + (cell_h - box_h) / 2;

            SDL_Rect rcell = { cx, 
                               cy, 
                               MAX(1, cell_w - 2), 
                               MAX(1, cell_h - 2) };

            SDL_SetRenderDrawColor(ren, 80, 80, 80, 255);
            SDL_RenderDrawRect(ren, &rcell);



            if (box_w > 0 && box_h > 0) 
            {
                SDL_Rect box = { bx, 
                                 by, 
                                 MAX(1, box_w - 1), 
                                 MAX(1, box_h - 1) };

                int col = (int)(180.0f * norm) + 50;
                if (col > 255) col = 255;

                SDL_SetRenderDrawColor(ren, col, 120, 255 - col, 255);
                SDL_RenderFillRect(ren, &box);
            }


            /* highlight if selected */
            if (selected_node == idx) 
            {
                SDL_Rect highlight = { cx - 2, 
                                       cy - 2, 
                                       MAX(3, cell_w), 
                                       MAX(3, cell_h) };

                SDL_SetRenderDrawColor(ren, 255, 220, 64, 200);
                SDL_RenderDrawRect(ren, &highlight);


                /* thicker highlight (draw twice) */
                SDL_Rect highlight2 = { cx - 3, 
                                        cy - 3, 
                                        MAX(5, cell_w + 2), 
                                        MAX(5, cell_h + 2) };

                SDL_RenderDrawRect(ren, &highlight2);
            }


            if (displaymode_tabulate) 
            {
                char buf[32];

                snprintf(buf, sizeof(buf), "%.2f", v);

                draw_text(ren, font, buf, cx + 2, cy + 2);
            }
        }
    }

    free(activation);
}






/* Render input pattern (out0[displaypattern]) as vertical bars */
static void render_input_pattern(SDL_Renderer *ren, TTF_Font *font)
{
    SDL_SetRenderDrawColor(ren, 20, 20, 30, 255);
    SDL_RenderFillRect(ren, &rect_input);

    char title[128];

    snprintf(title, sizeof(title), "Input Pattern %d / %d", displaypattern, nPatterns);
    
    draw_text(ren, font, title, rect_input.x + 6, rect_input.y + 6);

    int left = rect_input.x + 6;
    int top = rect_input.y + 36;
    int avail_h = rect_input.h - 42;
    int bar_h = (nInputNodes > 0) ? MAX(10, avail_h / nInputNodes) : 10;

    for (int i = 0; i < nInputNodes; i++) 
    {
        float v = out0[displaypattern][i];

        if (v < 0.0f) 
            v = 0.0f;

        if (v > 1.0f) 
            v = 1.0f;

        
        int bw = (int)((rect_input.w - 12) * v);

        SDL_Rect outline = { left, 
                             top + i * bar_h, 
                             rect_input.w - 12, 
                             bar_h - 6 };
        SDL_SetRenderDrawColor(ren, 60, 60, 60, 255);
        SDL_RenderDrawRect(ren, &outline);


        SDL_Rect fill = { left + 2, 
                         top + i * bar_h + 2, 
                         MAX(1, bw - 4), 
                         bar_h - 10 };
        SDL_SetRenderDrawColor(ren, 100, 200, 120, 255);
        SDL_RenderFillRect(ren, &fill);


        char buf[64];

        snprintf(buf, sizeof(buf), "Dim %d: %.3f", i, v);

        draw_text(ren, font, buf, left + 4, top + i * bar_h - 2);
    }
}






/* Render weights map (bottom-left) */
static void render_weights(SDL_Renderer *ren, TTF_Font *font)
{
    SDL_SetRenderDrawColor(ren, 24, 24, 24, 255);
    SDL_RenderFillRect(ren, &rect_weights);

    draw_text(ren, font, "Weights Map (click activation map to view detail)", rect_weights.x + 6, rect_weights.y + 6);

    int area_left = rect_weights.x + 6;
    int area_top = rect_weights.y + 30;
    int area_w = rect_weights.w - 12;
    int area_h = rect_weights.h - 36;

    int cols = Side;
    int rows = Side;
    int cell_w = (cols > 0) ? MAX(12, area_w / cols) : 12;
    int cell_h = (rows > 0) ? MAX(12, area_h / rows) : 12;

    for (int r = 0; r < rows; r++) 
    {
        for (int c = 0; c < cols; c++) 
        {
            int idx = r * cols + c;
            int px = area_left + c * cell_w;
            int py = area_top + r * cell_h;


            SDL_Rect box = { px, 
                             py, 
                             cell_w - 4, 
                             cell_h - 4
            };
            SDL_SetRenderDrawColor(ren, 50, 50, 50, 255);
            SDL_RenderDrawRect(ren, &box);


            /* mini glyph inside box */
            if (nInputNodes <= 8) 
            {
                int gap = 2;
                int try_wpw = (box.w - (nInputNodes + 1) * gap) / (nInputNodes ? nInputNodes : 1);
                int wpw = MAX(1, try_wpw);


                for (int d = 0; d < nInputNodes; d++) 
                {
                    float val = Weights[idx][d];

                    if (val < 0.0f) 
                        val = 0.0f;

                    if (val > 1.0f) 
                        val = 1.0f;


                    int gx = px + gap + d * (wpw + gap);
                    int gy = py + 2;
                    int gh = box.h - 6;
                    int gw = wpw;


                    SDL_Rect g = { gx, 
                                   gy + (int)((1.0f - val) * (gh - 2)), 
                                   gw, 
                                   MAX(2, (int)(val * (gh - 2))) 
                    };
                    SDL_SetRenderDrawColor(ren, (int)(120 + val * 120), (int)(80 + val * 120), (int)(200 - val * 120), 255);
                    SDL_RenderFillRect(ren, &g);
                }
            } 
            else 
            {
                int gx = px + 4;
                int gy = py + 4;
                int gw = box.w - 8;
                int gh = box.h - 8;

                for (int d = 0; d < nInputNodes; d++) 
                {
                    float val = Weights[idx][d];

                    if (val < 0.0f) 
                        val = 0.0f;

                    if (val > 1.0f) 
                        val = 1.0f;

                    int x = gx + (int)((float)d / nInputNodes * gw);


                    SDL_Rect seg = { x, 
                                     gy, 
                                     MAX(1, gw / (nInputNodes ? nInputNodes : 1)), 
                                     gh 
                    };
                    SDL_SetRenderDrawColor(ren, (int)(val * 255), (int)((1.0f - val) * 255), 120, 255);
                    SDL_RenderFillRect(ren, &seg);
                }
            }
        }
    }
}

/* Render detail panel for the selected node */
static void render_detail_panel(SDL_Renderer *ren, TTF_Font *font)
{
    SDL_SetRenderDrawColor(ren, 18, 20, 22, 255);
    SDL_RenderFillRect(ren, &rect_detail);

    draw_text(ren, font, "Node Detail Panel (click an activation cell)", rect_detail.x + 6, rect_detail.y + 6);

    if (selected_node < 0 || selected_node >= Side * Side) 
    {
        draw_text(ren, font, "No node selected", rect_detail.x + 6, rect_detail.y + 36);

        return;
    }

    int node = selected_node;
    int gx = node % Side;
    int gy = node / Side;

    /* activation value for current pattern or aggregated depending on mode */
    float activation_value = 0.0f;

    if (displaymode_selectpattern) 
    {
        activation_value = out2[displaypattern][node];
    } 
    else 
    {
        /* sum or winner-count depending on mode */
        if (displaymode_winner) 
        {
            int count = 0;

            for (int p = 0; p < nPatterns; p++) 
            {
                int widx = 0;

                for (int i = 1; i < Side * Side; i++)
                    if (out2[p][i] > out2[p][widx]) widx = i;

                if (widx == node) 
                    count++;
            }

            activation_value = (float)count;
        } 
        else 
        {
            float sum = 0.0f;

            for (int p = 0; p < nPatterns; p++)
                sum += out2[p][node];

            activation_value = sum;
        }
    }

    char header[128];
    snprintf(header, sizeof(header), "Node (%d, %d)  Index: %d   Activation: %.4f",
             gx, gy, node, activation_value);

    draw_text(ren, font, header, rect_detail.x + 6, rect_detail.y + 36);

    /* draw weight bars and numeric values */
    int left = rect_detail.x + 6;
    int top = rect_detail.y + 64;
    int avail_w = rect_detail.w - 12;
    int row_h = 18;
    int show_count = nInputNodes;
    int max_rows_that_fit = (rect_detail.h - (top - rect_detail.y) - 12) / row_h;

    if (show_count > max_rows_that_fit) 
        show_count = max_rows_that_fit;                                             /* clamp */


    /* compute max weight for scale (0..1 expected for demo; handle otherwise) */
    float vmax = 0.0f;

    for (int d = 0; d < nInputNodes; d++) 
    {
        float v = Weights[node][d];

        if (d == 0 || v > vmax) 
            vmax = v;
    }
    if (vmax <= 0.0f) 
        vmax = 1.0f;

    for (int d = 0; d < show_count; d++) 
    {
        float v = Weights[node][d];
        float norm = v / vmax;

        if (norm < 0.0f) 
            norm = 0.0f;

        if (norm > 1.0f) 
            norm = 1.0f;

        int bar_area = MAX(32, avail_w - 180);
        int bar_w = (int)(bar_area * norm);                                     /* leave space for label/number */
        int row_y = top + d * row_h;

        /* label */
        char lab[64];
        snprintf(lab, sizeof(lab), "W[%d]:", d);

        draw_text(ren, font, lab, left + 2, row_y + 2);


        /* number */
        char num[64];
        snprintf(num, sizeof(num), "%.4f", v);

        draw_text(ren, font, num, left + avail_w - 110, row_y + 2);



        /* bar background */
        SDL_Rect brow = { left + 60, 
                          row_y + 4, 
                          bar_area, 
                          row_h - 8 
        };
        SDL_SetRenderDrawColor(ren, 40, 40, 40, 255);
        SDL_RenderFillRect(ren, &brow);


        /* bar fill */
        SDL_Rect bfill = { left + 60, 
                          row_y + 4, 
                          MAX(2, bar_w), 
                          row_h - 8 
        };
        SDL_SetRenderDrawColor(ren, (int)(120 + norm * 120), (int)(80 + norm * 120), (int)(200 - norm * 120), 255);
        SDL_RenderFillRect(ren, &bfill);
    }

    if (nInputNodes > show_count) 
    {
        char more[64];
        snprintf(more, sizeof(more), "... (%d more weights)", nInputNodes - show_count);

        draw_text(ren, font, more, left + 6, rect_detail.y + rect_detail.h - 24);
    }
}

/* Map mouse coordinates to an activation grid cell index if within rect_activation.
   Returns node index or -1 if outside. */
static int pick_activation_cell(int mx, int my)
{
    if (mx < rect_activation.x || mx >= rect_activation.x + rect_activation.w || my < rect_activation.y || my >= rect_activation.y + rect_activation.h)

        return -1;

    int left = rect_activation.x;
    int top = rect_activation.y;
    int margin_top = 30;
    int grid_w = rect_activation.w - 12;
    int grid_h = rect_activation.h - margin_top - 8;
    int cell_w = (Side > 0) ? MAX(1, grid_w / Side) : 1;
    int cell_h = (Side > 0) ? MAX(1, grid_h / Side) : 1;

    int relx = mx - (left + 6);
    int rely = my - (top + margin_top);


    if (relx < 0 || rely < 0) 
        return -1;

    int gx = relx / cell_w;
    int gy = rely / cell_h;

    if (gx < 0 || gx >= Side || gy < 0 || gy >= Side) 
        return -1;

    return gy * Side + gx;
}




/* Handle keys */
static void handle_keydown(SDL_Keysym keysym)
{
    switch (keysym.sym) 
    {
        case SDLK_t:
            displaymode_tabulate = !displaymode_tabulate;
            break;
        case SDLK_p:
            displaymode_selectpattern = 1;
            displaypattern = (displaypattern + 1) % nPatterns;
            break;
        case SDLK_EQUALS:
        case SDLK_PLUS:
        case SDLK_KP_PLUS:
            displaypattern = (displaypattern + 1) % nPatterns;
            break;
        case SDLK_MINUS:
        case SDLK_KP_MINUS:
            displaypattern = (displaypattern - 1 + nPatterns) % nPatterns;
            break;
        case SDLK_w:
            displaymode_winner = !displaymode_winner;
            break;
        case SDLK_a:
            displaymode_selectpattern = !displaymode_selectpattern;
            break;
        default:
            break;
    }
}







int main(int argc, char **argv)
{
    const char *shm_name = NULL;

    for (int ai = 1; ai < argc; ++ai) 
    {
        if (strcmp(argv[ai], "-shm") == 0 && ai + 1 < argc) 
        { 
            shm_name = argv[ai+1]; 
            
            break; 
        }
    }

    /* If a shared-memory name was provided, try to open it and consume live state.
     * Otherwise fall back to demo data. */
    struct som_shm_hdr *shm_hdr = NULL;
    float *shm_data = NULL;
    size_t shm_size = 0;
    float *shm_out0 = NULL, *shm_out2 = NULL, *shm_wts = NULL;
    int use_shm = 0;


    if (shm_name) 
    {
        if (som_shm_consumer_open(shm_name, &shm_hdr, &shm_data, &shm_size) == 0) 
        {
            /* allocate local flat buffers sized from header */
            int Side_sh = shm_hdr->Side;
            int nInput_sh = shm_hdr->nInputNodes;
            int nOutput_sh = shm_hdr->nOutputNodes;
            int nPatterns_sh = shm_hdr->nPatterns;
            size_t out0_count = (size_t)nPatterns_sh * nInput_sh;
            size_t out2_count = (size_t)nPatterns_sh * nOutput_sh;
            size_t wts_count  = (size_t)nOutput_sh * nInput_sh;
            shm_out0 = (float*)malloc(out0_count * sizeof(float));
            shm_out2 = (float*)malloc(out2_count * sizeof(float));
            shm_wts  = (float*)malloc(wts_count  * sizeof(float));


            if (shm_out0 && shm_out2 && shm_wts) 
            {
                use_shm = 1;

                /* initialize net parameters to match shm header */
                Side = Side_sh; nInputNodes = nInput_sh; nOutputNodes = nOutput_sh; nPatterns = nPatterns_sh;


                /* allocate matrix storage consumed by renderer */
                out0 = (float**)malloc(sizeof(float*) * nPatterns);
                out2 = (float**)malloc(sizeof(float*) * nPatterns);
                Weights = (float**)malloc(sizeof(float*) * nOutputNodes);


                for (int p = 0; p < nPatterns; ++p) 
                {
                    out0[p] = (float*)malloc(sizeof(float) * nInputNodes);
                    out2[p] = (float*)malloc(sizeof(float) * nOutputNodes);
                }
                for (int n = 0; n < nOutputNodes; ++n) 
                {
                    Weights[n] = (float*)malloc(sizeof(float) * nInputNodes);
                }
                /* set bridge iterations from header
                 * (will be refreshed each successful read) */
                som_bridge_set_nlterations(shm_hdr->nlterations);

            } else 
            {
                /* allocation failed: cleanup and fall back */
                if (shm_out0) 
                    free(shm_out0); 
                
                
                if (shm_out2) 
                    free(shm_out2); 


                if (shm_wts) 
                    free(shm_wts);


                som_shm_consumer_close(shm_name, shm_hdr, shm_data, shm_size);
                
                shm_hdr = NULL; shm_data = NULL; shm_size = 0; shm_name = NULL;
            }
        } 
        else 
        {
            fprintf(stderr, "Warning: couldn't open shm '%s' — falling back to demo data\n", shm_name);
            
            shm_name = NULL;
        }
    }

#ifndef USE_REAL_DATA
    if (!use_shm) gen_demo_data();
#endif

    nOutputNodes = Side * Side;

    if (displaypattern < 0) 
        displaypattern = 0;

    if (displaypattern >= nPatterns) 
        displaypattern = 0;

    if (SDL_Init(SDL_INIT_VIDEO) != 0) 
    {
        fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());

        return 1;
    }
    if (TTF_Init() != 0) 
    {
        fprintf(stderr, "TTF_Init failed: %s\n", TTF_GetError());

        SDL_Quit();

        return 1;
    }

    /* Force Metal renderer on macOS (prevents OpenGL-related Sequoia crashes) */
    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");

    SDL_Window *win = SDL_CreateWindow("Kohonen SOM Visualizer (SDL2 + Metal)",
                                       SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                       WINDOW_W, WINDOW_H, SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE);

    if (!win) 
    {
        fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());

        TTF_Quit();
        
        SDL_Quit();
        
        return 1;
    }

    SDL_Renderer *ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!ren) 
    {
        fprintf(stderr, "SDL_CreateRenderer failed: %s\n", SDL_GetError());
      
        SDL_DestroyWindow(win);
      
        TTF_Quit();
      
        SDL_Quit();
      
        return 1;
    }




    /* Try to discover a TTF font at runtime; fall back to a short candidate list. */
    TTF_Font *font = NULL;

    char *found = find_font_ttf();

    if (found) 
    {
        font = TTF_OpenFont(found, 14);

        if (!font) 
        {
            free(found);

            found = NULL;
        }
    }
    if (!font) 
    {
        const char *font_candidates[] = {
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/SFNSText.ttf",
            "/System/Library/Fonts/SFNSText-Bold.ttf",
            "/System/Library/Fonts/SFNSText-Regular.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
            NULL
        };
        for (int i = 0; font_candidates[i] != NULL; i++) 
        {
            font = TTF_OpenFont(font_candidates[i], 14);

            if (font) break;
        }
    }
    if (!font) 
    {
        fprintf(stderr, "Warning: couldn't load TTF font; text will not render. Install a system font or edit path.\n");
    }
    if (found) 
        free(found);


    /* initialize layout for initial window size */
    update_layout(WINDOW_W, WINDOW_H);

    
    int running = 1;
    SDL_Event ev;


    while (running) 
    {
        while (SDL_PollEvent(&ev)) 
        {
            if (ev.type == SDL_QUIT) running = 0;
            else if (ev.type == SDL_KEYDOWN) 
            {
                if (ev.key.keysym.sym == SDLK_ESCAPE) 
                    running = 0;
                else handle_keydown(ev.key.keysym);
            } 
            else if (ev.type == SDL_WINDOWEVENT) 
            {
                if (ev.window.event == SDL_WINDOWEVENT_RESIZED) 
                {
                    int nw = ev.window.data1;
                    int nh = ev.window.data2;

                    update_layout(nw, nh);
                }
            } 
            else if (ev.type == SDL_MOUSEBUTTONDOWN) 
            {
                if (ev.button.button == SDL_BUTTON_LEFT) 
                {
                    int mx = ev.button.x;
                    int my = ev.button.y;
                    int picked = pick_activation_cell(mx, my);

                    if (picked >= 0) 
                    {
                        selected_node = picked;
                    }
                }
            }
        }

        SDL_SetRenderDrawColor(ren, 10, 10, 10, 255);
        SDL_RenderClear(ren);

        /* If using shared memory, try to read a consistent snapshot each frame. */
        if (use_shm && shm_hdr) 
        {
            if (som_shm_consumer_try_read(shm_hdr, shm_data, shm_out0, shm_out2, shm_wts) != 0) 
            {
                /* successful read: copy flat buffers into 2D arrays used by renderer */
                size_t idx = 0;

                for (int p = 0; p < nPatterns; ++p) 
                {
                    for (int i = 0; i < nInputNodes; ++i) out0[p][i] = shm_out0[idx++];
                }

                idx = 0;

                for (int p = 0; p < nPatterns; ++p) 
                {
                    for (int j = 0; j < nOutputNodes; ++j) out2[p][j] = shm_out2[idx++];
                }

                idx = 0;

                for (int n = 0; n < nOutputNodes; ++n) 
                {
                    for (int i = 0; i < nInputNodes; ++i) Weights[n][i] = shm_wts[idx++];
                }

                /* update bridge iteration counter */
                som_bridge_set_nlterations(shm_hdr->nlterations);
            }
        }

        /* sync lightweight bridge state from kohonen (if linked) */
        som_bridge_sync();

        render_activation(ren, font);
        render_input_pattern(ren, font);
        render_weights(ren, font);
        render_detail_panel(ren, font);

        char help[256];
        snprintf(help, sizeof(help),
             "Click activation cells to inspect node | T:Tabulate %s | P:+/-:Pattern (%d/%d) | W:Winner %s | A:Toggle All/Pattern | Esc:Quit",
             displaymode_tabulate ? "(ON)" : "(OFF)",
             displaypattern, nPatterns,
             displaymode_winner ? "(ON)" : "(OFF)");

        draw_text(ren, font, help, 8, win_h - 22);

        SDL_RenderPresent(ren);

        SDL_Delay(16);
    }

    if (font) 
        TTF_CloseFont(font);

    SDL_DestroyRenderer(ren);

    SDL_DestroyWindow(win);
    
    TTF_Quit();
    
    SDL_Quit();


#ifndef USE_REAL_DATA
    /* free demo allocations only if not using shared memory */
    if (!use_shm) 
    {
        for (int p = 0; p < nPatterns; p++) 
        {
            free(out0[p]);
            free(out2[p]);
        }

        free(out0);
        free(out2);

        for (int n = 0; n < nOutputNodes; n++) 
            free(Weights[n]);

        free(Weights);
    }
#endif

    /* If we opened shared memory, close and free associated buffers. */
    if (use_shm && shm_hdr) 
    {
        som_shm_consumer_close(shm_name, shm_hdr, shm_data, shm_size);

        if (shm_out0) 
            free(shm_out0);

        if (shm_out2) 
            free(shm_out2);

        if (shm_wts) 
            free(shm_wts);

        if (out0) 
        {
            for (int p = 0; p < nPatterns; ++p) if (out0[p]) free(out0[p]);

            free(out0);
        }

        if (out2) 
        {
            for (int p = 0; p < nPatterns; ++p) if (out2[p]) free(out2[p]);

            free(out2);
        }

        if (Weights) 
        {
            for (int n = 0; n < nOutputNodes; ++n) if (Weights[n]) free(Weights[n]);
            
            free(Weights);
        }
    }

    return 0;
}































// #include <stdio.h>
// #include <stdlib.h>
// #include <math.h>
// #include <unistd.h>
// #include <ctype.h>
// #include <string.h>
// #include <graphics.h>
// #include "graphnet.h"
// #include "vector.h"
// #include "kohonen.h"



// /* possible display modes */
// #define SELECTPATTERN   1                   /* display selected pattern only */
// #define WINNER          2                   /* accumulate only winning nodes */
// #define TABULATE        4                   /* tabulate data */



// static  int GraphicsMode = 0;               /* true when graphics mode set */
// static  int colornegative = LIGHTRED;
// static  int colorpositive = WHITE;
// static  int patternnegative = CLOSE_DOT_FILL;
// static  int patternpositive =  SOLID_FILL;
// static  int Zoom = 1;
// static  int displaypattern = 0;             /* pattern number to display  */
// static  int displaymode = SELECTPATTERN | TABULATE;

// void DisplayActivation(void);
// void DisplayPattern(void);
// void DisplayWeights(void);
// void displaylayer(VECTOR vect, int hSide, int vSide);
// void setwindows(void);



// VIEW    screen;
// VIEW    view =   {0, 0, 0 ,0 , 1};
// VIEW    viewin = {0, 0, 0 ,0 , 1};
// VIEW    viewwt = {0, 0, 0 ,0 , 1};
// VIEW    title =  {0, 0, 0 ,0 , 1};
// int     DX;
// int     DY;
// int     xt;
// int     yt;
// float   Vmax;
// float   Vmin;
// float   Vscale;
// int     fieldwidth = 7;
// char    dump[81];
// char    *lines[] = {dump, dump, dump};


// /* display network state (two dimensional Hinton type display) */
// void displaynet(void)
// {
//     if (!GraphicsMode)
//     {
//         InitScreen();                   /* enter graphics mode screen */
//         GraphicsMode++;
//         setwindows();
//     }
//     DisplayActivation();                /* display network activation state */
//     DisplayPattern();                   /* display network input pattern */
//     DisplayWeights();                   /* display weight vectors */

// }


// void displaytitle(int argc, char *argv[])
// {
//     int y = 0;
//     openviewport(&title);
//     outtextxy(20, y, "Khonen self organizing network");
//     while (argc-- > 0)
//     {
//         y += yt;                        /* advance to next line */
//         moveto(0, y);
//         outtext(*argv++);
//     }
// }



// /* Setup display windows */
// void setwindows(void)
// {
//     if (view.bottom == 0)
//     {
//         /* define viewports for title and activation state */
//         getviewsettings(&screen);
//         /* x,y increments for a numeric activation display */
//         xt = textwidth("O") * fieldwidth + 1;
//         yt = textheight("O") + 1;
//         title.right = getmaxx();
//         title.bottom = 3 * yt;          /* 3 lines in title */



//         /* network view */
//         view.left = 0;
//         view.top = title.bottom + 2;
//         view.right = getmaxx() / 2;
//         view.bottom = getmaxy() / 2;
//         /* input view */
//         viewin.left = view.right + 2;
//         viewin.top = title.bottom + 2;
//         viewin.right = getmaxx();
//         viewin.bottom = getmaxy() / 2;
//         /* weights view */
//         viewwt.left = 0;
//         viewwt.top = view.bottom + 2;
//         viewwt.right = getmaxx();
//         viewwt.bottom = getmaxy();
//         /* x,y increments for Hinton activation display */
//         DX = (view.right - view.left + 1) / Side;
//         DY = (view.bottom - view.top + 1) / Side;
//     }
// }




// /* monitor keyboard requests */
// int kbreqO
// {
//     if (kbhit())
//     {
//         int c = getch();

//         c = toupper(c);
//         if (IGraphicsMode)
//             return c;                   /* suppress keyboard until in graphics mode */
        
//         if (c == 'T')
//         {
//             /* toggle tabulate mode */
//             displaymode ^= TABULATE;
//             displaynet();               /* request display */
//         }
//         if(c == 'P' || c == '+' || c == '-')
//         {
//             displaymode |= SELECTPATTERN;
//             if(c == 'P')
//             {
//                 /* set pattern */
//                 lines[0] = "Enter pattern # to view: ";
//                 displaytitle(1, lines);
//                 GraphicsGetString(dump, 10);
//                 sscanf(dump, "%u", &displaypattern);
//             }
//             else if (c == '+')
//                 displaypattern++;
//             else if (c == '-')
//                 displaypattern--;
//             if (displaypattern >= nPatterns)
//                 displaypattern = 0;
//             else if (displaypattern < 0)
//                 displaypattern = nPatterns - 1;
//             displaynet();                   /* request display */
//         }
//         else if(c == 'W')
//         {
//             /* set mode */
//             lines[0] = "Enter display mode: P-Pattern A-All ";
//             displaytitle(1, lines);
//             c = GraphicsGetChar();
//             c = tolower(c);
//             if (c == 'p')
//             {
//                 /* display pattern */
//                 displaymode &= SELECTPATTERN;
//                 lines[0] = "Display nodes: A-All W-Winner";
//                 displaytitle(1, lines);
//                 c = GraphicsGetChar();
//                 c = tolower(c);
//                 if (c == 'w')
//                     displaymode |= WINNER;
//                 else
//                     displaymode &= ~WINNER;
//             }
//             else if (c == 'a')
//             {
//                 /* display all patterns */
//                 displaymode &= ~SELECTPATTERN;
//                 lines[0] = "Display patterns: A-Averages W-Winners ";
//                 displaytitle(1, lines);
//                 c = GraphicsGetChar();
//                 c = tolower(c);
//                 if (c == 'w')
//                     displaymode 1= WINNER;
//                 else
//                     displaymode &= -WINNER;
//             }
//             displaynet();                   /* request display */
//         }

//         return c;                           /* keypress request */
//     }
//     else 
//         return 0;                           /* no keypress */
// }




// void DisplayActivation()
// {
//     int h,
//         v,
//         X,
//         Y;
//     char dumpl[81];
//     static VECTOR activation;             /* local storage for layer */ 
//     static int HaveVector = 0;      
    
//     lines[0] = "Q-Quit  Esc-End     E-Display   T-Tabulate  P/+I--Pattern   M-Mode";
//     lines[1] = dump;
//     lines[2] = "Activations                                               Patterns";
//     sprintf(dump1, "pattern %d", displaypattern);
//     sprintf(dump,
//             "State: %s  Epoch %-4d   %s    %s",
//             q == nlterations ? "done" : "training",
//             q,
//             displaymode & SELECTPATTERN ? dumpl : " "
//             displaymode & WINNER ? "Winner" : "All");
//     displaytitle(2, lines);
//     openViewport(&view);

//     /* capture storage for the display pattern */
//     if (!HaveVector)
//     {
//         int p;
//         VectorAllocate(&activation, nOutputNodes);
//         HaveVector++;
//     }
//     if (displaymode & SELECTPATTERN)
//     {
//         /* 
//         * look at selected pattern only
//         * save pattern in display buffer
//         * note: this could be done without copying:
//         * simply set activation - out2; but we may want
//         * to manipulate this pattern before displaying it
//         */
//     }
//     /* set scale factors for patterns */
//     Vmax = 1.0;
//     Vmin = 0.0;
//     if(displaymode & WINNER)
//     {
//         int Winner = 0;
//         /* clear display vector */
//         for(h = 0; h < nOutputNodes; h++)
//             activation[h] = 0;
//         for(h = 1; h < nOutputNodes; h++)
//             if (out2[displaypattern][h] > out2[displaypattern][Winner])
//                 Winner - h;
//         activation[Winner] - Vmax;
//     }
//     else
//         for (h - 0; h < nOutputNodes; h++)
//         {
//         float a = out2[displaypattern][h];
//         activation[h] = a;
        
//         if (a > Vmax)
//         Vmax = a;
//     }
//     else
//     {
//         /* look at all patterns */
//         /* clear display vector */
//         for (h - 0; h < nOutputNodes; h++)
//             activation[h] = 0;

//         if (displaymode & WINNER)
//         {
//             /* accumulate winners for each pattern */
//             /* set scale factors for patterns */
//             Vmax = 1.0;
//             Vmin = 0.0;
//             for (p = 0; p < nPatterns; p++)
//             {
//                 int Winner = 0;
//                 for (h = 1; h < nOutputNodes; h++)
//                     if (out2[p][h] > out2[p][Winner])
//                         Winner = h;

//                 /* count number of times this node wins */
//                 activation[Winner] += 1;

//                 /* scale if not displaying tabulated data */
//                 if (!(displaymode & TABULATE) && activation[Winner] > Vmax)
//                     Vmax activation[Winner];
//             }
//         } 
//         else 
//         {
//             /* sum all nodes across all patterns */
//             /* set scale factors for patterns */
//             Vmax = 1.0;
//             Vmin = 0.0;
//             for (p = 0; p < nPatterns; p++)
//             {
//                 for (h = 0; h < nOutputNodes; h++)
//                 {
//                     activation[h] +- out2[p] [h];
//                     if (!(displaymode & TABULATE) && activation[h] > Vmax)
//                         Vmax = activation[h];
//                 } 
//             }
//         }  
//     }
//     Vscale = Vmax - Vmin;
//     displaylayer(activation, Side, Side);
//     setviewport(screen.left, screen.top, screen.right, screen.bottom, 1);        
// }


// void DisplayPattern(void)
// {
//     openviewport(&viewin);
//     Vscale = 1;
//     displaylayer(out0[displaypattern], nInputNodes, 1);
//     setviewport(screen.left, screen.top, screen.right, screen.bottom, 1);
// }


// void DisplayWeights(void)
// {
//     int h;
//     int v;
//     int Y;

//     if (nInputNodes > 2)            /* suppress display if higher than 2 dimension*/
//         return;

//     openviewport(&viewwt);
//     Y = Top;                        /* initial position in window */
//     Vscale = 1;

//     for ( h = 0; h < Side; h++)
//     {
//         Top = Y;                    /* start at the top in window */

//         for ( v = 0; v < Side; v++)
//         {
//             /* display weight vector for this node */
//             displaylayer(Weights[Side * v + h], nInputNodes, 1);

//             Top += DY;                      /* advance viewport to next position */
//         }
//         Left += DX * nInputNodes + 2;       /* next column in viewport */
//     }
//     setviewport(screen.left, screen.top, screen. right, screen. bottom, 1);
// }




// /* display a vector as a rectangular array */
// void displaylayer(VECTOR vect, int hSide, int vSide)
// {
//     int h, v;
//     int X, Y;

//     X = Left;

//     for ( h = 0; h < Side; h++)
//     {
//         Y = Top;

//         for ( v = 0; v < vSide; v++)
//         {
//             if (displaymode & TABULATE)
//             {
//                 /* display value as text string */
//                 char dump[21];

//                 sprintf(dump, "%4.2f", vect[hSide * v + h]);
//                 outtextxy(X, Y, dump);
//             }
//             else
//             {
//                 /* display value as filled rectangle */
//                 float f = vect[hSide * v + h];              /* actual value */
//                 float fn = f - Vmin;                        /* relative to minimum */
//                 float dx;
//                 float dy;

//                 /* scale value to range 0 .. 1 */
//                 dx = dy = sqrt((double)fn / Vscale);

//                 if(dx > 0)
//                 {
//                     int fillcolor f < 0 ? colornegative:
//                         colorpositive;
//                     int fillpattern = f < 0 patternnegative
//                         patternpositive;
//                     int fx;
//                     int fy;
//                     int rx;
//                     int ry

//                     dx *= DX - 1;               /* scale values to available screen space */
//                     dy *= DY - 1;               /* rectangle size + 1 pixel margin */
                   
//                     rx = X + dx;
//                     ry = Y + dy;
        
//                     setcolor(fillcolor);
//                     rectangle (X, Y, rx, ry);
//                     fx = X + 1;
//                     fy = Y + 1;
//                     fx = min(fx, rx);
//                     fy = min(fy, ry);
//                     setfillstyle(fillpattern, fillcolor);
//                     floodfill(fx, fy, getcolor());
//                 }
//             }
//             Y += DY;
//         }
//         X += DX;   
//     }
// }