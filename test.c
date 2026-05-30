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
static int nlterations = 1000;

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
static const SDL_Rect rect_activation = { 0, 0, WINDOW_W/2, WINDOW_H/2 };
static const SDL_Rect rect_input      = { WINDOW_W/2, 0, WINDOW_W - WINDOW_W/2, WINDOW_H/2 };

/* bottom area split: left for weights map, right for detail panel */
static const SDL_Rect rect_weights    = { 0, WINDOW_H/2, WINDOW_W * 2/3, WINDOW_H - WINDOW_H/2 };
static const SDL_Rect rect_detail     = { WINDOW_W * 2/3, WINDOW_H/2, WINDOW_W - WINDOW_W * 2/3, WINDOW_H - WINDOW_H/2 };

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
             displaypattern, q, nlterations,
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

                if (col > 255) 
                    col = 255;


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

    for (int i = 0; i < nInputNodes; i++) {
        float v = out0[displaypattern][i];
        if (v < 0.0f) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        int bw = (int)((rect_input.w - 12) * v);
        SDL_Rect outline = { left, top + i * bar_h, rect_input.w - 12, bar_h - 6 };
        SDL_SetRenderDrawColor(ren, 60, 60, 60, 255);
        SDL_RenderDrawRect(ren, &outline);
        SDL_Rect fill = { left + 2, top + i * bar_h + 2, MAX(1, bw - 4), bar_h - 10 };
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

    int nodes = Side * Side;
    int area_left = rect_weights.x + 6;
    int area_top = rect_weights.y + 30;
    int area_w = rect_weights.w - 12;
    int area_h = rect_weights.h - 36;

    int cols = Side;
    int rows = Side;
    int cell_w = (cols > 0) ? MAX(12, area_w / cols) : 12;
    int cell_h = (rows > 0) ? MAX(12, area_h / rows) : 12;

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            int idx = r * cols + c;
            int px = area_left + c * cell_w;
            int py = area_top + r * cell_h;
            SDL_Rect box = { px, py, cell_w - 4, cell_h - 4 };
            SDL_SetRenderDrawColor(ren, 50, 50, 50, 255);
            SDL_RenderDrawRect(ren, &box);

            /* mini glyph inside box */
            if (nInputNodes <= 8) {
                int gap = 2;
                int try_wpw = (box.w - (nInputNodes + 1) * gap) / (nInputNodes ? nInputNodes : 1);
                int wpw = MAX(1, try_wpw);
                for (int d = 0; d < nInputNodes; d++) {
                    float val = Weights[idx][d];
                    if (val < 0.0f) val = 0.0f;
                    if (val > 1.0f) val = 1.0f;
                    int gx = px + gap + d * (wpw + gap);
                    int gy = py + 2;
                    int gh = box.h - 6;
                    int gw = wpw;
                    SDL_Rect g = { gx, gy + (int)((1.0f - val) * (gh - 2)), gw, MAX(2, (int)(val * (gh - 2))) };
                    SDL_SetRenderDrawColor(ren, (int)(120 + val * 120), (int)(80 + val * 120), (int)(200 - val * 120), 255);
                    SDL_RenderFillRect(ren, &g);
                }
            } else {
                int gx = px + 4;
                int gy = py + 4;
                int gw = box.w - 8;
                int gh = box.h - 8;
                for (int d = 0; d < nInputNodes; d++) {
                    float val = Weights[idx][d];
                    if (val < 0.0f) val = 0.0f;
                    if (val > 1.0f) val = 1.0f;
                    int x = gx + (int)((float)d / nInputNodes * gw);
                    SDL_Rect seg = { x, gy, MAX(1, gw / (nInputNodes ? nInputNodes : 1)), gh };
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

    if (selected_node < 0 || selected_node >= Side * Side) {
        draw_text(ren, font, "No node selected", rect_detail.x + 6, rect_detail.y + 36);
        return;
    }

    int node = selected_node;
    int gx = node % Side;
    int gy = node / Side;

    /* activation value for current pattern or aggregated depending on mode */
    float activation_value = 0.0f;
    if (displaymode_selectpattern) {
        activation_value = out2[displaypattern][node];
    } else {
        /* sum or winner-count depending on mode */
        if (displaymode_winner) {
            int count = 0;
            for (int p = 0; p < nPatterns; p++) {
                int widx = 0;
                for (int i = 1; i < Side * Side; i++)
                    if (out2[p][i] > out2[p][widx]) widx = i;
                if (widx == node) count++;
            }
            activation_value = (float)count;
        } else {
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
    if (show_count > max_rows_that_fit) show_count = max_rows_that_fit; /* clamp */

    /* compute max weight for scale (0..1 expected for demo; handle otherwise) */
    float vmax = 0.0f;
    for (int d = 0; d < nInputNodes; d++) {
        float v = Weights[node][d];
        if (d == 0 || v > vmax) vmax = v;
    }
    if (vmax <= 0.0f) vmax = 1.0f;

    for (int d = 0; d < show_count; d++) {
        float v = Weights[node][d];
        float norm = v / vmax;
        if (norm < 0.0f) norm = 0.0f;
        if (norm > 1.0f) norm = 1.0f;
        int bar_area = MAX(32, avail_w - 180);
        int bar_w = (int)(bar_area * norm); /* leave space for label/number */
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
        SDL_Rect brow = { left + 60, row_y + 4, bar_area, row_h - 8 };
        SDL_SetRenderDrawColor(ren, 40, 40, 40, 255);
        SDL_RenderFillRect(ren, &brow);
        /* bar fill */
        SDL_Rect bfill = { left + 60, row_y + 4, MAX(2, bar_w), row_h - 8 };
        SDL_SetRenderDrawColor(ren, (int)(120 + norm * 120), (int)(80 + norm * 120), (int)(200 - norm * 120), 255);
        SDL_RenderFillRect(ren, &bfill);
    }

    if (nInputNodes > show_count) {
        char more[64];
        snprintf(more, sizeof(more), "... (%d more weights)", nInputNodes - show_count);
        draw_text(ren, font, more, left + 6, rect_detail.y + rect_detail.h - 24);
    }
}

/* Map mouse coordinates to an activation grid cell index if within rect_activation.
   Returns node index or -1 if outside. */
static int pick_activation_cell(int mx, int my)
{
    if (mx < rect_activation.x || mx >= rect_activation.x + rect_activation.w ||
        my < rect_activation.y || my >= rect_activation.y + rect_activation.h)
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
    if (relx < 0 || rely < 0) return -1;
    int gx = relx / cell_w;
    int gy = rely / cell_h;
    if (gx < 0 || gx >= Side || gy < 0 || gy >= Side) return -1;
    return gy * Side + gx;
}

/* Handle keys */
static void handle_keydown(SDL_Keysym keysym)
{
    switch (keysym.sym) {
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
#ifndef USE_REAL_DATA
    gen_demo_data();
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
                                       WINDOW_W, WINDOW_H, SDL_WINDOW_SHOWN);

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


    /* Try a few common font locations (macOS & Windows fallback) */
    TTF_Font *font = NULL;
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

        if (font) 
            break;
    }

    if (!font) 
    {
        fprintf(stderr, "Warning: couldn't load TTF font; text will not render. Install a system font or edit path.\n");
    }

    int running = 1;

    SDL_Event ev;

    while (running) 
    {
        while (SDL_PollEvent(&ev)) 
        {
            if (ev.type == SDL_QUIT) 
                running = 0;
            else if (ev.type == SDL_KEYDOWN) 
            {
                if (ev.key.keysym.sym == SDLK_ESCAPE) 
                    running = 0;
                else 
                    handle_keydown(ev.key.keysym);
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
        draw_text(ren, font, help, 8, WINDOW_H - 22);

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

    /* free demo allocations */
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

#endif



    return 0;
}



































// /*
//  netshow_sdl.c
//  Modern SDL2 replacement for the old BGI-based netshow.c
//  Target: Intel MacBook Pro running macOS Sequoia (Metal renderer)

//  - Forces SDL to use Metal (no OpenGL).
//  - Draws activation map (Hinton-like), input pattern, and weights map.
//  - Keyboard controls:
//      T : toggle tabulate (numeric) mode
//      P : cycle selected pattern (demo prompt replacement)
//      + / - : next / previous pattern
//      W : toggle winner mode
//      A : toggle All vs Selected pattern
//      Esc / window close : quit

//  Build (after installing SDL2 and SDL2_ttf via Homebrew):
//    clang -O2 -Wall netshow_sdl.c -o netshow_sdl `sdl2-config --cflags --libs` -lSDL2_ttf

//  Run:
//    ./netshow_sdl
//  or export explicitly (not necessary because the code sets the hint):
//    SDL_RENDER_DRIVER=metal ./netshow_sdl
// */

// #include <stdio.h>
// #include <stdlib.h>
// #include <string.h>
// #include <math.h>
// #include <time.h>

// #include <SDL2/SDL.h>
// #include <SDL2/SDL_ttf.h>

// /* --------
//    If you already have your SOM arrays (out0, out2, Weights, and
//    the parameters Side, nInputNodes, nOutputNodes, nPatterns),
//    compile with -DUSE_REAL_DATA and link these symbols from your project.

//    Otherwise the demo will generate synthetic data so the program runs standalone.
//    -------- */

// #ifdef USE_REAL_DATA
// /* expected external symbols from your SOM code */
// extern int Side;               /* side length of the 2D output grid */
// extern int nInputNodes;
// extern int nOutputNodes;
// extern int nPatterns;
// extern float **out0;           /* out0[pattern][inputDim]  (input patterns) */
// extern float **out2;           /* out2[pattern][outputNodes] (activation outputs) */
// extern float **Weights;        /* Weights[nodeIndex][inputDim] */
// extern int q;                  /* current epoch */
// extern int nlterations;
// #else
// /* Demo/synthesized data for standalone run */
// static int Side = 8;
// static int nInputNodes = 2;
// static int nOutputNodes;
// static int nPatterns = 16;
// static float **out0;
// static float **out2;
// static float **Weights;
// static int q = 0;
// static int nlterations = 1000;

// /* Generate synthetic demo data */
// static void gen_demo_data(void)
// {
//     int p, i, node;
//     nOutputNodes = Side * Side;

//     out0 = (float**)malloc(sizeof(float*) * nPatterns);
//     out2 = (float**)malloc(sizeof(float*) * nPatterns);
//     Weights = (float**)malloc(sizeof(float*) * nOutputNodes);
//     srand((unsigned)time(NULL));

//     for (p = 0; p < nPatterns; p++) {
//         out0[p] = (float*)malloc(sizeof(float) * nInputNodes);
//         out2[p] = (float*)malloc(sizeof(float) * nOutputNodes);
//         for (i = 0; i < nInputNodes; i++)
//             out0[p][i] = (float)rand() / (float)RAND_MAX;
//     }

//     for (node = 0; node < nOutputNodes; node++) {
//         Weights[node] = (float*)malloc(sizeof(float) * nInputNodes);
//         for (i = 0; i < nInputNodes; i++)
//             Weights[node][i] = (float)rand() / (float)RAND_MAX;
//     }

//     /* fake activations: similarity-based softmax */
//     for (p = 0; p < nPatterns; p++) {
//         float sum = 0.0f;
//         for (node = 0; node < nOutputNodes; node++) {
//             float d = 0.0f;
//             for (i = 0; i < nInputNodes; i++) {
//                 float diff = out0[p][i] - Weights[node][i];
//                 d += diff * diff;
//             }
//             out2[p][node] = expf(-d * 5.0f);
//             sum += out2[p][node];
//         }
//         for (node = 0; node < nOutputNodes; node++)
//             out2[p][node] /= (sum + 1e-12f);
//     }
// }
// #endif

// /* ---------- UI state ---------- */
// static int displaypattern = 0;
// static int displaymode_tabulate = 0;   /* numeric display ON/OFF */
// static int displaymode_winner = 0;     /* winner-only ON/OFF */
// static int displaymode_selectpattern = 1; /* selected pattern or aggregate */

// /* SDL window layout */
// #define WINDOW_W 1100
// #define WINDOW_H 700

// /* Panel rectangles */
// static const SDL_Rect rect_activation = { 0, 0, WINDOW_W/2, WINDOW_H/2 };
// static const SDL_Rect rect_input      = { WINDOW_W/2, 0, WINDOW_W - WINDOW_W/2, WINDOW_H/2 };
// static const SDL_Rect rect_weights    = { 0, WINDOW_H/2, WINDOW_W, WINDOW_H - WINDOW_H/2 };

// /* Drawing helper - renders UTF8 text using TTF font */
// static void draw_text(SDL_Renderer *r, TTF_Font *font, const char *txt, int x, int y)
// {
//     if (!font || !txt) return;
//     SDL_Color c = { 230, 230, 230, 255 };
//     SDL_Surface *s = TTF_RenderUTF8_Blended(font, txt, c);
//     if (!s) return;
//     SDL_Texture *t = SDL_CreateTextureFromSurface(r, s);
//     if (!t) { SDL_FreeSurface(s); return; }
//     SDL_Rect dst = { x, y, s->w, s->h };
//     SDL_FreeSurface(s);
//     SDL_RenderCopy(r, t, NULL, &dst);
//     SDL_DestroyTexture(t);
// }

// /* Render activation map (Hinton-like) */
// static void render_activation(SDL_Renderer *ren, TTF_Font *font)
// {
//     int w = rect_activation.w, h = rect_activation.h;
//     int left = rect_activation.x, top = rect_activation.y;
//     int node_count = Side * Side;

//     /* compute activation vector according to modes */
//     float *activation = (float*)malloc(sizeof(float) * node_count);
//     if (!activation) return;
//     float Vmax = 0.0f, Vmin = 0.0f;
//     int i;

//     if (displaymode_selectpattern) {
//         /* single pattern */
//         for (i = 0; i < node_count; i++) {
//             activation[i] = out2[displaypattern][i];
//             if (i == 0 || activation[i] > Vmax) Vmax = activation[i];
//             if (i == 0 || activation[i] < Vmin) Vmin = activation[i];
//         }
//         if (displaymode_winner) {
//             int winner = 0;
//             for (i = 1; i < node_count; i++)
//                 if (activation[i] > activation[winner]) winner = i;
//             for (i = 0; i < node_count; i++) activation[i] = (i == winner) ? Vmax : 0.0f;
//         }
//     } else {
//         /* aggregate across patterns */
//         for (i = 0; i < node_count; i++) activation[i] = 0.0f;
//         if (displaymode_winner) {
//             for (int p = 0; p < nPatterns; p++) {
//                 int widx = 0;
//                 for (i = 1; i < node_count; i++)
//                     if (out2[p][i] > out2[p][widx]) widx = i;
//                 activation[widx] += 1.0f;
//             }
//         } else {
//             for (int p = 0; p < nPatterns; p++)
//                 for (i = 0; i < node_count; i++)
//                     activation[i] += out2[p][i];
//         }
//         for (i = 0; i < node_count; i++) {
//             if (i == 0 || activation[i] > Vmax) Vmax = activation[i];
//             if (i == 0 || activation[i] < Vmin) Vmin = activation[i];
//         }
//     }

//     /* draw background */
//     SDL_SetRenderDrawColor(ren, 18, 18, 18, 255);
//     SDL_RenderFillRect(ren, &rect_activation);

//     /* title */
//     char titlebuf[256];
//     snprintf(titlebuf, sizeof(titlebuf), "Activations  (Pattern %d)  Epoch %d/%d   Mode: %s %s",
//              displaypattern, q, nlterations,
//              displaymode_selectpattern ? "Selected" : "All",
//              displaymode_winner ? "Winner" : "AllNodes");
//     draw_text(ren, font, titlebuf, left + 6, top + 6);

//     int margin_top = 30;
//     int grid_w = w - 12;
//     int grid_h = h - margin_top - 8;
//     int cell_w = (Side > 0) ? max(1, grid_w / Side) : 1;
//     int cell_h = (Side > 0) ? max(1, grid_h / Side) : 1;

//     for (int gy = 0; gy < Side; gy++) {
//         for (int gx = 0; gx < Side; gx++) {
//             int idx = gy * Side + gx;
//             float v = activation[idx];
//             float norm = 0.0f;
//             if (Vmax != Vmin) norm = (v - Vmin) / (Vmax - Vmin);
//             else norm = (Vmax == 0.0f) ? 0.0f : 1.0f;
//             if (norm < 0.0f) norm = 0.0f;
//             if (norm > 1.0f) norm = 1.0f;

//             int cx = left + 6 + gx * cell_w;
//             int cy = top + margin_top + gy * cell_h;
//             int box_w = (int)(cell_w * sqrtf(norm));
//             int box_h = (int)(cell_h * sqrtf(norm));
//             int bx = cx + (cell_w - box_w) / 2;
//             int by = cy + (cell_h - box_h) / 2;

//             SDL_Rect rcell = { cx, cy, max(1, cell_w - 2), max(1, cell_h - 2) };
//             SDL_SetRenderDrawColor(ren, 80, 80, 80, 255);
//             SDL_RenderDrawRect(ren, &rcell);

//             if (box_w > 0 && box_h > 0) {
//                 SDL_Rect box = { bx, by, max(1, box_w - 1), max(1, box_h - 1) };
//                 int col = (int)(180.0f * norm) + 50;
//                 if (col > 255) col = 255;
//                 SDL_SetRenderDrawColor(ren, col, 120, 255 - col, 255);
//                 SDL_RenderFillRect(ren, &box);
//             }

//             if (displaymode_tabulate) {
//                 char buf[32];
//                 snprintf(buf, sizeof(buf), "%.2f", v);
//                 draw_text(ren, font, buf, cx + 2, cy + 2);
//             }
//         }
//     }

//     free(activation);
// }

// /* Render input pattern (out0[displaypattern]) as vertical bars */
// static void render_input_pattern(SDL_Renderer *ren, TTF_Font *font)
// {
//     SDL_SetRenderDrawColor(ren, 20, 20, 30, 255);
//     SDL_RenderFillRect(ren, &rect_input);

//     char title[128];
//     snprintf(title, sizeof(title), "Input Pattern %d / %d", displaypattern, nPatterns);
//     draw_text(ren, font, title, rect_input.x + 6, rect_input.y + 6);

//     int left = rect_input.x + 6;
//     int top = rect_input.y + 36;
//     int avail_h = rect_input.h - 42;
//     int bar_h = (nInputNodes > 0) ? max(10, avail_h / nInputNodes) : 10;

//     for (int i = 0; i < nInputNodes; i++) {
//         float v = out0[displaypattern][i];
//         if (v < 0.0f) v = 0.0f;
//         if (v > 1.0f) v = 1.0f;
//         int bw = (int)((rect_input.w - 12) * v);
//         SDL_Rect outline = { left, top + i * bar_h, rect_input.w - 12, bar_h - 6 };
//         SDL_SetRenderDrawColor(ren, 60, 60, 60, 255);
//         SDL_RenderDrawRect(ren, &outline);
//         SDL_Rect fill = { left + 2, top + i * bar_h + 2, max(1, bw - 4), bar_h - 10 };
//         SDL_SetRenderDrawColor(ren, 100, 200, 120, 255);
//         SDL_RenderFillRect(ren, &fill);

//         char buf[64];
//         snprintf(buf, sizeof(buf), "Dim %d: %.3f", i, v);
//         draw_text(ren, font, buf, left + 4, top + i * bar_h - 2);
//     }
// }

// /* Render weights map */
// static void render_weights(SDL_Renderer *ren, TTF_Font *font)
// {
//     SDL_SetRenderDrawColor(ren, 24, 24, 24, 255);
//     SDL_RenderFillRect(ren, &rect_weights);

//     draw_text(ren, font, "Weights Map", rect_weights.x + 6, rect_weights.y + 6);

//     int nodes = Side * Side;
//     int area_left = rect_weights.x + 6;
//     int area_top = rect_weights.y + 30;
//     int area_w = rect_weights.w - 12;
//     int area_h = rect_weights.h - 36;

//     int cols = Side;
//     int rows = Side;
//     int cell_w = (cols > 0) ? max(12, area_w / cols) : 12;
//     int cell_h = (rows > 0) ? max(12, area_h / rows) : 12;

//     for (int r = 0; r < rows; r++) {
//         for (int c = 0; c < cols; c++) {
//             int idx = r * cols + c;
//             int px = area_left + c * cell_w;
//             int py = area_top + r * cell_h;
//             SDL_Rect box = { px, py, cell_w - 4, cell_h - 4 };
//             SDL_SetRenderDrawColor(ren, 50, 50, 50, 255);
//             SDL_RenderDrawRect(ren, &box);

//             if (nInputNodes <= 8) {
//                 int gap = 2;
//                 int wpw = (box.w - (nInputNodes + 1) * gap) / (nInputNodes ? nInputNodes : 1);
//                 for (int d = 0; d < nInputNodes; d++) {
//                     float val = Weights[idx][d];
//                     if (val < 0.0f) val = 0.0f;
//                     if (val > 1.0f) val = 1.0f;
//                     int gx = px + gap + d * (wpw + gap);
//                     int gy = py + 2;
//                     int gh = box.h - 6;
//                     int gw = wpw;
//                     SDL_Rect g = { gx, gy + (int)((1.0f - val) * (gh - 2)), gw, max(2, (int)(val * (gh - 2))) };
//                     SDL_SetRenderDrawColor(ren, (int)(120 + val * 120), (int)(80 + val * 120), (int)(200 - val * 120), 255);
//                     SDL_RenderFillRect(ren, &g);
//                 }
//             } else {
//                 int gx = px + 4;
//                 int gy = py + 4;
//                 int gw = box.w - 8;
//                 int gh = box.h - 8;
//                 for (int d = 0; d < nInputNodes; d++) {
//                     float val = Weights[idx][d];
//                     if (val < 0.0f) val = 0.0f;
//                     if (val > 1.0f) val = 1.0f;
//                     int x = gx + (int)((float)d / nInputNodes * gw);
//                     SDL_Rect seg = { x, gy, max(1, gw / (nInputNodes ? nInputNodes : 1)), gh };
//                     SDL_SetRenderDrawColor(ren, (int)(val * 255), (int)((1.0f - val) * 255), 120, 255);
//                     SDL_RenderFillRect(ren, &seg);
//                 }
//             }
//         }
//     }
// }

// /* Handle keys */
// static void handle_keydown(SDL_Keysym keysym)
// {
//     switch (keysym.sym) {
//         case SDLK_t:
//             displaymode_tabulate = !displaymode_tabulate;
//             break;
//         case SDLK_p:
//             displaymode_selectpattern = 1;
//             displaypattern = (displaypattern + 1) % nPatterns;
//             break;
//         case SDLK_EQUALS: /* '=' key also contains '+' on many keyboards */
//         case SDLK_PLUS:
//         case SDLK_KP_PLUS:
//             displaypattern = (displaypattern + 1) % nPatterns;
//             break;
//         case SDLK_MINUS:
//         case SDLK_KP_MINUS:
//             displaypattern = (displaypattern - 1 + nPatterns) % nPatterns;
//             break;
//         case SDLK_w:
//             displaymode_winner = !displaymode_winner;
//             break;
//         case SDLK_a:
//             displaymode_selectpattern = !displaymode_selectpattern;
//             break;
//         default:
//             break;
//     }
// }

// int main(int argc, char **argv)
// {
// #ifndef USE_REAL_DATA
//     gen_demo_data();
// #endif

//     nOutputNodes = Side * Side;
//     if (displaypattern < 0) displaypattern = 0;
//     if (displaypattern >= nPatterns) displaypattern = 0;

//     if (SDL_Init(SDL_INIT_VIDEO) != 0) {
//         fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
//         return 1;
//     }
//     if (TTF_Init() != 0) {
//         fprintf(stderr, "TTF_Init failed: %s\n", TTF_GetError());
//         SDL_Quit();
//         return 1;
//     }

//     /* Force Metal renderer on macOS (prevents OpenGL-related Sequoia crashes) */
//     SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");

//     SDL_Window *win = SDL_CreateWindow("Kohonen SOM Visualizer (SDL2 + Metal)",
//                                        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
//                                        WINDOW_W, WINDOW_H, SDL_WINDOW_SHOWN);

//     if (!win) {
//         fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
//         TTF_Quit();
//         SDL_Quit();
//         return 1;
//     }

//     SDL_Renderer *ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
//     if (!ren) {
//         fprintf(stderr, "SDL_CreateRenderer failed: %s\n", SDL_GetError());
//         SDL_DestroyWindow(win);
//         TTF_Quit();
//         SDL_Quit();
//         return 1;
//     }

//     /* Try a few common font locations (macOS & Windows fallback) */
//     TTF_Font *font = NULL;
//     const char *font_candidates[] = {
//         "/Library/Fonts/Arial.ttf",
//         "/System/Library/Fonts/SFNSText.ttf",
//         "/System/Library/Fonts/SFNSText-Bold.ttf",
//         "/System/Library/Fonts/SFNSText-Regular.ttf",
//         "C:\\Windows\\Fonts\\arial.ttf",
//         NULL
//     };
//     for (int i = 0; font_candidates[i] != NULL; i++) {
//         font = TTF_OpenFont(font_candidates[i], 14);
//         if (font) break;
//     }
//     if (!font) {
//         /* If no font found, we'll continue but text will not render */
//         fprintf(stderr, "Warning: couldn't load TTF font; text will not render. Install a system font or edit path.\n");
//     }

//     int running = 1;
//     SDL_Event ev;

//     while (running) {
//         while (SDL_PollEvent(&ev)) {
//             if (ev.type == SDL_QUIT) running = 0;
//             else if (ev.type == SDL_KEYDOWN) {
//                 if (ev.key.keysym.sym == SDLK_ESCAPE) running = 0;
//                 else handle_keydown(ev.key.keysym);
//             }
//         }

//         SDL_SetRenderDrawColor(ren, 10, 10, 10, 255);
//         SDL_RenderClear(ren);

//         render_activation(ren, font);
//         render_input_pattern(ren, font);
//         render_weights(ren, font);

//         char help[256];
//         snprintf(help, sizeof(help),
//                  "T:Tabulate %s | P:+/-:Pattern (%d/%d) | W:Winner %s | A:Toggle All/Pattern | Esc:Quit",
//                  displaymode_tabulate ? "(ON)" : "(OFF)",
//                  displaypattern, nPatterns,
//                  displaymode_winner ? "(ON)" : "(OFF)");
//         draw_text(ren, font, help, 8, WINDOW_H - 22);

//         SDL_RenderPresent(ren);

//         /* optionally sleep to yield CPU */
//         SDL_Delay(16);
//     }

//     if (font) TTF_CloseFont(font);
//     SDL_DestroyRenderer(ren);
//     SDL_DestroyWindow(win);
//     TTF_Quit();
//     SDL_Quit();

// #ifndef USE_REAL_DATA
//     /* free demo allocations */
//     for (int p = 0; p < nPatterns; p++) {
//         free(out0[p]);
//         free(out2[p]);
//     }
//     free(out0);
//     free(out2);
//     for (int n = 0; n < nOutputNodes; n++) free(Weights[n]);
//     free(Weights);
// #endif

//     return 0;
// }
