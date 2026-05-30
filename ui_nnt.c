/* netshow_sdl.c
   Metal-safe SDL2 SOM visualizer with mouse interaction fix for HiDPI (macOS Sequoia).
   Click activation cells to inspect node weights (bars + console dump).
   Build:
     clang -O2 -Wall netshow_sdl.c -o netshow_sdl `sdl2-config --cflags --libs` -lSDL2_ttf
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>


#include <SDL2/SDL.h>
#include <SDL2/SDL_ttf.h>


#include "som_bridge.h"



#ifndef MAX
#define MAX(a,b) (((a) > (b)) ? (a) : (b))
#endif
#ifndef MIN
#define MIN(a,b) (((a) < (b)) ? (a) : (b))
#endif




/* Demo data unless -DUSE_REAL_DATA provided */
#ifdef USE_REAL_DATA
extern int Side;
extern int nInputNodes;
extern int nOutputNodes;
extern int nPatterns;
extern float **out0;
extern float **out2;
extern float **Weights;
extern int q;
extern int nlterations;
#else
static int Side = 8;
static int nInputNodes = 6;
static int nOutputNodes;
static int nPatterns = 16;
static float **out0;
static float **out2;
static float **Weights;
static int q = 0;
static int nlterations = 1000;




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
            out0[p][i] = (float)rand() / RAND_MAX;
    }


    for (node = 0; node < nOutputNodes; node++) 
    {
        Weights[node] = (float*)malloc(sizeof(float) * nInputNodes);

        for (i = 0; i < nInputNodes; i++) 
            Weights[node][i] = (float)rand() / RAND_MAX;
    }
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

/* UI state */
static int displaypattern = 0;
static int displaymode_tabulate = 0;
static int displaymode_winner = 0;
static int displaymode_selectpattern = 1;
static int selected_node = -1;



/* Window logical size (what we use to layout UI) */
#define WINDOW_W 1200
#define WINDOW_H 720




/* Rects defined in logical coordinates */
static const SDL_Rect rect_activation = { 0, 0, WINDOW_W/2, WINDOW_H/2 };
static const SDL_Rect rect_input      = { WINDOW_W/2, 0, WINDOW_W - WINDOW_W/2, WINDOW_H/2 };
static const SDL_Rect rect_weights    = { 0, WINDOW_H/2, WINDOW_W * 2/3, WINDOW_H - WINDOW_H/2 };
static const SDL_Rect rect_detail     = { WINDOW_W * 2/3, WINDOW_H/2, WINDOW_W - WINDOW_W * 2/3, WINDOW_H - WINDOW_H/2 };



/* Drawable size (pixels) from renderer; used to map mouse -> drawable coords */
static int drawable_w = WINDOW_W;
static int drawable_h = WINDOW_H;




/* Helpers */
static void draw_text(SDL_Renderer *r, TTF_Font *font, const char *txt, int x, int y)
{
    if (!font || !txt) return;
    SDL_Color c = { 230, 230, 230, 255 };
    SDL_Surface *s = TTF_RenderUTF8_Blended(font, txt, c);
    if (!s) return;
    SDL_Texture *t = SDL_CreateTextureFromSurface(r, s);
    if (!t) { SDL_FreeSurface(s); return; }
    SDL_Rect dst = { x, y, s->w, s->h };
    SDL_FreeSurface(s);
    SDL_RenderCopy(r, t, NULL, &dst);
    SDL_DestroyTexture(t);
}



/* Forward declarations */
static void render_activation(SDL_Renderer *ren, TTF_Font *font);
static void render_input_pattern(SDL_Renderer *ren, TTF_Font *font);
static void render_weights(SDL_Renderer *ren, TTF_Font *font);
static void render_detail_panel(SDL_Renderer *ren, TTF_Font *font);




/* Render activation map */
static void render_activation(SDL_Renderer *ren, TTF_Font *font)
{
    int w = rect_activation.w, h = rect_activation.h;
    int left = rect_activation.x, top = rect_activation.y;
    int node_count = Side * Side;

    float *activation = malloc(sizeof(float) * node_count);
    if (!activation) return;
    float Vmax = 0.0f, Vmin = 0.0f;
    int i;

    if (displaymode_selectpattern) 
    {
        for (i = 0; i < node_count; i++) 
        {
            activation[i] = out2[displaypattern][i];

            if (i == 0 || activation[i] > Vmax) 
                Vmax = activation[i];
            if (i == 0 || activation[i] < Vmin) 
                Vmin = activation[i];
        }
        if (displaymode_winner) {
            int winner = 0;
            for (i = 1; i < node_count; i++) 
                if (activation[i] > activation[winner]) 
                    winner = i;
            for (i = 0; i < node_count; i++) 
                activation[i] = (i == winner) ? Vmax : 0.0f;
        }
    } else {
        for (i = 0; i < node_count; i++) 
            activation[i] = 0.0f;
            
        if (displaymode_winner) {
            for (int p = 0; p < nPatterns; p++) 
            {
                int widx = 0;
                for (i = 1; i < node_count; i++) 
                    if (out2[p][i] > out2[p][widx]) 
                        widx = i;

                activation[widx] += 1.0f;
            }
        } else {
            for (int p = 0; p < nPatterns; p++)
                for (i = 0; i < node_count; i++)
                    activation[i] += out2[p][i];
        }
        for (i = 0; i < node_count; i++) {
            if (i == 0 || activation[i] > Vmax) 
                Vmax = activation[i];

            if (i == 0 || activation[i] < Vmin) 
                Vmin = activation[i];
        }
    }


    /* background */
    SDL_SetRenderDrawColor(ren, 18, 18, 18, 255);
    SDL_Rect act_rect = {
        (int)(left * ((float)drawable_w / WINDOW_W)),
        (int)(top  * ((float)drawable_h / WINDOW_H)),
        (int)(w * ((float)drawable_w / WINDOW_W)),
        (int)(h * ((float)drawable_h / WINDOW_H))
    };
    SDL_RenderFillRect(ren, &act_rect);


    /* title (draw in logical coords if font present) */
    char titlebuf[256];
    snprintf(titlebuf, sizeof(titlebuf), "Activations  (Pattern %d)  Epoch %d/%d   Mode: %s %s",
             displaypattern, q, nlterations,
             displaymode_selectpattern ? "Selected" : "All",
             displaymode_winner ? "Winner" : "AllNodes");

    if (font) 
        draw_text(ren, font, titlebuf, left + 6, top + 6);



    int margin_top = 30;
    int grid_w = w - 12;
    int grid_h = h - margin_top - 8;
    int cell_w = (Side > 0) ? MAX(1, grid_w / Side) : 1;
    int cell_h = (Side > 0) ? MAX(1, grid_h / Side) : 1;


    /* Draw cells using drawable scaling */
    float sx = (float)drawable_w / WINDOW_W;
    float sy = (float)drawable_h / WINDOW_H;



    for (int gy = 0; gy < Side; gy++) 
    {
        for (int gx = 0; gx < Side; gx++) 
        {
            int idx = gy * Side + gx;
            float v = activation[idx];
            float norm = 0.0f;
            if (Vmax != Vmin) norm = 
                (v - Vmin) / (Vmax - Vmin);
            else norm = (Vmax == 0.0f) ? 0.0f : 1.0f;


            norm = fminf(1.0f, fmaxf(0.0f, norm));


            int cx = left + 6 + gx * cell_w;
            int cy = top + margin_top + gy * cell_h;
            int box_w = (int)(cell_w * sqrtf(norm));
            int box_h = (int)(cell_h * sqrtf(norm));
            int bx = cx + (cell_w - box_w) / 2;
            int by = cy + (cell_h - box_h) / 2;



            SDL_Rect rcell = {
                (int)(cx * sx),
                (int)(cy * sy),
                MAX(1, (int)((cell_w - 2) * sx)),
                MAX(1, (int)((cell_h - 2) * sy))
            };
            SDL_SetRenderDrawColor(ren, 80, 80, 80, 255);
            SDL_RenderDrawRect(ren, &rcell);



            if (box_w > 0 && box_h > 0) 
            {
                SDL_Rect box = {
                    (int)(bx * sx),
                    (int)(by * sy),
                    MAX(1, (int)((box_w - 1) * sx)),
                    MAX(1, (int)((box_h - 1) * sy))
                };

                int col = (int)(180.0f * norm) + 50;

                if (col > 255) 
                    col = 255;

                SDL_SetRenderDrawColor(ren, col, 120, 255 - col, 255);
                SDL_RenderFillRect(ren, &box);
            }

            if (selected_node == idx) 
            {
                SDL_Rect highlight = {
                    (int)((cx - 2) * sx),
                    (int)((cy - 2) * sy),
                    MAX(3, (int)(cell_w * sx)),
                    MAX(3, (int)(cell_h * sy))
                };

                SDL_SetRenderDrawColor(ren, 255, 220, 64, 200);
                SDL_RenderDrawRect(ren, &highlight);

                SDL_Rect highlight2 = {
                    (int)((cx - 3) * sx),
                    (int)((cy - 3) * sy),
                    MAX(5, (int)((cell_w + 2) * sx)),
                    MAX(5, (int)((cell_h + 2) * sy))
                };

                SDL_RenderDrawRect(ren, &highlight2);
            }
        }
    }

    free(activation);
}



/* input pattern */
static void render_input_pattern(SDL_Renderer *ren, TTF_Font *font)
{
    SDL_Rect r = {
        (int)(rect_input.x * ((float)drawable_w / WINDOW_W)),
        (int)(rect_input.y * ((float)drawable_h / WINDOW_H)),
        (int)(rect_input.w * ((float)drawable_w / WINDOW_W)),
        (int)(rect_input.h * ((float)drawable_h / WINDOW_H))
    };

    SDL_SetRenderDrawColor(ren, 20, 20, 30, 255);
    SDL_RenderFillRect(ren, &r);



    if (font) 
    {
        char title[128];
        snprintf(title, sizeof(title), "Input Pattern %d / %d", displaypattern, nPatterns);
        draw_text(ren, font, title, rect_input.x + 6, rect_input.y + 6);
    }



    /* draw bars scaled into drawable space */
    float sx = (float)drawable_w / WINDOW_W;
    float sy = (float)drawable_h / WINDOW_H;
    int left = rect_input.x + 6;
    int top = rect_input.y + 36;
    int avail_h = rect_input.h - 42;
    int bar_h = (nInputNodes > 0) ? MAX(10, avail_h / nInputNodes) : 10;

    

    for (int i = 0; i < nInputNodes; i++) 
    {
        float v = out0[displaypattern][i];
        v = fminf(1.0f, fmaxf(0.0f, v));
        int bw = (int)((rect_input.w - 12) * v);

        SDL_Rect outline = {(int)((left) * sx), (int)((top + i * bar_h) * sy), (int)((rect_input.w - 12) * sx), (int)((bar_h - 6) * sy)};
        SDL_SetRenderDrawColor(ren, 60, 60, 60, 255);
        SDL_RenderDrawRect(ren, &outline);
        SDL_Rect fill = {(int)((left + 2) * sx), (int)((top + i * bar_h + 2) * sy), MAX(1, (int)((bw - 4) * sx)), (int)((bar_h - 10) * sy)};
        SDL_SetRenderDrawColor(ren, 100, 200, 120, 255);
        SDL_RenderFillRect(ren, &fill);

        if (font) 
        {
            char buf[64];

            snprintf(buf, sizeof(buf), "Dim %d: %.3f", i, out0[displaypattern][i]);
            draw_text(ren, font, buf, left + 4, top + i * bar_h - 2);
        }
    }
}




/* weights map */
static void render_weights(SDL_Renderer *ren, TTF_Font *font)
{
    SDL_Rect r = {
        (int)(rect_weights.x * ((float)drawable_w / WINDOW_W)),
        (int)(rect_weights.y * ((float)drawable_h / WINDOW_H)),
        (int)(rect_weights.w * ((float)drawable_w / WINDOW_W)),
        (int)(rect_weights.h * ((float)drawable_h / WINDOW_H))
    };

    SDL_SetRenderDrawColor(ren, 24, 24, 24, 255);
    SDL_RenderFillRect(ren, &r);

    if (font) 
        draw_text(ren, font, "Weights Map (click activation map to view detail)", rect_weights.x + 6, rect_weights.y + 6);

    int area_left = rect_weights.x + 6, area_top = rect_weights.y + 30;
    int area_w = rect_weights.w - 12, area_h = rect_weights.h - 36;
    int cols = Side, rows = Side;
    int cell_w = (cols > 0) ? MAX(12, area_w / cols) : 12;
    int cell_h = (rows > 0) ? MAX(12, area_h / rows) : 12;
    float sx = (float)drawable_w / WINDOW_W;
    float sy = (float)drawable_h / WINDOW_H;

    for (int rrow = 0; rrow < rows; rrow++) 
    {
        for (int c = 0; c < cols; c++) 
        {
            int idx = rrow * cols + c;
            int px = area_left + c * cell_w;
            int py = area_top + rrow * cell_h;

            SDL_Rect box = {(int)(px * sx), (int)(py * sy), (int)((cell_w - 4) * sx), (int)((cell_h - 4) * sy)};
            SDL_SetRenderDrawColor(ren, 50, 50, 50, 255);
            SDL_RenderDrawRect(ren, &box);

            if (nInputNodes <= 8) 
            {
                int gap = 2;
                int wpw = (cell_w - (nInputNodes + 1) * gap) / (nInputNodes ? nInputNodes : 1);

                for (int d = 0; d < nInputNodes; d++) 
                {
                    float val = Weights[idx][d];
                    val = fminf(1.0f, fmaxf(0.0f, val));
                    int gx = px + gap + d * (wpw + gap);
                    int gy = py + 2;
                    int gh = cell_h - 6;
                    int gw = wpw;

                    SDL_Rect g = {(int)(gx * sx), (int)((gy + (1.0f - val) * (gh - 2)) * sy), MAX(1, (int)(gw * sx)), MAX(2, (int)((val * (gh - 2)) * sy))};
                    SDL_SetRenderDrawColor(ren, (int)(120 + val * 120), (int)(80 + val * 120), (int)(200 - val * 120), 255);
                    SDL_RenderFillRect(ren, &g);
                }
            } else {
                int gx = px + 4, gy = py + 4, gw = cell_w - 8, gh = cell_h - 8;
                for (int d = 0; d < nInputNodes; d++) 
                {
                    float val = fminf(1.0f, fmaxf(0.0f, Weights[idx][d]));
                    int x = gx + (int)((float)d / nInputNodes * gw);
                    SDL_Rect seg = {(int)(x * sx), (int)(gy * sy), MAX(1, (int)((gw / (nInputNodes ? nInputNodes : 1)) * sx)), (int)(gh * sy)};
                    SDL_SetRenderDrawColor(ren, (int)(val * 255), (int)((1.0f - val) * 255), 120, 255);
                    SDL_RenderFillRect(ren, &seg);
                }
            }
        }
    }
}




/* detail panel draws numeric weights (bars) even if font is NULL */
static void render_detail_panel(SDL_Renderer *ren, TTF_Font *font)
{
    SDL_Rect r = {
        (int)(rect_detail.x * ((float)drawable_w / WINDOW_W)),
        (int)(rect_detail.y * ((float)drawable_h / WINDOW_H)),
        (int)(rect_detail.w * ((float)drawable_w / WINDOW_W)),
        (int)(rect_detail.h * ((float)drawable_h / WINDOW_H))
    };

    SDL_SetRenderDrawColor(ren, 18, 20, 22, 255);
    SDL_RenderFillRect(ren, &r);


    if (font) 
        draw_text(ren, font, "Node Detail Panel (click an activation cell)", rect_detail.x + 6, rect_detail.y + 6);
    else 
    {
        /* fallback header using rectangle */
        SDL_Rect header = { r.x + 6, r.y + 6, r.w - 12, 20 };
        SDL_SetRenderDrawColor(ren, 30, 30, 30, 255);
        SDL_RenderFillRect(ren, &header);
    }

    if (selected_node < 0 || selected_node >= Side * Side) 
    {
        if (font) 
            draw_text(ren, font, "No node selected", rect_detail.x + 6, rect_detail.y + 36);

        return;
    }

    int node = selected_node;
    int gx = node % Side, gy = node / Side;

    float activation_value = 0.0f;

    if (displaymode_selectpattern) 
        activation_value = out2[displaypattern][node];
    else 
    {
        if (displaymode_winner) 
        {
            int count = 0;

            for (int p = 0; p < nPatterns; p++) 
            {
                int widx = 0;
                for (int i = 1; i < Side * Side; i++) 
                    if (out2[p][i] > out2[p][widx]) widx = i;

                if (widx == node) count++;
            }

            activation_value = (float)count;

        } else 
        {
            float sum = 0.0f;

            for (int p = 0; p < nPatterns; p++) 
                sum += out2[p][node];

            activation_value = sum;
        }
    }

    char header[128];
    snprintf(header, sizeof(header), "Node (%d,%d) Index:%d Activation:%.4f", gx, gy, node, activation_value);

    if (font) 
        draw_text(ren, font, header, rect_detail.x + 6, rect_detail.y + 36);
    else 
    {
        /* small rect as indicator */
        SDL_Rect h2 = { r.x + 6, r.y + 36, 200, 18 };
        SDL_SetRenderDrawColor(ren, 60, 60, 60, 255);
        SDL_RenderFillRect(ren, &h2);
    }

    /* draw bars */
    int left = rect_detail.x + 6;
    int top = rect_detail.y + 64;
    int avail_w = rect_detail.w - 12;
    int row_h = 18;
    int show_count = nInputNodes;
    int max_rows_that_fit = (rect_detail.h - (top - rect_detail.y) - 12) / row_h;

    if (show_count > max_rows_that_fit) 
        show_count = max_rows_that_fit;

    float vmax = 0.0f;

    for (int d = 0; d < nInputNodes; d++) 
    {
        float v = Weights[node][d];

        if (d == 0 || v > vmax) 
            vmax = v;
    }

    if (vmax <= 0.0f) 
        vmax = 1.0f;

    /* drawable scaling */
    float sx = (float)drawable_w / WINDOW_W;
    float sy = (float)drawable_h / WINDOW_H;

    for (int d = 0; d < show_count; d++) 
    {
        float v = Weights[node][d];
        float norm = v / vmax;
        norm = fminf(1.0f, fmaxf(0.0f, norm));
        int bar_w = (int)((avail_w - 120) * norm);
        int row_y = top + d * row_h;

        if (font) 
        {
            char lab[64]; snprintf(lab, sizeof(lab), "W[%d]:", d);
            draw_text(ren, font, lab, left + 2, row_y + 2);
            char num[64]; snprintf(num, sizeof(num), "%.4f", v);
            draw_text(ren, font, num, left + avail_w - 110, row_y + 2);
        }
        SDL_Rect brow = { (int)((left + 60) * sx), (int)((row_y + 4) * sy), MAX(2, (int)((avail_w - 180) * sx)), MAX(2, (int)((row_h - 8) * sy)) };
        SDL_SetRenderDrawColor(ren, 40, 40, 40, 255); SDL_RenderFillRect(ren, &brow);
        SDL_Rect bfill = { (int)((left + 60) * sx), (int)((row_y + 4) * sy), MAX(2, (int)(bar_w * sx)), MAX(2, (int)((row_h - 8) * sy)) };
        SDL_SetRenderDrawColor(ren, (int)(120 + norm * 120), (int)(80 + norm * 120), (int)(200 - norm * 120), 255);
        SDL_RenderFillRect(ren, &bfill);
    }

    /* console dump of full weights for reliability */
    printf("Selected node %d (x=%d y=%d) weights:\n", node, gx, gy);
    for (int d = 0; d < nInputNodes; d++) 
    {
        printf("  W[%d]=%.6f\n", d, Weights[node][d]);
    }
}





/* Convert mouse window coords (mx,my) to drawable coords accounting for HiDPI */
static void window_to_drawable(int mx, int my, int *dx, int *dy)
{
    int win_w, win_h;
    SDL_GetWindowSize(SDL_GL_GetCurrentWindow(), &win_w, &win_h); 

    /* If SDL_GL_GetCurrentWindow() is NULL (we didn't create GL), fallback:
       use ratio drawable_w / WINDOW_W and drawable_h / WINDOW_H with logical WINDOW dims */
    if (win_w <= 0 || win_h <= 0) 
    {
        *dx = (int)(mx * ((float)drawable_w / WINDOW_W));
        *dy = (int)(my * ((float)drawable_h / WINDOW_H));
    } 
    else 
    {
        *dx = (int)(mx * ((float)drawable_w / win_w));
        *dy = (int)(my * ((float)drawable_h / win_h));
    }
}




/* Map drawable coords to activation cell index; returns -1 if outside */
static int pick_activation_cell_drawable(int dx, int dy)
{
    /* compute scaled rect_activation in drawable coordinates */
    float sx = (float)drawable_w / WINDOW_W;
    float sy = (float)drawable_h / WINDOW_H;
    int left = (int)(rect_activation.x * sx);
    int top  = (int)(rect_activation.y * sy);
    int w = (int)(rect_activation.w * sx);
    int h = (int)(rect_activation.h * sy);
    if (dx < left || dx >= left + w || dy < top || dy >= top + h) return -1;

    int margin_top = (int)(30 * sy);
    int grid_w = w - (int)(12 * sx);
    int grid_h = h - margin_top - (int)(8 * sy);
    int cell_w = MAX(1, grid_w / Side);
    int cell_h = MAX(1, grid_h / Side);

    int relx = dx - (left + (int)(6 * sx));
    int rely = dy - (top + margin_top);

    if (relx < 0 || rely < 0) 
        return -1;

    int gx = relx / cell_w;
    int gy = rely / cell_h;

    if (gx < 0 || gx >= Side || gy < 0 || gy >= Side) 
        return -1;

    return gy * Side + gx;
}

/* handle keypresses */
static void handle_keydown(SDL_Keysym keysym)
{
    switch (keysym.sym) 
    {
        case SDLK_t: displaymode_tabulate = !displaymode_tabulate; break;
        case SDLK_p: displaymode_selectpattern = 1; displaypattern = (displaypattern + 1) % nPatterns; break;
        case SDLK_EQUALS: case SDLK_PLUS: case SDLK_KP_PLUS: displaypattern = (displaypattern + 1) % nPatterns; break;
        case SDLK_MINUS: case SDLK_KP_MINUS: displaypattern = (displaypattern - 1 + nPatterns) % nPatterns; break;
        case SDLK_w: displaymode_winner = !displaymode_winner; break;
        case SDLK_a: displaymode_selectpattern = !displaymode_selectpattern; break;
        default: break;
    }
}




int main(int argc, char **argv)
{
#ifndef USE_REAL_DATA
    gen_demo_data();
#endif
    nOutputNodes = Side * Side;
    if (displaypattern < 0) displaypattern = 0;
    if (displaypattern >= nPatterns) displaypattern = 0;

    
    if (SDL_Init(SDL_INIT_VIDEO) != 0) { fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError()); return 1; }
    if (TTF_Init() != 0) { fprintf(stderr, "TTF_Init failed: %s\n", TTF_GetError()); SDL_Quit(); return 1; }

    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");

    SDL_Window *win = SDL_CreateWindow("SOM Visualizer (SDL2 + Metal, HiDPI-safe)",
                                       SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                       WINDOW_W, WINDOW_H,
                                       SDL_WINDOW_SHOWN | SDL_WINDOW_ALLOW_HIGHDPI);
                                               
    if (!win) 
    { 
        fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError()); TTF_Quit(); SDL_Quit(); 
        
        return 1; 
    }


    SDL_Renderer *ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);

    if (!ren) 
    { 
        fprintf(stderr, "SDL_CreateRenderer failed: %s\n", SDL_GetError()); SDL_DestroyWindow(win); TTF_Quit(); SDL_Quit(); 
        
        return 1; 
    }


    /* query drawable size for correct mapping */
    SDL_GetRendererOutputSize(ren, &drawable_w, &drawable_h);

    if (drawable_w <= 0 || drawable_h <= 0) 
    { 
        drawable_w = WINDOW_W; drawable_h = WINDOW_H; 
    }




    /* Try to open a system font; it's okay if it fails (we fallback to console output) */
    TTF_Font *font = NULL;
    const char *fonts[] = { "/Library/Fonts/Arial.ttf", "/System/Library/Fonts/SFNSText.ttf", "/System/Library/Fonts/SFNSText-Regular.ttf", "/System/Library/Fonts/SFNSText-Bold.ttf", NULL };
    for (int i = 0; fonts[i]; ++i) 
    {
        font = TTF_OpenFont(fonts[i], 14);

        if (font) 
            break;
    }


    if (!font) 
        fprintf(stderr, "Warning: couldn't load TTF font; text rendering will be limited.\n");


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
                else handle_keydown(ev.key.keysym);
            } else if (ev.type == SDL_WINDOWEVENT) 
            {
                if (ev.window.event == SDL_WINDOWEVENT_SIZE_CHANGED || ev.window.event == SDL_WINDOWEVENT_RESIZED) 
                {
                    SDL_GetRendererOutputSize(ren, &drawable_w, &drawable_h);
                }
            } else if (ev.type == SDL_MOUSEBUTTONDOWN) {
                if (ev.button.button == SDL_BUTTON_LEFT) 
                {
                    int mx = ev.button.x, my = ev.button.y;
                    /* convert to drawable coords */
                    int dx, dy;

                    /* Use a safe approach: map from window size to drawable */
                    int win_w, win_h;

                    SDL_GetWindowSize(win, &win_w, &win_h);

                    if (win_w > 0 && win_h > 0) 
                    {
                        dx = (int)(mx * ((float)drawable_w / win_w));
                        dy = (int)(my * ((float)drawable_h / win_h));
                    } else 
                    {
                        dx = (int)(mx * ((float)drawable_w / WINDOW_W));
                        dy = (int)(my * ((float)drawable_h / WINDOW_H));
                    }

                    int picked = pick_activation_cell_drawable(dx, dy);

                    if (picked >= 0) 
                    {
                        selected_node = picked;

                        printf("Picked node %d\n", picked);

                        /* print weights to console for inspection (always available) */
                        for (int d = 0; d < nInputNodes; d++) 
                            printf(" W[%d]=%.6f", d, Weights[picked][d]);

                        printf("\n");
                    }
                }
            }
        }

        SDL_SetRenderDrawColor(ren, 10, 10, 10, 255);
        SDL_RenderClear(ren);

        /* Keep bridge state in sync with kohonen runtime when available */
        som_bridge_sync();

        render_activation(ren, font);
        render_input_pattern(ren, font);
        render_weights(ren, font);
        render_detail_panel(ren, font);

        if (font) 
        {
            char help[256];
            snprintf(help, sizeof(help), "Click activation cells to inspect node | T:Tabulate %s | P:+/- Pattern (%d/%d) | W:Winner %s | A:Toggle All/Pattern | Esc:Quit",
                     displaymode_tabulate ? "(ON)" : "(OFF)",
                     displaypattern, nPatterns,
                     displaymode_winner ? "(ON)" : "(OFF)");
            draw_text(ren, font, help, 8, WINDOW_H - 22);
        }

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
    for (int p = 0; p < nPatterns; p++) 
    { 
        free(out0[p]); free(out2[p]); 
    }
    free(out0); 
    free(out2);

    for (int n = 0; n < nOutputNodes; n++) 
        free(Weights[n]);

    free(Weights);
#endif

    return 0;
}
