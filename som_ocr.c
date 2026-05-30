/*
 som_ocr.c

 Modern C program:
  - loads PNG/JPG/BMP via stb_image
  - splits image into 16x16 tiles
  - converts each tile into a normalized grayscale vector (256 floats)
  - simple Self-Organizing Map (SOM) implementation in plain C
  - train SOM from tile vectors OR load pre-trained weights
  - optional labels file to map SOM nodes -> characters
  - outputs OCR-style text grid (each tile -> label or node index)

 Build:
   gcc -O2 -o som_ocr som_ocr.c -lm

 Usage examples:
   Train:
     ./som_ocr --image input.png --tile 16 --train --somout som_weights.txt --somside 8 --epochs 200

   Predict (use pretrained weights + labels):
     ./som_ocr --image input.png --tile 16 --somload som_weights.txt --labels labels.txt --out ocr_out.txt

 Author: ChatGPT (beginner-friendly, well-commented)
*/

#define STB_IMAGE_IMPLEMENTATION
/* stb_image: single-header image loader (public domain / MIT-like) */
#include "stb_image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ========== Configurable defaults ========== */
#define DEFAULT_TILE 16
#define DEFAULT_SOM_SIDE 8    /* 8x8 SOM (64 nodes) by default */
#define DEFAULT_EPOCHS 100
#define DEFAULT_OUTFILE "ocr_out.txt"

/* ========== Simple utility functions ========== */

static float frand01(void){
    return (float)rand() / (float)RAND_MAX;
}

static void fatal(const char *fmt, ...){
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    exit(1);
}

/* ========== Image loading and tile extraction ========== */

/* Loads image file using stb_image.
   Returns pointer to pixel buffer (unsigned char, row-major, 3 or 4 channels)
   and writes width, height, channels.
   Caller must free returned pointer with stbi_image_free().
*/
unsigned char *load_image(const char *path, int *w, int *h, int *channels){
    int req = 0; /* keep native channels */
    unsigned char *img = stbi_load(path, w, h, channels, req);
    if(!img) {
        fprintf(stderr, "Failed to load image '%s': %s\n", path, stbi_failure_reason());
        return NULL;
    }
    return img;
}

/* Convert an RGB(A) tile region to a normalized grayscale vector (0..1).
   src: full image pixels
   img_w,img_h,img_ch: image dimensions & channels
   tile_x,tile_y: top-left coordinate of tile in pixels
   tile_w,tile_h: tile size in pixels (we expect 16x16)
   out: pointer to preallocated float[tile_w * tile_h]
*/
void tile_to_vector(unsigned char *src, int img_w, int img_h, int img_ch,
                    int tile_x, int tile_y, int tile_w, int tile_h,
                    float *out)
{
    int idx = 0;
    for(int y = 0; y < tile_h; ++y){
        int py = tile_y + y;
        for(int x = 0; x < tile_w; ++x){
            int px = tile_x + x;
            int pidx = (py * img_w + px) * img_ch;
            unsigned char r = src[pidx + 0];
            unsigned char g = (img_ch >= 2) ? src[pidx + 1] : r;
            unsigned char b = (img_ch >= 3) ? src[pidx + 2] : r;
            /* Convert to luminance (simple formula) */
            float gray = (0.299f * r + 0.587f * g + 0.114f * b) / 255.0f;
            out[idx++] = gray;
        }
    }
}

/* ========== SOM (Self-Organizing Map) implementation ========== */

/* Simple 2D grid SOM stored as 1D array nodes: node i at (i % side, i / side) */
typedef struct {
    int side;       /* side length of square grid */
    int nodes;      /* total nodes = side * side */
    int dim;        /* input vector dimensionality (e.g., 256 for 16x16) */
    float *weights; /* weights array: nodes * dim floats (row-major: node0 w[], node1 w[], ...) */
} SOM;

/* Allocate a SOM and randomly initialize weights in [0,1) */
SOM *som_create(int side, int dim){
    SOM *s = (SOM*)malloc(sizeof(SOM));
    if(!s) return NULL;
    s->side = side;
    s->nodes = side * side;
    s->dim = dim;
    s->weights = (float*)malloc(sizeof(float) * s->nodes * dim);
    if(!s->weights){ free(s); return NULL; }
    for(int i=0;i<s->nodes * s->dim;i++) s->weights[i] = frand01();
    return s;
}






/* Free SOM */
void som_free(SOM *s){
    if(!s) return;
    if(s->weights) free(s->weights);
    free(s);
}






/* Euclidean distance squared between vector 'v' (dim floats) and node weights at node index n */
static float dist2_node(const SOM *s, int n, const float *v){
    const float *w = &s->weights[n * s->dim];
    float sum = 0.0f;
    for(int i=0;i<s->dim;++i){
        float d = v[i] - w[i];
        sum += d*d;
    }
    return sum;
}







/* Find Best Matching Unit (BMU) index for input vector v */
int som_bmu(const SOM *s, const float *v){
    int best = 0;
    float bestd = dist2_node(s, 0, v);
    for(int n=1;n<s->nodes;++n){
        float d = dist2_node(s, n, v);
        if(d < bestd){ bestd = d; best = n; }
    }
    return best;
}






/* squared euclidean distance between two grid coordinates */
static float grid_dist2(int x1, int y1, int x2, int y2){
    float dx = (float)(x1 - x2);
    float dy = (float)(y1 - y2);
    return dx*dx + dy*dy;
}







/* Train SOM on a dataset of M vectors (each dim floats).
   Simple batch-like online training:
     for epoch in 0..epochs-1:
       for each sample v:
         find bmu
         for each node j:
           compute neighborhood influence h = exp(-d_grid^2 / (2*radius^2))
           update weights: w += lr * h * (v - w)
   lr and radius decay over epochs.
*/
void som_train(SOM *s, const float *data, int M, int epochs, float init_lr, float init_radius){
    if(!s || !data || M <= 0) return;
    int nodes = s->nodes;
    int dim = s->dim;
    for(int ep = 0; ep < epochs; ++ep){
        /* decays */
        float t = (float)ep / (float)(epochs > 1 ? (epochs-1) : 1);
        float lr = init_lr * (1.0f - t); /* linear decay */
        if(lr < 0.01f*init_lr) lr = 0.01f*init_lr;
        float radius = init_radius * (1.0f - t); /* linear decay */
        if(radius < 1.0f) radius = 1.0f;
        float radius2 = radius * radius;

        for(int m=0;m<M;++m){
            const float *v = &data[m * dim];
            int bmu = som_bmu(s, v);
            int bx = bmu % s->side;
            int by = bmu / s->side;
            /* update nodes */
            for(int n=0;n<nodes;++n){
                int nx = n % s->side;
                int ny = n / s->side;
                float gd2 = grid_dist2(bx,by,nx,ny);
                /* neighborhood function (Gaussian) */
                float h = expf(-gd2 / (2.0f * radius2));
                if(h < 1e-6f) continue; /* negligible */
                float *w = &s->weights[n * dim];
                for(int d=0; d<dim; ++d){
                    /* w += lr * h * (v - w) */
                    w[d] += lr * h * (v[d] - w[d]);
                }
            }
        }
    }
}








/* Save SOM weights to simple text file:
   first line: nodes dim
   subsequent lines: each node weights separated by spaces
*/
int som_save(const SOM *s, const char *path){
    FILE *f = fopen(path, "w");
    if(!f) return 0;
    fprintf(f, "%d %d\n", s->nodes, s->dim);
    for(int n=0;n<s->nodes;++n){
        const float *w = &s->weights[n * s->dim];
        for(int d=0; d<s->dim; ++d){
            if(d) fputc(' ', f);
            fprintf(f, "%g", w[d]);
        }
        fputc('\n', f);
    }
    fclose(f);
    return 1;
}





/* Load SOM weights (expects same simple format as saved above).
   Returns allocated SOM* or NULL on failure.
*/
SOM *som_load(const char *path)
{
    FILE *f = fopen(path, "r");

    if(!f) 
        return NULL;

    int nodes, 
        dim;

    if(fscanf(f, "%d %d", &nodes, &dim) != 2)
    { 
        fclose(f); 
        
        return NULL; 
    }
    SOM *s = (SOM*)malloc(sizeof(SOM));

    if(!s)
    { 
        fclose(f); 

        return NULL; 
    }
    s->side = (int)round(sqrt((double)nodes));

    if(s->side * s->side != nodes) 
        s->side = nodes;                    /* fall back to 1 x nodes */

    s->nodes = nodes;
    s->dim = dim;
    s->weights = (float*)malloc(sizeof(float) * nodes * dim);

    if(!s->weights)
    { 
        free(s); 
        fclose(f); 
        
        return NULL; 
    }
    for(int n=0;n<nodes;++n)
    {
        for(int d=0;d<dim;++d)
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

/* ========== Labels load/save ========== */

/* Load labels mapping file:
   One line per node (node 0..nodes-1), each line is a label string (trimmed).
   Returns array of char* (size nodes). Caller must free entries and array.
*/
char **load_labels(const char *path, int nodes){
    FILE *f = fopen(path, "r");
    if(!f) return NULL;
    char **labels = (char**)malloc(sizeof(char*) * nodes);
    for(int i=0;i<nodes;++i) labels[i] = NULL;
    char buf[1024];
    int i = 0;
    while(i < nodes && fgets(buf, sizeof(buf), f)){
        /* trim newline */
        size_t L = strlen(buf);
        while(L > 0 && (buf[L-1] == '\n' || buf[L-1] == '\r')) { buf[--L] = '\0'; }
        labels[i] = strdup(buf);
        ++i;
    }
    fclose(f);
    /* If fewer labels than nodes, fill rest with NULL */
    return labels;
}

/* ========== Command-line and main flow ========== */

void print_usage(const char *prog){
    printf("SOM OCR tool (16x16 tiles)\n");
    printf("Usage:\n");
    printf("  %s --image <file> [options]\n", prog);
    printf("Options:\n");
    printf("  --image <file>       input image (png/jpg/bmp)\n");
    printf("  --tile <n>           tile size (default 16)\n");
    printf("  --somside <n>        som side length (default %d)\n", DEFAULT_SOM_SIDE);
    printf("  --train              train a new SOM from image tiles\n");
    printf("  --epochs <n>         training epochs (default %d)\n", DEFAULT_EPOCHS);
    printf("  --somout <file>      save learned SOM weights\n");
    printf("  --somload <file>     load SOM weights from file\n");
    printf("  --labels <file>      labels file mapping nodes->strings\n");
    printf("  --out <file>         output OCR text file (default %s)\n", DEFAULT_OUTFILE);
    printf("\nExamples:\n");
    printf(" Train SOM from image:  %s --image font.png --train --somside 8 --epochs 200 --somout som.txt\n", prog);
    printf(" Predict with weights:  %s --image input.png --somload som.txt --labels labels.txt --out result.txt\n", prog);
}

/* Utility: produce feature dataset by tiling image.
   Returns number of tiles produced, and allocates float* dataset = num_tiles * dim
   Caller must free dataset.
*/
float *create_tile_dataset(unsigned char *img, int img_w, int img_h, int img_ch,
                           int tile_w, int tile_h,
                           int *out_tiles_x, int *out_tiles_y, int *out_num_tiles)
{
    int tiles_x = img_w / tile_w;
    int tiles_y = img_h / tile_h;
    int num_tiles = tiles_x * tiles_y;
    int dim = tile_w * tile_h;
    float *data = (float*)malloc(sizeof(float) * num_tiles * dim);
    if(!data) return NULL;
    int t = 0;
    for(int ty=0; ty<tiles_y; ++ty){
        for(int tx=0; tx<tiles_x; ++tx){
            int px = tx * tile_w;
            int py = ty * tile_h;
            float *vec = &data[t * dim];
            tile_to_vector(img, img_w, img_h, img_ch, px, py, tile_w, tile_h, vec);
            ++t;
        }
    }
    *out_tiles_x = tiles_x;
    *out_tiles_y = tiles_y;
    *out_num_tiles = num_tiles;
    
    return data;
}

/* Write OCR output grid to file
   If labels is not NULL, labels[node] is printed; otherwise node index printed as integer.
*/
int write_ocr_output(const char *path, int tiles_x, int tiles_y, const int *bmu_indices, char **labels){
    FILE *f = fopen(path, "w");
    if(!f) { fprintf(stderr, "Failed to open output file '%s' for writing\n", path); return 0; }
    for(int y=0; y<tiles_y; ++y){
        for(int x=0; x<tiles_x; ++x){
            int idx = y * tiles_x + x;
            int node = bmu_indices[idx];
            if(labels && labels[node]){
                fprintf(f, "%s", labels[node]); /* label can be more than 1 char */
            } else {
                fprintf(f, "%d", node);
            }
            if(x < tiles_x-1) fputc(' ', f);
        }
        fputc('\n', f);
    }
    fclose(f);
    return 1;
}







//
// INTERACTIVE LABELING MODE
//
int interactive_labeling(const float *tiles, int tile_count, int dim,
                         const char *outfile)
{
    FILE *f = fopen(outfile, "w");
    if(!f) {
        fprintf(stderr, "Cannot write labels file '%s'\n", outfile);
        return 0;
    }

    printf("\n=== INTERACTIVE LABELING MODE ===\n");
    printf("For each tile, an ASCII 16x16 preview appears.\n");
    printf("Type a label (0-9, A-Z, etc), or press ENTER to skip.\n\n");

    char label[128];

    for(int t = 0; t < tile_count; t++)
    {
        printf("\nTile %d:\n", t);

        // ASCII preview
        for(int y = 0; y < 16; y++) {
            for(int x = 0; x < 16; x++) {
                float v = tiles[t*dim + y*16 + x];
                putchar(v > 0.5f ? '#' : '.');
            }
            putchar('\n');
        }

        printf("Label> ");
        fgets(label, sizeof(label), stdin);

        // remove newline
        label[strcspn(label, "\n")] = 0;

        if(strlen(label) == 0)
            fprintf(f, "?\n");         // skip label
        else
            fprintf(f, "%s\n", label);
    }

    fclose(f);

    printf("\nSaved labels to %s\n", outfile);
    return 1;
}












int main(int argc, char **argv)
{   
    int label_interactive = 0;
    const char *label_outfile = NULL;

    if(argc < 3)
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
    //const char *som_load = NULL;
    const char *som_load_path = NULL;
    const char *labels_file = NULL;
    const char *out_file = DEFAULT_OUTFILE;

    /* simple argv parsing */
    for(int i=1;i<argc;i++){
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
        else if(strcmp(argv[i], "--somload")==0 && i+1<argc) 
        {
            som_load_path = argv[++i];
        }
        else if(strcmp(argv[i], "--labels") == 0 && i+1 < argc) 
        { 
            labels_file = argv[++i]; 
        }
        else if(strcmp(argv[i], "--out") == 0 && i+1 < argc) 
        { 
            out_file = argv[++i]; 
        }
        else if(strcmp(argv[i], "--label-interactive") == 0 && i+1 < argc)
        {
            label_interactive = 1;
            label_outfile = argv[++i];
        }

        else 
        { 
            fprintf(stderr, "Unknown arg: %s\n", argv[i]); 
            print_usage(argv[0]); return 1; 
        }
    }

    if(!image_path)
    { 
        fprintf(stderr, "No image specified. Use --image <file>\n"); 

        return 1; 
    }

    int img_w, img_h, img_ch;
    unsigned char *img = load_image(image_path, &img_w, &img_h, &img_ch);

    if(!img) 
        return 2;
    printf("Loaded image %s: %dx%d channels=%d\n", image_path, img_w, img_h, img_ch);

    if(tile_size <= 0) 
        tile_size = DEFAULT_TILE;

    if(tile_size > img_w || tile_size > img_h)
    {
        fprintf(stderr, "Tile size %d is larger than image dimensions\n", tile_size);
        stbi_image_free(img);

        return 3;
    }

    int tiles_x, tiles_y, num_tiles;
    float *dataset = create_tile_dataset(img, img_w, img_h, img_ch, tile_size, tile_size,
                                        &tiles_x, &tiles_y, &num_tiles);
    if(!dataset)
    { 
        fprintf(stderr, "Failed to create tile dataset\n"); 
        stbi_image_free(img); 
        
        return 4; 
    }
    printf("Created %d tiles (%d x %d)\n", num_tiles, tiles_x, tiles_y);

    /* SOM dimension */
    int dim = tile_size * tile_size;

    SOM *som = NULL;
    if(som_load_path)
    {
        som = som_load(som_load_path);
        if(!som)
        {
            fprintf(stderr, "Failed to load SOM weights from '%s'\n", som_load_path);
            free(dataset); stbi_image_free(img); return 5;
        }
        if(som->dim != dim)
        {
            fprintf(stderr, "Loaded SOM dim (%d) != tile dim (%d)\n", som->dim, dim);
            som_free(som); free(dataset); stbi_image_free(img); return 6;
        }
        printf("Loaded SOM from '%s' (%d nodes, dim=%d)\n", som_load_path, som->nodes, som->dim);
    } 
    else 
    {
        /* create new SOM */
        som = som_create(som_side, dim);
        if(!som)
        { 
            fprintf(stderr, "Failed to create SOM\n"); 
            free(dataset); stbi_image_free(img); 
            
            return 7; 
        }
        printf("Created SOM side=%d nodes=%d dim=%d\n", som->side, som->nodes, som->dim);
    }

    if(do_train)
    {
        printf("Training SOM for %d epochs...\n", epochs);
        /* choose initial learning rate and radius */
        float init_lr = 0.5f;
        float init_radius = (float)(som->side) / 2.0f;
        som_train(som, dataset, num_tiles, epochs, init_lr, init_radius);
        printf("Training completed.\n");
        if(som_out)
        {
            if(som_save(som, som_out)) 
                printf("Saved SOM weights to %s\n", som_out);
            else 
                fprintf(stderr, "Failed to save SOM to %s\n", som_out);
        }
    }

    /* load labels if provided */
    char **labels = NULL;
    if(labels_file)
    {
        labels = load_labels(labels_file, som->nodes);

        if(!labels) 
            fprintf(stderr, "Warning: failed to load labels from %s (will output node indices)\n", labels_file);
        else 
            printf("Loaded labels file '%s'\n", labels_file);
    }

    /* For each tile, find BMU */
    int *bmus = (int*)malloc(sizeof(int) * num_tiles);

    if(!bmus) 
    { 
        fprintf(stderr, "OOM\n"); som_free(som); free(dataset); stbi_image_free(img); return 8; 
    }
    for(int t=0;t<num_tiles;++t)
    {
        const float *v = &dataset[t * dim];
        int b = som_bmu(som, v);
        bmus[t] = b;
    }

    /* write output file */
    if(write_ocr_output(out_file, tiles_x, tiles_y, bmus, labels))
    {
        printf("Wrote OCR output to %s\n", out_file);
    } 
    else 
    {
        fprintf(stderr, "Failed to write OCR output\n");
    }

    /* cleanup */
    if(labels)
    {
        for(int i=0;i<som->nodes;++i) if(labels[i]) free(labels[i]);

        free(labels);
    }
    free(bmus);
    som_free(som);
    free(dataset);
    stbi_image_free(img);


    return 0;
}

/* ========== end of file ========== */

/* stb_image.h is required. If you don't already have it, fetch from:
   https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
   Place stb_image.h in the same directory as this source file.
*/


