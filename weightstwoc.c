/* 
 * Name: Mwin-dagao
 * Date: 11/16/2025
 * Neural Networks & Programming Tools
 * weights.c
 *
 * Generates random weights for a neural network.
 * Usage: weights seed in hidden out [abs_max_wt]
 */

/*
 * Combined clean version of weights generator
 * - Cleaner formatting
 * - Prints input→hidden AND hidden→output weights
 * - Automatically saves to weights.dat
 */

#include <stdio.h>
#include <stdlib.h>

#define MAXWEIGHT   0.3f
#define SCALEWEIGHT 32767.0f
#define ITEMS       8

int main(int argc, char *argv[])
{
    FILE *fp;
    float scale = SCALEWEIGHT;
    float wmax;
    int i, j;
    int nInputNodes, nHiddenNodes, nOutputNodes;

    if (argc < 5) {
        printf("Usage: weights seed in hidden out [abs_max_wt]\n");
        exit(1);
    }

    srand((unsigned) atol(argv[1]));

    nInputNodes = atol(argv[2]);
    nHiddenNodes = atol(argv[3]);
    nOutputNodes = atol(argv[4]);

    wmax = (argc > 5) ? atof(argv[5]) : MAXWEIGHT;

    fp = fopen("weights.dat", "w");
    if (!fp) {
        perror("weights.dat");
        exit(1);
    }

    /* -------- Input → Hidden weights -------- */
    for (i = 0; i < nHiddenNodes; i++) {
        for (j = 0; j < nInputNodes + 1; j++) {   // +1 for bias
            float frand = rand();
            float w = wmax * (1.0f - 2.0f * frand / scale);
            fprintf(fp, "%9.6f%c", w,
                ((j + 1) % ITEMS == 0) ? '\n' : ' ');
        }
        fprintf(fp, "\n");
    }

    /* -------- Hidden → Output weights -------- */
    for (i = 0; i < nOutputNodes; i++) {
        for (j = 0; j < nHiddenNodes + 1; j++) { // +1 for bias
            float frand = rand();
            float w = wmax * (1.0f - 2.0f * frand / scale);
            fprintf(fp, "%9.6f%c", w,
                ((j + 1) % ITEMS == 0) ? '\n' : ' ');
        }
        fprintf(fp, "\n");
    }

    fclose(fp);

    printf("weights.dat created successfully.\n");

    return 0;
}




































// #include <stdio.h>
// #include <stdlib.h>

// #define MAXWEIGHT       ((float)0.3)     /* default max weight         */
// #define SCALEWEIGHT     ((float)32767)   /* normalization scale factor */
// #define ITEMS           8                /* items printed per line     */

// int main(int argc, char *argv[])
// {
//     float scale = SCALEWEIGHT;
//     float wmax;
//     int i, j;
//     int nInputNodes, nHiddenNodes, nOutputNodes;

//     /* abs_max_wt is optional, but at least 4 arguments are required */
//     if (argc < 5)
//     {
//         printf("Usage: weights seed in hidden out [abs_max_wt]\n");
//         return 1;
//     }

//     srand((unsigned) atol(argv[1]));
//     nInputNodes  = atol(argv[2]);
//     nHiddenNodes = atol(argv[3]);
//     nOutputNodes = atol(argv[4]);

//     /* if user does not give 5th argument, use default */
//     if (argc >= 6)
//         wmax = atof(argv[5]);
//     else
//         wmax = MAXWEIGHT;

//     if (wmax == 0)
//         wmax = MAXWEIGHT;

//     /* Generate weights for: Input → Hidden (including bias) */
//     for (i = 0; i < nHiddenNodes; i++)
//     {
//         for (j = 0; j < nInputNodes; j++)
//         {
//             float frand = rand();
//             float w = wmax * (1.0f - 2.0f * frand / scale);

//             /* print 8 items per line */
//             if ((j + 1) % ITEMS == 0)
//                 printf("%9.6f\n", w);
//             else
//                 printf("%9.6f ", w);
//         }
//         printf("\n");  /* separate each hidden neuron block */
//     }

//     return 0;
// }
