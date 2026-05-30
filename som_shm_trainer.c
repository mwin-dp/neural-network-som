/* som_shm_trainer.c
   Simple demo trainer that publishes synthetic SOM state into POSIX shared memory
   so the `netshow_sdl -shm /name` visualizer can read and display updates.

   Build:
     clang -O2 -Wall som_shm_trainer.c som_shm_producer.c -o som_shm_trainer

   Usage:
     ./som_shm_trainer /my_som_shm
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <math.h>

#include "som_shm.h"






int main(int argc, char **argv)
{
    const char *shm_name = (argc > 1) ? argv[1] : "/som_demo_shm";
    int Side = 8;
    int nInput = 6;
    int nPatterns = 16;

    struct som_shm_hdr *hdr = NULL;
    float *data = NULL;
    size_t size = 0;

    if (som_shm_producer_create(shm_name, Side, nInput, nPatterns, &hdr, &data, &size) != 0) 
    {
        fprintf(stderr, "Failed to create shared memory %s\n", shm_name);

        return 1;
    }

    int nOutput = Side * Side;
    size_t out0_count = (size_t)nPatterns * nInput;
    size_t out2_count = (size_t)nPatterns * nOutput;
    size_t wts_count  = (size_t)nOutput * nInput;

    float *out0 = (float*)malloc(out0_count * sizeof(float));
    float *out2 = (float*)malloc(out2_count * sizeof(float));
    float *wts  = (float*)malloc(wts_count  * sizeof(float));

    if (!out0 || !out2 || !wts) 
    {
        fprintf(stderr, "Allocation failed\n");
        som_shm_producer_close(shm_name, hdr, data, size);

        return 1;
    }

    srand((unsigned)time(NULL));

    /* init patterns and weights */
    for (size_t i = 0; i < out0_count; ++i) 
        out0[i] = (float)rand() / RAND_MAX;

    for (size_t i = 0; i < wts_count; ++i)  
        wts[i]  = (float)rand() / RAND_MAX;

    /* compute a simple softmax activations per pattern for demo */
    for (int p = 0; p < nPatterns; ++p) 
    {
        float sum = 0.0f;
        for (int o = 0; o < nOutput; ++o) 
        {
            size_t idx = (size_t)p * nOutput + o;

            /* similarity like measure to first input dim */
            float sim = 0.0f;

            for (int d = 0; d < nInput; ++d) 
            {
                float ip = out0[(size_t)p * nInput + d];
                float wt = wts[(size_t)o * nInput + d];
                float diff = ip - wt;
                sim -= diff * diff;
            }

            /* map to positive */
            out2[idx] = expf(sim * 5.0f);
            sum += out2[idx];
        }

        for (int o = 0; o < nOutput; ++o) 
        {
            size_t idx = (size_t)p * nOutput + o;

            out2[idx] /= (sum + 1e-12f);
        }
    }

    printf("Publishing demo SOM to shm '%s' (Side=%d, nInput=%d, nPatterns=%d)\n",
           shm_name, Side, nInput, nPatterns);

    int iter = 0;

    while (1) 
    {
        /* mutate weights slowly */
        for (size_t i = 0; i < wts_count; ++i) 
        {
            float delta = ((float)rand() / RAND_MAX - 0.5f) * 0.02f;

            wts[i] += delta;

            if (wts[i] < 0.0f) 
                wts[i] = 0.0f;


            if (wts[i] > 1.0f) 
                wts[i] = 1.0f; 
        }


        /* recompute activations */
        for (int p = 0; p < nPatterns; ++p) 
        {
            float sum = 0.0f;

            for (int o = 0; o < nOutput; ++o) 
            {
                float sim = 0.0f;

                for (int d = 0; d < nInput; ++d) 
                {
                    float ip = out0[(size_t)p * nInput + d];

                    float wt = wts[(size_t)o * nInput + d];

                    float diff = ip - wt;

                    sim -= diff * diff;
                }

                out2[(size_t)p * nOutput + o] = expf(sim * 5.0f);

                sum += out2[(size_t)p * nOutput + o];
            }

            for (int o = 0; o < nOutput; ++o)
                out2[(size_t)p * nOutput + o] /= (sum + 1e-12f);
        }

        /* update header metadata then publish */
        hdr->q = iter;
        hdr->nlterations = 1000000; /* arbitrary large total */
        

        som_shm_producer_publish(hdr, data, out0, out2, wts);

        ++iter;
        usleep(100000); /* 100 ms */
    }

    /* unreachable in demo, but tidy up */
    free(out0); 
    free(out2); 
    free(wts);

    som_shm_producer_close(shm_name, hdr, data, size);


    return 0;
}
