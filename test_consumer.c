/* test_consumer.c
   Minimal test to read from shared memory and verify consumer works.
*/
#include "som_shm.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>






int main(int argc, char *argv[]) 
{
    if (argc < 2) 
    {
        fprintf(stderr, "Usage: %s <shm_name>\n", argv[0]);

        return 1;
    }

    const char *shm_name = argv[1];

    
    fprintf(stderr, "[TEST] Opening shm '%s'\n", shm_name);

    struct som_shm_hdr *hdr = NULL;

    float *data = NULL;

    size_t size = 0;


    
    if (som_shm_consumer_open(shm_name, &hdr, &data, &size) != 0) 
    {
        fprintf(stderr, "[TEST] Failed to open shm\n");

        return 1;
    }


    
    fprintf(stderr, "[TEST] Shm opened: size=%zu\n", size);

    fprintf(stderr, "[TEST] Header magic=0x%08x version=%u seq=%lu\n",
            hdr->magic, hdr->version, hdr->seq);
    


    for (int i = 0; i < 5; i++) 
    {
        fprintf(stderr, "\n[TEST] Iteration %d\n", i);
        

        int nInput = hdr->nInputNodes;
        int nOutput = hdr->nOutputNodes;
        int nPatterns = hdr->nPatterns;
        

        size_t out0_sz = nPatterns * nInput * sizeof(float);
        size_t out2_sz = nPatterns * nOutput * sizeof(float);
        size_t wts_sz = nOutput * nInput * sizeof(float);

        
        fprintf(stderr, "[TEST] Allocating: out0=%zu out2=%zu weights=%zu\n", out0_sz, out2_sz, wts_sz);
        

        float *out0 = (float*)malloc(out0_sz);
        float *out2 = (float*)malloc(out2_sz);
        float *weights = (float*)malloc(wts_sz);
        

        if (!out0 || !out2 || !weights) 
        {
            fprintf(stderr, "[TEST] malloc failed\n");

            return 1;
        }
        

        fprintf(stderr, "[TEST] Calling som_shm_consumer_try_read...\n");


        int rc = som_shm_consumer_try_read(hdr, data, out0, out2, weights);


        fprintf(stderr, "[TEST] Read returned: %d\n", rc);
        

        if (rc) 
        {
            fprintf(stderr, "[TEST] Read successful. out0[0]=%f out2[0]=%f weights[0]=%f\n",
                    out0[0], out2[0], weights[0]);
        }
        
        
        free(out0);
        free(out2);
        free(weights);
        

        sleep(1);
    }


    
    fprintf(stderr, "[TEST] Closing shm\n");

    som_shm_consumer_close(shm_name, hdr, data, size);

    fprintf(stderr, "[TEST] Done\n");




    
    return 0;
}
