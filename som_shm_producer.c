/* som_shm_producer.c
   Example producer helpers for writing SOM state into POSIX shared memory.
*/

#include "som_shm.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include <sys/stat.h>









int som_shm_producer_create(const char *name, int Side, int nInputNodes, int nPatterns, struct som_shm_hdr **hdr_out, float **data_out, size_t *size_out)
{
    if (!name || !hdr_out || !data_out || !size_out) 
        return -1;

    size_t sz = som_shm_calc_size(Side, nInputNodes, nPatterns);

    /* try to unlink any stale shared memory with this name first (idempotent) */
    shm_unlink(name);

    /* debug: print requested size */
    /* printf("[som_shm_producer] creating shm '%s' size=%zu\n", name, sz); */

    int fd = shm_open(name, O_CREAT | O_RDWR, 0600);
    

    if (fd < 0) 
    { 
        perror("shm_open"); 
        
        return -1; 
    }


    if (ftruncate(fd, (off_t)sz) != 0) 
    { 
        perror("ftruncate"); 
        
        close(fd); return -1; 
    }


    void *m = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);

    if (m == MAP_FAILED) 
    { 
        perror("mmap"); 
        
        close(fd); return -1; 
    }
    close(fd);


    struct som_shm_hdr *hdr = (struct som_shm_hdr*)m;

    float *data = (float*)((char*)m + sizeof(struct som_shm_hdr));

    /* zero out header and data */
    memset(m, 0, sz);
    hdr->magic = SOM_SHM_MAGIC;
    hdr->version = SOM_SHM_VERSION;
    hdr->seq = 0;
    hdr->Side = Side;
    hdr->nInputNodes = nInputNodes;
    hdr->nOutputNodes = Side * Side;
    hdr->nPatterns = nPatterns;
    hdr->q = 0;
    hdr->nlterations = 0;

    *hdr_out = hdr;
    *data_out = data;
    *size_out = sz;



    return 0;
}




int som_shm_producer_close(const char *name, struct som_shm_hdr *hdr, float *data, size_t size)
{
    (void)name;

    if (!hdr) 
        return -1;

    if (munmap((void*)hdr, size) != 0) 
    { 
        perror("munmap"); 
        
        return -1; 
    }


    return 0;
}





int som_shm_producer_publish(struct som_shm_hdr *hdr, float *data,
                             const float *out0_flat, const float *out2_flat, const float *weights_flat)
{
    if (!hdr) 
        return -1;


    /* simple seq protocol: increment to odd, write, increment to even */
    __sync_fetch_and_add(&hdr->seq, 1ULL);                                  /* make odd */


    /* copy data into contiguous data buffer (order: out0, out2, weights) */
    int Side = hdr->Side;
    int nInput = hdr->nInputNodes;
    int nOutput = hdr->nOutputNodes;
    int nPatterns = hdr->nPatterns;

    size_t off = 0;
    size_t out0_count = (size_t)nPatterns * nInput;
    size_t out2_count = (size_t)nPatterns * nOutput;
    size_t wts_count  = (size_t)nOutput * nInput;


    if (out0_flat && out0_count) 
        memcpy(&data[off], out0_flat, out0_count * sizeof(float));

    off += out0_count;


    if (out2_flat && out2_count) 
        memcpy(&data[off], out2_flat, out2_count * sizeof(float));

    off += out2_count;


    if (weights_flat && wts_count) 
        memcpy(&data[off], weights_flat, wts_count * sizeof(float));


    /* memory barrier */
    __sync_synchronize();
    __sync_fetch_and_add(&hdr->seq, 1ULL);                                  /* make even */




    return 0;
}
