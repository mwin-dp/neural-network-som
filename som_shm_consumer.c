/* som_shm_consumer.c
   Consumer helpers to map and read SOM state from POSIX shared memory.
*/

#include "som_shm.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

int som_shm_consumer_open(const char *name, struct som_shm_hdr **hdr_out, float **data_out, size_t *size_out)
{
    if (!name || !hdr_out || !data_out || !size_out) 
        return -1;

    int fd = shm_open(name, O_RDONLY, 0);


    if (fd < 0) 
    { 
        perror("shm_open"); 
        
        return -1; 
    }

    /* determine mapping size using fstat (lseek may be unreliable for shm on macOS) */
    struct stat st;

    if (fstat(fd, &st) != 0) 
    { 
        perror("fstat"); close(fd); 
        
        return -1; 
    }
    off_t sz = st.st_size;

    if (sz <= 0) 
    { 
        close(fd); 
        
        fprintf(stderr, "shm size invalid\n"); 
        
        return -1; 
    }

    void *m = mmap(NULL, (size_t)sz, PROT_READ, MAP_SHARED, fd, 0);

    if (m == MAP_FAILED) 
    { 
        perror("mmap"); 
        
        close(fd); 
        
        return -1; 
    }
    close(fd);



    struct som_shm_hdr *hdr = (struct som_shm_hdr*)m;

    if (hdr->magic != SOM_SHM_MAGIC) 
    { 
        munmap(m, (size_t)sz); 
        
        fprintf(stderr, "bad shm magic\n"); return -1; 
    }

    float *data = (float*)((char*)m + sizeof(struct som_shm_hdr));

    *hdr_out = hdr; *data_out = data; *size_out = (size_t)sz;


    return 0;
}





int som_shm_consumer_close(const char *name, struct som_shm_hdr *hdr, float *data, size_t size)
{
    (void)name; 
    (void)data;


    if (!hdr) 
        return -1;



    if (munmap((void*)hdr, size) != 0) 
    { 
        perror("munmap"); 
        
        return -1; 
    }


    return 0;
}







int som_shm_consumer_try_read(struct som_shm_hdr *hdr, float *data, float *out0_dst, float *out2_dst, float *weights_dst)
{
    if (!hdr || !data) 
        return 0;


    /* basic header sanity checks to avoid misinterpreting memory */
    if (hdr->magic != SOM_SHM_MAGIC) 
        return 0;


    if (hdr->version != SOM_SHM_VERSION) 
        return 0;

    int Side = hdr->Side;
    int nInput = hdr->nInputNodes;
    int nOutput = hdr->nOutputNodes;
    int nPatterns = hdr->nPatterns;


    if (nInput <= 0 || nOutput <= 0 || nPatterns <= 0) 
        return 0;


    /* crude upper bounds to catch corrupted headers */
    if (nInput > 10000 || nOutput > 10000 || nPatterns > 100000) 
        return 0;


    uint64_t s1 = hdr->seq;

    if (s1 & 1) 
        return 0;                                                           /* writer in-progress */


    /* read header snapshot (already captured into locals above) */
    size_t off = 0;
    size_t out0_count = (size_t)nPatterns * nInput;
    size_t out2_count = (size_t)nPatterns * nOutput;
    size_t wts_count  = (size_t)nOutput * nInput;



    /* copy to destinations if provided */
    if (out0_dst && out0_count) 
        memcpy(out0_dst, &data[off], out0_count * sizeof(float));

    off += out0_count;

    if (out2_dst && out2_count) 
        memcpy(out2_dst, &data[off], out2_count * sizeof(float));

    off += out2_count;


    if (weights_dst && wts_count) 
        memcpy(weights_dst, &data[off], wts_count * sizeof(float));

    __sync_synchronize();

    uint64_t s2 = hdr->seq;

    if (s2 != s1 || (s2 & 1)) 
        return 0;                                                           /* inconsistent read */

    return 1;                                                               /* success */
}
