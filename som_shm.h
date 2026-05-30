/* som_shm.h
   Simple POSIX shared-memory protocol for sharing SOM state between
   a trainer process (producer) and the visualizer (consumer).

   Protocol notes:
   - Writer uses a 64-bit sequence counter (seq). Writer sets seq to odd
     while writing, then increments to even after write completes. Reader
     retries until it observes the same even seq before/after read.
   - Layout: header struct followed by three float arrays:
       out0: nPatterns * nInputNodes
       out2: nPatterns * nOutputNodes
       Weights: nOutputNodes * nInputNodes
   - This is intentionally minimal and lock-free; it assumes writer and
     reader run on same machine and memory coherency is provided by
     atomic seq updates and memory barriers.
*/

#ifndef SOM_SHM_H
#define SOM_SHM_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SOM_SHM_MAGIC 0x534F4D53u /* 'SOMS' */
#define SOM_SHM_VERSION 1

/* header placed at start of shared memory */
struct som_shm_hdr 
{
    uint32_t magic;
    uint32_t version;
    uint64_t seq;        /* seq counter for writer -> reader ordering */
    int32_t Side;
    int32_t nInputNodes;
    int32_t nOutputNodes;
    int32_t nPatterns;
    int32_t q;
    int32_t nlterations;

    /* padding to 64 bytes */
    uint8_t _pad[64 - (4+4+8+4*6)];
};

/* Helper to compute required shared memory size for given dimension */
static inline size_t som_shm_calc_size(int Side, int nInputNodes, int nPatterns)
{
    int nOutputNodes = Side * Side;
    size_t out0 = (size_t)nPatterns * (size_t)nInputNodes;
    size_t out2 = (size_t)nPatterns * (size_t)nOutputNodes;
    size_t wts  = (size_t)nOutputNodes * (size_t)nInputNodes;
    size_t total_floats = out0 + out2 + wts;
    return sizeof(struct som_shm_hdr) + total_floats * sizeof(float);
}


/* Producer API */
int som_shm_producer_create(const char *name, int Side, int nInputNodes, int nPatterns, struct som_shm_hdr **hdr_out, float **data_out, size_t *size_out);
int som_shm_producer_close(const char *name, struct som_shm_hdr *hdr, float *data, size_t size);
int som_shm_producer_publish(struct som_shm_hdr *hdr, float *data,
                             const float *out0_flat, const float *out2_flat, const float *weights_flat);


/* Consumer API */
int som_shm_consumer_open(const char *name, struct som_shm_hdr **hdr_out, float **data_out, size_t *size_out);
int som_shm_consumer_close(const char *name, struct som_shm_hdr *hdr, float *data, size_t size);


/* returns 1 if new consistent data copied into buffers, 0 if no new data */
int som_shm_consumer_try_read(struct som_shm_hdr *hdr, float *data, float *out0_dst, float *out2_dst, float *weights_dst);


#ifdef __cplusplus
}
#endif

#endif
