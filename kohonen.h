/*
*   kohonen.h
*   Name: Mwin-dagao
*   Date: 11/18/2025
*/

#define     TRUE    1
#define     FALSE   0
#define     ESC     27
#define     ABORT   17      /* ^Q */
#define     ITEMS   8

extern MATRIX   out0;                   /* input layer */
extern MATRIX   out2;                   /* output layer */
extern MATRIX   Weights;                /* weights input : output */
extern VECTOR   PatternID;              /* identifier for each stored pattern */
extern int      nInputNodes;            /* number of input nodes */
extern int      nOutputNodes;           /* number of output nodes */
extern int      nPatterns;              /* number of patterns desired */
extern int      nIterations;            /* number of iterations desired */
extern int      p;                      /* index pattern number */
extern int      Side;                   /* size of one side of output rectangle */
extern long     Tk;                     /* elapsed time in time steps */
extern float     eta;                    /* actual learning rate */
extern int      DensityFunction;        /* probability density of patterns */
extern int      q;                      /* epoch count */
extern int      t;                      /* time step in current segment */
