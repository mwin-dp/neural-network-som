/* 
* Name: Dassah Prosper
*  Date: 11/16/2025
*   Neural Networks & Programming Tools 
*   weights.c
    *    For use with a Neural Network with learnable biases, such as batchnet.c 
    *       weights seed in hidden out [abs_max_wt]
    *       Specifying abs_max_wt is optional, default value is 0.3
    *       Output is stdout:   can be redirected to weights.dat 
*
*   This PROGRAM GENERATES RANDOM WEIGHTS to be used in a Neural Network 
*       which has the number of nodes as specified above.
*/
#include <stdio.h>
#include <stdlib.h>



#define   MAXWEIGHT       ((float) 0.3)           /* maximum weight           */
#define   SCALEWEIGHT     ((float) 32767)         /* normalising scale factor */
#define   ITEMS           8                      /* itesm printed per line   */



int main(int argc, char *argv[])
{
    float   scale = SCALEWEIGHT;                  /* normalize weights in range += 1 */
    float   wmax;                                 /* vmax is abs value of max weight */
    int    i,
           j,
           nInputNodes,
           nHiddenNodes,
           nOutputNodes;


    if (argc < 5)                               /* specifying abs_max_wt is optional */
    {
        printf("Usage:  weights seed in hidden out [abs_max_wt]\n");
        
        exit(1);
    }

    srand((unsigned)atol(argv[1]));             /* parameter is random seed */
    nInputNodes = atol(argv[2]);                /* number of inout nodes    */
    nHiddenNodes = atol(argv[3]);               /* number of hidden nodes   */
    nOutputNodes = atol(argv[4]);               /* number of output nodes   */


    /* Set Range of Initial Weights */
    if ((wmax = atof(argv[5])) == 0)
    {
        wmax = MAXWEIGHT;                       /* default value, if not specified */
    }


    /* Set Weights to Random Number betwwen -wmax and wmax */
    /*      Generate Initial Layer 1 Weights, including a LEARNABLE BIAS for each HIDDEN UNIT */
    for ( i = 0; i < nHiddenNodes; i++)
    {
        for ( j = 0; j < nInputNodes; j++)
        {
            float frand = rand();
            float w2 = wmax * (1.0 - 2 * frand / scale);

        //  printf("%9.6f%c", w2, (j%ITEMS == ITEMS - 1 || j == nHiddenNodes) ? '\n' : ' ');

            printf("%9.6f", w2);
            
            if ((j + 1) % ITEMS == 0)
                printf("\n");
            else
                printf(" ");
        }   
    }        
}

