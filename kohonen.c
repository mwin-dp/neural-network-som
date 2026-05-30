/*
*   kohonen.c
*   Name: Mwin-dagao
*   Date: 11/18/2025
*
*   Kohonen Self-Organizing Neural Network 


/*
*   kohonen.c
*   Name: Mwin-dagao
*   Date: 11/18/2025



************** Source and run files for Self-organizing network
rem demo. bat
kohonen -e1 -t1000 -T5 -n.5 -a.2 demo.run
rem This batch command runs a simple demo of the Kohonen net.
rem The command options are as follows:
rem -e1 display network every iteration
rem -t1000 time steps during which neighborhood decreases linearly
rem -T5 factor by which above time interval is lengthened
rem -n.5 size of initial neighborhood as fraction of whole layer
rem -a.2 factor by which learning rate is decreased
******************************************************************
demo.run sample run file
1
kohonen.out my.dat RANDOM kohonen.wts 100 200 2 64 .3
npats number of patterns
Maximum number of patterns to read from pattern in file.

format of run file:
line 1: number of runs
line 2: description of run 1
...
line n: description of run n

format of run description line:
  fres fpat fwtsin fwtsout npats nepochs nin nout eta
where:
fres       results out filename
        final output activations
fpats      patterns in filename
        training or test set. If name is RANDOM then patterns are
        generated automatically with a random distribution:
        RANDOM/S square probability distribution
        RANDOM/C cross
        RANDOM/T triangle
fwtsin      weights in filename
        Initial values of weights. If name is RANDOM then weights
        are generated automatically.
fwtsout     weights out filename
        final weight values.
npats       number of patterns
        Maximum number of patterns to read from pattern in file.
nepochs     number of epochs
        Maximum number of epochs (complete presentations of pattern
        set) 
nin       number of input nodes
nout       number of output nodes
        A rectangular output array is assumed.
eta       learning factor.


******************************************************************
my.dat    sample data file 
.2 .2     0
.2 .2     1
 2 .2     2
.8 .2     3
.2 .2     4
.2 .2     5
.1 .9     6
.2 .2     7
.2 .2     8
.2 .8     9
.8 .2     10
.8 .2     11
.2 .2     12
.2 .8     13
.8 .2     14
.2 .2     15

******************************************************************
*/
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <ctype.h>
#include <string.h>
#include <time.h>
#include "vector.h"
#include "graphnet.h"
#include "kohonen.h"



void help(void);
void readweights(char *szWeights);
void readpatterns(char *szPattern);
void writeweights(char *szWeights);
void writeactivations(char *szResults);
int findwinner(int p);
void normalizeweights(int j);
/* Utility functions (declared in utils.h) */
#include "utils.h"


/* Define storage for net layers and weights */
MATRIX   out0;                   /* input layer */
MATRIX   out2;                   /* output layer */
MATRIX   Weights;                /* weights input : output */
VECTOR   PatternID;              /* identifier for each stored pattern */
int      nInputNodes;            /* number of input nodes */
int      nOutputNodes;           /* number of output nodes */
int      nPatterns;              /* number of patterns desired */
int      nIterations;            /* number of iterations desired */
int      p;                      /* index pattern number */
int      Side;                   /* size of one side of output rectangle */
long     Tk;                     /* elapsed time in time steps */
float     eta;                    /* actual learning rate */
int      DensityFunction;        /* probability density of patterns */
int      q;                      /* epoch count */
int      t;                      /* time step in current segment */



int main(int argc, char *argv[])
{
    float eta0 = 0.3;                           /* default initial learning rate */
    float etaShrink0 = .2;                      /* learning rate decrease factor */
    int i;                            /* index input layer */
    int j;                            /* index output layer */
    int r;                                     /* run number */
    int n;                                     /* requested number of nodes */
    int nRuns;                                 /* number of runs */
    int T1 = 1000;                             /* time interval during which eta decreases */                         
    int T1f = 5;                               /* time interval increase factor */
    int T2 = 10;                               /* display updating interval */
    char MonitorNet = 0;                       /* true when network monitor request */
    int Neighborhood0;                         /* initial neighborhood */
    float NeighborSize = .5;                    /* size as fraction of net */
    int Neighborhood;                          /* current neighborhood */
    FILE *fpRun;                               /* run file */
    char szResults[66];                        /* various file pathnames */
    char szPattern[66];
    char szWeights[66];
    char szWeightsOut[66];
    char *progname = *argv;                     /* name of executable */
    int WinnerHorizontal;                       /* location of winner in output rectangle */
    int WinnerVertical;                         
    int left;                                   /* neighborhood boundary of winner */
    int right;
    int top;
    int bottom;
    int h;                                      /* horizontal/vertical location of current node */
    int v;


    /* Read optional - arguments */
    for (; argc > 1; argc--)
    {
        char *arg = *++argv;

        if (*arg != '-')
            break;

        switch (*++arg)
        {
        case 'e':   sscanf(++arg, "%d", &T2);
            break;
        case 't':   sscanf(++arg, "%d", &T1);
            break;
        case 'T':   sscanf(++arg, "%d", &T1f);
            break;
        case 'n':   sscanf(++arg, "%f", &NeighborSize);
            break;
        case 'a':   sscanf(++arg, "%f", &etaShrink0);
            break;
        
        default:
            break;
        }  
    }
    
    if (argc < 2)
        help();
        
    
    /* Open RUN FILE for Reading */
    if ((fpRun = fopen(*argv, "r")) == NULL)
    {
        fprintf(stderr, "%s: can't open file %s\n", progname, *argv);
        
        exit(1);
    }
    

    /* READ first item: number of runs */
    if (fscanf(fpRun, "%d", &nRuns) != 1)
    {
        fprintf(stderr, "%s: can't read number of runs from %s\n", progname, *argv);
        fclose(fpRun);
        exit(1);
    }


    /*------------------------ Beginning of Work LOOP --------------------------*/
    for ( r = 0; r < nRuns; r++)
    {
        /* READ and PARSE the run specification line */
        int fields = fscanf(fpRun, 
            "%s %s %s %s %d %d %d %d %f %f",
            szResults,
            szPattern,
            szWeights,
            szWeightsOut,
            &nPatterns,
            &nIterations,
            &nInputNodes,
            &nOutputNodes,
            &eta0,
            &etaShrink0
        );
        
        if (fields != 10)
        {
            fprintf(stderr, "Warning: run %d has incomplete specification (got %d fields, expected 10)\n", r, fields);
            continue;
        }

        /* Must be rectangular output layer topology */
        Side = sqrt((double)nOutputNodes);
        n = Side * Side;

        if (n != nOutputNodes)
        {
            fprintf(stderr, "Rectangular output layer adjusted to %d (from %d)\n", n, nOutputNodes);

            nOutputNodes = n;
        }


        /*--------------- allocate dynamic storage for all data -----------------------*/
        MatrixAllocate(&out0,       nPatterns,      nInputNodes);
        MatrixAllocate(&out2,       nPatterns,      nOutputNodes);
        MatrixAllocate(&Weights,    nOutputNodes,      nInputNodes);
        VectorAllocate(&PatternID, nPatterns);



        /*--------------- Read the initial weight matrices ----------------------------*/
        readweights(szWeights);

        /*--------------- Read in ALL PATTERNS to be LEARNED  ----------------------------*/
        readpatterns(szPattern);

        fprintf(stderr, nIterations > 1 ? "Training...\n": "Testing\n");


        /*--------------- BEGIN ITERATION LOOP  ----------------------------*/
        /* set initial values for iterations */
        eta           = eta0;                             /* learning rate */
        Neighborhood0 = Side * NeighborSize;
        Tk            = 0;                                /* number of time steps elapsed */
        t             = 0;                                

        /* 
        *   Basic Unit of Operation is time step t 
        *       this inner loop presents T1 time steps 
        *       for each time step
        *          - one pattern is presented
        *          - a winner selected 
        *          - weights of neighborhood adapted 
        */
        /* Each ITERATION 'q' is one epoch ( complete pattern set )*/
        for ( q = 0; q < nIterations; q++)
        {
            for ( p = 0; p < nPatterns; p++)
            {
                int Winner;                             /* index in output layer of winning unit */

                /*---------------------- compute output layer activation -------------------------*/
                for ( j = 0; j < nOutputNodes; j++)
                {
                    float sum = 0;

                    for ( i = 0; i < nInputNodes; i++)
                        sum += Weights[j][i] * out0[p][i];
                    
                    out2[p][j] = sum;
                }

                /* !NB! want only the winner to output a value 
                *     all other nodes should be quiescent.
                *   This can be done by a post processing layer.
                */
                /*------------------------- FIND WINNING Unit -----------------------------*/
                Winner = findwinner(p);

                /*---------------------- ADAPT WEIGHTS INPUT : OUTPUT ---------------------*/
                /*
                *   Define the neighborhood:  
                *       Only the weights to those units in the neighborhood of the winner are adjusted 
                */

                /* horizontal and vertical coordinates of winner in two-dimensional output space */
                WinnerHorizontal = Winner % Side;
                WinnerVertical = Winner / Side;


                /* Neighborhood WIDTH is a LINEAR SHRINKING FUNCTION of the DISCRETE time STEP, t */
                Neighborhood = (int)(Neighborhood0 * (1.0f - (float)t / (float)T1) + 1.0f);

                /* CONSTRAIN Neighborhood to LIMITS of ARRAY */
                left = (WinnerHorizontal - Neighborhood < 0) ? 0 : WinnerHorizontal - Neighborhood;
                right = (WinnerHorizontal + Neighborhood > Side - 1) ? Side - 1 : WinnerHorizontal + Neighborhood;
                top = (WinnerVertical - Neighborhood < 0) ? 0 : WinnerVertical - Neighborhood;
                bottom = (WinnerVertical + Neighborhood > Side - 1) ? Side - 1 : WinnerVertical + Neighborhood;

                /* LEARNING Co-Officient is a LINEAR SHRINKING FUNCTION of the DISCRETE time STEP, t */
                eta = eta0 * (1.0f - (float)t / (float)T1);



                /* UPDATE WEIGHTS in the Neighborhood of the Winner */
                for ( h = left; h <= right; h++)
                {
                    for ( v = top; v <= bottom; v++)
                    {
                        j = Side * v + h;


                        /* 
                        *   EACH COMPONENT of the WEIGHT VECTOR CHANGES by some FRACTION
                        *       eta of its DIFFERENCE from the INPUT VECTOR 
                        */
                       for ( i = 0; i < nInputNodes; i++)
                            Weights[j][i] += eta * (out0[p][i] - Weights[j][i]);
                    }
                    

                    /*--------------------- MONITOR KEYBOARD REQUESTS ------------------------*/
                    int c = kbreq();

                    if (c)
                    {
                        if (c == 'E')
                        {
                            MonitorNet++;                   /* request network display */
                        }
                        else if (c == ESC)
                        {
                            goto DONE;                      /* Terminate gracefully (save) */
                        }
                        else if (c == ABORT)
                        {
                            goto QUIT;                      /* Terminate ungracefully */
                        }
                        
                        
                    }
                    
                }
                
                Tk++;                                       /* count time steps */
                if (++t > T1)
                {
                    /* completed a linear time segment, T1 */
                    t          = 0;                         /* begin new segment */
                    eta0       *= etaShrink0;               /* reduce learning factor */
                    Neighborhood0 = 0;                      
                    T1            *= T1f;                   /* adjust length of next segment */
                }
            }
            
            /* DISPLAY NETWORK STATE */
            if (MonitorNet || (q % T2 == 0))
            {
                displaynet();
                MonitorNet = 0;
            }
        }
        

        /*---------------------- END OF ITERATION LOOP ---------------------------*/
        DONE:
        displaynet();                           /* display final state */


        /* BROWSE LOOP while USER examines NETWORK STATE */
        for (;;)
        {
            int c = kbreq();

            if (c == ESC || c == ABORT)
                break;
        }

        ResetScreen();


        /* PRINT FINAL WEIGHTS */
        writeweights(szWeights);

        /* PRINT FINAL ACTIVATION VALUES */
        writeactivations(szResults);


        /* FREE DYNAMIC STORAGE FOR DATA */
        MatrixFree(out0,    nPatterns);
        MatrixFree(out2,    nPatterns);
        MatrixFree(Weights, nOutputNodes);
        free(PatternID);
                
    }
    
    QUIT:
    ResetScreen();
    if (fpRun != NULL)
        fclose(fpRun);

    return 0;
}






void help(void)
{
    fprintf(stderr, "Usage: kohonen {-etTna} runfilename\n");
    fprintf(stderr, "   -en     => display state every n iterations (100)\n");
    fprintf(stderr, "   -tn     => initial learning time interval steps (1000)\n");
    fprintf(stderr, "   -Tn     => learning time interval increase factor (5)\n");
    fprintf(stderr, "   -nf     => initial neighborhood size fraction of net\n");
    fprintf(stderr, "   -af     => learning rate decreasing factor (.2)\n");
    exit(1);
}




/*-------------------- FIND WINNING UNIT ----------------------*/
/* COMPUTE EUCLIDEAN DISTANCE between WEIGHT VECTOR and INPUT VECTOR, for each OUTPUT UNIT 
*       Winner is unit whose weight vector has minimum Euclidean distance to the INPUT pattern VECTOR.
*       Euclidean Distance of Vectors WEIGHTS and out0 is SQUARE ROOT (sum(square(Weights - out0)))
*       Here we are only interested in FINDING the MINIMUM, so we DON'T NEED the SQUARE ROOT  
*/
int findwinner(int p)
{
    int Winner = 0;
    int i;
    int j;

    float MinimumDistance = 1e30f;                  /* used to find winner */

    for ( j = 0; j < nOutputNodes; j++)
    {
        float EuclideanDistance = 0;                 /* used to find winner */

        for ( i = 0; i < nInputNodes; i++)
        {
            float d = out0[p][i] - Weights[j][i];
            EuclideanDistance += d * d;
        }
        
        if ( EuclideanDistance < MinimumDistance )
        {
            MinimumDistance = EuclideanDistance;
            Winner = j;
        }
    }


    return Winner;
}






void readweights(char *szWeights)
{
    int i;
    int j;


    if (strcmp(szWeights, "RANDOM") == 0)
    {
        /* RANDONMIZE WEIGHTS  */
        randomize();

        for ( j = 0; j < nOutputNodes; j++)
        {
            for ( i = 0; i < nInputNodes; i++)
            {
                float r = (float) rand() / RAND_MAX;                    /* 0.0 ..... 1.0 */

                Weights[j][i] = r;
            }
            
            normalizeweights(j);
        }
        
    }
    else
    {
        FILE *fpWeights;                                            /* inital weight file */

        if ((fpWeights = fopen(szWeights, "r")) ==  NULL)
        {
            fprintf(stderr, "can't open file %s\n", szWeights);
            
            exit(1);
        }
        

        /* READ INPUT : OUTPUT LAYER connection WEIGHT */
        for ( j = 0; j < nOutputNodes; j++)
        {
            for ( i = 0; i < nInputNodes; i++)
            {
                fscanf(fpWeights, "%f", &Weights[j][i]);
            }
            
            normalizeweights(j);
        }
        
        fclose(fpWeights);
    }
}








/* NORMALIZE WEIGHT VECTOR */
void normalizeweights(int j)
{
    int i;
    float d = 0;

    /* SUM SQUARES OF VECTOR COMPONENTS */
    for ( i = 0; i < nInputNodes; i++)
    {
        float r = Weights[j][i];

        d += r * r;
    }

    /* EUCLIDEAN NORM is sqrt (sum of the squares) */
    d = sqrt((double) d);                             /* length of vector */
    if (d == 0.0f)
        d = 1.0f; /* avoid divide-by-zero */

    /* DIVIDING EACH COMPONENT by the LENGTH gives a VECTOR of UNIT LENGTH */
    for ( i = 0; i < nInputNodes; i++)
        Weights[j][i] /= d; 
}






void readpatterns(char *szPattern)
{
    int i;

    if (strncmp(szPattern, "RANDOM/", 7) == 0)
    {
        char c = szPattern[7];


        /* GENERATE RANDOM INPUT DISTRIBUTION */
        c = toupper(c);

        if (strchr("TCS", c) == NULL)
        {
            fprintf(stderr, "can't understand RANDOM/%c %s\n", c, szPattern);

            exit(1);
        }

        DensityFunction = c;

        for ( p = 0; p < nPatterns; p++)
        {
            float n0, n1;

            for ( ; ;)
            {
                int Inside = FALSE;

                /* GENERATE a RANDOM SET of SAMPLES */
                n0 = (float) rand() / RAND_MAX;                 /* 0.0 .. 1.0 */
                n1 = (float) rand() / RAND_MAX;                 /* 0.0 .. 1.0 */

                switch (c)
                {
                case 'S':
                    /* square distribution ==> accept all */
                    Inside = TRUE;
                    break;

                case 'T':
                    /* triangular distribution */
                    if (n1 >= 2 * fabs((double) n0 - 0.5))
                        Inside = TRUE;
                        break;

                case 'C':
                    /* cross shape distribution */
                    if (fabs((double) n0 - 0.5) <= .25 || fabs((double) n1 - 0.5) <= .25) 
                        Inside = TRUE;
                    break;
                    
                }

                if (Inside)
                    break;    
            }

            out0[p][0] = n0;
            out0[p][1] = n1;
            PatternID[p] = p;   
        }    
    }
    else
    {
        FILE *fpPattern;                            /* source pattern input file */
        int patterns_read = 0;

        if ((fpPattern = fopen(szPattern, "r")) == NULL)
        {
            fprintf(stderr, "can't open file %s\n", szPattern);

            exit(1);
        }

        for (p = 0; p < nPatterns; p++)
        {
            float d = 0;
            int ok = 1;

            for (i = 0; i < nInputNodes; i++)
            {
                float r;
                if (fscanf(fpPattern, "%f", &r) != 1)
                {
                    ok = 0;
                    break;
                }
                out0[p][i] = r;
                d += r * r;                     /* sum of squares of components */
            }

            if (!ok)
            {
                /* incomplete pattern encountered; stop reading further */
                break;
            }

            /* NORMALIZE PATTERN VECTOR to UNIT LENGTH */
            d = sqrt((double) d);               /* EUCLIDEAN NORM */
            if (d == 0.0f) d = 1.0f;

            for (i = 0; i < nInputNodes; i++)
                out0[p][i] /= d;

            /* READ-IN IDENTIFIER for EACH PATTERN */
            if (fscanf(fpPattern, "%f", &PatternID[p]) != 1)
                PatternID[p] = p;

            patterns_read++;
        }

        fclose(fpPattern);

        if (patterns_read < nPatterns)
        {
            fprintf(stderr, "%d out of %d patterns read\n", patterns_read, nPatterns);
            nPatterns = patterns_read;
            p = patterns_read;
        }
    }
}






void writeweights(char *szwWeightsOut)
{
    int i;
    int j;
    FILE *fpWeightsOut;                         /* FINAL WEIGHT OUTPUT file */

    if ((fpWeightsOut = fopen(szwWeightsOut, "w")) == NULL)
    {
        fprintf(stderr, "can't open file %s\n", szwWeightsOut);

        exit(1);
    }  

    for ( j = 0; j < nOutputNodes; j++)
    {
        for ( i = 0; i < nInputNodes; i++)
        {
            fprintf(fpWeightsOut, "%g%c", Weights[j][i], (i == nInputNodes - 1) ? '\n' : ' ');
        } 
    }

    fclose(fpWeightsOut);
}






void writeactivations(char *szResults)
{
    int j;
    FILE *fpResults;                        /* results output file */

    if ((fpResults = fopen(szResults, "w")) == NULL)
    {
        fprintf(stderr, "can't write file %s\n", szResults);

        fpResults = stderr;
    }

    /* PRINT FINAL OUTPUT VECTOR */
    for ( p = 0; p < nPatterns; p++)
    {
        for ( j = 0; j < nOutputNodes; j++)
        {
            fprintf(fpResults, "%g ", out2[p][j]);
        }

        fprintf(fpResults, "    %-6.0f\n", PatternID[p]); 
    }
    
    if (fpResults != stderr)
        fclose(fpResults);
}