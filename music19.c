/* music19.c
    Generates a set of patterns for music generator neural network.
    Input is a text file of notes, where each note consists of a pitch
    plus a duration. Note value and duration are represented as a
    string of O's and one l's, separated by spaces, for example:
            note value                  duration in 16ths
        c d e f g a b c d e f g R     1 2 3 4 6 12
        0 0 0 0 0 0 0 1 0 0 0 0 0     0 1 0 0 0 0
        ^middle C               ^rest


        command line parameters:
            -nN             N is the number of notes in context (each
                            pattern line consists of N - 1 notes plus 1
                            target note).
*/
#include <stdio.h>
#include <stdlib.h>


#define MAXNOTES        6           /* maximum notes in a context */
#define NOTES           6           /* default notes in context */
#define MAXSCALE        13          /* maximum pitch scale including rest */
#define NOTESCALE       13          /* actual pitch scale */
#define MAXDURATION     6           /* maximum number of note durations */
#define NOTEDURATION    6           /* actual number of note durations */
#define LOSER           0           /* loser value for all inactive neurodes */
#define WINNER          1           /* winner value for active neurodes */
                                    /* only one active pitch, one duration */



void main(int argc, char *argv[])
{
    int *note[MAXNOTES]:            /* notes already seen plus the next note */
    int notesize = NOTESCALE + NOTEDURATION;
    int notes = NOTES;              /* number of notes in context */
    int i, 
        j, 
        k;
    int need;
    int *ptemp;
    float loser = LOSER;            /* loser value for nodes */
    float winner = WINNER;          /* winner value for nodes */

    /* process command line options */
    while (--argc)
    {
        char *arg;

        arg = *++argv;                  /* next argument */
        if (*arg++ == '-')              /* options */

        switch (*arg++)
        {
            case 'n':
                /* expecting number of notes */
                sscanf(arg, "Xd", &notes);
                break;
            case '1':
                /* expecting number */
                sscanf(arg, "%f", &loser);
                break;
            case 'w':
                /* expecting number */
                sscanf(arg, "Xf", &winner);
                break;
            case '?':
                fprintf(stderr, "Usage:\nmusic -riM -lL -wW <notes >patterns\n");
                fprintf(stderr, "N number of notes including target\n");
                fprintf(stderr, "L loser node value (O)\nW winner node value(1)\n");

                exit(1);
            default:
                break;
        }
    }


    /* allocate buffers for notes */
for (i = 0; i < notes; i++)
    if ((note[i] = (int *)malloc(notesize * sizeof(int))) == NULL)
    {
        printf("not enough memory\n");
        exit(1);
    }


    for ( k = 0; need = 0;  k++)
    {
        for ( i = need; i < notes; i++)
        {
            for ( j = 0; j < notesize; j++)
            {
                if (scanf("%d", &note[i][j]) != 1)              /* read another note */
                    goto DONE;
            } 
        }
        /* have a set of notes; write pattern: */
        for (i = 0; i < notes; i++)
        {
            for ( j = 0; j < notesize; j++)
            {
                int n = note[i][j];

                /*  map input pattern to floating point output:
                *   all nodes are "losers" except for one "winner".
                *   In case of the target, use the original (binary) values
                */
                printf("%g ", i == notes - 1 ? n : (n? winner: loser));
            }
            printf(" ");  
        }
        printf(" %d\n", k);                                 /* append a pattern ID (sequence number) */

        /* shift notes:
            drop first one leave last slot open for next note */
        need = notes - 1;                                   /* request another note */
        ptemp = note[0];

        /* this simply swaps pointers to the storage area */
        for (i = 0; i < need; i++)
            note[i] = note[i + 1];
        note[i] = ptemp;
    }
    DONE:;
    
}



























}
