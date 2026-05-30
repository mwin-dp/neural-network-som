PLAY19.C
/* playl9.c
    Plays music from music composition text file
    Composition is a string of notes, where each note consists of a pitch
    plus a duration. Note pitch and duration are represented as a
    string of 0’s and one 1’s, separated by spaces, for example:
        note value                    duration in 16ths
        c d e f g a b c d e f g R     1 2 3 4 6 12
        0 0 0 0 0 0 0 1 0 0 0 0 0     0 1 0 0 0 0
        ^middle C               ^rest

    R.W. Dobbins
*/

#include <stdio.h>
#include <stdlib.h>


/* #include <dos.h> */
void delay(unsigned milliseconds);
void sound(unsigned frequency);

#define MAXNOTES 100
#define NOTESCALE 13                /* actual no. of note pitch values incl */
#define NOTEDURATION 6              /* actual no. of note duration values */
#define PAUSE 5                     /* intemote pause in milliseconds */

struct
{
    int frequency;
    int duration;
} note[MAXNOTES];                  /* the composition file */

int notes;                         /* actual number of notes in composition */
char compositionfile[66];

/* note frequency mappings in cycles/sec */
int mapfreq[NOTESCALE] =
{
    262, 294, 330, 349, 392, 440, 494, 523, 587, 659, 698, 784, 0
};

/* note duration mapping in 1/16 notes: 1/16 1/8 3/16 1/4 3/8 3/4 */
int mapdur[NOTEDURATION] =
{   
    1, 2, 3, 4, 6, 12
};

/* duration of a sixteenth note in milliseconds, at normal tempo:   */
float sixteenth = 125;

/* read abbreviated notation for composition */
int readcomposition()
{
    FILE *fRun;

    if ((fRun = fopen(compositionfile, "r")) == NULL)
    {
        fprintf(stderr, "Can’t open file %s\n", compositionfile);

        return 0;
    }

    for (notes = 0; notes < MAXNOTES; notes++)
    {
        int j;

        /* read note frequency */
        for (j = 0; j < NOTESCALE; j++)
        {
            int f;

            if(fscanf(fRun, "%d", &f) != 1)
                goto ENDCOMPOSITION;

            if (f)
                note[notes].frequency = mapfreq[j]; 
        }

        /* read note duration */
        for (j = 0; j < NOTEDURATION; j++)
        {
            int d;

            if (fscanf(fRun, "%d", &d) != 1)
                goto ENDCOMPOSITION;

            if (d)
                note[notes].duration = mapdur[j];

    }
    ENDCOMPOSITION:
    fclose(fRun);
                
    return notes;
}








int playcomposition(void)
{
    int i;

    for(i = 0; i < notes; i++)
    {
        int f = note[i].frequency;
    
        if (f)
            sound(f);
        else
            nosound();

        delay(note[i].duration * sixteenth);
        
        nosound();
        
        delay(PAUSE);
        
        if (kbhit())
        {
            getch();

            break;
        }
    }

    nosound();
    
    return (i);
    
}



void main(int argc, char *argv[])
{
    /* process command line options */
    for ( ; argc > 1; --argc)
    {
        char *arg = *++argv;                    /* next argument */
        
        if (*arg != ’-’) break;                 /* options */

    
        switch (*++arg)
        {
        case 't':                               /* set tempo */
            int tempo;                          /* tempo in beats/min */
            sscanf(++arg, "Xd", &tempo);
            sixteenth = 60.0 * 1000 / 4 / tempo;
            
            break;
        
        default:
            break;
        }
    }
}