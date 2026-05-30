/*
*   kohonen.h
*   Name: Mwin-dagao
*   Date: 11/18/2025
*
*   Graphics support for network display 
*/
#include <stdio.h>
#include <stdlib.h>
#include <graphics.h>
#include <ctype.h>
#include "graphnet.h"
#include <string.h>



/* Prototypes for BGI-like functions provided by stub or real implementation */
int initgraph(int *driver, int *mode, char *path);
int graphresult(void);
void closegraph(void);
void clearviewport(void);

void InitScreen()
{
    /* Initialise graphics screen */
    for (;;)
    {
        int graphdriver;
        int graphmode;
        static char drivers[66] = "\\tc";
        int len;
        int result;


        //graphdriver = DETECT;
        initgraph(&graphdriver, &graphmode, drivers);

        if ((result = graphresult()) == 0)
            break;

        printf("Trouble loading BGI driver! Error code %d\n", result) ;
        
        if (result != -3)
            exit(1);

        printf("Cant find driver file. Enter driver directory pathname: ");

        fgets(drivers, 65, stdin);

        if ((len = strlen(drivers) - 1) <= 0)
            exit(1);

        if (drivers[len] == '\n')
            drivers[len] = '\0';
    }
}




void ResetScreen()
{
    closegraph();
}

int Left;
int Top;
int Right;
int Bottom;


void openViewport(VIEW *v)
{
    //setviewport(v->left, v->right, v->bottom, 1);
    clearviewport();

    /* Define some handy parameters for the active viewport */
    Left = 0;
    Top = 0;
    //Right = v->right - v->left;
    //Bottom = v->bottom - v->top;
    //rectangle(Left, Top, Right, Bottom);
}


//int GraphicsGetSring 