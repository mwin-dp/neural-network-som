/*
*   graphnet.h
*   Name: Mwin-dagao
*   Date: 11/18/2025
*/
extern int left;
extern int Top;
extern int Right;
extern int Bottom;
typedef struct viewporttype VIEW;

void InitScreen(void);
void ResetScreen(void);
void openViewport(VIEW *v);
