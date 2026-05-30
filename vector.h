/*
*   Vector.h
*   Name: Mwin-dagao
*   Date: 11/18/2025
*       typedefs and prototypes for dynamic storage of arrays
*/

typedef float *PFLOAT;
typedef PFLOAT  VECTOR;
typedef PFLOAT  *MATRIX;


void VectorAllocate(VECTOR *vector, int nCols);
void AllocateCols(PFLOAT matrix[], int nRows, int nCols);
void MatrixAllocate(MATRIX *pmatrix, int nRows, int nCols);
void MatrixFree(MATRIX matrix, int nRows);
