#ifndef P2PINTERFERENCE_COMPUTATIONPHASE_H
#define P2PINTERFERENCE_COMPUTATIONPHASE_H


#include <mpi.h>

typedef struct computationalCoreArgs {
  int *extraPerElementIterations = nullptr;
  int *extraOuterIterations = nullptr;
  double **matrixA = nullptr;
  double **matrixB = nullptr;
  int *iDataSize = nullptr;
  int *jDataSize = nullptr;
} computationalCoreArgs;

void ComputationalCore(computationalCoreArgs *args);

typedef struct computationPhaseWarmupArgs {
  computationalCoreArgs *computeBoundArgs = nullptr;
  computationalCoreArgs *memoryBoundArgs = nullptr;
  double *finalTimes = nullptr;

} computationPhaseWarmupArgs;

void ComputationPhaseWarmup(computationPhaseWarmupArgs *args);

#endif //P2PINTERFERENCE_COMPUTATIONPHASE_H