#include <iostream>
#include <chrono>
#include "utils.h"
#include <math.h>       /* fabs */
#include <mpi.h>
#include "ComputationPhase.h"

void ComputationPhaseWarmup(computationPhaseWarmupArgs *args) {
  std::chrono::time_point<std::chrono::steady_clock> tComputeBoundStart, tComputeBoundFinish, tMemoryBoundStart, tMemoryBoundFinish;
  auto computeBoundTime = std::chrono::microseconds(0);
  auto memoryBoundTime = std::chrono::microseconds(0);
  int i;
  double largerTime, timesDelta;

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  computationalCoreArgs *computeBoundArgs, *memoryBoundArgs;

  computeBoundArgs = args->computeBoundArgs;
  memoryBoundArgs = args->memoryBoundArgs;

//  perform 16 "warmup" iterations
  for (i = 0; i < 16; i++) {
    ComputationalCore(computeBoundArgs);
    ComputationalCore(memoryBoundArgs);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  // after everyone is done with the warmup
  // measure the compute and memory times
  tMemoryBoundStart = std::chrono::steady_clock::now();

  ComputationalCore(memoryBoundArgs);

  tMemoryBoundFinish = std::chrono::steady_clock::now();
  memoryBoundTime = std::chrono::duration_cast<std::chrono::microseconds>(tMemoryBoundFinish - tMemoryBoundStart);

  MPI_Barrier(MPI_COMM_WORLD);

  do {

    tComputeBoundStart = std::chrono::steady_clock::now();

    ComputationalCore(computeBoundArgs);

    tComputeBoundFinish = std::chrono::steady_clock::now();

    computeBoundTime = std::chrono::duration_cast<std::chrono::microseconds>(tComputeBoundFinish - tComputeBoundStart);

    if (memoryBoundTime.count() > computeBoundTime.count()) {
      *computeBoundArgs->extraPerElementIterations += 10;
      largerTime = double(memoryBoundTime.count());
    } else if (memoryBoundTime.count() < computeBoundTime.count()) {

      *computeBoundArgs->extraPerElementIterations -= 5;

      largerTime = double(computeBoundTime.count());
    } else {
      break;
    }
    timesDelta = fabs(double(memoryBoundTime.count() - computeBoundTime.count()));


  } while (timesDelta / largerTime > 0.1);

  MPI_Barrier(MPI_COMM_WORLD);
  args->finalTimes[0] =
          double(computeBoundTime.count());
  args->finalTimes[1] =
          double(memoryBoundTime.count());
}

void ComputationalCore(computationalCoreArgs *args) {
  int k = 0;
  // for 0 extraPerElementIterations this phase is memory bound for another number > 0
  // (can be found for different machines using ComputationPhaseWarmup)
  // this phase is compute bound
  // to balance the total time between membound and compbound loads
  // we can either increase the memory footprint or add extraOuterIterations to membound loads
  for (int t = 0; t < *args->extraOuterIterations; t++) {
    for (int i = 0; i < *args->iDataSize; i++) {
      for (int j = 0; j < *args->jDataSize; j++) {
        k = 0;
        while (k < *args->extraPerElementIterations) {
          args->matrixA[i][j] += args->matrixB[i][j];
          k++;
        }
      }
    }
  }
}

