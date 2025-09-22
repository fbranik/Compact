#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "utils.h"
#include <string.h>
#include "ComputationPhase.h"
#include <time.h>
#include <unistd.h>


enum allocationTypeEnum {
  seperated, collocated
};
const char allocationTypeStrings[3][30] = {"seperated", "collocated"};

enum computationTypeEnum {
  memoryBound, computeBound
};
const char computationTypeStrings[3][30] = {"Memory Bound", "Compute Bound"};

enum taskTypeEnum {
  oneTask, twoSimilarTasks, twoDifferentTasks
};
const char taskTypeStrings[3][30] = {"oneTask", "twoSimilarTasks", "twoDifferentTasks"};

int main(int argc, char **argv) {
  int rank, globalRank, size, procMappingOffset, messageSize;
  int global[2]; //global matrix dimensions and local matrix dimensions (2D-domain, 2D-subdomain)
  int grid[2];             //processor grid dimensions

  MPI_Init(&argc, &argv);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &globalRank);

  int computationPhasePerElementIterations, numNodes;
  int computationPhaseInnerTimeIterations = 1;
  enum computationTypeEnum computationType;
  enum allocationTypeEnum allocationType;
  enum taskTypeEnum taskType;

  char *workingSetSize, *messageSizeString;

  if (argc != 10) {
    fprintf(stderr, "Check Input Parameters\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  } else {
    global[0] = atoi(argv[1]);
    global[1] = atoi(argv[2]);
    grid[0] = atoi(argv[3]);
    grid[1] = atoi(argv[4]);

    messageSize = atoi(argv[5]);
    procMappingOffset = atoi(argv[6]);

    computationType = atoi(argv[7]);
    allocationType = atoi(argv[8]);
    taskType = atoi(argv[9]);

    numNodes = atoi(argv[10]);
  }
  std::uint64_t global0 = (std::uint64_t) global[0], global1 = (std::uint64_t) global[1];
  std::uint64_t grid0 = (std::uint64_t) grid[0], grid1 = (std::uint64_t) grid[1];
  workingSetSize = calculateSize((global0 * global1 * 8) / (grid0 * grid1));
  messageSizeString = calculateSize(8 * messageSize);

  int cpuID = getCoreId(); // get the cpu id of the current process to use later

  char *communicationType = new(500 * sizeof(char));
  if (procMappingOffset == 0) {
    sprintf(communicationType, "Intra-node");
  } else {
    sprintf(communicationType, "Inter-node");
  }

  //----Create 2D-cartesian communicator----//

  MPI_Comm globalComm, subComm, *mainComm;

  int reorder = false;

  int periods[2] = {false, false};
  if (procMappingOffset == 0) {
    // the following enable the communicator to be a 2D torus (default mapping)
    periods[0] = true;
    periods[1] = true;
  }

  MPI_Cart_create(MPI_COMM_WORLD, 2, grid, periods, reorder, &globalComm);
  int color;
  /*
   * Separated means that
   * the first half of the ranks belong to one communicator (color=0)
   * and the other half to another (color=1)
   * 
   * Collocated means that each node executes a portion of 2 tasks
   * CPU id is a number from 0 to [number of procs/node - 1]
   * create one communicator for even cpuIDs (task 1) (color=0)
   * and one communicator for odd cpuIDs (task 2) (color=0)
   */
  if (allocationType == seperated) {
    color = globalRank / (grid[0] * grid[1] / 2);
  } else if (allocationType == collocated) {
    color = cpuID % 2;
  } else {
    fprintf(stderr, "Check allocation type\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  // if there are 2 different tasks
  // one is compute bound and the other memory bound
  // specify which group performs which task
  // if we have one task or 2 similar tasks
  // computation type is taken from the input parameters
  // in any other case throw error
  if (taskType == twoDifferentTasks) {
    if (color == 0) {
      computationType = memoryBound;
    } else {
      computationType = computeBound;
    }
  } else if (!(taskType == oneTask || taskType == twoSimilarTasks)) {
    fprintf(stderr, "Check task type\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  char *computationTypeAndBarrier = new(200 * sizeof(char));
  if (computationType == computeBound) {
    // 310 iterations from Lumi warmup executions (Compute Bound WS size = 32MiB/process)
    computationPhasePerElementIterations = 310;
    computationPhaseInnerTimeIterations = 1;
  } else if (computationType == memoryBound) {
    // memory bound has 0 extra iterations per element but the phase is repeated for n times
    computationPhasePerElementIterations = 0;
    computationPhaseInnerTimeIterations = 10;
  } else {
    fprintf(stderr, "Check computation type\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  #ifdef SOCKET_BARRIER
  sprintf(computationTypeAndBarrier, "%sSocketBarrier", computationTypeStrings[computationType]);
  #elif GLOBAL_BARRIER
  sprintf(computationTypeAndBarrier, "%sBoundGlobalBarrier", computationTypeStrings[computationType]);
  #else
  sprintf(computationTypeAndBarrier, "%s", computationTypeStrings[computationType]);
  #endif

  if (taskType != oneTask) {
    // if there is more than one tasks,
    // two sub-communicators must be created using the color defined above
    MPI_Comm_split(globalComm, color, globalRank, &subComm);

    MPI_Comm_rank(subComm, &rank);
    mainComm = &subComm;
  } else {
    // if there is only one task, use the global communicator and rank
    mainComm = &globalComm;
    rank = globalRank;
  }

  int my_coords[2];
  MPI_Cart_coords(*mainComm, rank, 2, my_coords);

  //----Find the 4 neighbors with which a process exchanges messages----//
  //  fprintf(stderr,"neighbours ok\n");
  int neighbours[4];
  if (procMappingOffset == 0) {
    MPI_Cart_shift(*mainComm, 0, 1, &neighbours[0], &neighbours[2]); // west, east
    MPI_Cart_shift(*mainComm, 1, 1, &neighbours[1], &neighbours[3]); // south, north
  } else {
    findCustomMappedNeighbours(neighbours, my_coords, &grid[0], &grid[1], &procMappingOffset);
  }

  char *executionID = new(500 * sizeof(char));
  sprintf(executionID, "%s_%s_%s,%s_%s_%s_%d_%d",
          taskTypeStrings[taskType], allocationTypeStrings[allocationType], computationTypeAndBarrier,
          messageSizeString,
          workingSetSize, computationTypeAndBarrier,
          grid[0] * grid[1], grid[0] * grid[1] / numNodes);
  char hostname[1024];
  gethostname(hostname, 1024);

  char *mappingFileName = new(500 * sizeof(char));

  time_t filenameTimestamp;
  struct tm *tempTime;
  char *filenameTimestampString = new(100 * sizeof(char));

  time(&filenameTimestamp);
  tempTime = localtime(&filenameTimestamp);

  strftime(filenameTimestampString, sizeof(filenameTimestampString), "%Y%m%d", tempTime);

  sprintf(mappingFileName, "resultsTasks/lumiCustomMappingOffset%d_%dProcs_%dPpN_%s.csv", procMappingOffset,
          grid[0] * grid[1],
          grid[0] * grid[1] / numNodes, filenameTimestampString);

  int cpu = getCoreId();

  if (rank == 0) {
    if (access(mappingFileName, F_OK) != 0) {
      FILE *f = fopen(mappingFileName, "a+");

      fprintf(f,
              "Global Rank,Main Rank,coords,"
              "neighbours[0],neighbours[1],neighbours[2],neighbours[3],"
              "Hostname,CPU,"
              "Number of Processes,PpN"
              "Task Type,Allocation Type,Computation Type\n");
      fclose(f);
    }
  }

  MPI_Barrier(globalComm);
  MPI_File handle;
  int access_mode = MPI_MODE_WRONLY | MPI_MODE_APPEND;

  if (MPI_File_open(globalComm, mappingFileName, access_mode, MPI_INFO_NULL, &handle) != MPI_SUCCESS) {
    printf("[MPI process %d] Failure in opening the file.\n", rank);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  char *resultsBuffer = new(1000 * sizeof(char));
  MPI_Status status;

  sprintf(resultsBuffer, "%d,%d,(%d %d),%d,%d,%d,%d,%s,%d,%d,%d,%s,%s,%s\n",
          globalRank, rank, my_coords[0], my_coords[1],
          neighbours[0], neighbours[1], neighbours[2], neighbours[3],
          hostname, cpu,
          grid[0] * grid[1], grid[0] * grid[1] / numNodes,
          taskTypeStrings[taskType], allocationTypeStrings[allocationType], computationTypeStrings[computationType]);

  MPI_File_write_shared(handle, resultsBuffer, strlen(resultsBuffer), MPI_CHAR, &status);

  if (MPI_File_close(&handle) != MPI_SUCCESS) {
    printf("[MPI process %d] Failure in closing the file.\n", rank);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  free(mappingFileName);
  free(filenameTimestampString);
  free(resultsBuffer);

  MPI_Finalize();
  return 0;
}
