#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <mpi.h>
#include "utils.h"

int main(int argc, char **argv) {
  int size, rank, nodeID = -1, nodeNumber = -1, coresPerNode;
  int coreID = getCoreId();

  MPI_Init(&argc, &argv);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  if (argc != 2) {
    fprintf(stderr, "Check Input Parameters\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  } else {
    coresPerNode = atoi(argv[1]);
  }

  const char *nodeNameEnv = "SLURMD_NODENAME";
  char *nodeName = getenv(nodeNameEnv);

  if (nodeName) {
    if (strlen(nodeName) > 3) {
      nodeNumber = atoi(&nodeName[4]);
    }
  }
  if (nodeNumber < 0) {
    fprintf(stderr, "Couldn't get SLURMD_NODENAME\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  MPI_Barrier(MPI_COMM_WORLD);

  MPI_Comm cpuZeroComm;
  MPI_Comm_split(MPI_COMM_WORLD, coreID, coreID, &cpuZeroComm);

  if (coreID == 0) {
    // create a communicator with all cores with coreID=0 (i.e. the first core of each node)
    // the rank that each core gets in this sub-communicator is going to be the nodeID for all processes in each node
    MPI_Comm_rank(cpuZeroComm, &nodeID);
    MPI_Barrier(cpuZeroComm);
  }

  MPI_Barrier(MPI_COMM_WORLD);

  // create a per-node communicator, use the node number as a color and the coreID as key
  // since all the processes with coreID=0 hold the nodeID for each node, they should
  // broadcast it to the whole node
  MPI_Comm nodeComm;
  MPI_Comm_split(MPI_COMM_WORLD, nodeNumber, coreID, &nodeComm);

  int nodeCommRank;
  MPI_Comm_rank(nodeComm, &nodeCommRank);

  MPI_Bcast(&nodeID, 1, MPI_INT, 0, nodeComm);

  MPI_Barrier(MPI_COMM_WORLD);

  if (nodeID < 0) {
    fprintf(stderr, "Error in finding nodeID\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  int computedRank = nodeID * coresPerNode + coreID;

  // for lumi each node has 2 sockets
  // if the first socket gets an ID = nodeId
  // the second gets an ID = -nodeID
  int socketNumber = nodeID+1;
  if (coreID < 64) {
    // first socket
    socketNumber = -1-nodeID;
  }

  char *csvFileName = new(500 * sizeof(char));
  sprintf(csvFileName, "testingResults/coordinates.csv");

  if (rank == 0) {
    // Rank 0 writes the header for the outfile if it doesn't already exist
    if (access(csvFileName, F_OK) != 0) {
      FILE *f = fopen(csvFileName, "a+");

      fprintf(f, "MPI Rank,Computed Rank,Node ID,Core ID,Socket Number,Node Name\n");
      fclose(f);
    }
  }

  MPI_Barrier(MPI_COMM_WORLD);
  MPI_File handle;
  int access_mode = MPI_MODE_WRONLY | MPI_MODE_APPEND;

  if (MPI_File_open(MPI_COMM_WORLD, csvFileName, access_mode, MPI_INFO_NULL, &handle) != MPI_SUCCESS) {
    printf("[MPI process %d] Failure in opening the file.\n", rank);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  char *resultsBuffer = new(1000 * sizeof(char));
  MPI_Status status;

  sprintf(resultsBuffer, "%d,%d,%d,%d,%d,%s\n", rank, computedRank, nodeID, coreID, socketNumber, nodeName);

  MPI_File_write_shared(handle, resultsBuffer, strlen(resultsBuffer), MPI_CHAR, &status);

  if (MPI_File_close(&handle) != MPI_SUCCESS) {
    printf("[MPI process %d] Failure in closing the file.\n", rank);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  free(resultsBuffer);
  free(csvFileName);

}
