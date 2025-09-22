#include <iostream>
#include <string>
#include <cstring>
#include <unistd.h> // gethostname()
#include <fstream>
#include <chrono>
#include <mpi.h>
#include <sstream>
#include <boost/format.hpp>
#include <sys/stat.h>

#include "utils.h"
#include "ComputationPhase.h"
#include "CommunicationPhase.h"

int main(int argc, char **argv) {
  int globalRank, size;

  MPI_Init(&argc, &argv);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &globalRank);

  int numNodes, numProcesses;
  uint workingSetSizeBytes; //workingSetSizeBytes holds the size for matrixA and matrixB

  std::string aggregateWorkingSetSize, messageSize, communicationType, computationType, barrierType;
  std::string taskType, allocationType, systemName;

  inputParsingWarmupArguments inputParsingArgs;

  inputParsingArgs.argc = &argc;
  inputParsingArgs.argv = argv;
  inputParsingArgs.numNodes = &numNodes;
  inputParsingArgs.numProcesses = &numProcesses;

  inputParsingArgs.aggregateWorkingSetSize = &aggregateWorkingSetSize;

  inputParsingArgs.systemName = &systemName;

  inputParsingArgs.workingSetSizeBytes = &workingSetSizeBytes;

  parseInputWarmupArguments(&inputParsingArgs);

  int coresPerNode = numProcesses / numNodes;

  // determine the number of doubles needed to achieve the desired sizes sizeof(double) = 8
  int workingSetSizeDoubles = workingSetSizeBytes / 8;
  int coreId = getCoreId(); // get the core id of the current process to use later
  int nodeId = -1;

//  std::cerr << globalRank << " getting nodeID\n";
  getNodeId(&nodeId, &coreId); // determine the node id

  int computedRank = nodeId * coresPerNode + coreId;

  // the main communicator is where p2p communication will occur
  int mainRank;
  MPI_Comm mainCommunicator;

  MPI_Comm_split(MPI_COMM_WORLD, 0, computedRank, &mainCommunicator);
  MPI_Comm_rank(mainCommunicator, &mainRank);

  if (computedRank != mainRank) {
    std::cerr << "mainRank and computed rank mismatch\n";

    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  MPI_Barrier(mainCommunicator);
  // the communication type (inter-node or balanced between inter and intra node)
  // will be dictated by the way each process's neighbours are calculated
  communicationType = "interNode";
  int neighboursInterNode[4];
  findNeighbours(neighboursInterNode, &nodeId, &coreId, &numNodes, &numProcesses, &communicationType);

  MPI_Barrier(mainCommunicator);

  communicationType = "balanced";
  int neighboursBalanced[4];
  findNeighbours(neighboursBalanced, &nodeId, &coreId, &numNodes, &numProcesses, &communicationType);

  MPI_Barrier(mainCommunicator);

  double **matrixA, **matrixB, finalTimes[2];

  matrixA = allocate2d(workingSetSizeDoubles, 1);
  randomize2d(matrixA, workingSetSizeDoubles, 1);

  matrixB = allocate2d(workingSetSizeDoubles, 1);
  randomize2d(matrixB, workingSetSizeDoubles, 1);

  int jDim = 1;

  int computeBoundPerElementIterations = 250, computeBoundOuterIterations = 1;
  struct computationalCoreArgs computeBoundArgs;
  computeBoundArgs.extraPerElementIterations = &computeBoundPerElementIterations;
  computeBoundArgs.extraOuterIterations = &computeBoundOuterIterations;
  computeBoundArgs.matrixA = matrixA;
  computeBoundArgs.matrixB = matrixB;
  computeBoundArgs.iDataSize = &workingSetSizeDoubles;
  computeBoundArgs.jDataSize = &jDim;

  int memoryBoundPerElementIterations = 1, memoryBoundOuterIterations = 2;
  struct computationalCoreArgs memoryBoundArgs;
  memoryBoundArgs.extraPerElementIterations = &memoryBoundPerElementIterations;
  memoryBoundArgs.extraOuterIterations = &memoryBoundOuterIterations;
  memoryBoundArgs.matrixA = matrixA;
  memoryBoundArgs.matrixB = matrixB;
  memoryBoundArgs.iDataSize = &workingSetSizeDoubles;
  memoryBoundArgs.jDataSize = &jDim;

  char hostnameTemp[1024];
  gethostname(hostnameTemp, 1024);

  std::string hostname = hostnameTemp;
  std::string csvFileName = str(boost::format("results/%1%.csv") % systemName);

  std::string filenameTimestampString;

  std::stringstream executionIdS;
  executionIdS << "_" << systemName << "_" << aggregateWorkingSetSize << "_"
               << numNodes << "n_" << numProcesses << "p";
  std::string executionID = executionIdS.str();

  std::ofstream csvFile;

  if (globalRank == 0) {
    struct stat buffer;
    //    Rank 0 writes the header for the outfile if it doesn't already exist
    if (stat(csvFileName.c_str(), &buffer) != 0) {
      csvFile.open(csvFileName);

      csvFile << "System Name,Compute Bound per Element Iterations,Compute Bound Time,"
                 "Memory Bound Outer Iterations,Memory Bound Time,Total Time,"
                 "Compute Bound Frequency Delta,Memory Bound Frequency Delta\n";
      csvFile.close();
    }
  }

  struct computationPhaseWarmupArgs warmupArgs;
  warmupArgs.computeBoundArgs = &computeBoundArgs;
  warmupArgs.memoryBoundArgs = &memoryBoundArgs;
  warmupArgs.finalTimes = finalTimes;

  MPI_Barrier(MPI_COMM_WORLD);

  std::chrono::time_point<std::chrono::steady_clock> totalTimeStart;
  std::chrono::time_point<std::chrono::steady_clock> totalTimeFinish;

  auto totalTime = std::chrono::microseconds(0);

  totalTimeStart = std::chrono::steady_clock::now();

  ComputationPhaseWarmup(&warmupArgs);

  totalTimeFinish = std::chrono::steady_clock::now();

  MPI_Barrier(MPI_COMM_WORLD);

  totalTime = std::chrono::duration_cast<std::chrono::microseconds>(totalTimeFinish - totalTimeStart);

  std::string computeBoundFrequencyDelta = "";
  std::string memoryBoundFrequencyDelta = "";
  int tempFrequencyStart, tempFrequencyFinish;

  for (int i = 0; i < 16; i++) {
//    tempFrequencyStart = getCpuFrequency(coreId);
    ComputationalCore(&computeBoundArgs);
//    tempFrequencyFinish = getCpuFrequency(coreId);
//    computeBoundFrequencyDelta += std::to_string(tempFrequencyFinish - tempFrequencyStart)+";";
  }

  for (int i = 0; i < 16; i++) {
//    tempFrequencyStart = getCpuFrequency(coreId);
    ComputationalCore(&memoryBoundArgs);
//    tempFrequencyFinish = getCpuFrequency(coreId);
//    memoryBoundFrequencyDelta += std::to_string(tempFrequencyFinish - tempFrequencyStart)+";";
  }

  MPI_File handle;
  int access_mode = MPI_MODE_WRONLY | MPI_MODE_APPEND;

  if (MPI_File_open(mainCommunicator, csvFileName.c_str(), access_mode, MPI_INFO_NULL, &handle) != MPI_SUCCESS) {
    printf("[MPI process %d] Failure in opening the file.\n", globalRank);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  std::stringstream resultStringS;

  resultStringS << systemName << "," <<
                computeBoundPerElementIterations << "," << finalTimes[0] * 0.000001 << "," <<
                memoryBoundOuterIterations << "," << finalTimes[1] * 0.000001 << "," <<
                double(totalTime.count()) * 0.000001 << "," <<
                computeBoundFrequencyDelta << "," <<
                memoryBoundFrequencyDelta <<
                 "\n";

  std::string resultString = resultStringS.str();

  MPI_Status status;

  MPI_File_write_shared(handle, resultString.c_str(), strlen(resultString.c_str()), MPI_CHAR, &status);

  if (MPI_File_close(&handle) != MPI_SUCCESS) {
    printf("[MPI process %d] Failure in closing the file.\n", globalRank);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  free2d(matrixB, workingSetSizeDoubles);
  free2d(matrixA, workingSetSizeDoubles);

  MPI_Finalize();
  return 0;
}
