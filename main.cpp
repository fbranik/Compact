#include <iostream>
#include <string>
#include <cstring>
#include <chrono>
#include <mpi.h>
#include <fstream>
#include <sstream>
#include "boost/format.hpp"
#include <regex>
#include <unordered_map>
#include <sys/stat.h>

#include "utils.h"
#include "ComputationPhase.h"
#include "CommunicationPhase.h"

int main(int argc, char **argv) {
  int globalRank, size, mainRank;

  MPI_Init(&argc, &argv);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &globalRank);

  int t;
  int numNodes, numProcesses;
  uint workingSetSizeBytes, messageSizeBytes; //workingSetSizeBytes holds the size for matrixA and matrixB

  std::string aggregateWorkingSetSize, messageSize, communicationType, computationType, barrierType;
  std::string taskType, allocationType, systemName;

  inputParsingArguments inputParsingArgs;

  inputParsingArgs.argc = &argc;
  inputParsingArgs.argv = argv;

  inputParsingArgs.numNodes = &numNodes;
  inputParsingArgs.numProcesses = &numProcesses;

  inputParsingArgs.aggregateWorkingSetSize = &aggregateWorkingSetSize;
  inputParsingArgs.messageSize = &messageSize;
  inputParsingArgs.communicationType = &communicationType;
  inputParsingArgs.computationType = &computationType;
  inputParsingArgs.barrierType = &barrierType;
  inputParsingArgs.taskType = &taskType;
  inputParsingArgs.allocationType = &allocationType;
  inputParsingArgs.systemName = &systemName;

  inputParsingArgs.workingSetSizeBytes = &workingSetSizeBytes;
  inputParsingArgs.messageSizeBytes = &messageSizeBytes;

  parseInputArguments(&inputParsingArgs);

  // determine the number of doubles needed to achieve the desired sizes sizeof(double) = 8
  int messageSizeDoubles = static_cast<int>(messageSizeBytes) / 8;
  int workingSetSizeDoubles = static_cast<int>(workingSetSizeBytes) / 8;

  int coresPerNode = numProcesses / numNodes;

  int numberOfMessages, computationPhasePerElementIterations, computationPhaseOuterIterations;

  numberOfMessages = 8; // set to constant at 8 so everyone communicates with all their 2D grid neighbours 2 times
//  //std::cerr << globalRank << " getting CoreId\n";

  int coreId = getCoreId(); // get the core id of the current process to use later
  int nodeId = -1;

//  //std::cerr << globalRank << " getting nodeID\n";
  getNodeId(&nodeId, &coreId); // determine the node id
  //std::cerr << globalRank << " getNodeId: " << nodeId << ", " << coreId << "\n";

  int socketNumber = nodeId + 1;
  if (coreId < coresPerNode / 2) {
    // first socket of each node
    socketNumber = -nodeId - 1;
  }

  int computedRank = nodeId * coresPerNode + coreId;

  // the main communicator is where p2p communication will occur

  MPI_Comm mainCommunicator;

  MPI_Comm_split(MPI_COMM_WORLD, 0, computedRank, &mainCommunicator);
  MPI_Comm_rank(mainCommunicator, &mainRank);
  MPI_Barrier(MPI_COMM_WORLD);

  if (computedRank != mainRank) {
    std::cerr << "mainRank and computed rank mismatch\n";

    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  MPI_Barrier(mainCommunicator);
  MPI_Group mainGroup, task1Group, task2Group;
  MPI_Comm_group(mainCommunicator, &mainGroup);
  MPI_Comm task1Communicator, task2Communicator;

  bool task1 = false, task2 = false, separatedAllocation;

  if (taskType != "OneTask") {
    // we have two tasks, each will use a half of the available cores
    if (allocationType == "Collocated") {
      // Collocated means that task1 is run on half the cores of each node and
      // task2 on the rest, tasks are side by side inside the nodes
      task1 = coreId % 2 == 0;
      task2 = !task1;
    } else { // "Separated"
      // Separated means that task2 is run on the second n/2 nodes and
      // task1 on the first n/2, separately
      task2 = nodeId > ((numNodes / 2) - 1);
      task1 = !task2;
    }
    std::regex del("_");

    std::vector<std::string> types(
            std::sregex_token_iterator(taskType.begin(), taskType.end(), del, -1),
            std::sregex_token_iterator()
    );
    std::sregex_token_iterator end;

    if (task1) {
      communicationType = types[0];
      computationType = types[1];

    } else if (task2) {
      communicationType = types[2];
      computationType = types[3];
    }
    //std::cerr << communicationType << " " << computationType << ' ' << "(task1, task2)" << task1 << task2 << '\n';

    int task1Ranks[numProcesses / 2], task2Ranks[numProcesses / 2], i, iProcess;

    if (allocationType == "Separated") {
      for (i = 0; i < numProcesses / 2; i++) {
        task1Ranks[i] = i; // task1 takes the first half of the nodes
        task2Ranks[i] = i + (numProcesses / 2); // task2 takes the second half of the nodes
      }
    } else { // Collocated
      for (i = 0, iProcess = 0; i < numProcesses / 2 && iProcess < numProcesses; i++, iProcess += 2) {
        task1Ranks[i] = iProcess; // task1 takes the even ranks (and cores)
        task2Ranks[i] = iProcess + 1; // task2 takes the odd ranks (and cores)
      }
    }

    MPI_Group_incl(mainGroup, numProcesses / 2, task1Ranks, &task1Group);
    MPI_Group_incl(mainGroup, numProcesses / 2, task2Ranks, &task2Group);
    // Create the new communicator from that group of processes.
    MPI_Comm_create(mainCommunicator, task1Group, &task1Communicator);
    MPI_Comm_create(mainCommunicator, task2Group, &task2Communicator);

    if (task1){
      MPI_Comm_rank(task1Communicator, &mainRank);
    } else {
      MPI_Comm_rank(task2Communicator, &mainRank);
    }
  } else {
    task1 = false;
    task2 = false;
  }

  MPI_Barrier(mainCommunicator);

  // the halo communication type (inter-node or balanced between inter and intra node)
  // will be dictated by the way each process's neighbours are calculated
  // if the communication type is Allreduce we don't need to find neighbours

  int neighbours[] = {0, 0, 0, 0};

  if (communicationType != "AllReduce") {
    int tempNumProcesses = numProcesses;
    int tempNumNodes = numNodes;
    if (taskType != "OneTask" and allocationType == "Separated") {
      tempNumProcesses /= 2;
      tempNumNodes /= 2;
      if (nodeId > ((numNodes / 2) - 1)) {
        nodeId -= (numNodes / 2);
      }
    }
    findNeighbours(neighbours, &nodeId, &coreId, &tempNumNodes, &tempNumProcesses, &communicationType);
  } else {
    // if AllReduce number of messages is 1 for the buffers
    numberOfMessages = 1;
  }

  double **sendBuffer, **recvBuffer;
  //std::cerr << "init comm buffers\n";

  sendBuffer = allocate2d(numberOfMessages, messageSizeDoubles);
  randomize2d(sendBuffer, numberOfMessages, messageSizeDoubles);

  recvBuffer = allocate2d(numberOfMessages, messageSizeDoubles);
  randomize2d(recvBuffer, numberOfMessages, messageSizeDoubles);

  struct communicationalCoreArgs commArgs;
  separatedAllocation = (allocationType=="Separated");

  commArgs.numberOfMessages = &numberOfMessages;
  commArgs.messageSize = &messageSizeDoubles;
  commArgs.sendBuffer = sendBuffer;
  commArgs.recvBuffer = recvBuffer;
  commArgs.neighbours = neighbours;
  commArgs.communicator = &mainCommunicator;
  commArgs.pattern = &communicationType;

  commArgs.task1Communicator = &task1Communicator;
  commArgs.task2Communicator = &task2Communicator;
  commArgs.task1 = &task1;
  commArgs.task2 = &task2;
  commArgs.separatedAllocation = &separatedAllocation;

  // Initialize computation phase buffers
  double **matrixA, **matrixB;

  matrixA = allocate2d(workingSetSizeDoubles, 1);
  randomize2d(matrixA, workingSetSizeDoubles, 1);

  matrixB = allocate2d(workingSetSizeDoubles, 1);
  randomize2d(matrixB, workingSetSizeDoubles, 1);

  // Set to negative to perform check after reading the configuration file
  computationPhasePerElementIterations = -1;
  computationPhaseOuterIterations = -1;

  std::string computationPhaseConfigurationFileName = systemName + "ComputationPhase.config";
  std::ifstream computationPhaseConfigurationFile(computationPhaseConfigurationFileName);
  std::string configFileLine;

  //std::cerr << "get comp config\n";

  if (computationPhaseConfigurationFile.is_open()) {
    while (getline(computationPhaseConfigurationFile, configFileLine)) {
      if (computationType == "ComputeBound") {
        computationPhaseOuterIterations = 1;
        std::regex regex("computeBoundPerElementIterations=(\\d+)");
        std::smatch match;
        while (std::regex_search(configFileLine, match, regex)) {
          computationPhasePerElementIterations = std::stoi(match[1].str());
          configFileLine = match.suffix();
        }
      } else if (computationType == "MemoryBound") {
        computationPhasePerElementIterations = 1;
        computationPhaseOuterIterations = 2;
      } else {
        //std::cerr << "Check computation type\n";
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
      }
    }
    computationPhaseConfigurationFile.close();
  }
  if (computationPhasePerElementIterations < 0 || computationPhaseOuterIterations < 0) {
    //std::cerr << "Check Computation Phase Configuration File\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  int jDim = 1;
  struct computationalCoreArgs compArgs;

  compArgs.extraPerElementIterations = &computationPhasePerElementIterations;
  compArgs.extraOuterIterations = &computationPhaseOuterIterations;
  compArgs.matrixA = matrixA;
  compArgs.matrixB = matrixB;
  compArgs.iDataSize = &workingSetSizeDoubles;
  compArgs.jDataSize = &jDim;

  //std::cerr << "setup barrier\n";
  MPI_Comm barrierComm;
  if (barrierType == "SocketBarrier") {
    MPI_Comm_split(mainCommunicator, socketNumber, 0, &barrierComm);
  }
  std::string datestamp = getCurrentDatestamp();


  std::string executionLogFileName = str(boost::format("results/logfile%1%.csv") % systemName);

  std::stringstream executionIdS;
  if (taskType == "OneTask") {
    executionIdS << computationType << "_" << aggregateWorkingSetSize << "_"
                 << barrierType << "_"
                 << communicationType << "_" << messageSize << "_"

                 << taskType << "_" << allocationType << "_"

                 << numNodes << "n_" << numProcesses << "p_"
                 << systemName << "_" << datestamp << "\n";
  } else {
    executionIdS << "_" << aggregateWorkingSetSize << "_"
                 << barrierType << "_"
                 << "_" << messageSize << "_"

                 << taskType << "_" << allocationType << "_"

                 << numNodes << "n_" << numProcesses << "p_"
                 << systemName << "_" << datestamp << "\n";
  }

  std::string executionIDString = executionIdS.str();
  std::hash<std::string> hasher;
  auto executionID = hasher(executionIDString);

  std::string csvFileName = str(boost::format("results/%1%.csv")
                                % executionID);
  if (computedRank == 0) {
    //std::cerr << "setup out files\n";

    struct stat buffer;
    //    Rank 0 writes the header for the outfile if it doesn't already exist
    if (stat(csvFileName.c_str(), &buffer) != 0) {
      std::ofstream csvFile;
      csvFile.open(csvFileName);

      csvFile <<
              "Rank,nodeId,coreId," <<
              //              "neighbours[0],neighbours[1],neighbours[2],neighbours[3]," <<
              "Total Time,Computation Time,Derived Communication Time,Measured Communication Time,Communication Buffer Touch Time," <<
              "Communication Type,Message Size,Computation Type,Working Set Size," <<
              "Barrier,Allocation Type,Task Type," <<
              "Number of Nodes,Number of Processes," <<
              "Execution ID\n";
      csvFile.close();
    }

    if (stat(executionLogFileName.c_str(), &buffer) != 0) {
      std::ofstream executionLogFile;
      executionLogFile.open(executionLogFileName, std::ios::app);

      executionLogFile <<
                       "Total Time," << "Computation Time," << "Communication Time," <<
                       "Communication Type,Message Size,Computation Type,Working Set Size," <<
                       "Barrier,Allocation Type,Task Type," <<
                       "Number of Nodes,Number of Processes," <<
                       "Execution ID\n";
      executionLogFile.close();
    }

  }

  MPI_Barrier(MPI_COMM_WORLD);

  int timeIterations = 50;
  std::chrono::time_point<std::chrono::steady_clock> totalTimeStart;
  std::chrono::time_point<std::chrono::steady_clock> totalTimeFinish;
  std::chrono::time_point<std::chrono::steady_clock> computationTimeStart;
  std::chrono::time_point<std::chrono::steady_clock> computationTimeFinish;
  std::chrono::time_point<std::chrono::steady_clock> communicationTimeStart;
  std::chrono::time_point<std::chrono::steady_clock> communicationTimeFinish;
  std::chrono::time_point<std::chrono::steady_clock> communicationTouchTimeStart;
  std::chrono::time_point<std::chrono::steady_clock> communicationTouchTimeFinish;

  long long communicationTouchTime = 0, communicationTime = 0, computationTime = 0, totalTime = 0;

  for (t = 0; t < 2; t++) { // 2 warmup iterations
    CommunicationalCore(&commArgs);
    ComputationalCore(&compArgs);
  }
  //std::cerr << mainRank << "starting time loop\n";
  totalTimeStart = std::chrono::steady_clock::now();
  for (t = 0; t < timeIterations; t++) {

    /* Compute and Communicate */

    communicationTouchTimeStart = std::chrono::steady_clock::now();

    //    randomize2d(recvBuffer, numberOfMessages, messageSizeDoubles);
    randomize2d(sendBuffer, numberOfMessages, messageSizeDoubles);

    communicationTouchTimeFinish = std::chrono::steady_clock::now();


    communicationTimeStart = std::chrono::steady_clock::now();

    CommunicationalCore(&commArgs);

    communicationTimeFinish = std::chrono::steady_clock::now();

    if (barrierType != "NoBarrier") {
      MPI_Barrier(barrierComm);
    }

    computationTimeStart = std::chrono::steady_clock::now();

    ComputationalCore(&compArgs);

    computationTimeFinish = std::chrono::steady_clock::now();

    communicationTime += (std::chrono::duration_cast<std::chrono::microseconds>(
            communicationTimeFinish - communicationTimeStart)).count();

    computationTime += (std::chrono::duration_cast<std::chrono::microseconds>(
            computationTimeFinish - computationTimeStart)).count();

    communicationTouchTime += (std::chrono::duration_cast<std::chrono::microseconds>(
            communicationTouchTimeFinish - communicationTouchTimeStart)).count();
  }

  totalTimeFinish = std::chrono::steady_clock::now();

  MPI_Barrier(MPI_COMM_WORLD);

  totalTime = (std::chrono::duration_cast<std::chrono::microseconds>(totalTimeFinish - totalTimeStart)).count();

  MPI_File handle;
  int access_mode = MPI_MODE_WRONLY | MPI_MODE_APPEND;

  if (MPI_File_open(MPI_COMM_WORLD, csvFileName.c_str(), access_mode, MPI_INFO_NULL, &handle) != MPI_SUCCESS) {
    printf("[MPI process %d] Failure in opening the file.\n", mainRank);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  std::stringstream resultStringS;

  resultStringS << mainRank << "," << nodeId << "," << coreId << "," <<
                double(totalTime) * 0.000001 << "," << double(computationTime) * 0.000001 << "," <<
                double(totalTime) * 0.000001 - double(computationTime) * 0.000001 - double(communicationTouchTime) * 0.000001 << "," <<
                double(communicationTime) * 0.000001 << "," <<
                double(communicationTouchTime) * 0.000001 << "," <<
                communicationType << "," << messageSize << "," <<
                computationType << "," << aggregateWorkingSetSize << "," <<
                barrierType << "," << allocationType << "," << taskType << "," <<
                numNodes << "," << numProcesses << "," <<
                executionID << "\n";

  std::string resultString = resultStringS.str();

  MPI_Status status;

  MPI_File_write_shared(handle, resultString.c_str(), strlen(resultString.c_str()), MPI_CHAR, &status);

  if (MPI_File_close(&handle) != MPI_SUCCESS) {
    printf("[MPI process %d] Failure in closing the file.\n", mainRank);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  if (computedRank == 0) {
    std::ofstream logResultsFile;
    logResultsFile.open(executionLogFileName, std::ios::app);

    logResultsFile <<
                   double(totalTime) * 0.000001  << "," <<
                   double(computationTime) * 0.000001 << "," <<
                   double(communicationTime) * 0.000001 << "," <<
                   communicationType << "," << messageSize << "," << computationType << "," <<
                   aggregateWorkingSetSize << "," << barrierType << "," <<
                   allocationType << "," << taskType << "," <<
                   numNodes << "," << numProcesses << "," <<
                   executionID << "\n";

    logResultsFile.close();
  }
  MPI_Barrier(MPI_COMM_WORLD);

  free2d(matrixB, workingSetSizeDoubles);
  free2d(matrixA, workingSetSizeDoubles);

  free2d(sendBuffer, numberOfMessages);
  free2d(recvBuffer, numberOfMessages);
  if (taskType != "OneTask") {
    MPI_Group_free(&mainGroup);
    if (task1Group != MPI_GROUP_NULL) {
      MPI_Group_free(&task1Group);
    }
    if (task2Group != MPI_GROUP_NULL) {
      MPI_Group_free(&task2Group);
    }
    if (task1Communicator != MPI_COMM_NULL) {
      MPI_Comm_free(&task1Communicator);
    }
    if (task2Communicator != MPI_COMM_NULL) {
      MPI_Comm_free(&task2Communicator);
    }
  }
  MPI_Finalize();
  return 0;
}
