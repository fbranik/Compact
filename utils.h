#ifndef P2PINTERFERENCE_UTILS_H
#define P2PINTERFERENCE_UTILS_H
#include <mpi.h>
#include <string>
#include <iostream>

double **allocate2d(int dimX, int dimY);

void free2d(double **array, int dimX);

void randomize2d(double **array, int dimX, int dimY);

int getCoreId();

void getNodeId(int *nodeId, int *coreId);

void byteSizeStringToUint(std::string *byteSizeString, uint *byteSizeUint);

typedef struct inputParsingArguments {
  int *argc;
  char **argv;

  int *numNodes;
  int *numProcesses;

  std::string *aggregateWorkingSetSize;
  std::string *messageSize;
  std::string *communicationType;
  std::string *computationType;
  std::string *barrierType;
  std::string *taskType;
  std::string *allocationType;
  std::string *systemName;

  uint *workingSetSizeBytes;
  uint *messageSizeBytes;

} inputParsingArguments;

void parseInputArguments(inputParsingArguments *args);

typedef struct inputParsingWarmupArguments {
  int *argc;
  char **argv;

  int *numNodes;
  int *numProcesses;

  std::string *aggregateWorkingSetSize;

  std::string *systemName;

  uint *workingSetSizeBytes;

} inputParsingWarmupArguments;

void parseInputWarmupArguments(inputParsingWarmupArguments *args);

std::string getCurrentDatestamp();
#endif //P2PINTERFERENCE_UTILS_H

int getCpuFrequency(int cpuID);