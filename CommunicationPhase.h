#ifndef P2PINTERFERENCE_COMMUNICATIONPHASE_H
#define P2PINTERFERENCE_COMMUNICATIONPHASE_H

#include <mpi.h>
#include <string>

void findNeighbours(int *neighbours,
                    int *nodeId, int *coreId,
                    int *numNodes, int *numCores,
                    std::string *communicationType);

typedef struct communicationalCoreArgs {
  int *numberOfMessages = nullptr;
  int *messageSize = nullptr;
  double **sendBuffer = nullptr;
  double **recvBuffer = nullptr;
  int *neighbours = nullptr;
  MPI_Comm *communicator = nullptr;
  std::string *pattern = nullptr;
  MPI_Comm *task1Communicator = nullptr;
  MPI_Comm *task2Communicator = nullptr;
  bool *task1 = nullptr;
  bool *task2 = nullptr;
  bool *separatedAllocation = nullptr;
} communicationalCoreArgs;

void CommunicationalCore(communicationalCoreArgs *args);

void HaloCommunication(communicationalCoreArgs *args);

void AllReduceCommunication(communicationalCoreArgs *args);


#endif //P2PINTERFERENCE_COMMUNICATIONPHASE_H
