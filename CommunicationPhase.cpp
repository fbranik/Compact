#include "CommunicationPhase.h"
#include <mpi.h>
#include <iostream>

/*
 *  CommunicationalCore implements a message exchange for a given mpi process in a 2D communicator.
 *  Communication is done in a counter-clockwise manner starting from the northern neighbor.
 *  If a process is missing a neighbor (i.e. is a border process) then it loops to the bordering
 *  process. Arguments are number of messages, message size (number of doubles),
 *  buffers for outgoing and incoming messages (for non-blocking communication), ranks of neighbors,
 *  dimensions of the communicator and coordinates of the mpi process
 */

void CommunicationalCore(communicationalCoreArgs *args) {
  if (*args->pattern == "AllReduce") {
    AllReduceCommunication(args);
  } else {
    HaloCommunication(args);
  }
}

void HaloCommunication(communicationalCoreArgs *args) {
  MPI_Comm tempComm;
  if (*args->separatedAllocation) {
    if (*args->task1) {
      tempComm = *args->task1Communicator;
    } else if (*args->task2) {
      tempComm = *args->task2Communicator;
    } else {
      tempComm = *args->communicator;
    }
  } else {
    tempComm = *args->communicator;
  }
  int countSend = 0, countRecv = 0;
  int requestsIdx = 0, neighbourIdx;

  MPI_Request requests[2 * *args->numberOfMessages];
  MPI_Status reqStatus[2 * *args->numberOfMessages];

  while (countSend < *args->numberOfMessages) {

    for (neighbourIdx = 2; neighbourIdx < 6; neighbourIdx++) {
      // open recvs for msgs from south, west, north, east ([idx] mod [number of neighbours] )
      if (countRecv < *args->numberOfMessages) {
        MPI_Irecv(args->recvBuffer[countRecv], *args->messageSize, MPI_DOUBLE,
                  args->neighbours[neighbourIdx % 4],
                  0,
                  tempComm, &requests[requestsIdx]);
        requestsIdx += 1;
        countRecv += 1;
        //std::cerr<<"Halo recv ***** mainRank="<<*args->rank<<"->"<<args->neighbours[neighbourIdx % 4]<<"\n";

      }
    }

    // send msgs to north, east, south, west
    for (neighbourIdx = 0; neighbourIdx < 4; neighbourIdx++) {
      if (countSend < *args->numberOfMessages) {
        MPI_Isend(args->sendBuffer[countSend], *args->messageSize, MPI_DOUBLE, args->neighbours[neighbourIdx], 0,
                  tempComm, &requests[requestsIdx]);
        requestsIdx += 1;
        countSend += 1;
        //std::cerr<<"Halo send ***** mainRank="<<*args->rank<<"->"<<args->neighbours[neighbourIdx % 4]<<"\n";

      }
    }

  }

  MPI_Waitall(requestsIdx, requests, reqStatus);
  //std::cerr<<"Halo done ***** mainRank="<<*args->rank<<"\n";

}


void AllReduceCommunication(communicationalCoreArgs *args) {
  MPI_Comm tempComm;
  if (*args->task1) {
    tempComm = *args->task1Communicator;
  } else if (*args->task2) {
    tempComm = *args->task2Communicator;
  } else{
    tempComm = *args->communicator;
  }
  //std::cerr<<"Allreduce***** mainRank="<<*args->rank<<"\n";
  if (tempComm != MPI_COMM_NULL) {
    MPI_Allreduce(args->sendBuffer[0], args->recvBuffer[0], *args->messageSize, MPI_DOUBLE, MPI_SUM,
                  tempComm);
  } else {
    std::cerr << "Communicator is MPI_COMM_NULL\n";
  }
}


void findNeighbours(int *neighbours,
                    int *nodeId, int *coreId,
                    int *numNodes, int *numProcesses,
                    std::string *communicationType) {
  int tempNodeId, tempCoreId;
  int coresPerNode = *numProcesses / *numNodes;
  int i;

  // neighbors will be stored in a counter-clockwise order {north, west, south, east}
  for (i = 0; i < 4; i++) {
    tempCoreId = *coreId;
    tempNodeId = *nodeId;
    if (i == 0) {        //north
      // in any case the north neighbour has a different coreId
      tempCoreId -= 2;
      if (tempCoreId < 0) {
        tempCoreId += coresPerNode;
      }
      // if communication is interNode change the nodeId accordingly
      if (*communicationType == "HaloInterNode") {
        tempNodeId -= 2;
        // the next 2 conditions implement a 2D torus scheme (see documentation figures)
        if (*coreId < 2) {
          tempNodeId -= 2;
        }
        if (tempNodeId < 0) {
          tempNodeId += *numNodes;
        }
      }
    } else if (i == 1) { //west
      tempNodeId -= 1;
      if (tempNodeId < 0) {
        tempNodeId += *numNodes;
      }
    } else if (i == 2) { //south
      // the opposite scheme to north
      tempCoreId += 2;
      if (tempCoreId >= coresPerNode) {
        tempCoreId -= coresPerNode;
      }
      // if communication is interNode change the nodeId accordingly
      if (*communicationType == "HaloInterNode") {
        tempNodeId += 2;
        // the next 2 conditions implement a 2D torus scheme (see documentation figures)
        if (*coreId >= coresPerNode - 2) {
          tempNodeId += 2;
        }
        if (tempNodeId >= *numNodes) {
          tempNodeId -= *numNodes;
        }
      }
    } else if (i == 3) { //east
      // the opposite scheme to west
      tempNodeId += 1;
      if (tempNodeId >= *numNodes) {
        tempNodeId -= *numNodes;
      }
    }
    neighbours[i] = tempNodeId * coresPerNode + tempCoreId;
  }
}

