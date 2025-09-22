#define __STDC_FORMAT_MACROS 1

#include <iostream>
#include <unistd.h> // gethostname()
#include <regex>
#include <cmath>
#include <getopt.h>
#include "utils.h"
#include <string>
#include <iomanip> // put_time
#include <chrono>
#include <set>
#include <sstream>
#include <fstream>

double **allocate2d(int dimX, int dimY) {

  double **array = new double *[dimX];
  for (int i = 0; i < dimX; i++)
    array[i] = new double[dimY];

  return array;
}

void free2d(double **array, int dimX) {
  if (array == nullptr || dimX <= 0) {
    fprintf(stderr, "Error in freeing matrix\n");
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  for (int i = 0; i < dimX; i++) {
    delete[] array[i];
  }
  delete[] array;
}

void randomize2d(double **array, int dimX, int dimY) {
  int i, j;
  for (i = 0; i < dimX; i++)
    for (j = 0; j < dimY; j++)
      array[i][j] = rand() % 256; // random number from 0 to 255
}

int getCoreId() {
  /* Get the current process' stat file from the proc filesystem */
  FILE *procfile = fopen("/proc/self/stat", "r");
  long to_read = 8192;
  char buffer[to_read];
  fread(buffer, sizeof(char), to_read, procfile);
  fclose(procfile);

  // Field with index 38 (zero-based counting) is the one we want
  char *line = strtok(buffer, " ");
  for (int i = 1; i < 38; i++) {
    line = strtok(NULL, " ");
  }

  line = strtok(NULL, " ");
  int cpu_id = atoi(line);

  return cpu_id;
}

void getNodeId(int *nodeId, int *coreId) {
  char hostnameTemp[1024];
  gethostname(hostnameTemp, 1024);

  std::string hostname = hostnameTemp;

  std::regex regex("(\\d+)");
  std::smatch match;
  int hostnameNumber = -1;
  double tempPowerOfTen = 0, tempNumber = 0;

  while (std::regex_search(hostname, match, regex)) {
    tempNumber += pow(10, tempPowerOfTen) * std::stoi(match.str());
    tempPowerOfTen += 1;
    hostname = match.suffix();
  }
  if (tempPowerOfTen > 0) {
    hostnameNumber = static_cast<int>(tempNumber);
  }

  if (hostnameNumber < 0) {
    std::cerr << "hostname number not found\n";
    exit(-1);
  }

  MPI_Barrier(MPI_COMM_WORLD);

  MPI_Comm cpuZeroComm;
  MPI_Comm_split(MPI_COMM_WORLD, *coreId, *coreId, &cpuZeroComm);

  if (*coreId == 0) {
    // create a communicator containing all cores with coreId=0 (i.e. the first core of each node)
    // the rank that each core gets in this sub-communicator is going to be the nodeID for all processes in each node
    MPI_Comm_rank(cpuZeroComm, nodeId);
    MPI_Barrier(cpuZeroComm);
  }

  MPI_Barrier(MPI_COMM_WORLD);

  // create a per-node communicator, use the node number as a color and the coreId as key
  // since all the processes with coreId=0 hold the nodeID for each node, they should
  // broadcast it to the whole node
  MPI_Comm nodeComm;
  MPI_Comm_split(MPI_COMM_WORLD, hostnameNumber, *coreId, &nodeComm);

  int nodeCommRank;
  MPI_Comm_rank(nodeComm, &nodeCommRank);

  MPI_Bcast(nodeId, 1, MPI_INT, 0, nodeComm);

  MPI_Barrier(MPI_COMM_WORLD);

  if (*nodeId < 0) {
    fprintf(stderr, "Error in finding nodeID=%d,coreID=%d,hostname=%s,hostnameNum=%d\n",
            *nodeId, *coreId, hostname.c_str(), hostnameNumber);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

}

unsigned long hash(double *str) {
  unsigned long hash = 5381;
  int c;

  while ((c = *str++))
    hash = ((hash << 5) + hash) + c; /* hash * 33 + c */

  return hash;
}

static const std::string sizes[] = {"B", "KiB", "MiB", "GiB"}; //, "TiB", "PiB", "EiB"};

void byteSizeStringToUINT(std::string *byteSizeString, uint *byteSizeUINT) {
  int multiplier = -1, sizeNumber = -1;
  std::regex regex("(\\d+)");
  std::smatch match;
  std::string localSizeString = *byteSizeString;

  while (std::regex_search(localSizeString, match, regex)) {
    sizeNumber = std::stoi(match.str());
    localSizeString = match.suffix();
  }

  if (sizeNumber < 0) {
    std::cerr << "byteSizeStringToUINT: size number not found in string\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  for (int i = 0; i < 4; i++) {
    multiplier = 2 << (10 * i);
    if (localSizeString == sizes[i]) {
      break;
    }
  }

  if (multiplier < 0) {
    std::cerr << "byteSizeStringToUINT: suffix is not {B, KiB, MiB, GiB}\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  *byteSizeUINT = sizeNumber * multiplier;

}

std::set<std::string> communicationTypes = {"HaloInterNode", "HaloBalanced", "AllReduce"};
std::set<std::string> computationTypes = {"MemoryBound", "ComputeBound"};
std::set<std::string> barrierTypes = {"SocketBarrier", "NoBarrier"};
std::set<std::string> taskTypes = {"OneTask",
                                   "HaloBalanced_ComputeBound_HaloBalanced_ComputeBound",
                                   "HaloBalanced_MemoryBound_HaloBalanced_MemoryBound",
                                   "HaloBalanced_ComputeBound_HaloBalanced_MemoryBound",
                                   "AllReduce_ComputeBound_AllReduce_ComputeBound",
                                   "AllReduce_MemoryBound_AllReduce_MemoryBound",
                                   "AllReduce_ComputeBound_AllReduce_MemoryBound",
                                   "HaloBalanced_ComputeBound_AllReduce_ComputeBound",
                                   "HaloBalanced_ComputeBound_AllReduce_MemoryBound",
                                   "HaloBalanced_MemoryBound_AllReduce_MemoryBound",
                                   "HaloBalanced_MemoryBound_AllReduce_ComputeBound"};
std::set<std::string> allocationTypes = {"Separated", "Collocated"};

void parseInputArguments(inputParsingArguments *args) {
  int c;
  while (true) {
    static struct option long_options[] =
            {
                    {"numNodes",          required_argument, nullptr, 'N'},
                    {"numProcesses",      required_argument, nullptr, 'P'},
                    {"workingSetSize",    required_argument, nullptr, 'w'},
                    {"messageSize",       required_argument, nullptr, 'm'},
                    {"communicationType", required_argument, nullptr, 'c'},
                    {"computationType",   required_argument, nullptr, 'l'},
                    {"barrierType",       required_argument, nullptr, 'b'},
                    {"taskType",          required_argument, nullptr, 't'},
                    {"allocationType",    required_argument, nullptr, 'a'},
                    {"systemName",        required_argument, nullptr, 's'},
                    {nullptr, 0,                             nullptr, 0}
            };
    /* getopt_long stores the option index here. */
    int option_index = 0;

    c = getopt_long(*args->argc, args->argv, "N:P:w:m:c:l:b:t:a:s:",
                    long_options, &option_index);

    /* Detect the end of the options. */
    if (c == -1)
      break;

    switch (c) {
      case 0:
        /* If this option set a flag, do nothing else now. */
        if (long_options[option_index].flag != 0)
          break;
        printf("option %s", long_options[option_index].name);
        if (optarg)
          printf(" with arg %s", optarg);
        printf("\n");
        break;

      case 'N':
        // number of nodes
        *args->numNodes = std::stoi(optarg);
        break;
      case 'P':
        // total number of processes
        *args->numProcesses = std::stoi(optarg);
        break;
      case 'w':
        // aggregated computation size = sizeof(matrixA) + sizeof(matrixB)
        // in B, KiB, MiB or GiB
        *args->aggregateWorkingSetSize = optarg;
        break;
      case 'm':
        // message size in B, KiB, MiB or GiB
        *args->messageSize = optarg;
        break;
      case 'c':
        // communicationType (full inter-node, or balanced inter/intra-node)
        *args->communicationType = optarg;
        break;
      case 'l':
        // computation Type (full inter-node, or balanced inter/intra-node)
        *args->computationType = optarg;
        break;
      case 'b':
        // barrier Type (no barrier, socket barrier, global barrier)
        *args->barrierType = optarg;
        break;
      case 't':
        // task Type (oneTask, twoSimilarTasks, twoDifferentTasks)
        *args->taskType = optarg;
        break;
      case 'a':
        // allocation Type (seperated, collocated)
        *args->allocationType = optarg;
        break;
      case 's':
        // allocation Type (seperated, collocated)
        *args->systemName = optarg;
        break;
      case '?':
        /* getopt_long already printed an error message. */
        break;
      default:
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
  }

  if (communicationTypes.find(*args->communicationType) == communicationTypes.end()) {
    std::cerr << "communicationType can be {HaloInterNode, HaloBalanced, AllReduce}\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  if (computationTypes.find(*args->computationType) == computationTypes.end()) {
    std::cerr << "computationType can be {MemoryBound, ComputeBound}\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  if (barrierTypes.find(*args->barrierType) == barrierTypes.end()) {
    std::cerr << "barrierType can be {SocketBarrier, NoBarrier}\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  if (taskTypes.find(*args->taskType) == taskTypes.end()) {
    std::cerr
            << "taskType can be {OneTask, TwoAllReduce, OneAllReduceOneHaloBalanced, OneAllReduceOneHaloInterNode, TwoP2PTasks};\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }
  if (allocationTypes.find(*args->allocationType) == allocationTypes.end()) {
    std::cerr << "allocationType can be {Separated, Collocated};\n";
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  }

  byteSizeStringToUINT(args->aggregateWorkingSetSize, args->workingSetSizeBytes);
  // workingSetSizeBytes should hold the size for the 2 matrices A and B so div by 2
  *args->workingSetSizeBytes /= 2;

  byteSizeStringToUINT(args->messageSize, args->messageSizeBytes);

}

void parseInputWarmupArguments(inputParsingWarmupArguments *args) {
  int c;
  while (true) {
    static struct option long_options[] =
            {
                    {"numNodes",       required_argument, nullptr, 'N'},
                    {"numProcesses",   required_argument, nullptr, 'P'},
                    {"workingSetSize", required_argument, nullptr, 'w'},
                    {"systemName",     required_argument, nullptr, 's'},
                    {nullptr, 0,                          nullptr, 0}
            };
    /* getopt_long stores the option index here. */
    int option_index = 0;

    c = getopt_long(*args->argc, args->argv, "N:P:w:s:",
                    long_options, &option_index);

    /* Detect the end of the options. */
    if (c == -1)
      break;

    switch (c) {
      case 0:
        /* If this option set a flag, do nothing else now. */
        if (long_options[option_index].flag != 0)
          break;
        printf("option %s", long_options[option_index].name);
        if (optarg)
          printf(" with arg %s", optarg);
        printf("\n");
        break;

      case 'N':
        // number of nodes
        *args->numNodes = std::stoi(optarg);
        break;
      case 'P':
        // total number of processes
        *args->numProcesses = std::stoi(optarg);
        break;
      case 'w':
        // aggregated computation size = sizeof(matrixA) + sizeof(matrixB)
        // in B, KiB, MiB or GiB
        *args->aggregateWorkingSetSize = optarg;
        break;
      case 's':
        // allocation Type (seperated, collocated)
        *args->systemName = optarg;
        break;
      case '?':
        /* getopt_long already printed an error message. */
        break;
      default:
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
  }

  byteSizeStringToUINT(args->aggregateWorkingSetSize, args->workingSetSizeBytes);
  // workingSetSizeBytes should hold the size for the 2 matrices A and B so div by 2
  *args->workingSetSizeBytes /= 2;

}

std::string getCurrentDatestamp() {
  // Get the current time
  auto now = std::chrono::system_clock::now();

  // Convert to local time
  auto localTime = std::chrono::system_clock::to_time_t(now);

  // Format the timestamp as a string
  std::stringstream ss;
  ss << std::put_time(std::localtime(&localTime), "%F");
  return ss.str();
}

int getCpuFrequency(int cpuID = 0) {
  // Path to the CPU frequency file
  std::string freqPath = "/sys/devices/system/cpu/cpu" + std::to_string(cpuID) + "/cpufreq/scaling_cur_freq";

  // Open the file
  std::ifstream freqFile(freqPath);

  // Check if the file was opened successfully
  if (!freqFile.is_open()) {
    throw std::runtime_error("Unable to open " + freqPath);
  }

  // Read the frequency value
  std::string freqStr;
  std::getline(freqFile, freqStr);

  // Close the file
  freqFile.close();

  // Convert the string to an integer and return it
  return std::stoi(freqStr);
}
