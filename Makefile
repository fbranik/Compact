CXX=mpic++
CXXFLAGS=-O3 -lm -Wall -std=c++11

all: MainApp IsolatedCommunication IsolatedComputation ComputationPhaseWarmup

MainApp: main.cpp utils.cpp ComputationPhase.cpp CommunicationPhase.cpp
	$(CXX) $(CXXFLAGS) main.cpp utils.cpp ComputationPhase.cpp CommunicationPhase.cpp -o MainApp

IsolatedComputation: IsolatedComputation.cpp utils.cpp ComputationPhase.cpp CommunicationPhase.cpp
	$(CXX) $(CXXFLAGS) IsolatedComputation.cpp utils.cpp ComputationPhase.cpp CommunicationPhase.cpp -o IsolatedComputation

IsolatedCommunication: IsolatedCommunication.cpp utils.cpp ComputationPhase.cpp CommunicationPhase.cpp
	$(CXX) $(CXXFLAGS) IsolatedCommunication.cpp utils.cpp ComputationPhase.cpp CommunicationPhase.cpp -o IsolatedCommunication

ComputationPhaseWarmup: main.cpp utils.cpp ComputationPhase.cpp CommunicationPhase.cpp
	$(CXX) $(CXXFLAGS) ComputationPhaseWarmup.cpp utils.cpp ComputationPhase.cpp CommunicationPhase.cpp -o ComputationPhaseWarmup

clean:
	rm ComputationPhaseWarmup IsolatedCommunication IsolatedComputation MainApp
