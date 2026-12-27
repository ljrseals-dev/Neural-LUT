CXXFLAGS=-std=c++23 -O3 -Wall -Wextra
lut_train: train.cpp
	$(CXX) $(CXXFLAGS) train.cpp -o $@
test: lut_train
	python3 test.py
