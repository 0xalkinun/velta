CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -fPIC
LDFLAGS  ?= -shared

TARGET := libvelta.so

.PHONY: all clean

all: $(TARGET)

$(TARGET): libvelta.cpp velta.h
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ libvelta.cpp

clean:
	rm -f $(TARGET) test_c_api
