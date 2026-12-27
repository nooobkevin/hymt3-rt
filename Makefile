ROCM_PATH ?= /opt/rocm
HIPCC     ?= $(if $(wildcard $(ROCM_PATH)/bin/hipcc),$(ROCM_PATH)/bin/hipcc,hipcc)
ARCH      ?= gfx1150
TARGET    ?= hymt3-rt

RPATH_FLAGS :=
ifneq ($(wildcard $(ROCM_PATH)/lib),)
RPATH_FLAGS += -Wl,-rpath,$(ROCM_PATH)/lib
endif
ifneq ($(wildcard $(ROCM_PATH)/lib64),)
RPATH_FLAGS += -Wl,-rpath,$(ROCM_PATH)/lib64
endif

HIPFLAGS  := --offload-arch=$(ARCH) -O3 -std=c++20 -pthread $(RPATH_FLAGS)

SRCS      := src/kernels.hip src/server.cpp
HDRS      := $(wildcard src/*.hpp)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(HIPCC) $(HIPFLAGS) $(SRCS) -o $@

clean:
	rm -f $(TARGET)
