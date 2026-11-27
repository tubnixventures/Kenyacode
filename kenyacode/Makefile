CXX := g++
CXXFLAGS := -std=c++20 -O3 -fno-math-errno -Wall -Wextra -Wpedantic -pthread -Iinclude -DKENYACODE_HAS_SSE41_UNIT=1 -DKENYACODE_HAS_AVX2_UNIT=1
SSE41_FLAGS := -msse4.1
AVX2_FLAGS := -mavx2 -mfma

BUILD_DIR := build
OBJ_DIR := $(BUILD_DIR)/obj

LIB_SRCS := \
	src/core/config.cpp \
	src/core/tensor.cpp \
	src/core/math_ops.cpp \
	src/core/thread_pool.cpp \
	src/tokenizer/bpe_tokenizer.cpp \
	src/dataset/dataset_pipeline.cpp \
	src/model/rasm_model.cpp \
	src/training/adamw.cpp \
	src/training/trainer.cpp \
	src/training/grad_check.cpp \
	src/checkpoint/checkpoint.cpp \
	src/inference/generator.cpp \
	src/inference/evaluator.cpp

SSE_SRC := src/core/simd_sse41.cpp
SSE_OBJ := $(OBJ_DIR)/src/core/simd_sse41.o
AVX2_SRC := src/core/simd_avx2.cpp
AVX2_OBJ := $(OBJ_DIR)/src/core/simd_avx2.o

LIB_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(LIB_SRCS)) $(SSE_OBJ) $(AVX2_OBJ)

TEST_BINS := \
	$(BUILD_DIR)/test_tokenizer \
	$(BUILD_DIR)/test_tensor_math \
	$(BUILD_DIR)/test_rasm_gradcheck \
	$(BUILD_DIR)/test_checkpoint \
	$(BUILD_DIR)/test_dataset

.PHONY: all clean test

all: $(BUILD_DIR)/kenyacode $(TEST_BINS)

$(SSE_OBJ): $(SSE_SRC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(SSE41_FLAGS) -c $< -o $@

$(AVX2_OBJ): $(AVX2_SRC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(AVX2_FLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/kenyacode: $(OBJ_DIR)/src/cli/main.o $(LIB_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD_DIR)/test_%: $(OBJ_DIR)/tests/test_%.o $(LIB_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $^ -o $@

test: $(TEST_BINS)
	@for t in $(TEST_BINS); do \
		echo "=== Running $$t ==="; \
		$$t || exit 1; \
	done
	@echo "All KenyaCode C++20 tests passed."

clean:
	rm -rf $(BUILD_DIR)
