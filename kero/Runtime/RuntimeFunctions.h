#pragma once

#include "Storage.h"
#include <cstdint>

extern "C" {

void _mlir_ciface_kero_load(StridedMemRefType<int8_t, 1> *out, Chunks *chunks,
                            int64_t idx);

void _mlir_ciface_kero_alloc(StridedMemRefType<int8_t, 1> *out, Chunks *chunks,
                             int64_t idx, int64_t size, int64_t align);
}
