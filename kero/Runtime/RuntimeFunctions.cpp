#include "RuntimeFunctions.h"

extern "C" {

void _mlir_ciface_kero_load(StridedMemRefType<int8_t, 1> *out, Chunks *chunks,
                            int64_t idx) {
  *out = chunks->data[idx];
}

void _mlir_ciface_kero_alloc(StridedMemRefType<int8_t, 1> *out,
                                        Chunks *chunks, int64_t idx,
                                        int64_t size, int64_t align) {
  assert(idx >= 0 && size >= 0);
  // power of two
  assert(align >= 8 && (align & (align - 1)) == 0);

  // aligned_alloc needs a multiple of align; also avoid a 0-byte request
  int64_t rounded = ((size > 0 ? size : 1) + align - 1) / align * align;
  void *mem = std::aligned_alloc(align, rounded);
  if (!mem)
    std::abort(); // replace with real error reporting later

  chunks->buffers.emplace_back(mem);

  auto *ptr = static_cast<int8_t *>(mem);
  *out = {ptr, ptr, 0, {size}, {1}};

  if (idx >= static_cast<int64_t>(chunks->data.size()))
    chunks->data.resize(idx + 1);
  chunks->data[idx] = *out; // the host reads results from here
}
}
