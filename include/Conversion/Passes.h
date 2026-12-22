#ifndef CONVERSION_PASSES_H_
#define CONVERSION_PASSES_H_

#include "Conversion/DBToKero/DBToKero.h"
#include "Conversion/KeroToLinalg/KeroToLinalg.h"

namespace mlir {

void registerAllKeroPasses();

} // namespace mlir

#endif // CONVERSION_PASSES_H_
