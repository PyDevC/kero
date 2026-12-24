#include "mlir/Bindings/Python/NanobindAdaptors.h"

#include "kero-c/Dialect.h"
#include "kero-c/Registration.h"

#include "Compile.h"
#include "Runtime.h"

#include <llvm/Support/Format.h>
#include <llvm/Support/raw_ostream.h>

namespace nb = nanobind;

NB_MODULE(kero_module, m) {
  keroRegisterAllPasses();
  m.doc() = "Kero Engine for compilation and optimization of db IR";

  m.def(
      "register_everything",
      [](MlirContext context) { keroRegisterAllDialects(context); },
      nb::arg("context"));
}
