#ifndef CONVERSION_KERO_TO_LINALG_TD_
#define CONVERSION_KERO_TO_LINALG_TD_

include "mlir/Pass/PassBase.td"

def KeroToLinalg : Pass<"kero-to-linalg-convert"> {
    let summary = "lowers the kero dialect to linalg dialect";

    let dependentDialects = [
        "mlir::func::FuncDialect",
        "mlir::arith::ArithDialect",
        "mlir::scf::SCFDialect",
        "mlir::tensor::TensorDialect",
        "mlir::kero::KeroDialect",
        "mlir::linalg::LinalgDialect",
        "mlir::LLVM::LLVMDialect"
    ];
}

#endif // CONVERSION_KERO_TO_LINALG_TD_
