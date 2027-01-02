#ifndef CONVERSION_KERO_TO_LINALG_TD_
#define CONVERSION_KERO_TO_LINALG_TD_

include "mlir/Pass/PassBase.td"

def KeroToLinalg : Pass<"kero-to-linalg-convert"> {
    let summary = "lowers the kero dialect to linalg dialect";

    let dependentDialects = [
        "mlir::arith::ArithDialect",
        "mlir::bufferization::BufferizationDialect",
        "mlir::func::FuncDialect",
        "mlir::kero::KeroDialect",
        "mlir::linalg::LinalgDialect",
        "mlir::memref::MemRefDialect",
        "mlir::scf::SCFDialect",
        "mlir::tensor::TensorDialect",
        "mlir::LLVM::LLVMDialect"
    ];
}

#endif // CONVERSION_KERO_TO_LINALG_TD_
