#ifndef CONVERSION_DB_TO_KERO_TD_
#define CONVERSION_DB_TO_KERO_TD_

include "mlir/Pass/PassBase.td"

def DBToKero : Pass<"db-to-kero"> {
    let summary = "lowers the db dialect to kero dialect";

    let dependentDialects = [
        "mlir::func::FuncDialect",
        "mlir::arith::ArithDialect",
        "mlir::tensor::TensorDialect",
        "mlir::db::DBDialect",
    ];
}

#endif // CONVERSION_DB_TO_KERO_TD_
