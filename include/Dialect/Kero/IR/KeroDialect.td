//===---- KeroDialect.td - Base defs for kero dialect ------*- tablegen -*-===//
//
//===----------------------------------------------------------------------===//
// This file contains the dialect definition for `kero` dialect.
//===----------------------------------------------------------------------===//

#ifndef KERO_DIALECT_TD_
#define KERO_DIALECT_TD_


include "mlir/IR/DialectBase.td"

//===----------------------------------------------------------------------===//
// Kero Dialect definition
//===----------------------------------------------------------------------===//
def Kero_Dialect : Dialect {
    let summary = "compute dialect for tensors lowered from db dialect";
    let description = [{
        `kero` dialect is semantic representation of how to perform a compute
        like elementwise, reduction, joining, etc.
    }];

    let name = "kero";
    let cppNamespace = "::mlir::kero";
    let useDefaultTypePrinterParser = 1;
}

#endif // KERO_DIALECT_TD_
