//===---- KeroTypes.td - Kero type definitions -------------*- tablegen -*-===//

#ifndef KERO_TYPES_TD_
#define KERO_TYPES_TD_

include "mlir/IR/AttrTypeBase.td"
include "Dialect/Kero/IR/KeroDialect.td"

class Kero_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Kero_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

def KeroContext : Kero_Type<"Context", "context"> {
    let summary = "main context to load data";
}

#endif // KERO_TYPES_TD_
