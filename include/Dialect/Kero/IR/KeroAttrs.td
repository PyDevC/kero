//===---- KeroAttrs.td - Kero attrs definitions ------------*- tablegen -*-===//

#ifndef KERO_ATTRS_TD_
#define KERO_ATTRS_TD_


include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "Dialect/Kero/IR/KeroDialect.td"

//===----------------------------------------------------------------------===//
// Kero Attributes
//===----------------------------------------------------------------------===//
class Kero_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<Kero_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

#endif // KERO_ATTRS_TD_
