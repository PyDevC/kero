//===---- DbAttrs.td - Arith attrs definitions -------------*- tablegen -*-===//

#ifndef DB_ATTRS_TD_
#define DB_ATTRS_TD_


include "mlir/IR/EnumAttr.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "Dialect/DB/IR/DBDialect.td"

//===----------------------------------------------------------------------===//
// DB Attributes
//===----------------------------------------------------------------------===//
class DB_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<DB_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

//===----------------------------------------------------------------------===//
// DB Aggregation
//===----------------------------------------------------------------------===//
def DB_AggKind : I32EnumAttr<"AggKind", "aggregate function", [
    I32EnumAttrCase<"Sum",       0, "sum">,
    I32EnumAttrCase<"Count",     1, "count">,
    I32EnumAttrCase<"CountStar", 2, "count_star">,
    I32EnumAttrCase<"Min",       3, "min">,
    I32EnumAttrCase<"Max",       4, "max">,
    I32EnumAttrCase<"Avg",       5, "avg">,
  ]> {
  let cppNamespace = "::mlir::db";
}

def DB_AggAttr : DB_Attr<"Aggregation", "aggr"> {
    let summary = "";
    let description = [{
        `db` dialect is SQL first dialect, to represent relational queries.
    }];

    let parameters = (ins
        EnumParameter<DB_AggKind>:$aggr,
        "::mlir::StringAttr":$column,
        "::mlir::Type":$type,
        OptionalParameter<"::mlir::StringAttr">:$alias);

    let assemblyFormat = "`<` $aggr (`as` $alias^)? $column `:` $type `>`";
}

#endif // DB_ATTRS_TD_
