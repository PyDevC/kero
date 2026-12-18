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
    let summary = "Aggragtion attribute to apply to a column in a table";

    let parameters = (ins
        EnumParameter<DB_AggKind>:$aggr,
        "::mlir::StringAttr":$column,
        "::mlir::Type":$type,
        OptionalParameter<"::mlir::StringAttr">:$alias);

    let assemblyFormat = "`<` $aggr (`as` $alias^)? `on` $column `:` $type `>`";
}

def DB_AggArrayAttr : TypedArrayAttrBase<DB_AggAttr, "array of aggs">;

//===----------------------------------------------------------------------===//
// DB Join
//===----------------------------------------------------------------------===//
def DB_JoinKind : I32EnumAttr<"JoinKind", "join kind", [
    I32EnumAttrCase<"Inner", 0, "inner">,
    I32EnumAttrCase<"Left", 1, "left">,
    I32EnumAttrCase<"Right", 2, "right">,
    I32EnumAttrCase<"Full", 3, "full">
  ]> {
  let cppNamespace = "::mlir::db";
}

def DB_JoinAttr : DB_Attr<"JoinType", "join_type"> {
    let summary = "Join attribute two tables";
    let parameters = (ins EnumParameter<DB_JoinKind>:$aggr);
    let assemblyFormat = "$aggr";
}

#endif // DB_ATTRS_TD_
