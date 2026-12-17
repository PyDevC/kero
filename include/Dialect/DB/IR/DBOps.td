//===---- DbOps.td - Arith op definitions ------------------*- tablegen -*-===//

#ifndef DB_OPS_TD_
#define DB_OPS_TD_


include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "Dialect/DB/IR/DBDialect.td"
include "Dialect/DB/IR/DBAttrs.td"
include "Dialect/DB/IR/DBTypes.td"

//===----------------------------------------------------------------------===//
// DB Dialect Primary Operations
//===----------------------------------------------------------------------===//
class DB_Op<string mnemonic, list<Trait> traits = []>
    : Op<DB_Dialect, mnemonic, traits> {}

def DB_ScanOp : DB_Op<"scan"> {
    let summary = "Scan table and select required columns from the table";

    let arguments = (ins
        SymbolRefAttr:$table,
        StrArrayAttr:$columns,
        OptionalAttr<StrAttr>:$alias);
    let results = (outs DBTable:$output);
    let assemblyFormat = [{
        $table (`as` $alias^)? $columns attr-dict `:` type($output)
    }];
}

def DB_FilterOp : DB_Op<"filter"> {
    let summary = "Filter to apply predicates on selected columns";

    let arguments = (ins
        DBTable:$table,
        Variadic<AnyType>:$captures,
        StrArrayAttr:$columns);
    let regions = (region SizedRegion<1>:$predicate);
    let results = (outs DBTable:$output);
    let assemblyFormat = [{
        $table $columns (`with` `(` $captures^ `:` type($captures) `)`)?
        $predicate attr-dict `:` type($output) `->` type($table)
    }];
}

def DB_ProjectionOp : DB_Op<"project"> {
    let summary = "Project columsn to the table";
    let arguments = (ins DBTable:$table, StrArrayAttr:$columns);
    let results = (outs DBTable:$output);
    let assemblyFormat = [{
        $table $columns attr-dict `:` type($table) `->` type($output)
    }];
}

def DB_YieldOp : DB_Op<"yield", [Terminator, ParentOneOf<["FilterOp"]>]> {
    let arguments = (ins Variadic<AnyType>:$values);
    let assemblyFormat = "($values^ `:` type($values))? attr-dict";
}

#endif // DB_OPS_TD_
