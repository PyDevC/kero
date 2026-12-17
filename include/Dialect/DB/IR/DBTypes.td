//===---- DbTypes.td - Arith type definitions --------------*- tablegen -*-===//

#ifndef DB_TYPES_TD_
#define DB_TYPES_TD_

include "mlir/IR/AttrTypeBase.td"
include "Dialect/DB/IR/DBDialect.td"

class DB_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<DB_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

//===----------------------------------------------------------------------===//
// DB Table Type
//===----------------------------------------------------------------------===//
def DBTable : DB_Type<"Table", "table"> {
    let summary = "Symbolic Reference to a table";

    let parameters = (ins
        ArrayRefParameter<"::mlir::StringAttr", "column name">:$names,
        ArrayRefParameter<"::mlir::Type", "column types">:$types);

    let genVerifyDecl = 1;
    let assemblyFormat = "`<` custom<Columns>($names, $types) `>`";

    let extraClassDeclaration = [{
        size_t getNumColumns() const { return getNames().size(); }
        /// Index of a column, or -1.
        int64_t getColumnIndex(::llvm::StringRef name) const;
        /// Type of a column, or null.
        ::mlir::Type getColumnType(::llvm::StringRef name) const;
        /// New relation with extra/fewer columns.
        TableType appendColumns(::llvm::ArrayRef<::mlir::StringAttr> names,
                              ::llvm::ArrayRef<::mlir::Type> types) const;
        TableType selectColumns(::llvm::ArrayRef<::llvm::StringRef> names) const;
    }];
}

//===----------------------------------------------------------------------===//
// DB Custom Table types
//===----------------------------------------------------------------------===//
class DB_CustomTableTypes<string name, string typeMnemonic>
    : DB_Type<name, typeMnemonic> {
    let parameters = (ins "::mlir::Type":$type);
    let assemblyFormat = "`<` $type `>`";
}

def DBNullType : DB_CustomTableTypes<"Null", "null">;
def DBColumnType : DB_CustomTableTypes<"Column", "column">;

//===----------------------------------------------------------------------===//
// DB Custom Data types
//===----------------------------------------------------------------------===//
def DBStringType : DB_Type<"String", "string">;
def DBDateType : DB_Type<"Date", "date">;

#endif // DB_TYPES_TD_
