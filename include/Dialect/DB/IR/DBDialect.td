//===---- DBDialect.td - Base defs for db dialect ----------*- tablegen -*-===//
//
//===----------------------------------------------------------------------===//
// This file contains the dialect definition for `db` dialect.
//===----------------------------------------------------------------------===//

#ifndef DB_DIALECT_TD_
#define DB_DIALECT_TD_


include "mlir/IR/DialectBase.td"

//===----------------------------------------------------------------------===//
// DB Dialect definition
//===----------------------------------------------------------------------===//
def DB_Dialect : Dialect {
    let summary = "SQL query dialect abbreviation for database dialect `db`";
    // TODO (PyDevC): Update the db dialect description when you have completed
    // operations and attributes required to represent most retrival queries.
    let description = [{
        `db` dialect represents SQL queries, with operations that can breakdown
        query into SSA form.
    }];

    let name = "db";
    let cppNamespace = "::mlir::db";
    let useDefaultTypePrinterParser = 1;
    let useDefaultAttributePrinterParser = 1;
}

#endif // DB_DIALECT_TD_
