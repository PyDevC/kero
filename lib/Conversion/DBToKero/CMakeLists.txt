add_mlir_dialect_library(DBToKeroPass 
    DBToKero.cpp
    ${PROJECT_SOURCE_DIR}/lib/Conversion/DBToKero/

    DEPENDS
    DBDialectIncGen
    KeroDialectIncGen
    DBToKeroIncGen

    LINK_LIBS PUBLIC
    MLIRArithDialect
    MLIRFuncDialect
    MLIRTensorDialect
    DB
    Kero

    MLIRIR
    MLIRPass
    MLIRSupport
)
