add_mlir_dialect_library(Kero
    KeroDialect.cpp

    DEPENDS
    KeroDialectIncGen
    KeroOpsIncGen

    LINK_LIBS PUBLIC
    MLIRDialect
    MLIRIR
    MLIRSupport
)
