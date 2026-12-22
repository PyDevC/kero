add_mlir_dialect_library(KeroToLinalgPass
    KeroToLinalg.cpp
    ${PROJECT_SOURCE_DIR}/lib/Conversion/KeroToLinalg/

    DEPENDS
    KeroDialectIncGen
    KeroToLinalgIncGen

    LINK_LIBS PUBLIC
    MLIRArithDialect
    MLIRFuncDialect
    MLIRTensorDialect
    MLIRLinalgDialect
    MLIRSCFDialect
    MLIRLLVMDialect
    Kero

    MLIRIR
    MLIRPass
    MLIRSupport
    MLIRFuncTransforms
)
