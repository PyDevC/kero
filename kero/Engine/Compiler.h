#pragma once

#include <mlir/CAPI/IR.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Pass/PassManager.h>

mlir::LogicalResult lowerToLLVM(mlir::ModuleOp module);
