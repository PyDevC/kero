//===---- KeroOps.td - Kero op definitions -----------------*- tablegen -*-===//

#ifndef KERO_OPS_TD_
#define KERO_OPS_TD_


include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "Dialect/Kero/IR/KeroDialect.td"
include "Dialect/Kero/IR/KeroAttrs.td"
include "Dialect/Kero/IR/KeroTypes.td"

//===----------------------------------------------------------------------===//
// Kero Dialect Primary Operations
//===----------------------------------------------------------------------===//
class Kero_Op<string mnemonic, list<Trait> traits = []>
    : Op<Kero_Dialect, mnemonic, traits> {}

def Kero_LoadOp : Kero_Op<"load", [Pure]> {
    let summary = "load the columns from context using indexing";
    let arguments = (ins KeroContext:$context,
        ConfinedAttr<I64Attr, [IntNonNegative]>:$index);
    let results = (outs 1DTensorOf<[AnyType]>:$output);
    let assemblyFormat = [{
        $context `[` $index `]` attr-dict `:` type($context) `->` type($output)
    }];
}

def Kero_StoreOp : Kero_Op<"store", []> {
    let summary = "store a column tensor into context using indexing";
    let arguments = (ins KeroContext:$context,
        ConfinedAttr<I64Attr, [IntNonNegative]>:$index,
        1DTensorOf<[AnyType]>:$input);
    let assemblyFormat = [{
        $context `[` $index `]` `,` $input attr-dict `:`
        type($context) `,` type($input)
    }];
}

def Kero_YieldOp : Kero_Op<"yield", [Terminator, ParentOneOf<["MapOp"]>]> { 
    let arguments = (ins Variadic<AnyType>:$values);
    let assemblyFormat = "($values^ `:` type($values))? attr-dict";
}

def Kero_MapOp : Kero_Op<"map", [Pure]> {
    let summary = "map out computation and generate output tensors";

    let arguments = (ins Variadic<1DTensorOf<[AnyType]>>:$inputs);
    let results = (outs Variadic<1DTensorOf<[AnyType]>>:$outputs);
    let regions = (region SizedRegion<1>:$body);
    let assemblyFormat = [{
        `(` $inputs `)` attr-dict `:` functional-type($inputs, $outputs) $body
    }];
}

def Kero_FromMaskOp : Kero_Op<"from_mask", [Pure]> {
    let summary = "convert boolean tensor to index tensor";

    let arguments = (ins 1DTensorOf<[I1]>:$input);
    let results = (outs 1DTensorOf<[Index]>:$output);
    let assemblyFormat = "$input attr-dict `:` type($input) `->` type($output)";
}

def Kero_ApplyOp : Kero_Op<"apply", [Pure]> {
    let summary = "take in indices and generate new tensors from it";

    let arguments = (ins
        1DTensorOf<[Index]>:$indices,
        Variadic<1DTensorOf<[AnyType]>>:$inputs);
    let results = (outs Variadic<1DTensorOf<[AnyType]>>:$outputs);
    let assemblyFormat = [{
        $indices `(` $inputs `)` attr-dict `:` type($indices) `:`
                   functional-type($inputs, $outputs)
    }];
}

#endif // KERO_OPS_TD_
