// RUN: kero-opt --kero-to-linalg-convert %s | FileCheck %s

// CHECK: #[[MAP:.*]] = affine_map<(d0) -> (d0)>
// CHECK-DAG: func.func private @kero_load_f64(!llvm.ptr, i64) -> tensor<?xf64>
// CHECK-DAG: func.func private @kero_load_i32(!llvm.ptr, i64) -> tensor<?xi32>

// -----
// CHECK-LABEL: func.func @test_context_to_llvm_ptr
// CHECK-SAME:    (%{{.*}}: !llvm.ptr)
// CHECK-NEXT:    return
func.func @test_context_to_llvm_ptr(%ctx: !kero.context) {
    return
}

// -----
// CHECK-LABEL: func.func @test_load_to_kero_load_func_call
// CHECK-SAME:    (%[[CTX:.*]]: !llvm.ptr) -> (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>)
// CHECK-NEXT:    %[[I0:.*]] = arith.constant 0 : i64
// CHECK-NEXT:    %[[Q:.*]] = call @kero_load_i32(%[[CTX]], %[[I0]])
// CHECK-NEXT:    %[[I1:.*]] = arith.constant 1 : i64
// CHECK-NEXT:    %[[P:.*]] = call @kero_load_f64(%[[CTX]], %[[I1]])
// CHECK-NEXT:    %[[I2:.*]] = arith.constant 2 : i64
// CHECK-NEXT:    %[[D:.*]] = call @kero_load_f64(%[[CTX]], %[[I2]])
// CHECK-NEXT:    return %[[Q]], %[[P]], %[[D]] : tensor<?xi32>, tensor<?xf64>, tensor<?xf64>
func.func @test_load_to_kero_load_func_call(%ctx: !kero.context) -> (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>) {
    %quant = kero.load %ctx[0] : !kero.context -> tensor<?xi32>
    %price = kero.load %ctx[1] : !kero.context -> tensor<?xf64>
    %discount = kero.load %ctx[2] : !kero.context -> tensor<?xf64>
    return %quant, %price, %discount : tensor<?xi32>, tensor<?xf64>, tensor<?xf64>
}

// -----
// CHECK-LABEL: func.func @test_map_to_linalg_generic
// CHECK-SAME:    (%[[Q:.*]]: tensor<?xi32>, %[[P:.*]]: tensor<?xf64>) -> tensor<?xi1>
// CHECK-NEXT:    %[[C0:.*]] = arith.constant 0 : index
// CHECK-NEXT:    %[[N:.*]] = tensor.dim %[[Q]], %[[C0]]
// CHECK-NEXT:    %[[EMPTY:.*]] = tensor.empty(%[[N]]) : tensor<?xi1>
// CHECK-NEXT:    %[[MASK:.*]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[MAP]], #[[MAP]], #[[MAP]]], iterator_types = ["parallel"]
// CHECK-SAME:      ins(%[[Q]], %[[P]] : tensor<?xi32>, tensor<?xf64>) outs(%[[EMPTY]] : tensor<?xi1>)
// CHECK-NEXT:    ^bb0(%[[QE:.*]]: i32, %{{.*}}: f64, %{{.*}}: i1):
// CHECK-NEXT:      %[[C100:.*]] = arith.constant 100 : i32
// CHECK-NEXT:      %[[CMP:.*]] = arith.cmpi sgt, %[[QE]], %[[C100]] : i32
// CHECK-NEXT:      linalg.yield %[[CMP]] : i1
// CHECK-NEXT:    } -> tensor<?xi1>
// CHECK-NEXT:    return %[[MASK]] : tensor<?xi1>
func.func @test_map_to_linalg_generic(%quant: tensor<?xi32>, %price: tensor<?xf64>) -> (tensor<?xi1>) {
    %mapped = kero.map (%quant, %price) : (tensor<?xi32>, tensor<?xf64>) -> tensor<?xi1> {
        ^bb0(%q: i32, %p: f64):
            %c100 = arith.constant 100 : i32
            %cmp = arith.cmpi sgt, %q, %c100 : i32
            kero.yield %cmp : i1
    }

    return %mapped : tensor<?xi1>
}

// -----
// CHECK-LABEL: func.func @test_from_mask_op
// CHECK-SAME:    (%[[MASK:.*]]: tensor<?xi1>) -> tensor<?xindex>
// CHECK:         %[[N:.*]] = tensor.dim %[[MASK]]
// Convert the mask to 0/1 flags.
// CHECK:         %[[FLAGS:.*]] = linalg.generic
// CHECK-SAME:      ins(%[[MASK]] : tensor<?xi1>)
// CHECK:           arith.index_castui %{{.*}} : i1 to index
// Prefix sum.
// CHECK:         %[[SCAN:.*]]:2 = scf.while (%{{.*}} = %[[FLAGS]], %{{.*}} = %{{.*}})
// CHECK:           scf.condition
// CHECK:           linalg.generic
// CHECK:             linalg.index 0 : index
// CHECK:             tensor.extract
// CHECK:           arith.muli
// CHECK:           scf.yield
// Total number of selected rows.
// CHECK:         %[[COUNT:.*]] = scf.if
// CHECK:           tensor.extract %[[SCAN]]#0
// Scatter the selected indices.
// CHECK:         %[[OUT:.*]] = tensor.empty(%[[COUNT]]) : tensor<?xindex>
// CHECK-NEXT:    %[[RES:.*]] = scf.forall (%[[IV:.*]]) in (%[[N]]) shared_outs(%[[ACC:.*]] = %[[OUT]])
// CHECK-NEXT:      %[[FLAG:.*]] = tensor.extract %[[FLAGS]][%[[IV]]]
// CHECK-NEXT:      %[[INCL:.*]] = tensor.extract %[[SCAN]]#0[%[[IV]]]
// CHECK-NEXT:      %[[POS:.*]] = arith.subi %[[INCL]], %[[FLAG]] : index
// CHECK-NEXT:      %[[ONE:.*]] = tensor.from_elements %[[IV]] : tensor<1xindex>
// CHECK-NEXT:      %[[SRC:.*]] = tensor.extract_slice %[[ONE]][0] [%[[FLAG]]] [1]
// CHECK-NEXT:      scf.forall.in_parallel {
// CHECK-NEXT:        tensor.parallel_insert_slice %[[SRC]] into %[[ACC]][%[[POS]]] [%[[FLAG]]] [1]
// CHECK:         return %[[RES]] : tensor<?xindex>
func.func @test_from_mask_op(%mask: tensor<?xi1>) -> (tensor<?xindex>) {
    %out = kero.from_mask %mask : tensor<?xi1> -> tensor<?xindex>
    return %out : tensor<?xindex>
}

// -----
// CHECK-LABEL: func.func @test_query
// CHECK-SAME:    (%[[CTX:.*]]: !llvm.ptr) -> tensor<?xi32>
// CHECK:         %[[Q:.*]] = call @kero_load_i32(%[[CTX]], %{{.*}})
// CHECK:         %[[P:.*]] = call @kero_load_f64(%[[CTX]], %{{.*}})
// CHECK:         %[[D:.*]] = call @kero_load_f64(%[[CTX]], %{{.*}})
// CHECK:         %[[MASK:.*]] = linalg.generic
// CHECK-SAME:      ins(%[[Q]], %[[P]] : tensor<?xi32>, tensor<?xf64>)
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%[[MASK]] : tensor<?xi1>)
// CHECK:         scf.while
// CHECK:         %[[IDX:.*]] = scf.forall
// CHECK:         %[[N:.*]] = tensor.dim %[[IDX]]
// CHECK:         %[[EQ:.*]] = tensor.empty(%[[N]]) : tensor<?xi32>
// CHECK:         %[[EP:.*]] = tensor.empty(%[[N]]) : tensor<?xf64>
// CHECK:         %[[ED:.*]] = tensor.empty(%[[N]]) : tensor<?xf64>
// CHECK:         %[[APP:.*]]:3 = linalg.generic
// CHECK-SAME:      ins(%[[IDX]] : tensor<?xindex>) outs(%[[EQ]], %[[EP]], %[[ED]] :
// CHECK-NEXT:    ^bb0(%[[I:.*]]: index, %{{.*}}: i32, %{{.*}}: f64, %{{.*}}: f64):
// CHECK-NEXT:      %[[QV:.*]] = tensor.extract %[[Q]][%[[I]]]
// CHECK-NEXT:      %[[PV:.*]] = tensor.extract %[[P]][%[[I]]]
// CHECK-NEXT:      %[[DV:.*]] = tensor.extract %[[D]][%[[I]]]
// CHECK-NEXT:      linalg.yield %[[QV]], %[[PV]], %[[DV]] : i32, f64, f64
// CHECK:         return %[[APP]]#0 : tensor<?xi32>
func.func @test_query(%ctx: !kero.context) -> (tensor<?xi32>) {
    %quant = kero.load %ctx[0] : !kero.context -> tensor<?xi32>
    %price = kero.load %ctx[1] : !kero.context -> tensor<?xf64>
    %discount = kero.load %ctx[2] : !kero.context -> tensor<?xf64>

    %mask = kero.map (%quant, %price) : (tensor<?xi32>, tensor<?xf64>) -> tensor<?xi1> {
        ^bb0(%q: i32, %p: f64):
            %c100 = arith.constant 100 : i32
            %cmp = arith.cmpi sgt, %q, %c100 : i32
            kero.yield %cmp : i1
    }

    %indices = kero.from_mask %mask : tensor<?xi1> -> tensor<?xindex>

    %quant1, %price1, %discount1 = kero.apply %indices (%quant, %price, %discount)
        : tensor<?xindex> : (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>)
        -> (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>)

    return %quant1 : tensor<?xi32>
}
