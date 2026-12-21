// RUN: kero-opt %s | FileCheck %s

// -----
// CHECK-LABEL: func.func @test_context_type
// CHECK-SAME:    (%[[CTX:.*]]: !kero.context)
// CHECK-NEXT:    return
func.func @test_context_type(%ctx: !kero.context) {
    return
}

// -----
// CHECK-LABEL: func.func @test_load_from_context
// CHECK-SAME:    (%[[CTX:.*]]: !kero.context) -> (tensor<?xi32>, tensor<?xf64>)
// CHECK-NEXT:    %[[Q:.*]] = kero.load %[[CTX]][0] : !kero.context -> tensor<?xi32>
// CHECK-NEXT:    %[[P:.*]] = kero.load %[[CTX]][1] : !kero.context -> tensor<?xf64>
// CHECK-NEXT:    return %[[Q]], %[[P]] : tensor<?xi32>, tensor<?xf64>
func.func @test_load_from_context(%ctx: !kero.context) -> (tensor<?xi32>, tensor<?xf64>) {
    %quant = kero.load %ctx[0] : !kero.context -> tensor<?xi32>
    %price = kero.load %ctx[1] : !kero.context -> tensor<?xf64>
    return %quant, %price : tensor<?xi32>, tensor<?xf64>
}

// -----
// CHECK-LABEL: func.func @test_map_op
// CHECK-SAME:    (%[[QUANT:.*]]: tensor<?xi32>, %[[PRICE:.*]]: tensor<?xf64>) -> tensor<?xi1>
// CHECK-NEXT:    %[[MAPPED:.*]] = kero.map(%[[QUANT]], %[[PRICE]]) : (tensor<?xi32>, tensor<?xf64>) -> tensor<?xi1> {
// CHECK-NEXT:    ^bb0(%[[Q:.*]]: i32, %[[P:.*]]: f64):
// CHECK-NEXT:      %[[C100:.*]] = arith.constant 100 : i32
// CHECK-NEXT:      %[[CMP:.*]] = arith.cmpi sgt, %[[Q]], %[[C100]] : i32
// CHECK-NEXT:      kero.yield %[[CMP]] : i1
// CHECK-NEXT:    }
// CHECK-NEXT:    return %[[MAPPED]] : tensor<?xi1>
func.func @test_map_op(%quant: tensor<?xi32>, %price: tensor<?xf64>) -> (tensor<?xi1>) {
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
// CHECK-NEXT:    %[[OUT:.*]] = kero.from_mask %[[MASK]] : tensor<?xi1> -> tensor<?xindex>
// CHECK-NEXT:    return %[[OUT]] : tensor<?xindex>
func.func @test_from_mask_op(%mask: tensor<?xi1>) -> (tensor<?xindex>) {
    %out = kero.from_mask %mask : tensor<?xi1> -> tensor<?xindex>
    return %out : tensor<?xindex>
}

// -----
// CHECK-LABEL: func.func @test_apply_op
// CHECK-SAME:    (%[[MASK:.*]]: tensor<?xindex>, %[[QUANT:.*]]: tensor<?xi32>, %[[PRICE:.*]]: tensor<?xf64>)
// CHECK-SAME:    -> (tensor<?xi32>, tensor<?xf64>)
// CHECK-NEXT:    %[[OUT:.*]]:2 = kero.apply %[[MASK]](%[[QUANT]], %[[PRICE]]) : tensor<?xindex>
// CHECK-SAME:      : (tensor<?xi32>, tensor<?xf64>) -> (tensor<?xi32>, tensor<?xf64>)
// CHECK-NEXT:    return %[[OUT]]#0, %[[OUT]]#1 : tensor<?xi32>, tensor<?xf64>
func.func @test_apply_op(%mask: tensor<?xindex>, %quant: tensor<?xi32>, %price: tensor<?xf64>)
    -> (tensor<?xi32>, tensor<?xf64>) {
    %quant1, %price1 = kero.apply %mask (%quant, %price) : tensor<?xindex>
        : (tensor<?xi32>, tensor<?xf64>) -> (tensor<?xi32>, tensor<?xf64>)
    return %quant1, %price1 : tensor<?xi32>, tensor<?xf64>
}

// -----
// CHECK-LABEL: func.func @test_query
// CHECK-SAME:    (%[[CTX:.*]]: !kero.context) -> tensor<?xi32>
// CHECK-NEXT:    %[[Q_T:.*]] = kero.load %[[CTX]][0] : !kero.context -> tensor<?xi32>
// CHECK-NEXT:    %[[P_T:.*]] = kero.load %[[CTX]][1] : !kero.context -> tensor<?xf64>
// CHECK-NEXT:    %[[D_T:.*]] = kero.load %[[CTX]][2] : !kero.context -> tensor<?xf64>
// CHECK-NEXT:    %[[MASK:.*]] = kero.map(%[[Q_T]], %[[P_T]]) : (tensor<?xi32>, tensor<?xf64>) -> tensor<?xi1> {
// CHECK-NEXT:    ^bb0(%[[Q:.*]]: i32, %[[P:.*]]: f64):
// CHECK-NEXT:      %[[C100:.*]] = arith.constant 100 : i32
// CHECK-NEXT:      %[[CMP:.*]] = arith.cmpi sgt, %[[Q]], %[[C100]] : i32
// CHECK-NEXT:      kero.yield %[[CMP]] : i1
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[IDX:.*]] = kero.from_mask %[[MASK]] : tensor<?xi1> -> tensor<?xindex>
// CHECK-NEXT:    %[[APP:.*]]:3 = kero.apply %[[IDX]](%[[Q_T]], %[[P_T]], %[[D_T]]) : tensor<?xindex>
// CHECK-SAME:      : (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>) -> (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>)
// CHECK-NEXT:    return %[[APP]]#0 : tensor<?xi32>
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
