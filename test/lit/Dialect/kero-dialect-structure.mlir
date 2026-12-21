// RUN: kero-opt %s | FileCheck %s

// -----
// CHECK-LABEL: func @test_context_type
// CHECK-SAME:    !kero.context
func.func @test_context_type(%ctx: !kero.context) {
    return
}

// -----
// CHECK-LABEL: func @test_load_from_context
// CHECK-SAME:    %[[CTX:.*]]: !kero.context
// CHECK:         kero.load %[[CTX]][0] : !kero.context -> tensor<?xi32>
// CHECK:         kero.load %[[CTX]][1] : !kero.context -> tensor<?xf64>
func.func @test_load_from_context(%ctx: !kero.context) -> (tensor<?xi32>, tensor<?xf64>) {
    %quant = kero.load %ctx[0] : !kero.context -> tensor<?xi32>
    %price = kero.load %ctx[1] : !kero.context -> tensor<?xf64>
    return %quant, %price : tensor<?xi32>, tensor<?xf64>
}

// -----
// CHECK-LABEL: func @test_map_op
// CHECK-SAME:    %[[QUANT:.*]]: tensor<?xi32>, %[[PRICE:.*]]: tensor<?xf64>
// CHECK:         kero.map(%[[QUANT]], %[[PRICE]]) : (tensor<?xi32>, tensor<?xf64>) -> tensor<?xi1>
// CHECK:         ^bb0(%[[Q:.*]]: i32, %[[P:.*]]: f64):
// CHECK:         %[[C100:.*]] = arith.constant 100 : i32
// CHECK:         %[[CMP:.*]] = arith.cmpi sgt, %[[Q]], %[[C100]] : i32
// CHECK:         kero.yield %[[CMP]] : i1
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
// CHECK-LABEL: func @test_from_mask_op
// CHECK-SAME:    (%[[MASK:.*]]: tensor<?xi1>) -> tensor<?xindex>
// CHECK:         kero.from_mask %[[MASK]] : tensor<?xi1> -> tensor<?xindex>
func.func @test_from_mask_op(%mask: tensor<?xi1>) -> (tensor<?xindex>) {
    %out = kero.from_mask %mask : tensor<?xi1> -> tensor<?xindex>
    return %out : tensor<?xindex>
}

// -----
// CHECK-LABEL: func @test_apply_op
// CHECK: 
func.func @test_apply_op(%mask: tensor<?xindex>, %quant: tensor<?xi32>, %price: tensor<?xf64>)
    -> (tensor<?xi32>, tensor<?xf64>) {
    %quant1, %price1 = kero.apply %mask (%quant, %price) : tensor<?xindex>
        : (tensor<?xi32>, tensor<?xf64>) -> (tensor<?xi32>, tensor<?xf64>)
    return %quant1, %price1 : tensor<?xi32>, tensor<?xf64>
}

// -----
// CHECK-LABEL: func @test_query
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
