// RUN: kero-opt --db-to-kero-convert %s | FileCheck %s

!table = !db.table<"i.quant": i32, "i.price": f64, "i.discount": f64>

// -----
// CHECK-LABEL: func.func @test_db_to_tensor
// CHECK-SAME:    (%[[Q:.*]]: tensor<?xi32>, %[[P:.*]]: tensor<?xf64>, %[[D:.*]]: tensor<?xf64>)
// CHECK-NEXT:    return
func.func @test_db_to_tensor(%arg0: !table) {
    return
}

// -----
// CHECK-LABEL: func.func @test_scan_to_load
// CHECK-SAME:    (%[[CTX:.*]]: !kero.context) -> (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>)
// CHECK-NEXT:    %[[Q:.*]] = kero.load %[[CTX]][0] : !kero.context -> tensor<?xi32>
// CHECK-NEXT:    %[[P:.*]] = kero.load %[[CTX]][1] : !kero.context -> tensor<?xf64>
// CHECK-NEXT:    %[[D:.*]] = kero.load %[[CTX]][2] : !kero.context -> tensor<?xf64>
// CHECK-NEXT:    return %[[Q]], %[[P]], %[[D]] : tensor<?xi32>, tensor<?xf64>, tensor<?xf64>
func.func @test_scan_to_load() -> (!table) {
    %items = db.scan @items as "i" ["quant", "price", "discount"] : !table
    return %items : !table
}

// -----
// CHECK-LABEL: func.func @test_filter_op
// CHECK-SAME:    (%[[Q:.*]]: tensor<?xi32>, %[[P:.*]]: tensor<?xf64>, %[[D:.*]]: tensor<?xf64>)
// CHECK-SAME:    -> (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>)
// CHECK-NEXT:    %[[MASK:.*]] = kero.map(%[[Q]], %[[P]]) : (tensor<?xi32>, tensor<?xf64>) -> tensor<?xi1> {
// CHECK-NEXT:    ^bb0(%[[QE:.*]]: i32, %[[PE:.*]]: i32):
// CHECK-NEXT:      %[[C100:.*]] = arith.constant 100 : i32
// CHECK-NEXT:      %[[CMP:.*]] = arith.cmpi sgt, %[[QE]], %[[C100]] : i32
// CHECK-NEXT:      kero.yield %[[CMP]] : i1
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[IDX:.*]] = kero.from_mask %[[MASK]] : tensor<?xi1> -> tensor<?xindex>
// CHECK-NEXT:    %[[APP:.*]]:3 = kero.apply %[[IDX]](%[[Q]], %[[P]], %[[D]]) : tensor<?xindex>
// CHECK-SAME:      : (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>) -> (tensor<?xi32>, tensor<?xf64>, tensor<?xf64>)
// CHECK-NEXT:    return %[[APP]]#0, %[[APP]]#1, %[[APP]]#2 : tensor<?xi32>, tensor<?xf64>, tensor<?xf64>
func.func @test_filter_op(%arg0: !table) -> !table {
    %r1 = db.filter %arg0 ["i.quant", "i.price"] {
    ^bb0(%q: i32, %p: i32):
        %c100 = arith.constant 100 : i32
        %cmp = arith.cmpi sgt, %q, %c100 : i32
        db.yield %cmp : i1
    } : !table -> !table

    return %r1 : !table
}

// -----
!result = !db.table<"i.quant": i32>

// CHECK-LABEL: func.func @test_project_op
// CHECK-SAME:    (%[[Q:.*]]: tensor<?xi32>, %[[P:.*]]: tensor<?xf64>, %[[D:.*]]: tensor<?xf64>) -> tensor<?xi32>
// CHECK-NEXT:    return %[[Q]] : tensor<?xi32>
func.func @test_project_op(%arg0: !table) -> !result {
    %out = db.project %arg0 ["i.quant"] : !table -> !result
    return %out : !result
}
