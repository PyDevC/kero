// RUN: kero-opt %s | FileCheck %s

!table = !db.table<"i.quant": i32, "i.price": f64, "i.discount": f64>

// -----
// CHECK-LABEL: func @test_db_types
// CHECK-SAME:    %[[ARG0:.*]]: !db.table<["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK:         return
func.func @test_db_types(%arg0: !table) -> () {
    return
}


// -----
// CHECK-LABEL: func @test_scan_op
// CHECK-SAME:    !db.table<["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK:         %[[ITEMS:.*]] = db.scan @items as "i" ["quant", "price", "discount"]
// CHECK:         return %[[ITEMS]] : !db.table<["i.quant": i32, "i.price": f64, "i.discount": f64]>
func.func @test_scan_op() -> (!table) {
    %items = db.scan @items as "i" ["quant", "price", "discount"] : !table
    return %items : !table
}


!result = !db.table<"i.quant": i32>

// -----
// CHECK-LABEL: func @test_project_op
// CHECK-SAME:    %[[ARG0:.*]]: !db.table<["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK-SAME:    !db.table<["i.quant": i32]>
// CHECK:         %[[OUT0:.*]] = db.project %[[ARG0]] ["i.quant"] : {{.*}} -> <["i.quant": i32]>
// CHECK:         return %[[OUT0]] : {{.*}}
func.func @test_project_op(%arg0: !table) -> !result {
    %out = db.project %arg0 ["i.quant"] : !table -> !result
    return %out : !result
}


// -----
// CHECK-LABEL: func.func @test_filter_op(
// CHECK-SAME:    %[[ARG0]]: !db.table<["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK-SAME:    !db.table<["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK:         %[[FILTER:.*]] = db.filter %[[ARG0]] ["i.quant"] {
// CHECK-NEXT:      (%[[Q:.*]]: i32, %[[T:.*]]: i32):
// CHECK:           %[[P:.*]] = arith.cmpi sgt, %[[Q]], %[[T]] : i32
// CHECK:           db.yield %[[P]] : i1
// CHECK-NEXT:      : <["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK-SAME:      -> <["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK-NEXT:    return %[[FILTER]] : {{.*}}
func.func @test_filter_op(%arg0: !table) -> !table {
    %r1 = db.filter %arg0 ["i.quant"] {
    ^bb0(%q: i32, %t: i32):
        %p = arith.cmpi sgt, %q, %t : i32
        db.yield %p : i1
    } : !table -> !table

    return %r1 : !table
}
