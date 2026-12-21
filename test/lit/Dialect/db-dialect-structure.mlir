// RUN: kero-opt %s | FileCheck %s

!table = !db.table<"i.quant": i32, "i.price": f64, "i.discount": f64>

// -----
// CHECK-LABEL: func @test_db_types
// CHECK-SAME:    %[[ARG0:.*]]: !db.table<["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK:         return
func.func @test_db_types(%arg0: !table, %arg1: !db.string) -> () {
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
// CHECK-LABEL: func @test_filter_op
// CHECK-SAME:    %[[ARG0]]: !db.table<["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK-SAME:    !db.table<["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK:         %[[FILTER:.*]] = db.filter %[[ARG0]] ["i.quant", "i.price"] {
// CHECK-NEXT:      (%[[Q:.*]]: i32, %[[P:.*]]: i32):
// CHECK:           %[[C100:.*]] = arith.constant 100 : i32
// CHECK:           %[[CMP:.*]] = arith.cmpi sgt, %[[Q]], %[[C100]] : i32
// CHECK:           db.yield %[[CMP]] : i1
// CHECK-NEXT:      : <["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK-SAME:      -> <["i.quant": i32, "i.price": f64, "i.discount": f64]>
// CHECK-NEXT:    return %[[FILTER]] : {{.*}}
func.func @test_filter_op(%arg0: !table) -> !table {
    %r1 = db.filter %arg0 ["i.quant", "i.price"] {
    ^bb0(%q: i32, %p: i32):
        %c100 = arith.constant 100 : i32
        %cmp = arith.cmpi sgt, %q, %c100 : i32
        db.yield %cmp : i1
    } : !table -> !table

    return %r1 : !table
}

!t_left = !db.table<"i.quant": i32, "i.price": f64>
!t_right = !db.table<"b.quant": i32, "b.sales": f64>
!t_result = !db.table<"i_b.quant": i32, "i.price": f64, "b.sales": f64>

// -----
// CHECK-LABEL: func @test_join_op
// CHECK-SAME:    !db.table<["i_b.quant": i32, "i.price": f64, "b.sales": f64]>
// CHECK:         %[[JOIN:.*]] = db.join left, {{.*}}, {{.*}} : ({{.*}}, {{.*}}) ->  {{.*}}
func.func @test_join_op(%arg0: !t_left, %arg1: !t_right) -> (!t_result) {
    %r0 = db.join left, %arg0, %arg1 : (!t_left, !t_right) -> !t_result
    return %r0 : !t_result
}

!agg_table = !db.table<"sum_quant": i64, "max_quant": i32, "avg_price": f64>

// -----
// CHECK-LABEL: func @test_aggregation_op
// CHECK:    db.aggregate {{.*}} [#db.aggr<sum as "sum_quant" on "i.quant" : i32 : i64>, #db.aggr<max as "max_quant" on "i.quant" : i32 : i32>, #db.aggr<avg as "avg_price" on "i.price" : f64 : f64>]
func.func @test_aggregation_op(%arg0: !table) -> (!agg_table) {
    %r0 = db.aggregate %arg0 [ 
        #db.aggr<sum as "sum_quant" on "i.quant" : i32 : i64>,
        #db.aggr<max as "max_quant" on "i.quant" : i32 : i32>,
        #db.aggr<avg as "avg_price" on "i.price" : f64 : f64>
    ] : !table -> !agg_table
    return %r0 : !agg_table
}

// -----
// CHECK-LABEL: func @test_query
func.func @test_query() -> (!result) {
    %items = db.scan @items as "i" ["quant", "price", "discount"] : !table

    %filter = db.filter %items ["i.quant", "i.price"] {
    ^bb0(%q: i32, %p: i32):
        %c100 = arith.constant 100 : i32
        %cmp = arith.cmpi sgt, %q, %c100 : i32
        db.yield %cmp : i1
    } : !table -> !table

    %out = db.project %filter ["i.quant"] : !table -> !result
    return %out : !result
}
