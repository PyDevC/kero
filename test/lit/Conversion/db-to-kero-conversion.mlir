// RUN: kero-opt --db-to-kero-convert %s | FileCheck %s

!table = !db.table<"i.quant": i32, "i.price": f64, "i.discount": f64>

// -----
// CHECK-LABEL: func @test_db_to_tensor
// CHECK-SAME:    {{.*}}: tensor<?xi32>, {{.*}}: tensor<?xf64>, {{.*}}: tensor<?xf64>
func.func @test_db_to_tensor(%arg0: !table) {
    return
}

// -----
// CHECK-LABEL: func @test_scan_to_load
// CHECK-SAME: %[[CTX:.*]]: !kero.context
// CHECK: kero.load %[[CTX]][0] : !kero.context -> tensor<?xi32>
// CHECK: kero.load %[[CTX]][1] : !kero.context -> tensor<?xf64>
// CHECK: kero.load %[[CTX]][2] : !kero.context -> tensor<?xf64>
// CHECK:     return {{.*}}, {{.*}}, {{.*}} : tensor<?xi32>, tensor<?xf64>, tensor<?xf64>
func.func @test_scan_to_load() -> (!table) {
    %items = db.scan @items as "i" ["quant", "price", "discount"] : !table
    return %items : !table
}
