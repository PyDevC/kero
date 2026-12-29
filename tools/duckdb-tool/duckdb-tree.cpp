#include "duckdb.hpp"
#include "duckdb/catalog/catalog_entry/list.hpp"
#include "duckdb/planner/expression/list.hpp"
#include "duckdb/planner/operator/list.hpp"

#include <cassert>

// SELECT age, salary FROM employees.parquet WHERE age > 1000 AND rating < 100
//
// Columns used: [age: I32 rating: F64 salary: F64 ]
// Op: PROJECTION
// ├── Expr:COLUMN #age
// ├── Expr:COLUMN #salary
// └── Op: FILTER
//     ├── Expr:GREATERTHAN
//     │   ├── Expr:COLUMN #age
//     │   └── Expr:CAST
//     │       └── Expr:CONST 1000
//     ├── Expr:LESSTHAN
//     │   ├── Expr:COLUMN #rating
//     │   └── Expr:CAST
//     │       └── Expr:CONST 100
//     └── Op: SCAN #parquet_scan

enum class DTypes { BOOL, I32, I64, I128, F32, F64 };
struct Column {
  std::string name;
  DTypes type;
  bool operator<(const Column &other) const { return name < other.name; }
};

struct Node {
  std::string name;
  std::vector<Node> children;
};

static DTypes toDType(const duckdb::LogicalType &type) {
  using Id = duckdb::LogicalTypeId;
  switch (type.id()) {
  case Id::BOOLEAN:
    return DTypes::BOOL;
  case Id::INTEGER:
    return DTypes::I32;
  case Id::BIGINT:
    return DTypes::I64;
  case Id::HUGEINT:
    return DTypes::I128;
  case Id::FLOAT:
    return DTypes::F32;
  case Id::DOUBLE:
    return DTypes::F64;
  default:
    return DTypes::I32;
  };
}

static std::string DTypeToString(const DTypes &type) {
  switch (type) {
  case DTypes::BOOL:
    return "BOOL";
  case DTypes::I32:
    return "I32";
  case DTypes::I64:
    return "I64";
  case DTypes::I128:
    return "I128";
  case DTypes::F32:
    return "F32";
  case DTypes::F64:
    return "F64";
  };
}

struct TreeWalker {
private:
  static std::string ValueToString(const duckdb::Value &value) {
    using Id = duckdb::LogicalTypeId;
    if (value.IsNull()) {
      return "NULL";
    }
    switch (value.type().id()) {
    case Id::BOOLEAN:
      return value.GetValue<bool>() ? "true" : "false";
    case Id::INTEGER:
    case Id::BIGINT:
      return std::to_string(value.GetValue<int64_t>());
    case Id::FLOAT:
    case Id::DOUBLE:
      return std::to_string(value.GetValue<double>());
    default:
      return "unknown const type: " +
             duckdb::LogicalTypeIdToString(value.type().id());
    };
  }

  Node walkExpression(const duckdb::Expression &expr) {
    using ExprCls = duckdb::ExpressionClass;
    Node node;
    node.name = "Expr:";
    auto add = [&](const duckdb::Expression &child) {
      node.children.push_back(walkExpression(child));
    };

    switch (expr.GetExpressionClass()) {
    case ExprCls::BOUND_AGGREGATE: {
      auto &aggr = expr.Cast<duckdb::BoundAggregateExpression>();
    } break;
    case ExprCls::BOUND_CAST: {
      auto &cast = expr.Cast<duckdb::BoundCastExpression>();
      node.name += "CAST";
      add(*cast.child);
    } break;
    case ExprCls::BOUND_REF: {
      auto &ref = expr.Cast<duckdb::BoundReferenceExpression>();
      node.name += "COLUMN #" + ref.ToString();
      columns.insert({expr.GetName(), toDType(expr.return_type)});
    } break;
    case ExprCls::BOUND_COMPARISON: {
      auto &cmp = expr.Cast<duckdb::BoundComparisonExpression>();
      node.name += duckdb::ExpressionTypeToString(expr.GetExpressionType());
      add(*cmp.left);
      add(*cmp.right);
    } break;
    case ExprCls::BOUND_CONJUNCTION: {
      auto &conj = expr.Cast<duckdb::BoundConjunctionExpression>();
      node.name +=
          expr.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND
              ? "AND"
              : "OR";
      for (auto &child : conj.children) {
        add(*child);
      }
    } break;

    case ExprCls::BOUND_CONSTANT: {
      auto &constant = expr.Cast<duckdb::BoundConstantExpression>();
      node.name += "CONST " + ValueToString(constant.value);
      // Convert the types of values first and then you get value
    } break;
    case ExprCls::BOUND_OPERATOR: {
      auto &op = expr.Cast<duckdb::BoundOperatorExpression>();
      node.name += duckdb::ExpressionTypeToString(expr.GetExpressionType());
      for (auto &child : op.children) {
        add(*child);
      }
    } break;
    default: {
      node.name += "Unknown(" +
                   duckdb::ExpressionTypeToString(expr.GetExpressionType()) +
                   ")";
      duckdb::ExpressionIterator::EnumerateChildren(
          expr, [&](const duckdb::Expression &child) { add(child); });
    } break;
    };
    return node;
  }
  void walkChildren(const duckdb::LogicalOperator &op,
                    std::vector<Node> &children) {
    for (auto &child : op.children) {
      children.push_back(walk(*child));
    }
  }

  Node scanWalk(duckdb::LogicalGet &get) {
    Node node;
    auto table = get.GetTable();
    node.name =
        "Op: SCAN #" + (table ? std::string(table->name) : get.function.name);
    assert(get.children.empty()); // No nested operations
    return node;
  }

  Node projectionWalk(duckdb::LogicalProjection &proj) {
    Node node;
    node.name = "Op: PROJECTION";
    for (auto &expr : proj.expressions) {
      node.children.push_back(walkExpression(*expr));
    }

    walkChildren(proj, node.children);
    return node;
  }

  Node filterWalk(duckdb::LogicalFilter &filter) {
    Node node;
    node.name = "Op: FILTER";
    for (auto &expr : filter.expressions) {
      node.children.push_back(walkExpression(*expr));
    }

    walkChildren(filter, node.children);
    return node;
  }

public:
  Node walk(duckdb::LogicalOperator &op) {
    using OP = duckdb::LogicalOperatorType;
    switch (op.type) {
    case OP::LOGICAL_PROJECTION: {
      auto &projection = op.Cast<duckdb::LogicalProjection>();
      return projectionWalk(projection);
    } break;
    case OP::LOGICAL_FILTER: {
      auto &filter = op.Cast<duckdb::LogicalFilter>();
      return filterWalk(filter);
    } break;
    // case OP::LOGICAL_LIMIT: {
    //   auto &limit = op.Cast<duckdb::LogicalLimit>();
    // } break;
    // case OP::LOGICAL_ORDER_BY: {
    //   auto &order_by = op.Cast<duckdb::LogicalOrder>();
    // } break;
    case OP::LOGICAL_GET: {
      auto &get = op.Cast<duckdb::LogicalGet>();
      return scanWalk(get);
    } break;
    // case OP::LOGICAL_JOIN: {
    //   auto &join = op.Cast<duckdb::LogicalJoin>();
    // } break;
    default: {
      Node node;
      node.name =
          "Op: Unknown(" + duckdb::LogicalOperatorToString(op.type) + ")";
      walkChildren(op, node.children);
      return node;
    } break;
    };
  }

  std::set<Column> getColumns() const { return columns; }

private:
  std::set<Column> columns;
};

// -----
// AST Reader
// -----
struct PlanReader {

  static void walkNodes(const Node &node, const std::string &prefix = "",
                        bool isLast = true, bool isRoot = true) {
    std::cout << prefix
              << (isRoot   ? ""
                  : isLast ? "└── "
                           : "├── ")
              << node.name << "\n";
    auto childPrefix = prefix + (isRoot ? "" : isLast ? "    " : "│   ");
    for (size_t i = 0; i < node.children.size(); i++) {
      walkNodes(node.children[i], childPrefix, i + 1 == node.children.size(),
                false);
    }
  }

public:
  PlanReader(const char *pq_path) : db(nullptr), con(db) {
    parquetFile = con.ReadParquet(pq_path, false);
    // Disable Optimization because optimizer does not create complex trees
    // for large queries if data quality is insufficent
    con.Query("PRAGMA disable_optimizer");
  }

  void createPlan(const char *query) {
    auto plan = con.ExtractPlan(query);
    TreeWalker walker;
    root = walker.walk(*plan);
    auto out = walker.getColumns();
    std::cout << "Columns used: [";
    for (auto &o : out) {
      std::cout << o.name << ": " << DTypeToString(o.type) << " ";
    }
    std::cout << "]" << std::endl;
  }

  void printPlan() { walkNodes(root); }

private:
  duckdb::DuckDB db;
  duckdb::Connection con;
  duckdb::shared_ptr<duckdb::Relation> parquetFile;
  std::set<Column> catalog;
  Node root;
};

struct CLIConfig {
  const char *out_path;
  const char *pq_path;
  const char *query;
};

CLIConfig readFlags(int argc, char *argv[]) {
  CLIConfig config;
  int i = 1;
  while (i < argc) {
    switch (argv[i][1]) {
    case 'p':
      config.pq_path = argv[++i];
      break;
    case 's':
      config.query = argv[++i];
      break;
    default:
      return {};
    };
    ++i;
  }

  return config;
}

int main(int argc, char *argv[]) {
  if (argc < 2) {
    return 1;
  }

  auto config = readFlags(argc, argv);
  PlanReader reader(config.pq_path);
  reader.createPlan(config.query);
  reader.printPlan();
  return 0;
}
