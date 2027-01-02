#include "duckdb.hpp"
#include "duckdb/catalog/catalog_entry/list.hpp"
#include "duckdb/planner/expression/list.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/list.hpp"

#include <cassert>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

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

enum class DType { BOOL, I32, I64, I128, F32, F64 };
struct TableRef {
  std::string name;
  DType type;
  bool operator<(const TableRef &other) const { return name < other.name; }
};

struct Node {
  std::string name;
  std::vector<Node> children;
};

static DType LogicalTypeToDType(const duckdb::LogicalType &type) {
  using Id = duckdb::LogicalTypeId;
  switch (type.id()) {
  case Id::BOOLEAN:
    return DType::BOOL;
  case Id::INTEGER:
    return DType::I32;
  case Id::BIGINT:
    return DType::I64;
  case Id::HUGEINT:
    return DType::I128;
  case Id::FLOAT:
    return DType::F32;
  case Id::DOUBLE:
  case Id::DECIMAL:
    return DType::F64;
  default:
    return DType::I32;
  }
}

static std::string DTypeToString(const DType &type) {
  switch (type) {
  case DType::BOOL:
    return "BOOL";
  case DType::I32:
    return "I32";
  case DType::I64:
    return "I64";
  case DType::I128:
    return "I128";
  case DType::F32:
    return "F32";
  case DType::F64:
    return "F64";
  }
  return "UNKNOWN";
}

struct TreeWalker {
private:
  Node walkExpression(const duckdb::Expression &expr) {
    using Expr = duckdb::ExpressionClass;
    Node node;
    node.name = "Expr:";
    auto add = [&](const duckdb::Expression &child) {
      node.children.push_back(walkExpression(child));
    };

    switch (expr.GetExpressionClass()) {
    case Expr::BOUND_AGGREGATE: {
      auto &aggr = expr.Cast<duckdb::BoundAggregateExpression>();
      node.name += "AGGREGATE " + aggr.function.name;
      if (aggr.IsDistinct()) {
        node.name += " DISTINCT";
      }
      for (auto &child : aggr.children) {
        add(*child);
      }
      if (aggr.filter) {
        add(*aggr.filter);
      }
    } break;
    case Expr::BOUND_CAST: {
      auto &cast = expr.Cast<duckdb::BoundCastExpression>();
      node.name += "CAST";
      add(*cast.child);
    } break;
    case Expr::BOUND_REF: {
      node.name += "COLUMN #" + expr.ToString();
      columns.insert({expr.GetName(), LogicalTypeToDType(expr.return_type)});
    } break;
    case Expr::BOUND_COMPARISON: {
      auto &cmp = expr.Cast<duckdb::BoundComparisonExpression>();
      node.name += duckdb::ExpressionTypeToString(expr.GetExpressionType());
      add(*cmp.left);
      add(*cmp.right);
    } break;
    case Expr::BOUND_FUNCTION: {
      auto &func = expr.Cast<duckdb::BoundFunctionExpression>();
      node.name += "FUNCTION " + func.function.name;
      for (auto &child : func.children) {
        add(*child);
      }
    } break;
    case Expr::BOUND_CONJUNCTION: {
      auto &conj = expr.Cast<duckdb::BoundConjunctionExpression>();
      node.name +=
          expr.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND
              ? "AND"
              : "OR";
      for (auto &child : conj.children) {
        add(*child);
      }
    } break;
    case Expr::BOUND_CONSTANT: {
      auto &constant = expr.Cast<duckdb::BoundConstantExpression>();
      node.name += "CONST " + constant.value.ToString();
    } break;
    case Expr::BOUND_OPERATOR: {
      auto &op = expr.Cast<duckdb::BoundOperatorExpression>();
      node.name += duckdb::ExpressionTypeToString(expr.GetExpressionType());
      for (auto &child : op.children) {
        add(*child);
      }
    } break;
    default: {
      // CASE, BETWEEN, WINDOW, SUBQUERY and so on
      node.name += duckdb::ExpressionTypeToString(expr.GetExpressionType()) +
                   " " + expr.ToString();
      duckdb::ExpressionIterator::EnumerateChildren(
          expr, [&](const duckdb::Expression &child) { add(child); });
    } break;
    }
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
    walkChildren(get, node.children);
    return node;
  }

  Node cteWalk(duckdb::LogicalCTE &cte) {
    Node node;
    node.name = "Op: CTE #" + cte.ctename;
    // remember the name so that CTE_REF can look it up
    cteNames[cte.table_index] = cte.ctename;
    walkChildren(cte, node.children);
    return node;
  }

  Node cteRefWalk(duckdb::LogicalCTERef &cte) {
    Node node;
    node.name = "Op: CTE_REF #" + cteNames[cte.cte_index];
    walkChildren(cte, node.children);
    return node;
  }

  Node orderByWalk(duckdb::LogicalOrder &order_by) {
    Node node;
    node.name = "Op: ORDER_BY";
    for (auto &order : order_by.orders) {
      Node key = walkExpression(*order.expression);
      key.name +=
          order.type == duckdb::OrderType::DESCENDING ? " DESC" : " ASC";
      node.children.push_back(key);
    }
    walkChildren(order_by, node.children);
    return node;
  }

  Node joinWalk(duckdb::LogicalJoin &join) {
    Node node;
    node.name = "Op: JOIN " + duckdb::JoinTypeToString(join.join_type);

    if (join.type == duckdb::LogicalOperatorType::LOGICAL_ANY_JOIN) {
      // arbitrary condition, e.g. ON a.x = b.x OR a.y = b.y
      auto &any = join.Cast<duckdb::LogicalAnyJoin>();
      node.children.push_back(walkExpression(*any.condition));
    } else {
      auto &comp = join.Cast<duckdb::LogicalComparisonJoin>();
      for (auto &cond : comp.conditions) {
        Node c;
        c.name = "Expr:" + duckdb::ExpressionTypeToString(cond.comparison);
        c.children.push_back(walkExpression(*cond.left));
        c.children.push_back(walkExpression(*cond.right));
        node.children.push_back(c);
      }
      if (comp.predicate) {
        node.children.push_back(walkExpression(*comp.predicate));
      }
    }

    walkChildren(join, node.children);
    return node;
  }

  // Any operator whose expressions live in op.expressions
  Node genericWalk(duckdb::LogicalOperator &op, const std::string &name) {
    Node node;
    node.name = "Op: " + name;
    for (auto &expr : op.expressions) {
      node.children.push_back(walkExpression(*expr));
    }
    walkChildren(op, node.children);
    return node;
  }

  Node distinctWalk(duckdb::LogicalDistinct &distinct) {
    Node node;
    node.name = "Op: DISTINCT";
    for (auto &expr : distinct.distinct_targets) {
      node.children.push_back(walkExpression(*expr));
    }
    walkChildren(distinct, node.children);
    return node;
  }

  Node limitWalk(duckdb::LogicalLimit &limit) {
    Node node;
    node.name = "Op: LIMIT";
    if (limit.limit_val.Type() == duckdb::LimitNodeType::CONSTANT_VALUE) {
      node.name += " " + std::to_string(limit.limit_val.GetConstantValue());
    }
    if (limit.offset_val.Type() == duckdb::LimitNodeType::CONSTANT_VALUE) {
      node.name +=
          " OFFSET " + std::to_string(limit.offset_val.GetConstantValue());
    }
    walkChildren(limit, node.children);
    return node;
  }

  Node aggrWalk(duckdb::LogicalAggregate &aggr) {
    Node node;
    node.name = "Op: AGGREGATE";
    for (auto &group : aggr.groups) {
      Node key = walkExpression(*group);
      key.name += " (GROUP KEY)";
      node.children.push_back(key);
    }
    for (auto &expr : aggr.expressions) {
      node.children.push_back(walkExpression(*expr));
    }
    walkChildren(aggr, node.children);
    return node;
  }

public:
  Node walk(duckdb::LogicalOperator &op) {
    using OP = duckdb::LogicalOperatorType;
    switch (op.type) {
    case OP::LOGICAL_PROJECTION:
      return genericWalk(op, "PROJECTION");
    case OP::LOGICAL_FILTER:
      return genericWalk(op, "FILTER");
    case OP::LOGICAL_LIMIT:
      return limitWalk(op.Cast<duckdb::LogicalLimit>());
    case OP::LOGICAL_AGGREGATE_AND_GROUP_BY:
      return aggrWalk(op.Cast<duckdb::LogicalAggregate>());
    case OP::LOGICAL_DISTINCT:
      return distinctWalk(op.Cast<duckdb::LogicalDistinct>());
    case OP::LOGICAL_ORDER_BY:
      return orderByWalk(op.Cast<duckdb::LogicalOrder>());
    case OP::LOGICAL_GET:
      return scanWalk(op.Cast<duckdb::LogicalGet>());
    case OP::LOGICAL_MATERIALIZED_CTE:
    case OP::LOGICAL_RECURSIVE_CTE:
      return cteWalk(op.Cast<duckdb::LogicalCTE>());
    case OP::LOGICAL_CTE_REF:
      return cteRefWalk(op.Cast<duckdb::LogicalCTERef>());
    case OP::LOGICAL_COMPARISON_JOIN:
    case OP::LOGICAL_ASOF_JOIN:
    case OP::LOGICAL_DELIM_JOIN:
    case OP::LOGICAL_ANY_JOIN:
      return joinWalk(op.Cast<duckdb::LogicalJoin>());
    default:
      // CROSS_PRODUCT, WINDOW, UNION, EXCEPT, INTERSECT and so on
      return genericWalk(op, duckdb::LogicalOperatorToString(op.type));
    }
  }

  std::set<TableRef> getColumns() const { return columns; }

private:
  std::set<TableRef> columns;
  std::map<duckdb::idx_t, std::string> cteNames;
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
    // Fails early if the file cannot be read
    con.ReadParquet(pq_path, false);
  }

  void createPlan(const char *query) {
    auto plan = con.ExtractPlan(query);
    TreeWalker walker;
    root = walker.walk(*plan);
    std::cout << "Columns used: [";
    for (auto &o : walker.getColumns()) {
      std::cout << o.name << ": " << DTypeToString(o.type) << " ";
    }
    std::cout << "]" << std::endl;
  }

  void printPlan() { walkNodes(root); }

private:
  duckdb::DuckDB db;
  duckdb::Connection con;
  Node root;
};

struct CLIConfig {
  const char *pq_path = nullptr;
  const char *query = nullptr;
};

static CLIConfig readFlags(int argc, char *argv[]) {
  CLIConfig config;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string flag = argv[i];
    if (flag == "-p") {
      config.pq_path = argv[i + 1];
    } else if (flag == "-s") {
      config.query = argv[i + 1];
    } else {
      return {};
    }
  }
  return config;
}

int main(int argc, char *argv[]) {
  auto config = readFlags(argc, argv);
  if (!config.pq_path || !config.query) {
    std::cerr << "usage: " << argv[0] << " -p <file.parquet> -s <query>\n";
    return 1;
  }

  try {
    PlanReader reader(config.pq_path);
    reader.createPlan(config.query);
    reader.printPlan();
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
