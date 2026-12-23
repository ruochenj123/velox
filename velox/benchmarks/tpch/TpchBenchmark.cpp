/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "velox/vector/MaterializableVector.h"
#include "velox/benchmarks/tpch/TpchBenchmark.h"
#include <unordered_set>
#include <map>
#include <functional>
#include <iostream>
#include "velox/exec/OperatorType.h"
#include "velox/exec/PlanNodeStats.h"
#include "velox/functions/Macros.h"
#include "velox/functions/Registerer.h"
#include <fstream>

using namespace facebook::velox;
using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::dwio::common;

DECLARE_int32(num_drivers);
DEFINE_bool(
    resident_tables,
    false,
    "Serve every TableScan from process-resident, pre-decoded RowVector "
    "batches (loaded once per process by running the real scan; filters "
    "stay as CPU FilterNodes). Removes Parquet decode from the timed "
    "region for every arm. See ResidentTables.h.");
DEFINE_string(
    data_path,
    "",
    "Root path of TPC-H data. Data layout must follow Hive-style partitioning. "
    "Example layout for '-data_path=/data/tpch10'\n"
    "       /data/tpch10/customer\n"
    "       /data/tpch10/lineitem\n"
    "       /data/tpch10/nation\n"
    "       /data/tpch10/orders\n"
    "       /data/tpch10/part\n"
    "       /data/tpch10/partsupp\n"
    "       /data/tpch10/region\n"
    "       /data/tpch10/supplier\n"
    "If the above are directories, they contain the data files for "
    "each table. If they are files, they contain a file system path for each "
    "data file, one per line. This allows running against cloud storage or "
    "HDFS");
namespace {
static bool notEmpty(const char* /*flagName*/, const std::string& value) {
  return !value.empty();
}
} // namespace

DEFINE_validator(data_path, &notEmpty);

DEFINE_int32(
    run_query_verbose,
    -1,
    "Run a given query and print execution statistics");
DEFINE_int32(
    io_meter_column_pct,
    0,
    "Percentage of lineitem columns to "
    "include in IO meter query. The columns are sorted by name and the n% first "
    "are scanned");
DEFINE_int32(
    s_selectivity_pct,
    100,
    "Selectivity percentage for S table in Q31 (10, 30, 60, 90, or 100)");

DEFINE_int32(
    synth_payload_cols,
    12,
    "Synthetic benches (Q31 join / Q40 sort): number of payload/projection "
    "columns to carry (1..12; VARCHARs are the last two).");
DEFINE_int32(
    synth_sort_keys,
    4,
    "Q40 sort bench: number of sort keys (1..4, low-cardinality first).");

DEFINE_bool(
    synth_join_build_filter,
    false,
    "Q31 (flipped): apply the --s_selectivity_pct predicate to the BUILD side "
    "(S) instead of the probe, so the probe carries all 100M R rows and only "
    "sel%% of them find a match = true JOIN selectivity.");
DEFINE_bool(
    synth_join_flip,
    false,
    "Q31: FLIP the sides -- probe R (keys + payloads, thinned by "
    "--s_selectivity_pct), build S (keys only). Same output cardinality "
    "(S holds every R row_id twice), payload now on the PROBE side.");
DEFINE_bool(
    synth_sort_gather,
    false,
    "Q40/Q31 sort benches: insert a gather LocalPartition before the ORDER BY "
    "so the scan/pack pipeline keeps all drivers (a final ORDER BY otherwise "
    "collapses the whole pipeline to one driver).");
DEFINE_bool(
    synth_join_sort,
    false,
    "Q31 join bench: append the 4-key sort after the join.");

DEFINE_int32(
    synth_build_payload_cols,
    0,
    "GPU synthetic join (q51): number of payload columns projected from the "
    "BUILD side R (the last N of the payload order, renamed b_*).");
DEFINE_int32(
    synth_probe_payload_cols,
    0,
    "CPU synthetic join (q31): number of payload columns projected from the "
    "PROBE side S (the last N of the payload order, renamed p_*; S must "
    "carry them, e.g. point --data_path at a dir whose S is the GPU P table).");
DEFINE_int32(
    synth_build_sel,
    100,
    "Q44 build-side selectivity in percent (MSR-style hit-rate knob): <100 "
    "adds a CPU-side FilterNode on orders (o_orderdate < cut) keeping this "
    "fraction of build rows; the join being PK-FK, the same fraction of "
    "lineitem rows find a match. 100 = no filter.");
DEFINE_int32(
    synth_probe_sel,
    100,
    "Q44 probe-side selectivity in percent (MSR Fig. 9a knob): <100 adds a "
    "CPU-side FilterNode on lineitem (l_shipdate < cut) keeping this fraction "
    "of probe rows; the build (orders) stays unfiltered, so |B| is fixed while "
    "|S| shrinks. Supported values: 10, 30, 60, 100.");
DEFINE_bool(
    synth_payload_strings_first,
    false,
    "Q44 width sweep: reverse the per-side payload order so the string "
    "columns come FIRST (longest first) and the fixed-width columns follow. "
    "Default (false) keeps the original order: fixed-width first, then "
    "strings longest-first.");
// 2026-09-19: Q44 join + ungrouped aggregate that references EVERY projected
// column (count(*) + count(col)): the join output is consumed on the device
// and only one row returns, so the end-to-end time has no result-return
// term. Mirrors the Sirius "<cell>agg" variant.
DEFINE_bool(
    synth_join_agg,
    false,
    "Q44: consume the join output with count(*)+count(col) over every "
    "projected column (no result return).");
// 2026-09-19: MSR-style join+aggregate (Li et al. PVLDB'25 microbenchmark):
// SUM(o_totalprice - l_extendedprice * (1 - l_discount)); the join carries
// only the three numeric columns the aggregate consumes (no strings, nothing
// to defer) -- a narrow engine-speed cell, not a deferral test.
DEFINE_bool(
    synth_join_agg_sum,
    false,
    "Q44: MSR-style SUM(o_totalprice - l_extendedprice*(1-l_discount)) over "
    "the join; projects only those three columns.");
// 2026-10-12 (Sec 5.3 join -> HashAgg): TPC-H Q1's aggregation over the join. The
// join carries the six lineitem columns Q1 groups and aggregates on (l_returnflag,
// l_linestatus, l_quantity, l_extendedprice, l_discount, l_tax); orders contributes only
// the join key; the HashAgg on the GPU consumes the join output (GPU materialization
// point for deferred payload).
// 2026-10-12 (Sec 5.3): the o_orderdate build filter is CORRELATED with the l_shipdate
// probe filter (early shipments belong to early orders), so combining them does not give
// the requested join selectivity. With this flag the build filter is o_orderkey % 100 < sel
// instead: exactly sel% of the orders and, independent of l_shipdate, sel% of the
// (filtered) lineitem rows find a match.
DEFINE_bool(
    synth_build_sel_orderkey,
    false,
    "Q44/Q46: build-side selectivity via o_orderkey % 100 < --synth_build_sel "
    "(independent of the l_shipdate probe filter) instead of the o_orderdate cut.");
DEFINE_bool(
    synth_join_agg_q1,
    false,
    "Q44: TPC-H Q1's aggregation (group by l_returnflag, l_linestatus; sum/avg over "
    "l_quantity, l_extendedprice, l_discount, l_tax) over the lineitem-orders join.");
DEFINE_string(
    synth_join_type,
    "inner",
    "Q44: join type of the lineitem-orders join: inner, semi (left semi), "
    "anti, rsemi (right semi) or right (right outer). The output follows the "
    "type: lineitem columns for semi/anti, orders columns for rsemi, both "
    "sides otherwise.");
DEFINE_int32(
    synth_join_keys,
    4,
    "Q31 join bench: number of join keys (1..4; row_id first, so match "
    "cardinality is identical for any count).");
DEFINE_int32(
    synth_wide_payload_cols,
    64,
    "Number of BIGINT payload columns for the wide sort benchmark (Q41), "
    "0-256. Mirrors the 64/128/256 widths used in Velox's row-based-sort "
    "evaluation; requires the 'wide' table from gen_widesort.sh");
DEFINE_int32(
    synth_wide_sort_keys,
    2,
    "Number of sort key columns for the wide sort benchmark (Q41), 1-16");



DEFINE_bool(
    result_checksum,
    false,
    "Print an order-sensitive checksum over all columns of all output rows "
    "(correctness gate; --include_results only compares the first 5 columns)");


std::shared_ptr<TpchQueryBuilder> TpchBenchmark::makeQueryBuilder() const {
  return std::make_shared<TpchQueryBuilder>(toFileFormat(FLAGS_data_format));
}

void TpchBenchmark::initQueryBuilder() {
  queryBuilder_ = makeQueryBuilder();
  queryBuilder_->setResidentTables(FLAGS_resident_tables, FLAGS_num_drivers);
  queryBuilder_->initialize(FLAGS_data_path);
}


// 2026-09-22 semi-join reduction (MSR-style sideways information passing, done
// statically): a bitmap over o_orderkey of the orders that survive the
// build-side filter; the q44 plan adds the CPU filter bitmap_contains(l_orderkey)
// on lineitem so rows that cannot join never reach the boundary. Built by
// exp/.../semijoin/make_bitmaps.py (uint64 words, bit k = key k survives).
DEFINE_string(
    synth_semijoin_bitmap,
    "",
    "Path of the surviving-build-key bitmap; empty = no semi-join reduction");

namespace {
std::vector<uint64_t> gSemijoinBitmap;
int64_t gSemijoinBits = 0;

template <typename T>
struct BitmapContainsFunction {
  VELOX_DEFINE_FUNCTION_TYPES(T);
  FOLLY_ALWAYS_INLINE void call(bool& out, const int64_t& key) {
    out = key >= 0 && key < gSemijoinBits &&
        ((gSemijoinBitmap[key >> 6] >> (key & 63)) & 1ULL) != 0;
  }
};

void loadSemijoinBitmap(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  VELOX_CHECK(in.good(), "cannot open semi-join bitmap {}", path);
  const auto bytes = static_cast<size_t>(in.tellg());
  gSemijoinBitmap.assign(bytes / sizeof(uint64_t), 0);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(gSemijoinBitmap.data()), bytes);
  gSemijoinBits = static_cast<int64_t>(gSemijoinBitmap.size()) * 64;
  size_t ones = 0;
  for (auto w : gSemijoinBitmap) {
    ones += __builtin_popcountll(w);
  }
  std::cerr << "[semijoin] bitmap " << path << ": " << bytes / 1e6 << " MB, "
            << ones << " surviving keys" << std::endl;
  ::facebook::velox::registerFunction<
      BitmapContainsFunction,
      bool,
      int64_t>({"bitmap_contains"});
}
} // namespace

void TpchBenchmark::initialize() {
  QueryBenchmarkBase::initialize();
  if (!FLAGS_synth_semijoin_bitmap.empty()) {
    loadSemijoinBitmap(FLAGS_synth_semijoin_bitmap);
  }
  initQueryBuilder();
}

void TpchBenchmark::shutdown() {
  QueryBenchmarkBase::shutdown();
  queryBuilder_.reset();
}

void TpchBenchmark::runMain(
    std::ostream& out,
    facebook::velox::RunStats& runStats) {
  if (FLAGS_run_query_verbose == -1 && FLAGS_io_meter_column_pct == 0) {
    folly::runBenchmarks();
  } else {
    auto queryPlan = FLAGS_io_meter_column_pct > 0
        ? queryBuilder_->getIoMeterPlan(FLAGS_io_meter_column_pct)
        : getQueryPlan(FLAGS_run_query_verbose);
    auto [cursor, actualResults] = runWithResults(queryPlan, queryConfigs_);
    if (FLAGS_include_results) {
      // Native-layout results (MaterializableVector) are extracted into
      // Velox columns only here, where their values are actually needed.
      for (auto& v : actualResults) {
        if (auto* m = dynamic_cast<const MaterializableVector*>(v.get())) {
          v = m->materialize();
        } else {
          // The cursor no longer copies results (copyResult=false), so
          // encoded outputs (e.g. dictionary-wrapped probe columns of the
          // CPU hash join) must be flattened here to print as values.
          VectorPtr flat = v;
          BaseVector::flattenVector(flat);
          v = std::dynamic_pointer_cast<RowVector>(flat);
        }
      }
    }
    if (!cursor) {
      LOG(ERROR) << "Query terminated with error. Exiting";
      exit(1);
    }
    auto task = cursor->task();
    if (FLAGS_include_results) {
      printResults(actualResults, out);
      out << std::endl;
    }
    if (FLAGS_result_checksum) {
      // Order-sensitive checksum over EVERY column of EVERY output row.
      // printResults() cannot serve as a correctness gate here because
      // RowVector::toString() truncates to the first 5 children, so wide
      // results would be compared on a handful of columns only.
      // Two digests are printed. The ordered one chains every row into a
      // single FNV-1a stream and is the strict gate for order-defined
      // results (sort). Join output order is not defined across drivers, so
      // for those the unordered digest -- a commutative combination of
      // per-row hashes -- is the gate: it is invariant to row order but
      // still sensitive to any changed, dropped, or duplicated row.
      uint64_t ordered = 1469598103934665603ULL; // FNV offset basis
      uint64_t unorderedSum = 0;
      uint64_t unorderedXor = 0;
      int64_t nrows = 0;
      for (const auto& vector : actualResults) {
        auto* rowVector = vector->as<RowVector>();
        const auto ncols = rowVector->childrenSize();
        for (vector_size_t i = 0; i < vector->size(); ++i) {
          uint64_t row = 1469598103934665603ULL;
          for (size_t c = 0; c < ncols; ++c) {
            const auto& child = rowVector->childAt(c);
            const uint64_t h =
                child->isNullAt(i) ? 0xDEADBEEFULL : child->hashValueAt(i);
            row = (row ^ h) * 1099511628211ULL; // FNV-1a mix
          }
          ordered = (ordered ^ row) * 1099511628211ULL;
          unorderedSum += row;
          unorderedXor ^= row;
          ++nrows;
        }
      }
      out << "Result checksum: " << std::hex << ordered
          << " unordered: " << unorderedSum << "/" << unorderedXor << std::dec
          << " rows: " << nrows << std::endl;
    }
    const auto stats = task->taskStats();
    int64_t rawInputBytes = 0;
    for (auto& pipeline : stats.pipelineStats) {
      auto& first = pipeline.operatorStats[0];
      if (first.operatorType == OperatorType::kTableScan) {
        rawInputBytes += first.rawInputBytes;
      }
    }
    runStats.rawInputBytes = rawInputBytes;
    out << fmt::format(
               "Execution time: {}",
               facebook::velox::succinctMillis(
                   stats.executionEndTimeMs - stats.executionStartTimeMs))
        << std::endl;
    out << fmt::format(
               "Splits total: {}, finished: {}",
               stats.numTotalSplits,
               stats.numFinishedSplits)
        << std::endl;
    out << printPlanWithStats(
               *queryPlan.plan, stats, FLAGS_include_custom_stats)
        << std::endl;
    // Operators registered under synthetic plan-node ids (e.g. the cudf
    // "<id>-from-velox" / "<id>-to-velox" conversion operators) are not in
    // the plan tree and printPlanWithStats drops them. Print them here,
    // aggregated per (planNodeId, operatorType) across drivers.
    {
      std::unordered_set<std::string> planIds;
      std::function<void(const core::PlanNode&)> collect =
          [&](const core::PlanNode& n) {
            planIds.insert(n.id());
            for (const auto& src : n.sources()) {
              collect(*src);
            }
          };
      collect(*queryPlan.plan);
      std::map<std::string, exec::OperatorStats> extra;
      for (const auto& pipeline : stats.pipelineStats) {
        for (const auto& op : pipeline.operatorStats) {
          if (planIds.count(op.planNodeId)) {
            continue;
          }
          const auto key = op.planNodeId + " " + op.operatorType;
          auto it = extra.find(key);
          if (it == extra.end()) {
            extra.emplace(key, op);
          } else {
            it->second.add(op);
          }
        }
      }
      for (const auto& [key, op] : extra) {
        out << "-- [extra] " << key << ": Input: " << op.inputPositions
            << " rows (" << succinctBytes(op.inputBytes) << ", "
            << op.inputVectors << " batches), Output: " << op.outputPositions
            << " rows (" << succinctBytes(op.outputBytes)
            << "), Cpu time: "
            << succinctNanos(
                   op.addInputTiming.cpuNanos + op.getOutputTiming.cpuNanos +
                   op.finishTiming.cpuNanos + op.isBlockedTiming.cpuNanos)
            << ", Wall time: "
            << succinctNanos(
                   op.addInputTiming.wallNanos + op.getOutputTiming.wallNanos +
                   op.finishTiming.wallNanos + op.isBlockedTiming.wallNanos)
            << ", Blocked wall time: " << succinctNanos(op.blockedWallNanos)
            << ", drivers: " << op.numDrivers << std::endl;
        if (FLAGS_include_custom_stats) {
          for (const auto& [name, st] : op.runtimeStats) {
            out << "      " << name << "  sum: " << st.sum
                << ", count: " << st.count << ", min: " << st.min
                << ", max: " << st.max << std::endl;
          }
        }
      }
    }
  }
}

std::unique_ptr<TpchBenchmark> benchmark;

BENCHMARK(q1) {
  benchmark->runQuery(1);
}

BENCHMARK(q2) {
  benchmark->runQuery(2);
}

BENCHMARK(q3) {
  benchmark->runQuery(3);
}

BENCHMARK(q4) {
  benchmark->runQuery(4);
}

BENCHMARK(q5) {
  benchmark->runQuery(5);
}

BENCHMARK(q6) {
  benchmark->runQuery(6);
}

BENCHMARK(q7) {
  benchmark->runQuery(7);
}

BENCHMARK(q8) {
  benchmark->runQuery(8);
}

BENCHMARK(q9) {
  benchmark->runQuery(9);
}

BENCHMARK(q10) {
  benchmark->runQuery(10);
}

BENCHMARK(q11) {
  benchmark->runQuery(11);
}

BENCHMARK(q12) {
  benchmark->runQuery(12);
}

BENCHMARK(q13) {
  benchmark->runQuery(13);
}

BENCHMARK(q14) {
  benchmark->runQuery(14);
}

BENCHMARK(q15) {
  benchmark->runQuery(15);
}

BENCHMARK(q16) {
  benchmark->runQuery(16);
}

BENCHMARK(q17) {
  benchmark->runQuery(17);
}

BENCHMARK(q18) {
  benchmark->runQuery(18);
}

BENCHMARK(q19) {
  benchmark->runQuery(19);
}

BENCHMARK(q20) {
  benchmark->runQuery(20);
}

BENCHMARK(q21) {
  benchmark->runQuery(21);
}

BENCHMARK(q22) {
  benchmark->runQuery(22);
}

void tpchBenchmarkMain() {
  VELOX_CHECK_NOT_NULL(benchmark);
  benchmark->initialize();
  if (FLAGS_test_flags_file.empty()) {
    RunStats ignore;
    benchmark->runMain(std::cout, ignore);
  } else {
    benchmark->runAllCombinations();
  }
  benchmark->shutdown();
}
