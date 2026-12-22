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

#include "velox/benchmarks/QueryBenchmarkBase.h"
#include <folly/String.h>
#include <algorithm>
#include <iostream>
#include "velox/common/base/SuccinctPrinter.h"
#include "velox/common/caching/SsdCache.h"
#include "velox/common/file/FileSystems.h"
#include "velox/connectors/ConnectorRegistry.h"
#include "velox/connectors/hive/HiveConnector.h"
#include "velox/dwio/dwrf/RegisterDwrfReader.h"
#include "velox/dwio/dwrf/common/Config.h"
#include "velox/dwio/parquet/RegisterParquetReader.h"
#include "velox/exec/Split.h"
#include "velox/exec/tests/utils/HiveConnectorTestBase.h"
#include "velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h"
#include "velox/functions/prestosql/registration/RegistrationFunctions.h"
#include "velox/parse/TypeResolver.h"

namespace {

bool validateDataFormat(const char* flagname, const std::string& value) {
  if ((value.compare("parquet") == 0) || (value.compare("dwrf") == 0)) {
    return true;
  }
  std::cout
      << fmt::format(
             "Invalid value for --{}: {}. Allowed values are [\"parquet\", \"dwrf\"]",
             flagname,
             value)
      << std::endl;
  return false;
}
} // namespace

DEFINE_string(data_format, "parquet", "Data format: parquet or dwrf.");

DEFINE_validator(data_format, &validateDataFormat);

DEFINE_bool(
    include_custom_stats,
    false,
    "Include custom statistics along with execution statistics");
DEFINE_bool(include_results, false, "Include results in the output");
DEFINE_int32(
    include_results_max_rows,
    0,
    "Cap the number of result rows printed by --include_results (0 = all). "
    "Exists so --include_results can serve as an eyeball sample on large "
    "results without emitting one line per output row; --result_checksum is "
    "what actually covers every row and column.");
DEFINE_int32(num_drivers, 4, "Number of drivers");

DEFINE_int32(num_splits_per_file, 10, "Number of splits per file");
DEFINE_int32(
    cache_gb,
    0,
    "GB of process memory for cache and query.. if "
    "non-0, uses mmap to allocator and in-process data cache.");
DEFINE_bool(
    flatten_result,
    true,
    "Flatten dictionary/constant-encoded result vectors in the task sink "
    "(on the driver thread, inside the timed window). GPU arms already emit "
    "flat columns or native rows; this charges the CPU probe for "
    "materializing its dictionary-wrapped probe-side output.");
DEFINE_int32(num_repeats, 1, "Number of times to run each query");
DEFINE_int32(
    warmup,
    0,
    "Repeats discarded before the median (same protocol as the join "
    "microbenchmark: all repeats run in ONE process, so pinned slots, "
    "device pool, kernel modules and the file cache are warm after the "
    "first). Per-repeat times are printed; 'Median execution time' is "
    "over repeats >= warmup.");
DEFINE_int32(num_io_threads, 8, "Threads for speculative IO");
DEFINE_string(
    test_flags_file,
    "",
    "Path to a file containing gflafs and "
    "values to try. Produces results for each flag combination "
    "sorted on performance");
DEFINE_bool(
    full_sorted_stats,
    true,
    "Add full stats to the report on  --test_flags_file");

DEFINE_string(ssd_path, "", "Directory for local SSD cache");
DEFINE_int32(ssd_cache_gb, 0, "Size of local SSD cache in GB");
DEFINE_int32(
    ssd_checkpoint_interval_gb,
    8,
    "Checkpoint every n "
    "GB new data in cache");
DEFINE_bool(
    clear_ram_cache,
    false,
    "Clear RAM cache before each query."
    "Flushes in process and OS file system cache (if root on Linux)");
DEFINE_bool(
    clear_ssd_cache,
    false,
    "Clears SSD cache before "
    "each query");

DEFINE_bool(
    warmup_after_clear,
    false,
    "Runs one warmup of the query before "
    "measured run. Use to run warm after clearing caches.");

DEFINE_int64(
    max_coalesced_bytes,
    128 << 20,
    "Maximum size of single coalesced IO");

DEFINE_string(
    max_coalesced_distance_bytes,
    "512kB",
    "Maximum distance in bytes in which coalesce will combine requests");

DEFINE_int32(
    parquet_prefetch_rowgroups,
    1,
    "Number of next row groups to "
    "prefetch. 1 means prefetch the next row group before decoding "
    "the current one");

DEFINE_string(
    query_configs,
    "",
    "Semicolon-separated Velox query configs applied to every query, "
    "e.g. 'key1=value1;key2=value2'.");

using namespace facebook::velox::exec;
using namespace facebook::velox::exec::test;
using namespace facebook::velox::dwio::common;

namespace facebook::velox {

std::string RunStats::toString(bool detail) const {
  std::stringstream out;
  out << succinctNanos(micros * 1000) << " "
      << succinctBytes(rawInputBytes / (micros / 1000000.0)) << "/s raw, "
      << succinctNanos(userNanos) << " user " << succinctNanos(systemNanos)
      << " system (" << (100 * (userNanos + systemNanos) / (micros * 1000))
      << "%)";
  if (!flags.empty()) {
    out << " flags: ";
    for (auto& pair : flags) {
      out << pair.first << "=" << pair.second << " ";
    }
  }
  out << std::endl << "======" << std::endl;
  if (detail) {
    out << std::endl << output << std::endl;
  }
  return out.str();
}

void QueryBenchmarkBase::printResults(
    const TpchPlan& tpchPlan,
    const std::unordered_map<std::string, std::string>& queryConfigs,
    std::ostream& out) {
  auto pool = memory::memoryManager()->addLeafPool();
  // Declared after 'pool' so that it is destroyed first.
  const auto results =
      makeQuery(tpchPlan, queryConfigs).copyResultBatches(pool.get());
  out << "Results:" << std::endl;
  bool printType = true;
  for (const auto& vector : results) {
    // Print RowType only once.
    if (printType) {
      out << vector->type()->asRow().toString() << std::endl;
      printType = false;
    }
    for (vector_size_t i = 0; i < vector->size(); ++i) {
      out << vector->toString(i) << std::endl;
    }
  }
}

namespace {
// Parses the semicolon-separated key=value entries of --query_configs into
// 'queryConfigs'. Whitespace around each entry, key and value is trimmed.
// Empty entries are skipped.
void applyQueryConfigOverrides(
    std::unordered_map<std::string, std::string>& queryConfigs) {
  if (FLAGS_query_configs.empty()) {
    return;
  }
  std::vector<std::string_view> entries;
  folly::split(";", FLAGS_query_configs, entries);
  for (const auto& rawEntry : entries) {
    const std::string_view entry = folly::trimWhitespace(rawEntry);
    if (entry.empty()) {
      continue;
    }
    const auto equals = entry.find('=');
    VELOX_USER_CHECK_NE(
        equals,
        std::string_view::npos,
        "Invalid --query_configs entry, expected key=value: '{}'",
        entry);
    const std::string_view key = folly::trimWhitespace(entry.substr(0, equals));
    const std::string_view value =
        folly::trimWhitespace(entry.substr(equals + 1));
    queryConfigs[std::string(key)] = std::string(value);
  }
}
} // namespace

void QueryBenchmarkBase::initialize() {
  applyQueryConfigOverrides(config_);
  if (FLAGS_cache_gb) {
    memory::MemoryManager::Options options;
    int64_t memoryBytes = FLAGS_cache_gb * (1LL << 30);
    options.useMmapAllocator = true;
    options.allocatorCapacity = memoryBytes;
    options.useMmapArena = true;
    options.mmapArenaCapacityRatio = 1;
    memory::MemoryManager::testingSetInstance(options);
    std::unique_ptr<cache::SsdCache> ssdCache;
    if (FLAGS_ssd_cache_gb) {
      constexpr int32_t kNumSsdShards = 16;
      cacheExecutor_ =
          std::make_unique<folly::IOThreadPoolExecutor>(kNumSsdShards);
      const cache::SsdCache::Config config(
          FLAGS_ssd_path,
          static_cast<uint64_t>(FLAGS_ssd_cache_gb) << 30,
          kNumSsdShards,
          cacheExecutor_.get(),
          static_cast<uint64_t>(FLAGS_ssd_checkpoint_interval_gb) << 30);
      ssdCache = std::make_unique<cache::SsdCache>(config);
    }

    cache_ = cache::AsyncDataCache::create(
        memory::memoryManager()->allocator(), std::move(ssdCache));
    cache::AsyncDataCache::setInstance(cache_.get());
  } else {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }
  functions::prestosql::registerAllScalarFunctions();
  aggregate::prestosql::registerAllAggregateFunctions();
  parse::registerTypeResolver();
  filesystems::registerLocalFileSystem();

  ioExecutor_ =
      std::make_unique<folly::IOThreadPoolExecutor>(FLAGS_num_io_threads);

  // Add new values into the hive configuration...
  auto properties = makeConnectorProperties();

  // Create hive connector with config...
  connector::hive::HiveConnectorFactory factory;
  auto hiveConnector =
      factory.newConnector(kHiveConnectorId, properties, ioExecutor_.get());
  connector::ConnectorRegistry::global().insert(
      hiveConnector->connectorId(), hiveConnector);
  parquet::registerParquetReaderFactory();
  dwrf::registerDwrfReaderFactory();
}

std::shared_ptr<config::ConfigBase>
QueryBenchmarkBase::makeConnectorProperties() {
  // Default behaviour identical to the original hard-coded version.
  auto configurationValues = std::unordered_map<std::string, std::string>();
  configurationValues[connector::hive::HiveConfig::kMaxCoalescedBytes] =
      std::to_string(FLAGS_max_coalesced_bytes);
  const auto orcMaxCoalesceDistance = std::string("hive.orc.") +
      std::string(dwrf::Config::kOrcMaxCoalesceDistance);
  configurationValues[orcMaxCoalesceDistance] =
      FLAGS_max_coalesced_distance_bytes;
  configurationValues[connector::hive::HiveConfig::kPrefetchRowGroups] =
      std::to_string(FLAGS_parquet_prefetch_rowgroups);
  return std::make_shared<config::ConfigBase>(
      std::move(configurationValues), true);
}

std::vector<std::shared_ptr<connector::ConnectorSplit>>
QueryBenchmarkBase::listSplits(
    const std::string& path,
    int32_t numSplitsPerFile,
    const exec::test::TpchPlan& plan) {
  std::vector<std::shared_ptr<connector::ConnectorSplit>> result;
  auto temp = HiveConnectorTestBase::makeHiveConnectorSplits(
      path, numSplitsPerFile, plan.dataFileFormat);
  for (auto& i : temp) {
    result.push_back(i);
  }
  return result;
}

void QueryBenchmarkBase::shutdown() {
  if (cache_) {
    cache_->shutdown();
  }
}

exec::test::AssertQueryBuilder QueryBenchmarkBase::makeQuery(
    const TpchPlan& tpchPlan,
    const std::unordered_map<std::string, std::string>& queryConfigs) {
  exec::test::AssertQueryBuilder builder(tpchPlan.plan);
  builder.maxDrivers(FLAGS_num_drivers).configs(queryConfigs).configs(config_);
  for (const auto& [nodeId, paths] : tpchPlan.dataFiles) {
    std::vector<std::shared_ptr<connector::ConnectorSplit>> splits;
    for (const auto& path : paths) {
      auto pathSplits = listSplits(path, FLAGS_num_splits_per_file, tpchPlan);
      splits.insert(splits.end(), pathSplits.begin(), pathSplits.end());
    }
    builder.splits(nodeId, splits);
  }
  return builder;
}

void QueryBenchmarkBase::printResults(
    const std::vector<RowVectorPtr>& results,
    std::ostream& out) {
  out << "Results:" << std::endl;
  bool printType = true;
  int64_t printed = 0;
  for (const auto& vector : results) {
    // Print RowType only once.
    if (printType) {
      out << vector->type()->asRow().toString() << std::endl;
      printType = false;
    }
    for (vector_size_t i = 0; i < vector->size(); ++i) {
      if (FLAGS_include_results_max_rows > 0 &&
          printed >= FLAGS_include_results_max_rows) {
        out << "... (truncated at " << FLAGS_include_results_max_rows
            << " rows by --include_results_max_rows)" << std::endl;
        return;
      }
      out << vector->toString(i) << std::endl;
      ++printed;
    }
  }
}

std::pair<std::unique_ptr<TaskCursor>, std::vector<RowVectorPtr>>
QueryBenchmarkBase::runWithResults(
    const TpchPlan& tpchPlan,
    const std::unordered_map<std::string, std::string>& queryConfigs) {
  int32_t repeat = 0;
  std::vector<double> repeatMs;
  try {
    for (;;) {
      CursorParameters params;
      // Do not copy result vectors into the cursor (2026-08-25): the copy is
      // a harness artifact paid by every arm, and it would flatten a
      // native-layout result (HostRowVector) into an empty RowVector. The
      // task outlives result printing, so the originals stay valid.
      params.copyResult = false;
      // Materialize encoded (dictionary-wrapped) results on the driver thread
      // so every arm delivers materialized output inside the timed window.
      params.flattenResult = FLAGS_flatten_result;
      params.maxDrivers = FLAGS_num_drivers;
      params.planNode = tpchPlan.plan;
      params.queryConfigs = queryConfigs;
      for (const auto& [key, value] : config_) {
        params.queryConfigs[key] = value;
      }
      const int numSplitsPerFile = FLAGS_num_splits_per_file;

      auto addSplits = [&](TaskCursor* taskCursor) {
        auto& task = taskCursor->task();
        if (!taskCursor->noMoreSplits()) {
          for (const auto& entry : tpchPlan.dataFiles) {
            for (const auto& path : entry.second) {
              auto splits = listSplits(path, numSplitsPerFile, tpchPlan);
              for (auto split : splits) {
                task->addSplit(entry.first, exec::Split(std::move(split)));
              }
            }
            task->noMoreSplits(entry.first);
          }
        }
        taskCursor->setNoMoreSplits();
        return ContinueFuture::makeEmpty();
      };
      auto cursor = TaskCursor::create(params);
      std::vector<RowVectorPtr> results;
      // Waits for the task (and its drivers) to finish before returning.
      readCursorAsync(
          *cursor, addSplits, 5'000'000, [&](const RowVectorPtr& vector) {
            results.push_back(vector);
          });
      // Query-level engine-tracked footprint: peak of the task's root memory
      // pool (all operator pools are children). Per-operator peaks occur at
      // different times and cannot be summed into a query-level number.
      std::cout << "Query peak memory bytes: "
                << cursor->task()->pool()->peakBytes() << std::endl;
      {
        const auto stats = cursor->task()->taskStats();
        const double ms = static_cast<double>(
            stats.executionEndTimeMs - stats.executionStartTimeMs);
        repeatMs.push_back(ms);
        std::cout << "Repeat " << repeat << " execution time: " << ms
                  << " ms" << (repeat < FLAGS_warmup ? " (warmup)" : "")
                  << std::endl;
      }
      if (++repeat >= FLAGS_num_repeats) {
        std::vector<double> warm(
            repeatMs.begin() +
                std::min<size_t>(FLAGS_warmup, repeatMs.size() - 1),
            repeatMs.end());
        std::sort(warm.begin(), warm.end());
        const double median = warm.size() % 2
            ? warm[warm.size() / 2]
            : (warm[warm.size() / 2 - 1] + warm[warm.size() / 2]) / 2;
        std::cout << "Median execution time: " << median << " ms (over "
                  << warm.size() << " warm repeats, min " << warm.front()
                  << " ms, max " << warm.back() << " ms)" << std::endl;
        return {std::move(cursor), std::move(results)};
      }
    }
  } catch (const std::exception& e) {
    LOG(ERROR) << "Query terminated with: " << e.what();
    return {nullptr, std::vector<RowVectorPtr>()};
  }
}

exec::TaskPtr QueryBenchmarkBase::run(
    const TpchPlan& tpchPlan,
    const std::unordered_map<std::string, std::string>& queryConfigs) {
  try {
    exec::TaskPtr task;
    for (auto repeat = 0; repeat < FLAGS_num_repeats; ++repeat) {
      makeQuery(tpchPlan, queryConfigs).countResults(task);
    }
    return task;
  } catch (const std::exception& e) {
    LOG(ERROR) << "Query terminated with: " << e.what();
    return nullptr;
  }
}

void QueryBenchmarkBase::readCombinations() {
  std::ifstream file(FLAGS_test_flags_file);
  std::string line;
  while (std::getline(file, line)) {
    ParameterDim dim;
    int32_t previous = 0;
    for (auto i = 0; i < line.size(); ++i) {
      if (line[i] == ':') {
        dim.flag = line.substr(0, i);
        previous = i + 1;
      } else if (line[i] == ',') {
        dim.values.push_back(line.substr(previous, i - previous));
        previous = i + 1;
      }
    }
    if (previous < line.size()) {
      dim.values.push_back(line.substr(previous, line.size() - previous));
    }
    if (!dim.flag.empty() && !dim.values.empty()) {
      parameters_.push_back(dim);
    }
  }
}

void QueryBenchmarkBase::runCombinations(int32_t level) {
  if (level == parameters_.size()) {
    if (FLAGS_clear_ram_cache) {
#ifdef linux
      // system("echo 3 >/proc/sys/vm/drop_caches");
      bool success = false;
      auto fd = open("/proc//sys/vm/drop_caches", O_WRONLY);
      if (fd > 0) {
        success = write(fd, "3", 1) == 1;
        close(fd);
      }
      if (!success) {
        LOG(ERROR) << "Failed to clear OS disk cache: errno=" << errno;
      }
#endif

      if (cache_) {
        cache_->clear();
      }
    }
    if (FLAGS_clear_ssd_cache) {
      if (cache_) {
        auto ssdCache = cache_->ssdCache();
        if (ssdCache) {
          ssdCache->clear();
        }
      }
    }
    if (FLAGS_warmup_after_clear) {
      std::stringstream result;
      RunStats ignore;
      runMain(result, ignore);
    }
    RunStats stats;
    std::stringstream result;
    uint64_t micros = 0;
    {
      struct rusage start;
      getrusage(RUSAGE_SELF, &start);
      MicrosecondTimer timer(&micros);
      runMain(result, stats);
      struct rusage final;
      getrusage(RUSAGE_SELF, &final);
      auto tvNanos = [](struct timeval tv) {
        return tv.tv_sec * 1000000000 + tv.tv_usec * 1000;
      };
      if (!stats.userNanos) {
        stats.userNanos = tvNanos(final.ru_utime) - tvNanos(start.ru_utime);
        stats.systemNanos = tvNanos(final.ru_stime) - tvNanos(start.ru_stime);
      }
    }
    if (!stats.micros) {
      stats.micros = micros;
    }
    stats.output = result.str();
    for (auto i = 0; i < parameters_.size(); ++i) {
      std::string name;
      gflags::GetCommandLineOption(parameters_[i].flag.c_str(), &name);
      stats.flags[parameters_[i].flag] = name;
    }
    runStats_.push_back(std::move(stats));
  } else {
    auto& flag = parameters_[level].flag;
    for (auto& value : parameters_[level].values) {
      if (flag.substr(0, 2) == "s-") {
        auto config = flag.substr(2, flag.size() - 2);
        config_[config] = value;
        std::cout << "Set session config " << config << " = " << value
                  << std::endl;
      } else {
        std::string result =
            gflags::SetCommandLineOption(flag.c_str(), value.c_str());
        if (result.empty()) {
          LOG(ERROR) << "Failed to set " << flag << "=" << value;
        }
        std::cout << result << std::endl;
      }
      runCombinations(level + 1);
    }
  }
}

void QueryBenchmarkBase::runOne(std::ostream& out, RunStats& stats) {
  std::stringstream result;
  uint64_t micros = 0;
  {
    struct rusage start;
    getrusage(RUSAGE_SELF, &start);
    MicrosecondTimer timer(&micros);
    runMain(out, stats);
    struct rusage final;
    getrusage(RUSAGE_SELF, &final);
    auto tvNanos = [](struct timeval tv) {
      return tv.tv_sec * 1000000000 + tv.tv_usec * 1000;
    };
    stats.userNanos = tvNanos(final.ru_utime) - tvNanos(start.ru_utime);
    stats.systemNanos = tvNanos(final.ru_stime) - tvNanos(start.ru_stime);
  }
  stats.micros = micros;
  stats.output = result.str();
  out << result.str();
}

void QueryBenchmarkBase::runAllCombinations() {
  readCombinations();
  runCombinations(0);
  std::sort(
      runStats_.begin(),
      runStats_.end(),
      [](const RunStats& left, const RunStats& right) {
        return left.micros < right.micros;
      });
  for (auto& stats : runStats_) {
    std::cout << stats.toString(false);
  }
  if (FLAGS_full_sorted_stats) {
    std::cout << "Detail for stats:" << std::endl;
    for (auto& stats : runStats_) {
      std::cout << stats.toString(true);
    }
  }
}

} // namespace facebook::velox
