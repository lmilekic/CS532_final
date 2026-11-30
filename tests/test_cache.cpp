#include "../src/cache.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <gtest/gtest.h>
#include <initializer_list>
#include <sstream>
#include <streambuf>
#include <string>
#include <utility>

namespace {

std::string serialize_entries(std::initializer_list<TraceEntry> entries) {
    std::string bytes;
    for (const TraceEntry& entry : entries) {
        const uint64_t fields[] = {
            entry.address,
            entry.op,
            entry.core_id,
            entry.size,
            entry.tensor_tag,
        };
        const size_t widths[] = {8, 1, 1, 2, 4};
        for (size_t field = 0; field < 5; ++field) {
            for (size_t byte = 0; byte < widths[field]; ++byte) {
                bytes.push_back(static_cast<char>(
                    (fields[field] >> (byte * 8)) & 0xFF));
            }
        }
    }
    return bytes;
}

CacheConfig small_cache_config() {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    EXPECT_TRUE(cfg.finalize());
    return cfg;
}

class FailingReadBuffer : public std::streambuf {
protected:
    std::streamsize xsgetn(char*, std::streamsize) override {
        throw std::ios_base::failure("synthetic trace read failure");
    }
};

} // namespace

struct CacheTestAccess {
    static void set_counter(Cache& cache, uint64_t Stats::*counter, uint64_t value) {
        cache.stats_.*counter = value;
    }
};

// 1. Config & Bitmask Edge Cases
TEST(CacheTest, ConfigAndDecode) {
    CacheConfig bad1;
    bad1.cache_size = 600; // Not divisible by line size times associativity.
    ASSERT_TRUE(!bad1.finalize());

    CacheConfig bad2;
    bad2.cache_size = 256;
    bad2.line_size = 64;
    bad2.associativity = 8; // cache_size < line_size * assoc
    ASSERT_TRUE(!bad2.finalize());

    // Valid 1-set fully-associative config (index_bits = 0)
    CacheConfig fa;
    fa.cache_size = 256;
    fa.line_size = 64;
    fa.associativity = 4;
    ASSERT_TRUE(fa.finalize());
    ASSERT_EQ(fa.num_sets, 1ULL);
    ASSERT_EQ(fa.index_bits, 0U);
    ASSERT_EQ(fa.offset_bits, 6U);

    CacheConfig invalid_timing;
    invalid_timing.hit_latency_cycles = 0;
    ASSERT_TRUE(!invalid_timing.finalize());

    CacheConfig invalid_bandwidth;
    invalid_bandwidth.dram_bandwidth_bytes_per_cycle = 0;
    ASSERT_TRUE(!invalid_bandwidth.finalize());

    CacheConfig invalid_split;
    invalid_split.split_tensor_buffers = true;
    invalid_split.associativity = 1;
    invalid_split.cache_size = 64;
    ASSERT_TRUE(!invalid_split.finalize());

    DecodedAddress d = decode(0x123456789ABCDEF0ULL, fa);
    ASSERT_EQ(d.offset, 0x30ULL);
    ASSERT_EQ(d.index, 0ULL);
    ASSERT_EQ(d.block_addr, 0x123456789ABCDEF0ULL >> 6);

    // Safe 64-bit mask edge cases
    ASSERT_EQ(make_mask(0), 0ULL);
    ASSERT_EQ(make_mask(64), ~0ULL);
    ASSERT_EQ(make_mask(6), 0x3FULL);
}

TEST(CacheTest, NonPowerOfTwoCapacityAndAssociativity) {
    CacheConfig cfg;
    cfg.cache_size = 1536;
    cfg.line_size = 64;
    cfg.associativity = 12;
    ASSERT_TRUE(cfg.finalize());
    ASSERT_EQ(cfg.num_sets, 2ULL);

    ASSERT_EQ(decode(0, cfg).index, 0ULL);
    ASSERT_EQ(decode(64, cfg).index, 1ULL);
    ASSERT_EQ(decode(128, cfg).index, 0ULL);
    ASSERT_EQ(decode(128, cfg).tag, 1ULL);

    Cache cache(cfg);
    ASSERT_FALSE(cache.access(0, 4, false));
    ASSERT_FALSE(cache.access(64, 4, false));
    ASSERT_FALSE(cache.access(128, 4, false));
    ASSERT_EQ(cache.stats().line_accesses, 3ULL);

    cfg.cache_size = 2304;
    ASSERT_FALSE(cfg.finalize());
}

TEST(CacheTest, NonPowerOfTwoAssociativityReplacement) {
    CacheConfig cfg;
    cfg.cache_size = 64 * 12;
    cfg.line_size = 64;
    cfg.associativity = 12;
    cfg.policy = ReplPolicy::LRU;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    for (uint64_t block = 0; block < 12; ++block) {
        ASSERT_FALSE(cache.access(block * 64, 4, false));
    }
    ASSERT_TRUE(cache.access(0, 4, false));
    ASSERT_FALSE(cache.access(12 * 64, 4, false));
    ASSERT_TRUE(cache.access(0, 4, false));
    ASSERT_FALSE(cache.access(64, 4, false));
    ASSERT_EQ(cache.stats().clean_evictions, 2ULL);
}

TEST(CacheTest, OutputPathEscaping) {
    ASSERT_EQ(json_escape("a\"b\\c\n\t"), "a\\\"b\\\\c\\n\\t");
    ASSERT_EQ(json_escape(std::string("x") + char(1) + "y"), "x\\u0001y");
    ASSERT_EQ(csv_escape("a,b\"c"), "\"a,b\"\"c\"");
    ASSERT_EQ(csv_escape("plain"), "\"plain\"");
}

// 2. Replacement Policies: LRU vs. FIFO
TEST(CacheTest, ReplacementPolicies) {
    // 128B cache, 64B line, 2-way => 1 set (2 ways total)
    auto run_policy = [](ReplPolicy pol) {
        CacheConfig cfg;
        cfg.cache_size = 128;
        cfg.line_size = 64;
        cfg.associativity = 2;
        cfg.policy = pol;
        EXPECT_TRUE(cfg.finalize());

        Cache cache(cfg);
        cache.access(0x00, 4, false); // Miss: insert A (lru=1, fifo=1)
        cache.access(0x40, 4, false); // Miss: insert B (lru=2, fifo=2)
        cache.access(0x00, 4, false); // Hit A: updates LRU (lru=3), keeps FIFO (fifo=1)
        cache.access(0x80, 4, false); // Miss C: LRU evicts B; FIFO evicts A

        bool hit_A;
        bool hit_B;
        if (pol == ReplPolicy::FIFO) {
            hit_B = cache.access(0x40, 4, false);
            hit_A = cache.access(0x00, 4, false);
        } else {
            hit_A = cache.access(0x00, 4, false);
            hit_B = cache.access(0x40, 4, false);
        }
        return std::make_pair(hit_A, hit_B);
    };

    auto [lru_A, lru_B] = run_policy(ReplPolicy::LRU);
    ASSERT_TRUE(lru_A);   // A stayed in cache under LRU
    ASSERT_TRUE(!lru_B);  // B was evicted under LRU

    auto [fifo_A, fifo_B] = run_policy(ReplPolicy::FIFO);
    ASSERT_TRUE(!fifo_A); // A was evicted under FIFO (oldest insertion)
    ASSERT_TRUE(fifo_B);  // B stayed in cache under FIFO
}

// 3. Write-Back, Write-Allocate, and Flush
TEST(CacheTest, WritebackAndFlush) {
    // 64B cache, 64B line, 1-way => 1 set, 1 line total
    CacheConfig cfg;
    cfg.cache_size = 64;
    cfg.line_size = 64;
    cfg.associativity = 1;
    cfg.policy = ReplPolicy::LRU;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // Write miss -> Write-Allocate fetches 64B, marks dirty, 0B written yet
    ASSERT_TRUE(!cache.access(0x00, 4, true));
    ASSERT_EQ(cache.stats().write_misses, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 64ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 0ULL);

    // Write hit -> updates in place, no DRAM traffic
    ASSERT_TRUE(cache.access(0x04, 4, true));
    ASSERT_EQ(cache.stats().write_hits, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 0ULL);

    // Read miss on different tag -> evicts dirty line (writes 64B) + fetches new line (reads 64B)
    ASSERT_TRUE(!cache.access(0x40, 4, false));
    ASSERT_EQ(cache.stats().dirty_evictions, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 64ULL);

    // Write hit on current line, then end-of-sim flush()
    ASSERT_TRUE(cache.access(0x44, 4, true));
    cache.flush();
    ASSERT_EQ(cache.stats().flushed_dirty_lines, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 128ULL);

    // Second flush should be a no-op since lines are now clean
    cache.flush();
    ASSERT_EQ(cache.stats().flushed_dirty_lines, 1ULL);
}

TEST(CacheTest, CycleAccounting) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    cfg.hit_latency_cycles = 2;
    cfg.miss_penalty_cycles = 10;
    cfg.dram_bandwidth_bytes_per_cycle = 16;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x00, 4, false)); // 2 hit + 10 miss + 4 transfer
    ASSERT_TRUE(cache.access(0x04, 4, false));  // 2 hit
    ASSERT_TRUE(!cache.access(0x40, 4, true));  // 2 hit + 10 miss + 4 transfer
    cache.flush();                              // 10 miss + 4 transfer

    ASSERT_EQ(cache.stats().total_cycles, 48ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 42ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 64ULL);
}

// 4. Multi-Byte Unaligned / Line-Crossing Accesses
TEST(CacheTest, LineCrossingSplits) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // Warm line 0, then access across it and line 1: one line hit and one miss.
    ASSERT_TRUE(!cache.access(0x00, 4, false));
    ASSERT_TRUE(!cache.access(0x3C, 8, false));
    ASSERT_EQ(cache.stats().total_requests, 2ULL);
    ASSERT_EQ(cache.stats().request_hits, 0ULL);
    ASSERT_EQ(cache.stats().request_misses, 2ULL);
    ASSERT_EQ(cache.stats().split_accesses, 1ULL);
    ASSERT_EQ(cache.stats().line_accesses, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 2ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);

    // Re-accessing the same straddling address should hit both lines
    ASSERT_TRUE(cache.access(0x3C, 8, false));
    ASSERT_EQ(cache.stats().request_hits, 1ULL);
    ASSERT_EQ(cache.stats().request_misses, 2ULL);
    ASSERT_EQ(cache.stats().read_hits, 3ULL);
    ASSERT_TRUE(cache.stats().line_hit_rate() > 0.59 && cache.stats().line_hit_rate() < 0.61);
}

// 5. 3C Miss Classification (Compulsory, Conflict, Capacity)
TEST(CacheTest, Classification3C) {
    // 256B cache, 64B line, 2-way => 2 sets (4 lines total)
    // Set 0 maps addresses with bit 6 == 0 (0x000, 0x080, 0x100, 0x180, 0x200)
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    cfg.policy = ReplPolicy::LRU;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // 3 compulsory misses in Set 0 -> evicts 0x000 from Set 0,
    // BUT 0x000 is still inside the 4-line shadow fully-associative cache!
    cache.access(0x000, 4, false); // Compulsory #1
    cache.access(0x080, 4, false); // Compulsory #2
    cache.access(0x100, 4, false); // Compulsory #3 (evicts 0x000 in 2-way Set 0)

    // Accessing 0x000 again: missed due to 2-way set collision -> CONFLICT MISS
    cache.access(0x000, 4, false);
    ASSERT_EQ(cache.stats().compulsory_misses, 3ULL);
    ASSERT_EQ(cache.stats().conflict_misses, 1ULL);
    ASSERT_EQ(cache.stats().capacity_misses, 0ULL);

    // Now access 2 more unique lines (0x180, 0x200) -> working set is now 5 unique blocks (> 4 lines)
    cache.access(0x180, 4, false); // Compulsory #4
    cache.access(0x200, 4, false); // Compulsory #5 (pushes 0x080 out of 4-line shadow FA cache)

    // Accessing 0x080 again: missed in BOTH 2-way and 4-line FA cache -> CAPACITY MISS
    cache.access(0x080, 4, false);
    ASSERT_EQ(cache.stats().compulsory_misses, 5ULL);
    ASSERT_EQ(cache.stats().conflict_misses, 1ULL);
    ASSERT_EQ(cache.stats().capacity_misses, 1ULL);
}

// 6. 16-Byte Binary Trace Struct & File Ingestion
TEST(CacheTest, BinaryTraceIngestion) {
    ASSERT_EQ(sizeof(TraceEntry), 16ULL);

    const std::string tmp_file = "ut_temp_trace.bin";
    const std::string bytes = serialize_entries({
        {0x100000000ULL, 0, 0, 4, 1},
        {0x100000004ULL, 0, 0, 4, 1},
        {0x300000000ULL, 1, 0, 4, 3},
    });
    {
        std::ofstream out(tmp_file, std::ios::binary);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    CacheConfig cfg;
    cfg.cache_size = 1024;
    cfg.line_size = 64;
    cfg.associativity = 4;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    std::ifstream in(tmp_file, std::ios::binary);
    std::ostringstream diagnostics;
    ASSERT_EQ(process_trace(in, cache, 0, diagnostics), 3ULL);
    in.close();
    std::remove(tmp_file.c_str());

    ASSERT_EQ(cache.stats().total_requests, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().write_misses, 1ULL);
    ASSERT_EQ(cache.stats().compulsory_misses, 2ULL);
}

TEST(CacheTest, TraceEntryDecodesLittleEndianFields) {
    const uint8_t bytes[16] = {
        0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
        'W', 0x2A, 0x04, 0x03, 0x0C, 0x0B, 0x0A, 0x09,
    };
    const TraceEntry entry = decode_trace_entry(bytes);
    EXPECT_EQ(entry.address, 0x0102030405060708ULL);
    EXPECT_EQ(entry.op, static_cast<uint8_t>('W'));
    EXPECT_EQ(entry.core_id, 0x2A);
    EXPECT_EQ(entry.size, 0x0304);
    EXPECT_EQ(entry.tensor_tag, 0x090A0B0CU);
}

TEST(CacheTest, TraceIngestionAcceptsEmptyAndExactRecords) {
    CacheConfig cfg = small_cache_config();
    Cache empty_cache(cfg);
    std::istringstream empty("", std::ios::in | std::ios::binary);
    std::ostringstream diagnostics;
    ASSERT_EQ(process_trace(empty, empty_cache, 0, diagnostics), 0ULL);
    ASSERT_EQ(empty_cache.stats().total_requests, 0ULL);

    const std::string bytes = serialize_entries({
        {0x100, 0, 0, 4, TENSOR_TAG_ACTIVATION},
        {0x140, 'W', 0, 4, TENSOR_TAG_WEIGHT},
    });
    ASSERT_EQ(bytes.size(), 2 * sizeof(TraceEntry));
    Cache cache(cfg);
    std::istringstream exact_records(bytes, std::ios::in | std::ios::binary);
    ASSERT_EQ(process_trace(exact_records, cache, 0, diagnostics), 2ULL);
    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().write_misses, 1ULL);
}

TEST(CacheTest, TraceIngestionRejectsPartialRecords) {
    CacheConfig cfg = small_cache_config();
    for (size_t byte_count : {15U, 17U, 31U}) {
        Cache cache(cfg);
        std::istringstream partial(
            std::string(byte_count, '\0'), std::ios::in | std::ios::binary);
        std::ostringstream diagnostics;
        EXPECT_THROW(process_trace(partial, cache, 0, diagnostics), std::runtime_error)
            << "byte count: " << byte_count;
    }
}

TEST(CacheTest, TraceIngestionRejectsUnknownOpcode) {
    CacheConfig cfg = small_cache_config();
    Cache cache(cfg);
    const std::string bytes = serialize_entries({
        {0x100, 0x7F, 0, 4, TENSOR_TAG_ACTIVATION},
    });
    std::istringstream input(bytes, std::ios::in | std::ios::binary);
    std::ostringstream diagnostics;
    EXPECT_THROW(process_trace(input, cache, 0, diagnostics), std::runtime_error);
    EXPECT_EQ(cache.stats().total_requests, 0ULL);
}

TEST(CacheTest, TraceIngestionRejectsInvalidAccessWithoutUpdatingStats) {
    CacheConfig cfg = small_cache_config();
    const std::string zero_size = serialize_entries({
        {0x100, 0, 0, 0, TENSOR_TAG_ACTIVATION},
    });
    const std::string overflowing_address = serialize_entries({
        {0xFFFFFFFFFFFFFFFEULL, 0, 0, 4, TENSOR_TAG_ACTIVATION},
    });

    for (const std::string* bytes : {&zero_size, &overflowing_address}) {
        Cache cache(cfg);
        std::istringstream input(*bytes, std::ios::in | std::ios::binary);
        std::ostringstream diagnostics;
        if (bytes == &zero_size) {
            EXPECT_THROW(
                process_trace(input, cache, 0, diagnostics), std::invalid_argument);
        } else {
            EXPECT_THROW(
                process_trace(input, cache, 0, diagnostics), std::overflow_error);
        }
        EXPECT_EQ(cache.stats().total_requests, 0ULL);
        EXPECT_EQ(cache.stats().line_accesses, 0ULL);
        EXPECT_EQ(cache.stats().read_misses, 0ULL);
        EXPECT_EQ(cache.stats().dram_bytes_read, 0ULL);
    }
}

TEST(CacheTest, TraceIngestionReportsReadFailure) {
    CacheConfig cfg = small_cache_config();
    Cache cache(cfg);
    FailingReadBuffer buffer;
    std::istream input(&buffer);
    std::ostringstream diagnostics;
    EXPECT_THROW(process_trace(input, cache, 0, diagnostics), std::runtime_error);
    EXPECT_TRUE(input.bad());
    EXPECT_EQ(cache.stats().total_requests, 0ULL);
}

TEST(CacheTest, TraceIngestionUnknownTensorTagUsesSharedFallback) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    cfg.split_tensor_buffers = true;
    cfg.weight_ways = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    const std::string bytes = serialize_entries({
        {0x100, 0, 0, 4, TENSOR_TAG_ACTIVATION},
        {0x100, 0, 0, 4, 99},
    });
    std::istringstream input(bytes, std::ios::in | std::ios::binary);
    std::ostringstream diagnostics;
    ASSERT_EQ(process_trace(input, cache, 0, diagnostics), 2ULL);
    EXPECT_EQ(cache.stats().read_misses, 1ULL);
    EXPECT_EQ(cache.stats().read_hits, 1ULL);
}

TEST(CacheTest, TraceIngestionAcceptsAllSupportedOpcodes) {
    CacheConfig cfg = small_cache_config();
    Cache cache(cfg);
    const std::string bytes = serialize_entries({
        {0x000, 0, 0, 4, TENSOR_TAG_ACTIVATION},
        {0x040, 'R', 0, 4, TENSOR_TAG_ACTIVATION},
        {0x080, 'r', 0, 4, TENSOR_TAG_ACTIVATION},
        {0x0C0, 1, 0, 4, TENSOR_TAG_WEIGHT},
        {0x100, 'W', 0, 4, TENSOR_TAG_WEIGHT},
        {0x140, 'w', 0, 4, TENSOR_TAG_WEIGHT},
    });
    std::istringstream input(bytes, std::ios::in | std::ios::binary);
    std::ostringstream diagnostics;
    ASSERT_EQ(process_trace(input, cache, 0, diagnostics), 6ULL);
    ASSERT_EQ(cache.stats().read_misses, 3ULL);
    ASSERT_EQ(cache.stats().write_misses, 3ULL);
}

TEST(CacheTest, DirectMappedConflicts) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 1;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    ASSERT_TRUE(!cache.access(0x00, 4, false)); // Miss A
    ASSERT_TRUE(!cache.access(0x80, 4, false)); // Miss B, evicts A
    ASSERT_TRUE(!cache.access(0x00, 4, false)); // Miss A again
    ASSERT_TRUE(cache.access(0x00, 4, false));  // Hit A

    ASSERT_EQ(cache.stats().read_misses, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().conflict_misses, 1ULL);
}

TEST(CacheTest, MultiSetIsolation) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 1;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    ASSERT_TRUE(!cache.access(0x00, 4, false)); // Set 0
    ASSERT_TRUE(!cache.access(0x40, 4, false)); // Set 1
    ASSERT_TRUE(!cache.access(0x80, 4, false)); // Evicts 0x00 from Set 0

    ASSERT_TRUE(cache.access(0x40, 4, false));  // Set 1 is unaffected
    ASSERT_TRUE(!cache.access(0x00, 4, false)); // Set 0 was evicted

    ASSERT_EQ(cache.stats().read_misses, 4ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
}

TEST(CacheTest, TensorBufferPartitions) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    cfg.split_tensor_buffers = true;
    cfg.weight_ways = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x1000, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(!cache.access(0x1040, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));

    ASSERT_TRUE(cache.access(0x1000, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 6ULL);
}

TEST(CacheTest, SplitBuffersIsolateSameAddressByTensor) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    cfg.split_tensor_buffers = true;
    cfg.weight_ways = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_WEIGHT));

    ASSERT_EQ(cache.stats().read_misses, 2ULL);
    ASSERT_EQ(cache.stats().read_hits, 2ULL);
    ASSERT_EQ(cache.stats().compulsory_misses, 1ULL);
    ASSERT_EQ(cache.stats().conflict_misses, 1ULL);
}

TEST(CacheTest, SplitBuffersIsolateSameAddressWeightThenActivation) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    cfg.split_tensor_buffers = true;
    cfg.weight_ways = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_FALSE(cache.access(0x000, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_FALSE(cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().read_misses, 2ULL);
    ASSERT_EQ(cache.stats().read_hits, 2ULL);
}

TEST(CacheTest, PartitionReplacementIsolation) {
    for (ReplPolicy policy : {ReplPolicy::LRU, ReplPolicy::FIFO, ReplPolicy::RANDOM}) {
        CacheConfig cfg;
        cfg.cache_size = 256;
        cfg.line_size = 64;
        cfg.associativity = 4;
        cfg.policy = policy;
        cfg.split_tensor_buffers = true;
        cfg.weight_ways = 2;
        ASSERT_TRUE(cfg.finalize());

        Cache activation_overflow(cfg);
        ASSERT_FALSE(activation_overflow.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
        ASSERT_FALSE(activation_overflow.access(0x1000, 4, false, TENSOR_TAG_WEIGHT));
        ASSERT_FALSE(activation_overflow.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
        ASSERT_FALSE(activation_overflow.access(0x1040, 4, false, TENSOR_TAG_WEIGHT));
        ASSERT_FALSE(activation_overflow.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
        ASSERT_TRUE(activation_overflow.access(0x1000, 4, false, TENSOR_TAG_WEIGHT));
        ASSERT_TRUE(activation_overflow.access(0x1040, 4, false, TENSOR_TAG_WEIGHT));

        Cache weight_overflow(cfg);
        ASSERT_FALSE(weight_overflow.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
        ASSERT_FALSE(weight_overflow.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
        ASSERT_FALSE(weight_overflow.access(0x1000, 4, false, TENSOR_TAG_WEIGHT));
        ASSERT_FALSE(weight_overflow.access(0x1040, 4, false, TENSOR_TAG_WEIGHT));
        ASSERT_FALSE(weight_overflow.access(0x1080, 4, false, TENSOR_TAG_WEIGHT));
        ASSERT_TRUE(weight_overflow.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
        ASSERT_TRUE(weight_overflow.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    }
}

TEST(CacheTest, PrefetchPartitionReplacementIsolation) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    cfg.split_tensor_buffers = true;
    cfg.weight_ways = 2;
    cfg.stride_prefetch_enabled = true;
    cfg.miss_penalty_cycles = 0;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x0C0, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(!cache.access(0x140, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_useful, 1ULL);
    ASSERT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_WEIGHT));
    ASSERT_TRUE(cache.access(0x140, 4, false, TENSOR_TAG_WEIGHT));
}

TEST(CacheTest, PrefetchSkipsTargetAlreadyInSamePartition) {
    CacheConfig cfg = small_cache_config();
    cfg.miss_penalty_cycles = 0;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_FALSE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_FALSE(cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_FALSE(cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_FALSE(cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    EXPECT_EQ(cache.stats().prefetches_issued, 0ULL);
    EXPECT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    EXPECT_EQ(cache.stats().prefetches_useful, 0ULL);
}

TEST(CacheTest, OutputStreamingBypass) {
    CacheConfig cfg;
    cfg.cache_size = 64;
    cfg.line_size = 64;
    cfg.associativity = 1;
    cfg.bypass_output = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x00, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x3E, 4, true, TENSOR_TAG_OUTPUT));
    ASSERT_TRUE(cache.access(0x00, 4, false, TENSOR_TAG_ACTIVATION));

    ASSERT_EQ(cache.stats().total_requests, 3ULL);
    ASSERT_EQ(cache.stats().line_accesses, 4ULL);
    ASSERT_EQ(cache.stats().split_accesses, 1ULL);
    ASSERT_EQ(cache.stats().bypassed_bytes, 4ULL);
    ASSERT_EQ(cache.stats().bypass_misses, 2ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().write_misses, 2ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 64ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 4ULL);
    ASSERT_EQ(cache.stats().clean_evictions, 0ULL);
    ASSERT_EQ(cache.stats().dirty_evictions, 0ULL);
    ASSERT_EQ(
        cache.stats().read_misses + cache.stats().write_misses - cache.stats().bypass_misses,
        cache.stats().compulsory_misses + cache.stats().conflict_misses +
            cache.stats().capacity_misses);
}

TEST(CacheTest, ThreeCMissInvariantAcrossPoliciesAndPartitions) {
    for (ReplPolicy policy : {ReplPolicy::LRU, ReplPolicy::FIFO, ReplPolicy::RANDOM}) {
        for (bool split : {false, true}) {
            CacheConfig cfg;
            cfg.cache_size = 256;
            cfg.line_size = 64;
            cfg.associativity = 4;
            cfg.policy = policy;
            cfg.split_tensor_buffers = split;
            cfg.weight_ways = 2;
            cfg.bypass_output = true;
            ASSERT_TRUE(cfg.finalize());

            Cache cache(cfg);
            cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION);
            cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION);
            cache.access(0x100, 4, false, TENSOR_TAG_ACTIVATION);
            cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION);
            cache.access(0x1000, 4, false, TENSOR_TAG_WEIGHT);
            cache.access(0x1080, 4, false, TENSOR_TAG_WEIGHT);
            cache.access(0x1100, 4, false, TENSOR_TAG_WEIGHT);
            cache.access(0x1000, 4, false, TENSOR_TAG_WEIGHT);
            cache.access(0x03E, 4, true, TENSOR_TAG_OUTPUT);

            const Stats& stats = cache.stats();
            EXPECT_EQ(
                stats.read_misses + stats.write_misses - stats.bypass_misses,
                stats.compulsory_misses + stats.conflict_misses +
                    stats.capacity_misses)
                << "policy=" << cfg.policy_name() << " split=" << split;
            if (split) {
                EXPECT_GT(stats.conflict_misses, 0ULL);
            }
        }
    }
}

TEST(CacheTest, StridePrefetcherMetrics) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 0;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_EQ(cache.stats().prefetches_useful, 0ULL);
    ASSERT_EQ(cache.stats().total_cycles, 6ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 3ULL);
    ASSERT_EQ(cache.stats().prefetch_late_uses, 0ULL);

    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_WEIGHT, 1));
    ASSERT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().read_misses, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 2ULL);
    ASSERT_EQ(cache.stats().prefetches_issued, 2ULL);
    ASSERT_EQ(cache.stats().prefetches_useful, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 320ULL);
    ASSERT_EQ(cache.stats().total_cycles, 8ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 3ULL);
    ASSERT_EQ(cache.stats().prefetch_late_uses, 0ULL);
    ASSERT_EQ(cache.stats().prefetch_lateness_cycles, 0ULL);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_accuracy() - 0.5) < 0.0001);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_coverage() - 0.25) < 0.0001);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_timeliness_cycles() - 1.0) < 0.0001);
    ASSERT_EQ(
        cache.stats().read_misses + cache.stats().write_misses,
        cache.stats().compulsory_misses + cache.stats().conflict_misses +
            cache.stats().capacity_misses);
    ASSERT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_useful, 1ULL);
}

TEST(CacheTest, LatePrefetchStallsOnDemand) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 10;
    cfg.dram_bandwidth_bytes_per_cycle = 8;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_EQ(cache.stats().total_cycles, 57ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 54ULL);

    ASSERT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_useful, 1ULL);
    ASSERT_EQ(cache.stats().prefetch_late_uses, 1ULL);
    ASSERT_EQ(cache.stats().prefetch_lateness_cycles, 7ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 61ULL);
    ASSERT_EQ(cache.stats().total_cycles, 65ULL);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_timeliness_cycles() + 7.0) < 0.0001);
}

TEST(CacheTest, PrefetchOverlapsTriggeringMissLatency) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 10;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().total_cycles, 36ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 33ULL);

    ASSERT_TRUE(cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_useful, 1ULL);
    ASSERT_EQ(cache.stats().prefetch_late_uses, 0ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 33ULL);
    ASSERT_EQ(cache.stats().total_cycles, 37ULL);
    ASSERT_TRUE(std::abs(cache.stats().prefetch_timeliness_cycles()) < 0.0001);
}

TEST(CacheTest, StridePrefetchSupportsNegativeStride) {
    CacheConfig cfg = small_cache_config();
    cfg.miss_penalty_cycles = 0;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x100, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x0C0, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_TRUE(cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_useful, 1ULL);
}

TEST(CacheTest, StrideChangeResetsPrediction) {
    CacheConfig cfg = small_cache_config();
    cfg.miss_penalty_cycles = 0;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_FALSE(cache.access(0 * 64, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_FALSE(cache.access(1 * 64, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_FALSE(cache.access(2 * 64, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);

    ASSERT_FALSE(cache.access(4 * 64, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_FALSE(cache.access(6 * 64, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 2ULL);
}

TEST(CacheTest, PrefetchTargetOverflowIsIgnored) {
    CacheConfig cfg = small_cache_config();
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    const uint64_t max_block = std::numeric_limits<uint64_t>::max() >> cfg.offset_bits;
    ASSERT_FALSE(cache.access((max_block - 2) << cfg.offset_bits, 1, false,
                              TENSOR_TAG_ACTIVATION));
    ASSERT_FALSE(cache.access((max_block - 1) << cfg.offset_bits, 1, false,
                              TENSOR_TAG_ACTIVATION));
    ASSERT_FALSE(cache.access(max_block << cfg.offset_bits, 1, false,
                              TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 0ULL);
}

TEST(CacheTest, StridePrefetchStreamsAreKeyedByCoreAndTensor) {
    CacheConfig cfg = small_cache_config();
    cfg.miss_penalty_cycles = 0;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    cache.access(0 * 64, 4, false, TENSOR_TAG_ACTIVATION, 0);
    cache.access(100 * 64, 4, false, TENSOR_TAG_ACTIVATION, 1);
    cache.access(10 * 64, 4, false, TENSOR_TAG_ACTIVATION, 0);
    cache.access(200 * 64, 4, false, TENSOR_TAG_WEIGHT, 0);
    cache.access(101 * 64, 4, false, TENSOR_TAG_ACTIVATION, 1);
    cache.access(20 * 64, 4, false, TENSOR_TAG_ACTIVATION, 0);
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);

    cache.access(201 * 64, 4, false, TENSOR_TAG_WEIGHT, 0);
    cache.access(202 * 64, 4, false, TENSOR_TAG_WEIGHT, 0);
    ASSERT_EQ(cache.stats().prefetches_issued, 2ULL);
}

TEST(CacheTest, PrefetchReservesBandwidthForDemand) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 0;
    cfg.dram_bandwidth_bytes_per_cycle = 8;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_TRUE(!cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(!cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().total_cycles, 27ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 24ULL);
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);

    ASSERT_TRUE(!cache.access(0x100, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().total_cycles, 43ULL);
    ASSERT_EQ(cache.stats().memory_stall_cycles, 39ULL);
}

TEST(CacheTest, EvictedPendingPrefetchIsNotUseful) {
    CacheConfig cfg;
    cfg.cache_size = 512;
    cfg.line_size = 64;
    cfg.associativity = 8;
    cfg.hit_latency_cycles = 1;
    cfg.miss_penalty_cycles = 1000;
    cfg.dram_bandwidth_bytes_per_cycle = 64;
    cfg.stride_prefetch_enabled = true;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    for (uint64_t block : {0ULL, 1ULL, 2ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL}) {
        ASSERT_TRUE(!cache.access(block * 64, 4, false, 0));
    }

    ASSERT_TRUE(cache.access(0x000, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(cache.access(0x040, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_TRUE(cache.access(0x080, 4, false, TENSOR_TAG_ACTIVATION));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_EQ(cache.stats().prefetches_useful, 0ULL);

    for (uint64_t block : {0ULL, 1ULL, 2ULL, 5ULL, 6ULL, 7ULL, 8ULL}) {
        ASSERT_TRUE(cache.access(block * 64, 4, false, 0));
    }
    ASSERT_TRUE(!cache.access(0x240, 4, false, 0));
    ASSERT_TRUE(!cache.access(0x0C0, 4, false, 0));
    ASSERT_EQ(cache.stats().prefetches_issued, 1ULL);
    ASSERT_EQ(cache.stats().prefetches_useful, 0ULL);
}

TEST(CacheTest, ZeroSizeAccess) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    ASSERT_THROW(cache.access(0x00, 0, false), std::invalid_argument);
    ASSERT_EQ(cache.stats().total_requests, 0ULL);
}

TEST(CacheTest, StrictUnsignedCliNumberParsing) {
    uint64_t value = 0;
    EXPECT_FALSE(parse_uint64_argument("2048abc", value));
    EXPECT_FALSE(parse_uint64_argument("-1", value));
    EXPECT_FALSE(parse_uint64_argument("", value));
    EXPECT_TRUE(parse_uint64_argument("2048", value));
    EXPECT_EQ(value, 2048ULL);

    CacheConfig invalid_assoc;
    invalid_assoc.cache_size = 256;
    invalid_assoc.line_size = 64;
    invalid_assoc.associativity = 0;
    EXPECT_FALSE(invalid_assoc.finalize());
}

TEST(CacheTest, CounterAddRejectsOverflow) {
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    EXPECT_EQ(cache_detail::checked_counter_add(max, 0), max);
    EXPECT_THROW(cache_detail::checked_counter_add(max, 1), std::overflow_error);
}

TEST(CacheTest, StatsCounterOverflowProtection) {
    CacheConfig cfg = small_cache_config();
    Cache cache(cfg);
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    CacheTestAccess::set_counter(cache, &Stats::read_misses, max);

    EXPECT_THROW(cache.access(0, 4, false), std::overflow_error);
    EXPECT_EQ(cache.stats().read_misses, max);
}

TEST(CacheTest, DramByteCounterOverflowProtection) {
    CacheConfig cfg = small_cache_config();
    Cache read_cache(cfg);
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    CacheTestAccess::set_counter(read_cache, &Stats::dram_bytes_read, max - 63);
    EXPECT_THROW(read_cache.access(0, 4, false), std::overflow_error);
    EXPECT_EQ(read_cache.stats().dram_bytes_read, max - 63);

    cfg.bypass_output = true;
    ASSERT_TRUE(cfg.finalize());
    Cache write_cache(cfg);
    CacheTestAccess::set_counter(write_cache, &Stats::dram_bytes_written, max);
    EXPECT_THROW(
        write_cache.access(0, 1, true, TENSOR_TAG_OUTPUT), std::overflow_error);
    EXPECT_EQ(write_cache.stats().dram_bytes_written, max);
}

TEST(CacheTest, CycleCounterOverflowProtection) {
    CacheConfig cfg = small_cache_config();
    const uint64_t max = std::numeric_limits<uint64_t>::max();

    Cache total_cycles_cache(cfg);
    CacheTestAccess::set_counter(total_cycles_cache, &Stats::total_cycles, max);
    EXPECT_THROW(total_cycles_cache.access(0, 4, false), std::overflow_error);
    EXPECT_EQ(total_cycles_cache.stats().total_cycles, max);

    Cache stall_cycles_cache(cfg);
    CacheTestAccess::set_counter(stall_cycles_cache, &Stats::memory_stall_cycles, max);
    EXPECT_THROW(stall_cycles_cache.access(0, 4, false), std::overflow_error);
    EXPECT_EQ(stall_cycles_cache.stats().memory_stall_cycles, max);
}

TEST(CacheTest, CacheLineBoundaries) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // Last byte of line 0
    ASSERT_TRUE(!cache.access(63, 1, false));

    // First byte of line 1
    ASSERT_TRUE(!cache.access(64, 1, false));

    // Access ending exactly at boundary
    ASSERT_TRUE(cache.access(60, 4, false));

    ASSERT_EQ(cache.stats().line_accesses, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 2ULL);
    ASSERT_EQ(cache.stats().split_accesses, 0ULL);
}

TEST(CacheTest, MultiLineAllMisses) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    ASSERT_TRUE(!cache.access(0x3C, 8, false));

    ASSERT_EQ(cache.stats().total_requests, 1ULL);
    ASSERT_EQ(cache.stats().line_accesses, 2ULL);
    ASSERT_EQ(cache.stats().split_accesses, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 2ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);
}

TEST(CacheTest, ReadWriteInteractions) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    // Read miss
    ASSERT_TRUE(!cache.access(0x00, 4, false));

    // Write hit
    ASSERT_TRUE(cache.access(0x04, 4, true));

    // Read hit
    ASSERT_TRUE(cache.access(0x08, 4, false));

    // Write hit
    ASSERT_TRUE(cache.access(0x0C, 4, true));

    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().write_misses, 0ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().write_hits, 2ULL);

    // One dirty line should be written during flush
    cache.flush();

    ASSERT_EQ(cache.stats().flushed_dirty_lines, 1ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 64ULL);
}

TEST(CacheTest, CleanEviction) {
    CacheConfig cfg;
    cfg.cache_size = 64;
    cfg.line_size = 64;
    cfg.associativity = 1;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x00, 4, false); // Clean line
    cache.access(0x40, 4, false); // Evicts clean line

    ASSERT_EQ(cache.stats().clean_evictions, 1ULL);
    ASSERT_EQ(cache.stats().dirty_evictions, 0ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 0ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 128ULL);
}

TEST(CacheTest, MultipleDirtyLinesFlush) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x00, 4, true);
    cache.access(0x40, 4, true);
    cache.access(0x80, 4, true);

    cache.flush();

    ASSERT_EQ(cache.stats().flushed_dirty_lines, 3ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 192ULL);

    // Flushing again must not write anything additional
    cache.flush();

    ASSERT_EQ(cache.stats().flushed_dirty_lines, 3ULL);
    ASSERT_EQ(cache.stats().dram_bytes_written, 192ULL);
}

TEST(CacheTest, FlushChargesMissLatencyOnceForMultipleDirtyLines) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    cfg.miss_penalty_cycles = 10;
    cfg.dram_bandwidth_bytes_per_cycle = 16;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    ASSERT_FALSE(cache.access(0x00, 4, true));
    ASSERT_FALSE(cache.access(0x40, 4, true));
    ASSERT_FALSE(cache.access(0x80, 4, true));

    const uint64_t cycles_before_flush = cache.stats().total_cycles;
    const uint64_t stalls_before_flush = cache.stats().memory_stall_cycles;
    cache.flush();

    EXPECT_EQ(cache.stats().total_cycles - cycles_before_flush, 22ULL);
    EXPECT_EQ(cache.stats().memory_stall_cycles - stalls_before_flush, 22ULL);
    EXPECT_EQ(cache.stats().dram_bytes_written, 192ULL);

    const uint64_t cycles_after_flush = cache.stats().total_cycles;
    cache.flush();
    EXPECT_EQ(cache.stats().total_cycles, cycles_after_flush);
}

TEST(CacheTest, FifoRepeatedHits) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    cfg.policy = ReplPolicy::FIFO;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x00, 4, false); // A inserted
    cache.access(0x40, 4, false); // B inserted

    cache.access(0x00, 4, false); // Hit A
    cache.access(0x00, 4, false); // Hit A again
    cache.access(0x00, 4, false); // Hit A again

    cache.access(0x80, 4, false); // Evicts A, not B

    ASSERT_TRUE(cache.access(0x40, 4, false));
    ASSERT_TRUE(!cache.access(0x00, 4, false));
}

TEST(CacheTest, FullyAssociativeBehavior) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 4;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x000, 4, false);
    cache.access(0x040, 4, false);
    cache.access(0x080, 4, false);
    cache.access(0x0C0, 4, false);

    // All four lines should coexist
    ASSERT_TRUE(cache.access(0x000, 4, false));
    ASSERT_TRUE(cache.access(0x040, 4, false));
    ASSERT_TRUE(cache.access(0x080, 4, false));
    ASSERT_TRUE(cache.access(0x0C0, 4, false));

    ASSERT_EQ(cache.stats().read_misses, 4ULL);
    ASSERT_EQ(cache.stats().read_hits, 4ULL);
}

TEST(CacheTest, MaxAddress) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    uint64_t addr = UINT64_MAX;

    ASSERT_TRUE(!cache.access(addr, 1, false));
    ASSERT_TRUE(cache.access(addr, 1, false));

    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_THROW(
        cache.access(0xFFFFFFFFFFFFFFFEULL, 4, false), std::overflow_error);
    ASSERT_EQ(cache.stats().total_requests, 2ULL);
}

TEST(CacheTest, AddressOverflowDoesNotUpdateAccessStats) {
    CacheConfig cfg = small_cache_config();
    Cache cache(cfg);
    EXPECT_THROW(
        cache.access(0xFFFFFFFFFFFFFFFEULL, 4, false), std::overflow_error);
    EXPECT_EQ(cache.stats().total_requests, 0ULL);
    EXPECT_EQ(cache.stats().split_accesses, 0ULL);
    EXPECT_EQ(cache.stats().line_accesses, 0ULL);
    EXPECT_EQ(cache.stats().read_misses, 0ULL);
    EXPECT_EQ(cache.stats().dram_bytes_read, 0ULL);
}

TEST(CacheTest, LargeAccess) {
    CacheConfig cfg;
    cfg.cache_size = 4096;
    cfg.line_size = 64;
    cfg.associativity = 4;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0, 256, false);

    ASSERT_EQ(cache.stats().total_requests, 1ULL);
    ASSERT_EQ(cache.stats().line_accesses, 4ULL);
    ASSERT_EQ(cache.stats().read_misses, 4ULL);
    ASSERT_EQ(cache.stats().dram_bytes_read, 256ULL);
}

TEST(CacheTest, StatisticsInvariants) {
    CacheConfig cfg;
    cfg.cache_size = 256;
    cfg.line_size = 64;
    cfg.associativity = 2;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);

    cache.access(0x00, 4, false);
    cache.access(0x04, 4, true);
    cache.access(0x40, 4, false);
    cache.access(0x80, 4, true);
    cache.access(0x00, 4, false);

    const Stats& s = cache.stats();

    ASSERT_EQ(
        s.line_accesses,
        s.read_hits + s.write_hits +
        s.read_misses + s.write_misses
    );

    ASSERT_EQ(
        s.read_misses + s.write_misses,
        s.compulsory_misses +
        s.conflict_misses +
        s.capacity_misses +
        s.bypass_misses
    );
}

TEST(CacheTest, RandomReproducibility) {
    CacheConfig cfg;
    cfg.cache_size = 128;
    cfg.line_size = 64;
    cfg.associativity = 2;
    cfg.policy = ReplPolicy::RANDOM;
    ASSERT_TRUE(cfg.finalize());

    Cache a(cfg);
    Cache b(cfg);

    uint64_t addresses[] = {
        0x00, 0x40, 0x80, 0xC0,
        0x100, 0x00, 0x40, 0x80
    };

    for (uint64_t addr : addresses) {
        a.access(addr, 4, false);
        b.access(addr, 4, false);
    }

    ASSERT_EQ(a.stats().read_hits, b.stats().read_hits);
    ASSERT_EQ(a.stats().read_misses, b.stats().read_misses);
    ASSERT_EQ(a.stats().clean_evictions, b.stats().clean_evictions);
}
