#include "../src/cache.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Lightweight test assertion macro with line numbers
#define ASSERT_EQ(actual, expected)                                                      \
    do {                                                                                 \
        auto _a = (actual);                                                              \
        auto _e = (expected);                                                            \
        if (_a != _e) {                                                                  \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " -> Expected "     \
                      << _e << ", got " << _a << "\n";                                   \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define ASSERT_TRUE(cond)                                                                \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " -> Condition '"   \
                      << #cond << "' failed\n";                                          \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

// 1. Config & Bitmask Edge Cases
void test_config_and_decode() {
    CacheConfig bad1;
    bad1.cache_size = 300; // Not power of two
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

    DecodedAddress d = decode(0x123456789ABCDEF0ULL, fa);
    ASSERT_EQ(d.offset, 0x30ULL);
    ASSERT_EQ(d.index, 0ULL);
    ASSERT_EQ(d.block_addr, 0x123456789ABCDEF0ULL >> 6);

    // Safe 64-bit mask edge cases
    ASSERT_EQ(make_mask(0), 0ULL);
    ASSERT_EQ(make_mask(64), ~0ULL);
    ASSERT_EQ(make_mask(6), 0x3FULL);
}

void test_output_path_escaping() {
    ASSERT_EQ(json_escape("a\"b\\c\n\t"), "a\\\"b\\\\c\\n\\t");
    ASSERT_EQ(json_escape(std::string("x") + char(1) + "y"), "x\\u0001y");
    ASSERT_EQ(csv_escape("a,b\"c"), "\"a,b\"\"c\"");
    ASSERT_EQ(csv_escape("plain"), "\"plain\"");
}

// 2. Replacement Policies: LRU vs. FIFO
void test_replacement_policies() {
    // 128B cache, 64B line, 2-way => 1 set (2 ways total)
    auto run_policy = [](ReplPolicy pol) {
        CacheConfig cfg;
        cfg.cache_size = 128;
        cfg.line_size = 64;
        cfg.associativity = 2;
        cfg.policy = pol;
        ASSERT_TRUE(cfg.finalize());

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
void test_writeback_and_flush() {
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

// 4. Multi-Byte Unaligned / Line-Crossing Accesses
void test_line_crossing_splits() {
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
void test_3c_classification() {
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
void test_binary_trace_ingestion() {
    ASSERT_EQ(sizeof(TraceEntry), 16ULL);

    const std::string tmp_file = "ut_temp_trace.bin";
    {
        std::ofstream out(tmp_file, std::ios::binary);
        TraceEntry entries[3] = {
            {0, 0, 0, 4, 0x10000000ULL}, // Read  A[0]
            {0, 0, 0, 4, 0x10000004ULL}, // Read  A[1] (same 64B line -> hit)
            {64, 1, 0, 4, 0x30000000ULL}, // Write C[0] (write miss)
        };
        out.write(reinterpret_cast<const char*>(entries), sizeof(entries));
    }

    CacheConfig cfg;
    cfg.cache_size = 1024;
    cfg.line_size = 64;
    cfg.associativity = 4;
    ASSERT_TRUE(cfg.finalize());

    Cache cache(cfg);
    std::ifstream in(tmp_file, std::ios::binary);
    TraceEntry e;
    while (in.read(reinterpret_cast<char*>(&e), sizeof(TraceEntry))) {
        cache.access(e.address, e.size, e.op == 1);
    }
    in.close();
    std::remove(tmp_file.c_str());

    ASSERT_EQ(cache.stats().total_requests, 3ULL);
    ASSERT_EQ(cache.stats().read_hits, 1ULL);
    ASSERT_EQ(cache.stats().read_misses, 1ULL);
    ASSERT_EQ(cache.stats().write_misses, 1ULL);
    ASSERT_EQ(cache.stats().compulsory_misses, 2ULL);
}

int main() {
    test_config_and_decode();
    test_output_path_escaping();
    test_replacement_policies();
    test_writeback_and_flush();
    test_line_crossing_splits();
    test_3c_classification();
    test_binary_trace_ingestion();

    std::cout << "All 7 cache unit tests passed!\n";
    return 0;
}
