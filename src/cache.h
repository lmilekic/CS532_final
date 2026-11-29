#ifndef CACHE_H
#define CACHE_H

#include <cstdint>
#include <limits>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <list>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

inline std::string json_escape(const std::string& value) {
    std::string escaped;
    const char hex[] = "0123456789abcdef";
    for (unsigned char ch : value) {
        switch (ch) {
            case '"': escaped += "\\\""; break;
            case '\\': escaped += "\\\\"; break;
            case '\b': escaped += "\\b"; break;
            case '\f': escaped += "\\f"; break;
            case '\n': escaped += "\\n"; break;
            case '\r': escaped += "\\r"; break;
            case '\t': escaped += "\\t"; break;
            default:
                if (ch < 0x20) {
                    escaped += "\\u00";
                    escaped += hex[ch >> 4];
                    escaped += hex[ch & 0x0f];
                } else {
                    escaped += static_cast<char>(ch);
                }
        }
    }
    return escaped;
}

inline std::string csv_escape(const std::string& value) {
    std::string escaped = "\"";
    for (char ch : value) {
        if (ch == '"') escaped += '"';
        escaped += ch;
    }
    escaped += '"';
    return escaped;
}

enum class ReplPolicy { LRU, FIFO, RANDOM };
enum class OutputFormat { TEXT, JSON, CSV };

// ---- 16-Byte Binary Trace Record -------------------------------------------
#pragma pack(push, 1)
struct TraceEntry {
    uint64_t address;     // Bytes 0..7:   64-bit memory address
    uint8_t  op;          // Byte  8:      0 = Read, 1 = Write
    uint8_t  core_id;     // Byte  9:      Core identifier
    uint16_t size;        // Bytes 10..11: Access size in bytes
    uint32_t tensor_tag;  // Bytes 12..15: Tensor ID (0, 1, 2...)
};
#pragma pack(pop)
static_assert(sizeof(TraceEntry) == 16, "TraceEntry must be exactly 16 bytes");

// ---- Safe Bitmask Helper (avoids 1ULL << 64 UB) ----------------------------
inline uint64_t make_mask(uint32_t bits) {
    if (bits == 0) return 0ULL;
    if (bits >= 64) return ~0ULL;
    return (1ULL << bits) - 1ULL;
}

// ---- Config + decode --------------------------------------------------------
struct CacheConfig {
    uint64_t cache_size = 32768;
    uint64_t line_size = 64;
    uint32_t associativity = 8;
    uint64_t hit_latency_cycles = 1;
    uint64_t miss_penalty_cycles = 100;
    uint64_t dram_bandwidth_bytes_per_cycle = 16;
    ReplPolicy policy = ReplPolicy::LRU;
    bool flush_at_end = false;

    std::string trace_path = "";
    OutputFormat out_fmt = OutputFormat::TEXT;
    bool csv_header = true;
    uint64_t dump_entries = 0;

    uint64_t num_sets = 0;
    uint32_t offset_bits = 0;
    uint32_t index_bits = 0;

    static uint32_t log2_of(uint64_t x) {
        uint32_t n = 0;
        while (x > 1) { x >>= 1; ++n; }
        return n;
    }
    static bool is_power_of_two(uint64_t x) { return x != 0 && (x & (x - 1)) == 0; }

    bool finalize() {
        if (!is_power_of_two(cache_size) || !is_power_of_two(line_size) ||
            associativity == 0 || !is_power_of_two(associativity)) {
            return false;
        }
        if (hit_latency_cycles == 0 || dram_bandwidth_bytes_per_cycle == 0) return false;
        if (line_size > std::numeric_limits<uint64_t>::max() / associativity) return false;
        uint64_t set_lines = line_size * associativity;
        if (cache_size < set_lines || cache_size % set_lines != 0) return false;
        num_sets = cache_size / set_lines;
        if (!is_power_of_two(num_sets)) return false;
        offset_bits = log2_of(line_size);
        index_bits = log2_of(num_sets);
        return true;
    }

    const char* policy_name() const {
        switch (policy) {
            case ReplPolicy::LRU:    return "LRU";
            case ReplPolicy::FIFO:   return "FIFO";
            case ReplPolicy::RANDOM: return "RANDOM";
        }
        return "UNKNOWN";
    }
};

struct DecodedAddress { uint64_t tag, index, offset, block_addr; };

DecodedAddress decode(uint64_t address, const CacheConfig& cfg) {
    DecodedAddress d;
    d.offset = address & make_mask(cfg.offset_bits);
    d.index = (address >> cfg.offset_bits) & make_mask(cfg.index_bits);
    uint32_t tag_shift = cfg.offset_bits + cfg.index_bits;
    d.tag = (tag_shift >= 64) ? 0ULL : (address >> tag_shift);
    d.block_addr = (cfg.offset_bits >= 64) ? 0ULL : (address >> cfg.offset_bits);
    return d;
}

// ---- Shadow Fully-Associative LRU Cache (for 3C classification) ------------
class ShadowFullyAssocLRU {
public:
    explicit ShadowFullyAssocLRU(size_t total_lines) : capacity_(total_lines) {}

    bool access(uint64_t block_addr) {
        if (capacity_ == 0) return false;
        auto it = map_.find(block_addr);
        if (it != map_.end()) {
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
            return true;
        }
        if (lru_list_.size() >= capacity_) {
            uint64_t victim = lru_list_.back();
            lru_list_.pop_back();
            map_.erase(victim);
        }
        lru_list_.push_front(block_addr);
        map_[block_addr] = lru_list_.begin();
        return false;
    }

private:
    size_t capacity_;
    std::list<uint64_t> lru_list_;
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> map_;
};

// ---- Counters ---------------------------------------------------------------
struct Stats {
    uint64_t total_requests = 0;
    uint64_t request_hits = 0;
    uint64_t request_misses = 0;
    uint64_t line_accesses = 0;
    uint64_t split_accesses = 0;

    uint64_t read_hits = 0, write_hits = 0;
    uint64_t read_misses = 0, write_misses = 0;

    // 3C Miss Classification
    uint64_t compulsory_misses = 0;
    uint64_t capacity_misses = 0;
    uint64_t conflict_misses = 0;

    uint64_t clean_evictions = 0;
    uint64_t dirty_evictions = 0;
    uint64_t flushed_dirty_lines = 0;
    uint64_t dram_bytes_read = 0;
    uint64_t dram_bytes_written = 0;
    uint64_t total_cycles = 0;
    uint64_t memory_stall_cycles = 0;

    // Hit rate across individual cache-line accesses.
    double line_hit_rate() const {
        uint64_t total = read_hits + write_hits + read_misses + write_misses;
        return total == 0 ? 0.0 : static_cast<double>(read_hits + write_hits) / total;
    }

    // Kept as a source-compatible alias; this is also a line-based rate.
    double hit_rate() const { return line_hit_rate(); }
};

// ---- One cache line ---------------------------------------------------------
struct CacheLine {
    uint64_t tag = 0;
    bool valid = false;
    bool dirty = false;
    uint64_t lru_counter = 0;
    uint64_t fifo_stamp = 0;
};

// ---- One set ----------------------------------------------------------------
class CacheSet {
public:
    explicit CacheSet(uint32_t ways) : lines_(ways) {}

    int find(uint64_t tag) const {
        for (size_t way = 0; way < lines_.size(); ++way)
            if (lines_[way].valid && lines_[way].tag == tag) return (int)way;
        return -1;
    }

    int pick_victim(ReplPolicy policy, std::mt19937_64& rng) const {
        for (size_t way = 0; way < lines_.size(); ++way)
            if (!lines_[way].valid) return (int)way;
        if (policy == ReplPolicy::RANDOM) return (int)(rng() % lines_.size());

        int victim = 0;
        for (size_t way = 1; way < lines_.size(); ++way) {
            uint64_t cand = (policy == ReplPolicy::LRU) ? lines_[way].lru_counter : lines_[way].fifo_stamp;
            uint64_t best = (policy == ReplPolicy::LRU) ? lines_[victim].lru_counter : lines_[victim].fifo_stamp;
            if (cand < best) victim = (int)way;
        }
        return victim;
    }

    CacheLine& at(int way) { return lines_[way]; }
    const CacheLine& at(int way) const { return lines_[way]; }
    size_t num_ways() const { return lines_.size(); }

private:
    std::vector<CacheLine> lines_;
};

// ---- The whole cache --------------------------------------------------------
class Cache {
public:
    explicit Cache(const CacheConfig& cfg)
        : cfg_(cfg),
          sets_(cfg.num_sets, CacheSet(cfg.associativity)),
          shadow_fa_(cfg.cache_size / cfg.line_size),
          rng_(42) {}

    bool access(uint64_t address, uint32_t size, bool is_write) {
        if (size == 0) size = 1;
        ++stats_.total_requests;

        uint64_t start_block = address >> cfg_.offset_bits;
        uint64_t last_address = address;
        if (static_cast<uint64_t>(size - 1) > std::numeric_limits<uint64_t>::max() - address) {
            last_address = std::numeric_limits<uint64_t>::max();
        } else {
            last_address += static_cast<uint64_t>(size - 1);
        }
        uint64_t end_block = last_address >> cfg_.offset_bits;

        if (end_block > start_block) {
            ++stats_.split_accesses;
        }

        bool all_hit = true;
        for (uint64_t blk = start_block;; ++blk) {
            uint64_t line_addr = blk << cfg_.offset_bits;
            if (!access_single_line(line_addr, is_write)) {
                all_hit = false;
            }
            if (blk == end_block) break;
        }
        if (all_hit) {
            ++stats_.request_hits;
        } else {
            ++stats_.request_misses;
        }
        return all_hit;
    }

    void flush() {
        for (auto& set : sets_) {
            for (size_t w = 0; w < set.num_ways(); ++w) {
                CacheLine& ln = set.at((int)w);
                if (ln.valid && ln.dirty) {
                    ++stats_.flushed_dirty_lines;
                    stats_.dram_bytes_written += cfg_.line_size;
                    account_memory_stall(cfg_.line_size, cfg_.miss_penalty_cycles);
                    ln.dirty = false;
                }
            }
        }
    }

    const Stats& stats() const { return stats_; }

private:
    bool access_single_line(uint64_t line_aligned_addr, bool is_write) {
        ++clock_;
        ++stats_.line_accesses;
        stats_.total_cycles = checked_cycle_add(stats_.total_cycles, cfg_.hit_latency_cycles);

        DecodedAddress d = decode(line_aligned_addr, cfg_);
        CacheSet& set = sets_[d.index];

        bool hit_in_fa = shadow_fa_.access(d.block_addr);
        bool first_time_seen = seen_blocks_.insert(d.block_addr).second;

        int way = set.find(d.tag);

        // ---- HIT ----
        if (way >= 0) {
            CacheLine& ln = set.at(way);
            ln.lru_counter = clock_;
            if (is_write) {
                ln.dirty = true;
                ++stats_.write_hits;
            } else {
                ++stats_.read_hits;
            }
            return true;
        }

        // ---- MISS ----
        if (is_write) ++stats_.write_misses; else ++stats_.read_misses;

        if (first_time_seen) {
            ++stats_.compulsory_misses;
        } else if (hit_in_fa) {
            ++stats_.conflict_misses;
        } else {
            ++stats_.capacity_misses;
        }

        int victim = set.pick_victim(cfg_.policy, rng_);
        CacheLine& ln = set.at(victim);
        uint64_t transfer_bytes = cfg_.line_size;

        if (ln.valid) {
            if (ln.dirty) {
                ++stats_.dirty_evictions;
                stats_.dram_bytes_written += cfg_.line_size;
                transfer_bytes = checked_cycle_add(transfer_bytes, cfg_.line_size);
            } else {
                ++stats_.clean_evictions;
            }
        }

        stats_.dram_bytes_read += cfg_.line_size;
        ln.tag = d.tag;
        ln.valid = true;
        ln.dirty = is_write;
        ln.lru_counter = clock_;
        ln.fifo_stamp = clock_;
        account_memory_stall(transfer_bytes, cfg_.miss_penalty_cycles);
        return false;
    }

    static uint64_t checked_cycle_add(uint64_t value, uint64_t increment) {
        if (increment > std::numeric_limits<uint64_t>::max() - value) {
            throw std::overflow_error("simulated cycle count overflow");
        }
        return value + increment;
    }

    void account_memory_stall(uint64_t bytes, uint64_t latency_cycles) {
        const uint64_t request_cycle = stats_.total_cycles;
        const uint64_t queue_start = dram_available_cycle_ > request_cycle
            ? dram_available_cycle_
            : request_cycle;
        const uint64_t bandwidth = cfg_.dram_bandwidth_bytes_per_cycle;
        const uint64_t transfer_cycles = bytes / bandwidth + (bytes % bandwidth != 0);
        const uint64_t transfer_end = checked_cycle_add(queue_start, transfer_cycles);
        const uint64_t completion_cycle = checked_cycle_add(transfer_end, latency_cycles);

        stats_.memory_stall_cycles = checked_cycle_add(
            stats_.memory_stall_cycles, completion_cycle - request_cycle);
        stats_.total_cycles = completion_cycle;
        dram_available_cycle_ = transfer_end;
    }

    CacheConfig cfg_;
    std::vector<CacheSet> sets_;
    ShadowFullyAssocLRU shadow_fa_;
    std::unordered_set<uint64_t> seen_blocks_;
    std::mt19937_64 rng_;
    uint64_t clock_ = 0;
    uint64_t dram_available_cycle_ = 0;
    Stats stats_;
};

#endif // CACHE_H
