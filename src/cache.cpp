#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <list>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

enum class ReplPolicy { LRU, FIFO, RANDOM };
enum class OutputFormat { TEXT, JSON, CSV };

// ---- 16-Byte Binary Trace Record -------------------------------------------
#pragma pack(push, 1)
struct TraceEntry {
    uint64_t address;     // Bytes 0..7:   64-bit memory address[cite: 1]
    uint8_t  op;          // Byte  8:      0 = Read, 1 = Write[cite: 1]
    uint8_t  core_id;     // Byte  9:      Core identifier[cite: 1]
    uint16_t size;        // Bytes 10..11: Access size in bytes[cite: 1]
    uint32_t tensor_tag;  // Bytes 12..15: Tensor ID (0, 1, 2...)[cite: 1]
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
        if (!is_power_of_two(line_size) || associativity == 0) return false;
        if (cache_size % (line_size * associativity) != 0) return false;
        num_sets = cache_size / (line_size * associativity);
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

    double hit_rate() const {
        uint64_t total = read_hits + write_hits + read_misses + write_misses;
        return total == 0 ? 0.0 : static_cast<double>(read_hits + write_hits) / total;
    }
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
        uint64_t end_block = (address + size - 1) >> cfg_.offset_bits;

        if (end_block > start_block) {
            ++stats_.split_accesses;
        }

        bool all_hit = true;
        for (uint64_t blk = start_block; blk <= end_block; ++blk) {
            uint64_t line_addr = blk << cfg_.offset_bits;
            if (!access_single_line(line_addr, is_write)) {
                all_hit = false;
            }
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

        if (ln.valid) {
            if (ln.dirty) {
                ++stats_.dirty_evictions;
                stats_.dram_bytes_written += cfg_.line_size;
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
        return false;
    }

    CacheConfig cfg_;
    std::vector<CacheSet> sets_;
    ShadowFullyAssocLRU shadow_fa_;
    std::unordered_set<uint64_t> seen_blocks_;
    std::mt19937_64 rng_;
    uint64_t clock_ = 0;
    Stats stats_;
};

// ---- Output Formatters ------------------------------------------------------
void print_results(const CacheConfig& cfg, const Stats& s) {
    if (cfg.out_fmt == OutputFormat::JSON) {
        std::cout << std::fixed << std::setprecision(6)
                  << "{\n"
                  << "  \"trace\": \"" << cfg.trace_path << "\",\n"
                  << "  \"cache_size\": " << cfg.cache_size << ",\n"
                  << "  \"line_size\": " << cfg.line_size << ",\n"
                  << "  \"associativity\": " << cfg.associativity << ",\n"
                  << "  \"num_sets\": " << cfg.num_sets << ",\n"
                  << "  \"policy\": \"" << cfg.policy_name() << "\",\n"
                  << "  \"total_requests\": " << s.total_requests << ",\n"
                  << "  \"line_accesses\": " << s.line_accesses << ",\n"
                  << "  \"split_accesses\": " << s.split_accesses << ",\n"
                  << "  \"read_hits\": " << s.read_hits << ",\n"
                  << "  \"write_hits\": " << s.write_hits << ",\n"
                  << "  \"read_misses\": " << s.read_misses << ",\n"
                  << "  \"write_misses\": " << s.write_misses << ",\n"
                  << "  \"hit_rate\": " << s.hit_rate() << ",\n"
                  << "  \"compulsory_misses\": " << s.compulsory_misses << ",\n"
                  << "  \"conflict_misses\": " << s.conflict_misses << ",\n"
                  << "  \"capacity_misses\": " << s.capacity_misses << ",\n"
                  << "  \"clean_evictions\": " << s.clean_evictions << ",\n"
                  << "  \"dirty_evictions\": " << s.dirty_evictions << ",\n"
                  << "  \"flushed_dirty_lines\": " << s.flushed_dirty_lines << ",\n"
                  << "  \"dram_bytes_read\": " << s.dram_bytes_read << ",\n"
                  << "  \"dram_bytes_written\": " << s.dram_bytes_written << "\n"
                  << "}\n";
    } else if (cfg.out_fmt == OutputFormat::CSV) {
        if (cfg.csv_header) {
            std::cout << "trace,cache_size,line_size,associativity,num_sets,policy,"
                      << "total_requests,line_accesses,split_accesses,"
                      << "read_hits,write_hits,read_misses,write_misses,hit_rate,"
                      << "compulsory_misses,conflict_misses,capacity_misses,"
                      << "clean_evictions,dirty_evictions,flushed_dirty_lines,"
                      << "dram_bytes_read,dram_bytes_written\n";
        }
        std::cout << std::fixed << std::setprecision(6)
                  << cfg.trace_path << "," << cfg.cache_size << "," << cfg.line_size << ","
                  << cfg.associativity << "," << cfg.num_sets << "," << cfg.policy_name() << ","
                  << s.total_requests << "," << s.line_accesses << "," << s.split_accesses << ","
                  << s.read_hits << "," << s.write_hits << "," << s.read_misses << ","
                  << s.write_misses << "," << s.hit_rate() << ","
                  << s.compulsory_misses << "," << s.conflict_misses << "," << s.capacity_misses << ","
                  << s.clean_evictions << "," << s.dirty_evictions << "," << s.flushed_dirty_lines << ","
                  << s.dram_bytes_read << "," << s.dram_bytes_written << "\n";
    } else {
        std::cout << std::fixed << std::setprecision(2)
                  << "Config: " << cfg.cache_size << "B, " << cfg.line_size << "B line, "
                  << cfg.associativity << "-way (" << cfg.num_sets << " sets), " << cfg.policy_name() << "\n"
                  << "Requests: " << s.total_requests << " (line accesses: " << s.line_accesses
                  << ", splits: " << s.split_accesses << ")\n"
                  << "Hits: " << (s.read_hits + s.write_hits) << " (" << (s.hit_rate() * 100.0) << "%)"
                  << " [read=" << s.read_hits << ", write=" << s.write_hits << "]\n"
                  << "Misses: " << (s.read_misses + s.write_misses)
                  << " [read=" << s.read_misses << ", write=" << s.write_misses << "]\n"
                  << "3C Breakdown: compulsory=" << s.compulsory_misses
                  << ", conflict=" << s.conflict_misses
                  << ", capacity=" << s.capacity_misses << "\n"
                  << "Evictions: clean=" << s.clean_evictions
                  << ", dirty=" << s.dirty_evictions
                  << ", end-flushed=" << s.flushed_dirty_lines << "\n"
                  << "DRAM Traffic: read=" << s.dram_bytes_read << " B"
                  << ", written=" << s.dram_bytes_written << " B\n";
    }
}

// ---- CLI Parsing ------------------------------------------------------------
void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " --trace <file.bin> [options]\n"
              << "Options:\n"
              << "  --trace <path>       Path to 16-byte binary trace file (required)\n"
              << "  --size <bytes>       Total cache size in bytes (default: 32768)\n"
              << "  --line <bytes>       Cache line size in bytes (default: 64)\n"
              << "  --assoc <ways>       Set associativity (default: 8)\n"
              << "  --policy <name>      Replacement policy: lru | fifo | random (default: lru)\n"
              << "  --flush              Flush remaining dirty lines to DRAM at end of simulation\n"
              << "  --json               Output stats in JSON format\n"
              << "  --csv                Output stats in CSV format\n"
              << "  --no-header          Omit CSV header row\n"
              << "  --dump <N>           Print first N decoded trace entries to stderr for verification\n"
              << "  --help               Show this help message\n";
}

bool parse_args(int argc, char* argv[], CacheConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--trace" && i + 1 < argc) {
            cfg.trace_path = argv[++i];
        } else if (arg == "--size" && i + 1 < argc) {
            cfg.cache_size = std::stoull(argv[++i]);
        } else if (arg == "--line" && i + 1 < argc) {
            cfg.line_size = std::stoull(argv[++i]);
        } else if (arg == "--assoc" && i + 1 < argc) {
            cfg.associativity = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--policy" && i + 1 < argc) {
            std::string p = argv[++i];
            if (p == "lru" || p == "LRU") cfg.policy = ReplPolicy::LRU;
            else if (p == "fifo" || p == "FIFO") cfg.policy = ReplPolicy::FIFO;
            else if (p == "random" || p == "RANDOM") cfg.policy = ReplPolicy::RANDOM;
            else {
                std::cerr << "Error: Unknown replacement policy '" << p << "'\n";
                return false;
            }
        } else if (arg == "--flush") {
            cfg.flush_at_end = true;
        } else if (arg == "--json") {
            cfg.out_fmt = OutputFormat::JSON;
        } else if (arg == "--csv") {
            cfg.out_fmt = OutputFormat::CSV;
        } else if (arg == "--no-header") {
            cfg.csv_header = false;
        } else if (arg == "--dump" && i + 1 < argc) {
            cfg.dump_entries = std::stoull(argv[++i]);
        } else {
            std::cerr << "Error: Unknown or incomplete argument '" << arg << "'\n";
            print_usage(argv[0]);
            return false;
        }
    }
    return true;
}

int main(int argc, char* argv[]) {
    CacheConfig cfg;
    if (!parse_args(argc, argv, cfg)) return 1;

    if (cfg.trace_path.empty()) {
        std::cerr << "Error: --trace <file.bin> is required.\n";
        print_usage(argv[0]);
        return 1;
    }

    if (!cfg.finalize()) {
        std::cerr << "Error: Invalid cache geometry (must be powers of two, cache_size % (line_size * assoc) == 0).\n";
        return 1;
    }

    std::ifstream infile(cfg.trace_path, std::ios::binary);
    if (!infile) {
        std::cerr << "Error: Could not open trace file '" << cfg.trace_path << "'\n";
        return 1;
    }

    Cache cache(cfg);

    constexpr size_t CHUNK_SIZE = 65536;
    std::vector<TraceEntry> buffer(CHUNK_SIZE);
    uint64_t entries_seen = 0;

    while (infile) {
        infile.read(reinterpret_cast<char*>(buffer.data()), buffer.size() * sizeof(TraceEntry));
        std::streamsize bytes_read = infile.gcount();
        size_t num_entries = static_cast<size_t>(bytes_read) / sizeof(TraceEntry);

        for (size_t i = 0; i < num_entries; ++i) {
            const TraceEntry& entry = buffer[i];
            bool is_write = (entry.op == 1 || entry.op == 'W' || entry.op == 'w');

            if (entries_seen < cfg.dump_entries) {
                std::cerr << "[entry " << entries_seen << "] "
                          << (is_write ? "W" : "R")
                          << " addr=0x" << std::hex << entry.address << std::dec
                          << " size=" << entry.size
                          << " core=" << static_cast<int>(entry.core_id)
                          << " tag=" << entry.tensor_tag << "\n";
            }
            ++entries_seen;

            cache.access(entry.address, entry.size, is_write);
        }
    }

    if (cfg.flush_at_end) {
        cache.flush();
    }

    print_results(cfg, cache.stats());
    return 0;
}
