// FusionEqual4 stream merger: weighted fair interleaving with exact dedup and
// checkpoint hit accounting.  Four candidate streams are read lazily:
//   0 open-vocab Markov-PCFG (member C)
//   1 closed-vocab Markov-PCFG (member C baseline)
//   2 LearnedAffix (Ding branch mechanism, ported)
//   3 OMEN-style character Markov (Ding branch mechanism, reimplemented)
//
// Usage:
//   fusion_merge.exe RESULT.json MERGED.txt BUDGET TESTDIR
//       OPEN CLOSED AFFIX OMEN
//       START:w0,w1,w2,w3 [START:w0,w1,w2,w3 ...]
//
// A phase applies from its START-th accepted (unique) guess until the next
// phase.  Within a phase streams are selected by normalized next rank
// (rank_i / weight_i), i.e. weighted round-robin.  Duplicate candidates are
// skipped (not charged to the budget), unlike FusionEqual3's raw round-robin.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
constexpr int kStreams = 4;
const char* kNames[kStreams] = {"open_vocab", "closed_vocab", "learned_affix", "omen_style"};
const std::uint64_t kCheckpoints[] = {1'000'000ULL, 10'000'000ULL, 100'000'000ULL};

std::uint64_t mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
std::uint64_t hash_string(std::string_view value) {
    std::uint64_t h = 0x243f6a8885a308d3ULL;
    for (unsigned char c : value) h = mix64(h ^ c);
    return h;
}

struct Stream {
    std::ifstream input;
    std::string current;
    bool active{false};
    std::uint64_t raw_lines{0};
    std::uint64_t accepted{0};
    std::uint64_t phase_accepted{0};
};

bool advance(Stream& stream) {
    if (!stream.input) { stream.active = false; return false; }
    if (!std::getline(stream.input, stream.current)) { stream.active = false; return false; }
    if (!stream.current.empty() && stream.current.back() == '\r') stream.current.pop_back();
    ++stream.raw_lines;
    stream.active = true;
    return true;
}

struct Phase { std::uint64_t start; std::array<double, kStreams> weights; };
struct Targets {
    std::unordered_map<std::string, std::uint8_t> map;
    std::uint64_t count = 0;
};
Targets load_targets(const std::string& directory) {
    static const char* names[] = {"rockyou_test.txt", "000webhost_test.txt", "taobao_test.txt", "libero_test.txt"};
    Targets targets;
    targets.map.reserve(450'000);
    for (int index = 0; index < 4; ++index) {
        std::ifstream input(directory + "/" + names[index], std::ios::binary);
        if (!input) throw std::runtime_error("cannot open test file");
        std::string password;
        std::uint64_t count = 0;
        while (std::getline(input, password)) {
            if (!password.empty() && password.back() == '\r') password.pop_back();
            targets.map[password] |= static_cast<std::uint8_t>(1U << index);
            ++count;
        }
        if (count != 100000) throw std::runtime_error("unexpected test rows");
        targets.count += count;
    }
    return targets;
}
std::vector<Phase> parse_phases(const std::vector<std::string>& args) {
    std::vector<Phase> phases;
    for (const auto& arg : args) {
        auto colon = arg.find(':');
        if (colon == std::string::npos) throw std::runtime_error("bad phase");
        Phase phase;
        phase.start = std::stoull(arg.substr(0, colon));
        std::string weights = arg.substr(colon + 1);
        std::stringstream stream(weights);
        std::string item;
        int i = 0;
        while (std::getline(stream, item, ',')) {
            if (i >= kStreams) throw std::runtime_error("too many weights");
            phase.weights[i++] = std::stod(item);
        }
        if (i != kStreams) throw std::runtime_error("need four weights");
        phases.push_back(phase);
    }
    std::sort(phases.begin(), phases.end(), [](const Phase& a, const Phase& b) { return a.start < b.start; });
    if (phases.empty() || phases.front().start != 0) throw std::runtime_error("first phase must start at 0");
    return phases;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 10) {
            std::cerr << "usage: fusion_merge RESULT MERGED BUDGET TESTDIR OPEN CLOSED AFFIX OMEN PHASE...\n";
            return 2;
        }
        const std::string result_path = argv[1];
        const std::string merged_path = argv[2];
        const std::uint64_t budget = std::stoull(argv[3]);
        const std::string test_directory = argv[4];
        std::array<std::string, kStreams> paths;
        for (int i = 0; i < kStreams; ++i) paths[i] = argv[5 + i];
        std::vector<std::string> phase_args;
        for (int i = 5 + kStreams; i < argc; ++i) phase_args.emplace_back(argv[i]);
        const auto phases = parse_phases(phase_args);
        const auto targets = load_targets(test_directory);

        std::array<std::unique_ptr<Stream>, kStreams> streams;
        for (int i = 0; i < kStreams; ++i) {
            streams[i] = std::make_unique<Stream>();
            if (paths[i] != "-") {
                streams[i]->input.open(paths[i], std::ios::binary);
                if (!streams[i]->input) throw std::runtime_error("cannot open stream " + paths[i]);
                advance(*streams[i]);
            }
        }
        std::ofstream merged;
        if (merged_path != "-") {
            merged.open(merged_path, std::ios::binary);
            if (!merged) throw std::runtime_error("cannot open merged output");
        }
        std::unordered_set<std::uint64_t> seen;
        seen.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(budget, 110'000'000ULL)));
        std::array<std::uint64_t, kStreams> accepted_by_stream{};
        std::array<std::uint64_t, 4> hits{};
        std::uint64_t accepted = 0, duplicates = 0;
        std::size_t checkpoint_index = 0;
        std::vector<std::string> checkpoint_json;
        std::size_t phase_index = 0;
        const auto started = std::chrono::steady_clock::now();
        while (accepted < budget) {
            while (phase_index + 1 < phases.size() && accepted >= phases[phase_index + 1].start) {
                ++phase_index;
                for (auto& stream : streams) stream->phase_accepted = 0;
            }
            const auto& weights = phases[phase_index].weights;
            int chosen = -1;
            double best_priority = std::numeric_limits<double>::infinity();
            for (int i = 0; i < kStreams; ++i) {
                if (!streams[i]->active || weights[i] <= 0.0) continue;
                const double priority = (static_cast<double>(streams[i]->phase_accepted) + 1.0) / weights[i];
                if (priority < best_priority) {
                    best_priority = priority;
                    chosen = i;
                }
            }
            if (chosen < 0) break;
            Stream& stream = *streams[chosen];
            const std::uint64_t hash = hash_string(stream.current);
            const bool inserted = seen.insert(hash).second;
            if (inserted) {
                ++accepted;
                ++stream.accepted;
                ++stream.phase_accepted;
                ++accepted_by_stream[chosen];
                if (!merged_path.empty() && merged_path != "-") {
                    merged.write(stream.current.data(), static_cast<std::streamsize>(stream.current.size()));
                    merged.put('\n');
                }
                const auto found = targets.map.find(stream.current);
                if (found != targets.map.end()) {
                    for (int i = 0; i < 4; ++i)
                        if (found->second & (1U << i)) ++hits[i];
                }
                if (checkpoint_index < std::size(kCheckpoints) && accepted == kCheckpoints[checkpoint_index]) {
                    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                    std::ostringstream line;
                    line << "{\"budget\":" << accepted << ",\"hits\":[" << hits[0] << "," << hits[1]
                         << "," << hits[2] << "," << hits[3] << "],\"same_site_mean_pct\":"
                         << (100.0 * (hits[0] + hits[1]) / 2.0 / 100000.0)
                         << ",\"cross_site_mean_pct\":"
                         << (100.0 * (hits[2] + hits[3]) / 2.0 / 100000.0)
                         << ",\"all_eight_mean_pct\":"
                         << (100.0 * (hits[0] + hits[1] + hits[2] + hits[3]) / 4.0 / 100000.0)
                         << ",\"seconds\":" << seconds << ",\"stream_accepted\":["
                         << accepted_by_stream[0] << "," << accepted_by_stream[1] << ","
                         << accepted_by_stream[2] << "," << accepted_by_stream[3] << "]}";
                    checkpoint_json.push_back(line.str());
                    std::cerr << "CHECKPOINT " << line.str() << "\n";
                    std::cerr.flush();
                    ++checkpoint_index;
                }
            } else {
                ++duplicates;
            }
            advance(stream);
        }
        if (merged_path != "-") merged.flush();
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::ofstream result(result_path, std::ios::binary);
        if (!result) throw std::runtime_error("cannot open result");
        result << "{\n  \"method\": \"FusionEqual4\",\n  \"budget\": " << budget
               << ",\n  \"accepted_unique\": " << accepted << ",\n  \"duplicates_skipped\": " << duplicates
               << ",\n  \"elapsed_seconds\": " << elapsed << ",\n  \"stream_names\": [\"open_vocab\", \"closed_vocab\", \"learned_affix\", \"omen_style\"]"
               << ",\n  \"raw_lines_read\": [";
        for (int i = 0; i < kStreams; ++i) result << (i ? "," : "") << streams[i]->raw_lines;
        result << "],\n  \"accepted_by_stream\": [";
        for (int i = 0; i < kStreams; ++i) result << (i ? "," : "") << accepted_by_stream[i];
        result << "],\n  \"phases\": [";
        for (std::size_t i = 0; i < phases.size(); ++i) {
            result << (i ? "," : "") << "{\"start\":" << phases[i].start << ",\"weights\":[";
            for (int j = 0; j < kStreams; ++j) result << (j ? "," : "") << phases[i].weights[j];
            result << "]}";
        }
        result << "],\n  \"checkpoints\": [\n";
        for (std::size_t i = 0; i < checkpoint_json.size(); ++i)
            result << (i ? ",\n" : "") << "    " << checkpoint_json[i];
        result << "\n  ],\n  \"final_hits\": [" << hits[0] << "," << hits[1] << "," << hits[2] << "," << hits[3]
               << "]\n}\n";
        result.flush();
        std::cerr << "done accepted=" << accepted << " duplicates=" << duplicates << " seconds=" << elapsed << "\n";
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
