#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

constexpr std::size_t kMaxSegments = 32;
constexpr std::uint64_t kCheckpoints[] = {1'000'000ULL, 10'000'000ULL, 100'000'000ULL};

template <typename T>
T read_value(std::ifstream& input) {
    T value{};
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("truncated model file");
    }
    return value;
}

struct Segment {
    std::string text;
    double log_probability{};
};

struct Key {
    std::uint8_t class_id{};
    std::uint8_t length{};
    std::vector<Segment> segments;
};

struct Structure {
    double log_prior{};
    std::vector<std::uint16_t> keys;
};

struct Model {
    std::vector<Key> keys;
    std::vector<Structure> structures;
};

Model load_model(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open model file: " + path);
    }
    char magic[4]{};
    input.read(magic, sizeof(magic));
    if (!input || std::memcmp(magic, "MPC1", 4) != 0) {
        throw std::runtime_error("invalid model file header");
    }

    Model model;
    const auto key_count = read_value<std::uint32_t>(input);
    model.keys.reserve(key_count);
    for (std::uint32_t i = 0; i < key_count; ++i) {
        Key key;
        key.class_id = read_value<std::uint8_t>(input);
        key.length = read_value<std::uint8_t>(input);
        const auto segment_count = read_value<std::uint32_t>(input);
        key.segments.reserve(segment_count);
        for (std::uint32_t j = 0; j < segment_count; ++j) {
            Segment segment;
            segment.text.resize(key.length);
            input.read(segment.text.data(), key.length);
            if (!input) {
                throw std::runtime_error("truncated segment vocabulary");
            }
            segment.log_probability = read_value<double>(input);
            key.segments.push_back(std::move(segment));
        }
        model.keys.push_back(std::move(key));
    }

    const auto structure_count = read_value<std::uint32_t>(input);
    model.structures.reserve(structure_count);
    for (std::uint32_t i = 0; i < structure_count; ++i) {
        Structure structure;
        structure.log_prior = read_value<double>(input);
        const auto segment_count = read_value<std::uint8_t>(input);
        if (segment_count == 0 || segment_count > kMaxSegments) {
            throw std::runtime_error("unsupported structure segment count");
        }
        structure.keys.reserve(segment_count);
        for (std::uint8_t j = 0; j < segment_count; ++j) {
            const auto key_id = read_value<std::uint16_t>(input);
            if (key_id >= model.keys.size()) {
                throw std::runtime_error("invalid key id in structure");
            }
            structure.keys.push_back(key_id);
        }
        model.structures.push_back(std::move(structure));
    }
    return model;
}

struct StringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view value) const noexcept {
        return std::hash<std::string_view>{}(value);
    }
    std::size_t operator()(const std::string& value) const noexcept {
        return (*this)(std::string_view(value));
    }
};

struct StringEqual {
    using is_transparent = void;
    bool operator()(std::string_view left, std::string_view right) const noexcept {
        return left == right;
    }
};

using Targets = std::unordered_map<std::string, std::uint8_t, StringHash, StringEqual>;

Targets load_targets(const std::string& directory) {
    static const char* names[] = {
        "rockyou_test.txt",
        "000webhost_test.txt",
        "taobao_test.txt",
        "libero_test.txt",
    };
    Targets targets;
    targets.max_load_factor(0.70F);
    targets.reserve(450'000);
    for (std::uint8_t index = 0; index < 4; ++index) {
        const std::string path = directory + "\\" + names[index];
        std::ifstream input(path, std::ios::binary);
        if (!input) {
            throw std::runtime_error("cannot open test file: " + path);
        }
        std::string password;
        std::uint64_t count = 0;
        while (std::getline(input, password)) {
            if (!password.empty() && password.back() == '\r') {
                password.pop_back();
            }
            targets[password] |= static_cast<std::uint8_t>(1U << index);
            ++count;
        }
        if (count != 100'000) {
            throw std::runtime_error(
                std::string("expected 100000 test records in ") + names[index]
            );
        }
    }
    return targets;
}

struct Node {
    double score{};
    std::array<std::uint32_t, kMaxSegments> indices{};
    std::uint8_t dimensions{};
};

struct NodeCompare {
    bool operator()(const Node& left, const Node& right) const noexcept {
        if (left.score != right.score) {
            return left.score < right.score;
        }
        return std::lexicographical_compare(
            right.indices.begin(), right.indices.begin() + right.dimensions,
            left.indices.begin(), left.indices.begin() + left.dimensions
        );
    }
};

struct Cursor {
    const Structure* structure{};
    const std::vector<Key>* keys{};
    std::priority_queue<Node, std::vector<Node>, NodeCompare> pending;

    Cursor(const Structure* structure_value, const std::vector<Key>* keys_value)
        : structure(structure_value), keys(keys_value) {
        Node first;
        first.dimensions = static_cast<std::uint8_t>(structure->keys.size());
        first.score = structure->log_prior;
        for (const auto key_id : structure->keys) {
            const auto& vocabulary = (*keys)[key_id].segments;
            if (vocabulary.empty()) {
                throw std::runtime_error("empty segment vocabulary");
            }
            first.score += vocabulary.front().log_probability;
        }
        pending.push(first);
    }

    bool next(Node& result) {
        if (pending.empty()) {
            return false;
        }
        result = pending.top();
        pending.pop();

        // Canonical parent rule: increment dimension d only while every
        // preceding coordinate is zero. This visits each Cartesian tuple once.
        bool preceding_zero = true;
        for (std::uint8_t dimension = 0; dimension < result.dimensions; ++dimension) {
            if (preceding_zero) {
                const auto key_id = structure->keys[dimension];
                const auto& vocabulary = (*keys)[key_id].segments;
                const auto old_index = result.indices[dimension];
                if (old_index + 1 < vocabulary.size()) {
                    Node child = result;
                    child.indices[dimension] = old_index + 1;
                    child.score += vocabulary[old_index + 1].log_probability
                        - vocabulary[old_index].log_probability;
                    pending.push(child);
                }
            }
            preceding_zero = preceding_zero && result.indices[dimension] == 0;
        }
        return true;
    }
};

struct Candidate {
    double score{};
    std::uint32_t structure_id{};
    Node node;
    std::array<char, 33> text{};
    std::uint8_t length{};
};

Candidate make_candidate(
    std::uint32_t structure_id,
    const Node& node,
    const Model& model
) {
    Candidate candidate;
    candidate.score = node.score;
    candidate.structure_id = structure_id;
    candidate.node = node;
    std::size_t offset = 0;
    const auto& structure = model.structures[structure_id];
    for (std::size_t dimension = 0; dimension < structure.keys.size(); ++dimension) {
        const auto& segment = model.keys[structure.keys[dimension]]
            .segments[node.indices[dimension]].text;
        if (offset + segment.size() > 32) {
            throw std::runtime_error("candidate exceeds the assignment length limit");
        }
        std::memcpy(candidate.text.data() + offset, segment.data(), segment.size());
        offset += segment.size();
    }
    candidate.length = static_cast<std::uint8_t>(offset);
    return candidate;
}

struct CandidateCompare {
    bool operator()(const Candidate& left, const Candidate& right) const noexcept {
        if (left.score != right.score) {
            return left.score < right.score;
        }
        return std::lexicographical_compare(
            right.text.begin(), right.text.begin() + right.length,
            left.text.begin(), left.text.begin() + left.length
        );
    }
};

void run(
    const std::string& model_path,
    const std::string& test_directory,
    const std::string& output_path,
    std::uint64_t max_guesses
) {
    const auto started = std::chrono::steady_clock::now();
    const Model model = load_model(model_path);
    auto targets = load_targets(test_directory);
    std::ofstream output(output_path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("cannot open output file: " + output_path);
    }

    std::vector<Cursor> cursors;
    cursors.reserve(model.structures.size());
    std::priority_queue<Candidate, std::vector<Candidate>, CandidateCompare> global;
    for (std::uint32_t id = 0; id < model.structures.size(); ++id) {
        cursors.emplace_back(&model.structures[id], &model.keys);
        Node first;
        if (cursors.back().next(first)) {
            global.push(make_candidate(id, first, model));
        }
    }

    std::uint64_t hits[4] = {0, 0, 0, 0};
    std::uint64_t generated = 0;
    std::size_t checkpoint_index = 0;
    const auto progress_interval = 10'000'000ULL;
    auto last_progress = std::uint64_t{0};

    while (!global.empty() && generated < max_guesses) {
        Candidate candidate = global.top();
        global.pop();
        ++generated;

        const std::string_view guess(candidate.text.data(), candidate.length);
        const auto found = targets.find(guess);
        if (found != targets.end()) {
            for (std::size_t index = 0; index < 4; ++index) {
                if (found->second & (1U << index)) {
                    ++hits[index];
                }
            }
        }

        Node next;
        if (cursors[candidate.structure_id].next(next)) {
            global.push(make_candidate(candidate.structure_id, next, model));
        }

        if (checkpoint_index < std::size(kCheckpoints)
            && generated == kCheckpoints[checkpoint_index]) {
            output << "CHECKPOINT\t" << generated;
            for (const auto hit : hits) {
                output << '\t' << hit;
            }
            output << '\n';
            output.flush();
            ++checkpoint_index;
        }
        if (generated - last_progress >= progress_interval) {
            const auto elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started
            ).count();
            std::cerr << "progress generated=" << generated
                      << " elapsed_seconds=" << elapsed << '\n';
            last_progress = generated;
        }
    }

    const auto elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started
    ).count();
    output << "SUMMARY\t" << generated << '\t' << elapsed << '\n';
    if (global.empty()) {
        output << "EXHAUSTED\t" << generated << '\n';
    }
    output.flush();
    std::cerr << "finished generated=" << generated
              << " elapsed_seconds=" << elapsed
              << " remaining_structures=" << global.size() << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 5) {
            std::cerr << "usage: candidate_enumerator MODEL.bin TEST_DIRECTORY OUTPUT.tsv MAX_GUESSES\n";
            return 2;
        }
        run(argv[1], argv[2], argv[3], std::stoull(argv[4]));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
