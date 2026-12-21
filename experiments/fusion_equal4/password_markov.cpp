// OMEN-style global variable-order character Markov candidate stream.
//
// This is a self-contained reimplementation of the *mechanism* used by the
// OMEN component of FusionEqual3 (a variable-order character n-gram with
// suffix backoff and length-aware termination), not a copy of the vendor
// implementation.  It learns only from the prepared training file.  The
// first argument is the context length K (a (K+1)-gram model); we use K=3.
//
// Usage:
//   password_markov.exe train TRAIN.txt MODEL.bin K GAMMA BETA
//   password_markov.exe generate MODEL.bin OUTPUT.txt LIMIT BEAM LEN_MIN LEN_MAX
//
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr int kAlpha = 95;
constexpr int kEnd = 95;
constexpr int kMaxLen = 32;
constexpr int kAlphabet = 96;

struct StateSpace {
    int K;
    std::vector<std::uint32_t> offset;
    std::vector<std::uint32_t> power;
    std::uint32_t states;

    explicit StateSpace(int order) : K(order), offset(order + 2), power(order + 2) {
        power[0] = 1;
        for (int i = 1; i <= K; ++i) power[i] = power[i - 1] * kAlpha;
        offset[0] = 0;
        for (int len = 0; len <= K; ++len) {
            offset[len + 1] = offset[len] + power[len];
        }
        states = offset[K + 1];
    }
    int length(std::uint32_t id) const {
        int len = 0;
        while (len < K && id >= offset[len + 1]) ++len;
        return len;
    }
    std::uint32_t code(std::uint32_t id, int len) const { return id - offset[len]; }
    std::uint32_t id(int len, std::uint32_t code) const { return offset[len] + code; }
    std::uint32_t backoff(std::uint32_t id) const {
        int len = length(id);
        if (len == 0) return 0;
        return this->id(len - 1, code(id, len) % power[len - 1]);
    }
    std::uint32_t next(std::uint32_t id, int symbol) const {
        int len = length(id);
        std::uint32_t value = code(id, len);
        if (len < K) return this->id(len + 1, value * kAlpha + static_cast<std::uint32_t>(symbol));
        return this->id(K, (value % power[K - 1]) * kAlpha + static_cast<std::uint32_t>(symbol));
    }
};

std::uint32_t context_id(const StateSpace& space, const std::string& word, int end, int length) {
    std::uint32_t value = 0;
    for (int i = end - length; i < end; ++i) {
        int symbol = static_cast<unsigned char>(word[i]) - 32;
        value = value * kAlpha + static_cast<std::uint32_t>(symbol);
    }
    return space.id(length, value);
}

int train(const std::string& train_path, const std::string& model_path,
          int K, double gamma, double beta) {
    StateSpace space(K);
    const std::size_t cells = static_cast<std::size_t>(space.states) * kAlphabet;
    std::vector<std::uint32_t> counts(cells, 0);
    std::vector<std::uint64_t> totals(space.states, 0);
    std::ifstream input(train_path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open training file");
    std::string word;
    std::uint64_t rows = 0;
    auto started = std::chrono::steady_clock::now();
    while (std::getline(input, word)) {
        if (!word.empty() && word.back() == '\r') word.pop_back();
        if (word.empty() || word.size() > kMaxLen) throw std::runtime_error("invalid length");
        for (char c : word) {
            if (static_cast<unsigned char>(c) < 32 || static_cast<unsigned char>(c) > 126)
                throw std::runtime_error("invalid character");
        }
        const int length = static_cast<int>(word.size());
        for (int position = 0; position < length; ++position) {
            const int symbol = static_cast<unsigned char>(word[position]) - 32;
            for (int t = 0; t <= std::min(K, position); ++t) {
                std::uint32_t id = context_id(space, word, position, t);
                counts[static_cast<std::size_t>(id) * kAlphabet + symbol] += 1;
                totals[id] += 1;
            }
        }
        for (int t = 0; t <= std::min(K, length); ++t) {
            std::uint32_t id = context_id(space, word, length, t);
            counts[static_cast<std::size_t>(id) * kAlphabet + kEnd] += 1;
            totals[id] += 1;
        }
        ++rows;
    }
    std::cerr << "trained rows=" << rows << " states=" << space.states
              << " seconds=" << std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - started).count() << "\n";

    std::vector<float> logp(cells, 0.0F);
    auto fit_started = std::chrono::steady_clock::now();
    for (std::uint32_t id = 0; id < space.states; ++id) {
        const int len = space.length(id);
        const std::uint64_t total = totals[id];
        const double weight = total == 0 ? 0.0 : static_cast<double>(total) / (total + beta);
        const std::uint32_t back = len == 0 ? 0 : space.backoff(id);
        const double denom = static_cast<double>(total) + gamma * kAlphabet;
        for (int symbol = 0; symbol < kAlphabet; ++symbol) {
            const double local = (counts[static_cast<std::size_t>(id) * kAlphabet + symbol] + gamma) / denom;
            double probability;
            if (len == 0) probability = local;
            else probability = weight * local + (1.0 - weight) * std::exp(logp[static_cast<std::size_t>(back) * kAlphabet + symbol]);
            logp[static_cast<std::size_t>(id) * kAlphabet + symbol] = static_cast<float>(std::log(probability));
        }
    }
    std::cerr << "logp seconds=" << std::chrono::duration<double>(
        std::chrono::steady_clock::now() - fit_started).count() << "\n";

    std::ofstream output(model_path, std::ios::binary);
    if (!output) throw std::runtime_error("cannot open model output");
    const std::uint32_t magic = 0x4D344D50; // PM4M little-endian-ish marker
    output.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    output.write(reinterpret_cast<const char*>(&K), sizeof(K));
    output.write(reinterpret_cast<const char*>(&space.states), sizeof(space.states));
    output.write(reinterpret_cast<const char*>(&gamma), sizeof(gamma));
    output.write(reinterpret_cast<const char*>(&beta), sizeof(beta));
    output.write(reinterpret_cast<const char*>(logp.data()), static_cast<std::streamsize>(logp.size() * sizeof(float)));
    std::cerr << "wrote " << model_path << " bytes=" << logp.size() * sizeof(float) + 28 << "\n";
    return 0;
}

struct Item {
    float score;
    std::uint32_t state;
    std::uint32_t parent;
    std::uint8_t symbol;
};

struct Candidate {
    float score;
    std::string text;
};

int generate(const std::string& model_path, const std::string& output_path,
             std::uint64_t limit, std::uint32_t beam, int len_min, int len_max) {
    std::ifstream input(model_path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open model");
    std::uint32_t magic = 0, states = 0;
    int K = 0;
    double gamma = 0, beta = 0;
    input.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    input.read(reinterpret_cast<char*>(&K), sizeof(K));
    input.read(reinterpret_cast<char*>(&states), sizeof(states));
    input.read(reinterpret_cast<char*>(&gamma), sizeof(gamma));
    input.read(reinterpret_cast<char*>(&beta), sizeof(beta));
    if (!input) throw std::runtime_error("truncated model header");
    StateSpace space(K);
    if (space.states != states) throw std::runtime_error("state-count mismatch");
    std::vector<float> logp(static_cast<std::size_t>(states) * kAlphabet);
    input.read(reinterpret_cast<char*>(logp.data()), static_cast<std::streamsize>(logp.size() * sizeof(float)));
    if (!input) throw std::runtime_error("truncated model");
    std::cerr << "loaded K=" << K << " states=" << states << " beam=" << beam
              << " lengths=" << len_min << "-" << len_max << "\n";

    std::vector<Candidate> pool;
    auto add_layer = [&](std::vector<Item>& previous, int step, int length) { (void)length; };
    (void)add_layer;
    for (int length = len_min; length <= len_max; ++length) {
        auto started = std::chrono::steady_clock::now();
        std::vector<std::vector<Item>> layers;
        layers.reserve(length + 1);
        layers.push_back(std::vector<Item>{{0.0F, 0, 0, 0}});
        for (int step = 0; step < length; ++step) {
            const auto& previous = layers.back();
            std::vector<Item> children;
            children.reserve(previous.size() * kAlpha);
            for (std::uint32_t pi = 0; pi < previous.size(); ++pi) {
                const Item& parent = previous[pi];
                const float* row = logp.data() + static_cast<std::size_t>(parent.state) * kAlphabet;
                for (int symbol = 0; symbol < kAlpha; ++symbol) {
                    children.push_back(Item{
                        parent.score + row[symbol],
                        space.next(parent.state, symbol),
                        pi,
                        static_cast<std::uint8_t>(symbol),
                    });
                }
            }
            if (children.size() > beam) {
                std::nth_element(children.begin(), children.begin() + beam, children.end(),
                    [](const Item& a, const Item& b) { return a.score > b.score; });
                children.resize(beam);
                // The expansion buffer is 95x larger than a kept layer.  Release
                // that capacity before storing the layer for final string
                // reconstruction; otherwise 24 layers would retain tens of GB.
                children.shrink_to_fit();
            }
            layers.push_back(std::move(children));
        }
        // Every surviving item of the last layer is a candidate for this length.
        for (std::size_t index = 0; index < layers.back().size(); ++index) {
            const Item& last = layers.back()[index];
            std::array<char, kMaxLen> buffer{};
            std::uint32_t cursor = static_cast<std::uint32_t>(index);
            for (int step = length; step >= 1; --step) {
                const Item& item = layers[step][cursor];
                buffer[step - 1] = static_cast<char>(item.symbol + 32);
                cursor = item.parent;
            }
            float final_score = last.score + logp[static_cast<std::size_t>(last.state) * kAlphabet + kEnd];
            pool.push_back(Candidate{final_score, std::string(buffer.data(), length)});
        }
        std::cerr << "length=" << length << " kept=" << layers.back().size()
                  << " seconds=" << std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - started).count() << "\n";
    }
    std::sort(pool.begin(), pool.end(), [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.text < b.text;
    });
    std::size_t write_count = std::min<std::size_t>(limit, pool.size());
    std::ofstream output(output_path, std::ios::binary);
    if (!output) throw std::runtime_error("cannot open output");
    for (std::size_t i = 0; i < write_count; ++i) {
        output.write(pool[i].text.data(), pool[i].text.size());
        output.put('\n');
    }
    std::cerr << "wrote " << write_count << " of pool " << pool.size() << "\n";
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "train") {
            if (argc != 7) { std::cerr << "train TRAIN MODEL K GAMMA BETA\n"; return 2; }
            return train(argv[2], argv[3], std::stoi(argv[4]), std::stod(argv[5]), std::stod(argv[6]));
        }
        if (argc >= 2 && std::string(argv[1]) == "generate") {
            if (argc != 8) { std::cerr << "generate MODEL OUTPUT LIMIT BEAM LEN_MIN LEN_MAX\n"; return 2; }
            return generate(argv[2], argv[3], std::stoull(argv[4]), static_cast<std::uint32_t>(std::stoul(argv[5])),
                            std::stoi(argv[6]), std::stoi(argv[7]));
        }
        std::cerr << "unknown command\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}
