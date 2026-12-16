#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <list>
#include <tuple>
#include <unordered_map>
#include <vector>

// Only the model thread changes cache ownership. The readers only fill host slots.
class SlotCache {
    using Rows = std::vector<std::vector<int>>;
    using Key = std::tuple<int, int, int>;
    using Read = std::pair<Key, int>;
    using Order = std::list<long long>;
    struct Entry { int slot; Order::iterator position; };
    int capacity, batch, blocks, demand, limit;
    Order order;
    std::unordered_map<long long, Entry> resident;
    std::vector<std::unordered_map<long long, int>> speculative;

    long long id(int l, int r, int b) const {
        if (b < 0 || b >= blocks) throw std::out_of_range("KV block outside backing file");
        return (static_cast<long long>(l) * batch + r) * blocks + b;
    }

public:
    SlotCache(int slots, int layers, int requests, int nb, int width, int cap)
        : capacity(slots), batch(requests), blocks(nb), demand(width * requests),
          limit(cap), speculative(layers) { resident.reserve(slots); }
    SlotCache(const SlotCache &) = delete;

    void reset() {
        resident.clear();
        order.clear();
        for (auto &s : speculative) s.clear();
    }

    std::vector<Read> predict(int l, const Rows &rows) {
        auto &spec = speculative.at(l);
        spec.clear();
        if (rows.size() != size_t(batch)) throw std::invalid_argument("invalid prediction batch");
        std::vector<Read> out;
        for (int r = 0; r < batch; ++r) {
            const int first = demand + (l * batch + r) * limit;
            int used = 0;
            for (int b : rows[r]) {
                if (used == limit) break;
                auto key = id(l, r, b);
                if (resident.count(key) || !spec.emplace(key, first + used).second) continue;
                out.emplace_back(Key{l, r, b}, first + used++);
            }
        }
        return out;
    }

    auto acquire(int l, const Rows &rows) {
        auto &spec = speculative.at(l);
        if (rows.size() != size_t(batch)) throw std::invalid_argument("invalid selection batch");
        std::vector<int> slots, upload, sources;
        std::vector<Read> absent, reads;
        // Protect all hits before recycling any slot. Top-k IDs are unique per row.
        for (int r = 0; r < batch; ++r) {
            if (rows[r].size() > size_t(demand / batch)) throw std::invalid_argument("selection too large");
            for (int b : rows[r]) {
                auto hit = resident.find(id(l, r, b));
                if (hit == resident.end()) {
                    absent.emplace_back(Key{l, r, b}, int(slots.size()));
                    slots.push_back(-1);
                } else {
                    order.splice(order.end(), order, hit->second.position);
                    slots.push_back(hit->second.slot);
                }
            }
        }
        for (const auto &[coords, pos] : absent) {
            auto [layer, row, block] = coords;
            auto key = id(layer, row, block);
            int slot = int(resident.size());
            if (slot == capacity) {
                auto victim = resident.find(order.front());
                slot = victim->second.slot;
                resident.erase(victim);
                order.pop_front();
            }
            order.push_back(key);
            resident.emplace(key, Entry{slot, std::prev(order.end())});
            slots[pos] = slot;
            upload.push_back(slot);
            auto predicted = spec.find(key);
            if (predicted != spec.end()) {
                sources.push_back(predicted->second);
                spec.erase(predicted);
            } else {
                sources.push_back(int(reads.size()));
                reads.emplace_back(coords, int(reads.size()));
            }
        }
        int unused = int(spec.size());
        spec.clear();
        return std::make_tuple(slots, reads, upload, sources, unused);
    }

    pybind11::dict snapshot() const {
        pybind11::dict out;
        for (auto key : order) {
            auto row = key / blocks;
            out[pybind11::make_tuple(row / batch, row % batch, key % blocks)] = resident.at(key).slot;
        }
        return out;
    }
};

inline void bind_cache(pybind11::module_ &m) {
    pybind11::class_<SlotCache>(m, "SlotCache")
        .def(pybind11::init<int, int, int, int, int, int>())
        .def("reset", &SlotCache::reset)
        .def("predict", &SlotCache::predict)
        .def("acquire", &SlotCache::acquire)
        .def("snapshot", &SlotCache::snapshot);
}
