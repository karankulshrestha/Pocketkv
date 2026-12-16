// Single-producer asynchronous reader. The Python cache owns the aligned slab
// and file descriptor and drains both queues before reusing or releasing them.
#include <liburing.h>
#include "cache.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace py = pybind11;

static void check(int rc) {
    if (rc < 0) throw std::system_error(-rc, std::generic_category(), "io_uring");
}

class Reader {
    struct Batch {
        std::vector<iovec> buffers;
        int pending = 0;
        int error = 0;
    };
    io_uring ring{};
    int fd;
    char *base;
    size_t bytes, slots;
    std::vector<Batch> batches;
    unsigned inflight = 0;
    bool open = false;

    void reap(bool block) {
        io_uring_cqe *cqe = nullptr;
        int rc;
        do {
            rc = block ? io_uring_wait_cqe(&ring, &cqe) : io_uring_peek_cqe(&ring, &cqe);
        } while (rc == -EINTR);
        if (!block && rc == -EAGAIN) return;
        check(rc);
        const uint64_t tag = io_uring_cqe_get_data64(cqe);
        auto &batch = batches.at(tag >> 32);
        if (cqe->res != static_cast<int>(tag & 0xffffffffULL))
            batch.error = cqe->res < 0 ? -cqe->res : EIO;
        --batch.pending;
        --inflight;
        io_uring_cqe_seen(&ring, cqe);
    }

    void flush() {
        while (io_uring_sq_ready(&ring)) {
            int rc = io_uring_submit(&ring);
            if (rc == -EINTR) continue;
            check(rc);
            if (!rc) throw std::runtime_error("io_uring made no submission progress");
        }
    }

public:
    Reader(int file, uintptr_t address, size_t record, size_t capacity, size_t groups)
        : fd(file), base(reinterpret_cast<char *>(address)), bytes(record), slots(capacity), batches(groups) {
        check(io_uring_queue_init(256, &ring, 0));
        open = true;
    }
    Reader(const Reader &) = delete;
    ~Reader() { close(); }

    void close() {
        if (open) {
            io_uring_queue_exit(&ring);
            open = false;
        }
    }

    // Each entry contains an absolute byte offset and a staging slot.
    void submit(size_t group, std::vector<std::pair<uint64_t, size_t>> entries) {
        if (!open) throw std::runtime_error("closed reader");
        auto &b = batches.at(group);
        if (b.pending || b.error) throw std::runtime_error("unconsumed read group");
        std::sort(entries.begin(), entries.end());
        b.buffers.clear();
        b.buffers.reserve(entries.size());
        for (auto [offset, slot] : entries) {
            if (slot >= slots || offset % bytes) throw std::invalid_argument("invalid read range");
            b.buffers.push_back({base + slot * bytes, bytes});
        }
        for (size_t i = 0, end; i < entries.size(); i = end) {
            end = i + 1;
            while (end < entries.size() && end-i < 1024 &&
                   entries[end].first == entries[end-1].first + bytes) ++end;
            if (inflight >= ring.sq.ring_entries) {
                flush();
                reap(true);
            }
            auto *sqe = io_uring_get_sqe(&ring);
            if (!sqe) throw std::runtime_error("io_uring submission queue is full");
            io_uring_prep_readv(sqe, fd, b.buffers.data() + i, end-i, entries[i].first);
            io_uring_sqe_set_data64(sqe, (uint64_t(group) << 32) | ((end-i) * bytes));
            ++b.pending;
            ++inflight;
        }
        flush();
    }

    bool done(size_t group) {
        if (!open) throw std::runtime_error("closed reader");
        auto &b = batches.at(group);
        while (b.pending) {
            auto before = inflight;
            reap(false);
            if (before == inflight) break;
        }
        return !b.pending;
    }

    void wait(size_t group) {
        if (!open) throw std::runtime_error("closed reader");
        auto &b = batches.at(group);
        while (b.pending) reap(true);
        int err = b.error;
        b.error = 0;
        check(-err);
    }
};

PYBIND11_MODULE(_pocketkv_uring, m) {
    bind_cache(m);
    py::class_<Reader>(m, "Reader")
        .def(py::init<int, uintptr_t, size_t, size_t, size_t>())
        .def("submit", &Reader::submit)
        .def("done", &Reader::done)
        .def("wait", &Reader::wait, py::call_guard<py::gil_scoped_release>())
        .def("close", &Reader::close);
}
