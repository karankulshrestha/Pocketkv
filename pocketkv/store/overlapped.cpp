// Windows equivalent of the Linux native reader. Each read owns one event
// until completion. The cache keeps the file and pinned staging slab alive.
#define NOMINMAX
#include <windows.h>
#include "cache.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace py = pybind11;

[[noreturn]] static void fail(DWORD code) {
    throw std::system_error(code, std::system_category(), "overlapped KV I/O");
}

struct Operation {
    OVERLAPPED ov{};
    Operation() {
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ov.hEvent) fail(GetLastError());
    }
    Operation(const Operation &) = delete;
    ~Operation() { CloseHandle(ov.hEvent); }

    void prepare(uint64_t offset) {
        HANDLE event = ov.hEvent;
        ov = {};
        ov.hEvent = event;
        ov.Offset = static_cast<DWORD>(offset);
        ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
    }
    DWORD finish(HANDLE file, DWORD expected) {
        DWORD actual = 0;
        if (!GetOverlappedResult(file, &ov, &actual, TRUE)) return GetLastError();
        return actual == expected ? ERROR_SUCCESS : ERROR_HANDLE_EOF;
    }
};

class File {
    Operation writer;
public:
    HANDLE handle;
    File(const std::wstring &path, bool overwrite) {
        handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                             overwrite ? OPEN_ALWAYS : CREATE_NEW,
                             FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (handle == INVALID_HANDLE_VALUE) fail(GetLastError());
    }
    File(const File &) = delete;
    void resize(int64_t size) {
        LARGE_INTEGER target;
        target.QuadPart = size;
        if (!SetFilePointerEx(handle, target, nullptr, FILE_BEGIN) || !SetEndOfFile(handle))
            fail(GetLastError());
    }
    void write(uintptr_t data, DWORD length, uint64_t offset) {
        writer.prepare(offset);
        if (!WriteFile(handle, reinterpret_cast<void *>(data), length, nullptr, &writer.ov)) {
            DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) fail(err);
        }
        if (DWORD err = writer.finish(handle, length)) fail(err);
    }
    void close() {
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
        }
    }
    ~File() { close(); }
};

class Reader {
    struct Batch {
        std::vector<std::unique_ptr<Operation>> ops;
        size_t pending = 0;
    };
    HANDLE file;
    char *base;
    DWORD bytes;
    size_t slots;
    std::vector<Batch> batches;

    DWORD finish(Batch &b) {
        DWORD error = 0;
        for (size_t i = 0; i < b.pending; ++i) {
            if (DWORD err = b.ops[i]->finish(file, bytes)) error = err;
        }
        b.pending = 0;
        return error;
    }

public:
    Reader(File &f, uintptr_t address, DWORD record, size_t capacity, size_t groups)
        : file(f.handle), base(reinterpret_cast<char *>(address)), bytes(record),
          slots(capacity), batches(groups) {}
    Reader(const Reader &) = delete;
    ~Reader() { close(); }
    void close() {
        for (auto &b : batches) finish(b);
        batches.clear();
    }
    void submit(size_t group, const std::vector<std::pair<uint64_t, size_t>> &entries) {
        auto &b = batches.at(group);
        if (b.pending) throw std::runtime_error("unconsumed read group");
        while (b.ops.size() < entries.size()) b.ops.push_back(std::make_unique<Operation>());
        for (auto [offset, slot] : entries) {
            if (slot >= slots || offset % bytes) {
                finish(b);
                throw std::invalid_argument("invalid read range");
            }
            Operation &op = *b.ops[b.pending];
            op.prepare(offset);
            if (!ReadFile(file, base + slot * bytes, bytes, nullptr, &op.ov)) {
                DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    finish(b);
                    fail(err);
                }
            }
            ++b.pending;
        }
    }
    bool done(size_t group) {
        auto &b = batches.at(group);
        for (size_t i = 0; i < b.pending; ++i)
            if (!HasOverlappedIoCompleted(&b.ops[i]->ov)) return false;
        return true;
    }
    void wait(size_t group) {
        if (DWORD err = finish(batches.at(group))) fail(err);
    }
};

PYBIND11_MODULE(_pocketkv_overlapped, m) {
    bind_cache(m);
    py::class_<File>(m, "File")
        .def(py::init<const std::wstring &, bool>())
        .def("resize", &File::resize)
        .def("write", &File::write, py::call_guard<py::gil_scoped_release>())
        .def("close", &File::close);
    py::class_<Reader>(m, "Reader")
        .def(py::init<File &, uintptr_t, DWORD, size_t, size_t>(), py::keep_alive<1, 2>())
        .def("submit", &Reader::submit)
        .def("done", &Reader::done)
        .def("wait", &Reader::wait, py::call_guard<py::gil_scoped_release>())
        .def("close", &Reader::close);
}
