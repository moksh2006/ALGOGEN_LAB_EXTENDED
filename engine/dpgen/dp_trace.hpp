// dp_trace.hpp -- execution tracer for DP code (part of ALGOGEN dpgen).
//
// Included BEFORE the submitted C++ code. After it, `vector`, `std::vector`, `map`,
// `unordered_map` refer to instrumented containers that behave like the std ones but log:
//   new    container created (id, initial values, return address of the creating code)
//   link   nested container (row) attached to its parent at an index
//   rd     element access  (id, index, value at access time, return address of the caller)
//   wr     element changed (detected by comparing snapshots at the next access / at the end)
//   len    size changed (push_back / resize / assign)
//   mrd    map access (key, value, hit = key existed before the access)
//   mwr    map entry inserted or changed
//   call / ret   user function entry / exit (via -finstrument-functions)
//   oob    out-of-bounds index (logged, then the program stops with exit code 87)
// Return addresses are mapped to source lines afterwards with addr2line, so every event
// knows which line of the submitted code caused it.
#pragma once
#include <bits/stdc++.h>

namespace dpt {

inline FILE*& out() { static FILE* f = nullptr; return f; }
struct Node {
    int id = 0;
    virtual void diff() = 0;
    virtual ~Node() {}
};
struct Reg {
    std::vector<Node*> live;
    int next = 1;
    long events = 0;
    long limit = 400000;
    void* last_ra = nullptr;
    bool on = false;
};
inline Reg& R() { static Reg r; return r; }

__attribute__((no_instrument_function)) inline bool active() {
    return out() != nullptr && R().on && R().events < R().limit;
}
__attribute__((no_instrument_function)) inline void emit(const std::string& s) {
    if (!active()) return;
    R().events++;
    std::fputs(s.c_str(), out());
    std::fputc('\n', out());
}
inline std::string hex(void* p) {
    char b[32];
    std::snprintf(b, sizeof b, "\"%p\"", p);
    return b;
}
inline std::string q(const std::string& s) {
    std::string r = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        if ((unsigned char)c < 32) { r += ' '; continue; }
        r += c;
    }
    return r + "\"";
}

template <class T> struct is_tvec : std::false_type {};

template <class T> std::string js(const T& v) {
    if constexpr (std::is_same_v<T, bool>) return v ? "1" : "0";
    else if constexpr (std::is_same_v<T, char>) return q(std::string(1, v));
    else if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(v)) return q(v > 0 ? "inf" : (v < 0 ? "-inf" : "nan"));
        std::ostringstream o; o << std::setprecision(10) << v; return o.str();
    } else if constexpr (std::is_arithmetic_v<T>) { std::ostringstream o; o << +v; return o.str(); }
    else if constexpr (std::is_same_v<T, std::string>) return q(v);
    else if constexpr (is_tvec<T>::value) return "\"<row>\"";
    else return "\"?\"";
}
template <class A, class B> std::string js(const std::pair<A, B>& p) {
    return q("(" + std::string(js(p.first)) + "," + std::string(js(p.second)) + ")");
}
template <class T> std::string key(const T& k) {
    std::string s = js(k);
    if (s.size() >= 2 && s.front() == '"') return s;
    return q(s);
}

inline void sync() {
    for (Node* n : R().live) n->diff();
}

template <class T, class A = std::allocator<T>>
struct tvec : Node {
    using base_t = std::vector<T, A>;
    using value_type = T;
    using allocator_type = A;
    using size_type = typename base_t::size_type;
    using difference_type = typename base_t::difference_type;
    using reference = typename base_t::reference;
    using const_reference = typename base_t::const_reference;
    using iterator = typename base_t::iterator;
    using const_iterator = typename base_t::const_iterator;
    using reverse_iterator = typename base_t::reverse_iterator;
    using const_reverse_iterator = typename base_t::const_reverse_iterator;
    using pointer = typename base_t::pointer;
    using const_pointer = typename base_t::const_pointer;
    static constexpr bool leaf = !is_tvec<T>::value;

    base_t v;
    std::vector<T> snap;     // leaf only: last logged contents
    int parent = -1;
    long pidx = -1;

    // ---------------------------------------------------------------- bookkeeping
    __attribute__((noinline, no_instrument_function)) void reg(void* ra) {
        id = R().next++;
        if (active()) {
            sync();
            std::string s = "{\"e\":\"new\",\"id\":" + std::to_string(id) + ",\"ra\":" + hex(ra) +
                            ",\"leaf\":" + (leaf ? "1" : "0") + ",\"vals\":[";
            if constexpr (leaf)
                for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + js(static_cast<T>(v[i]));
            s += "],\"n\":" + std::to_string(v.size()) + "}";
            emit(s);
        }
        if constexpr (leaf) snap.assign(v.begin(), v.end());
        R().live.push_back(this);
        relink();
    }
    void relink() {
        if constexpr (!leaf) {
            for (size_t i = 0; i < v.size(); ++i) {
                if (v[i].parent != id || v[i].pidx != (long)i) {
                    v[i].parent = id;
                    v[i].pidx = (long)i;
                    emit("{\"e\":\"link\",\"id\":" + std::to_string(v[i].id) + ",\"parent\":" +
                         std::to_string(id) + ",\"idx\":" + std::to_string(i) + "}");
                }
            }
        }
    }
    void diff() override {
        if constexpr (leaf) {
            size_t m = std::min(v.size(), snap.size());
            for (size_t i = 0; i < m; ++i) {
                if (!(static_cast<T>(v[i]) == snap[i])) {
                    emit("{\"e\":\"wr\",\"id\":" + std::to_string(id) + ",\"i\":" + std::to_string(i) +
                         ",\"old\":" + js(snap[i]) + ",\"new\":" + js(static_cast<T>(v[i])) +
                         ",\"ra\":" + hex(R().last_ra) + "}");
                    snap[i] = v[i];
                }
            }
            if (v.size() != snap.size()) {
                std::string s = "{\"e\":\"len\",\"id\":" + std::to_string(id) + ",\"ra\":" + hex(R().last_ra) + ",\"vals\":[";
                for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + js(static_cast<T>(v[i]));
                emit(s + "]}");
                snap.assign(v.begin(), v.end());
            }
        }
    }
    __attribute__((noinline, no_instrument_function)) void access(size_type i, void* ra) const {
        sync();
        R().last_ra = ra;
        if (i >= v.size()) {
            emit("{\"e\":\"oob\",\"id\":" + std::to_string(id) + ",\"i\":" + std::to_string((long long)i) +
                 ",\"n\":" + std::to_string(v.size()) + ",\"ra\":" + hex(ra) + "}");
            if (out()) std::fflush(out());
            std::fprintf(stderr, "DPTRACE: out-of-bounds access index %lld (size %zu)\n", (long long)i, v.size());
            std::exit(87);
        }
        if constexpr (leaf)
            emit("{\"e\":\"rd\",\"id\":" + std::to_string(id) + ",\"i\":" + std::to_string(i) +
                 ",\"v\":" + js(static_cast<T>(v[i])) + ",\"ra\":" + hex(ra) + "}");
    }
    void unreg() {
        auto& L = R().live;
        if (R().on) sync();
        L.erase(std::remove(L.begin(), L.end(), this), L.end());
    }

    // ---------------------------------------------------------------- construction
    __attribute__((noinline)) tvec() { reg(__builtin_return_address(0)); }
    __attribute__((noinline)) explicit tvec(size_type n) : v(n) { reg(__builtin_return_address(0)); }
    __attribute__((noinline)) tvec(size_type n, const T& x) : v(n, x) { reg(__builtin_return_address(0)); }
    template <class It, class = std::enable_if_t<!std::is_integral_v<It>>>
    __attribute__((noinline)) tvec(It a, It b) : v(a, b) { reg(__builtin_return_address(0)); }
    __attribute__((noinline)) tvec(std::initializer_list<T> il) : v(il) { reg(__builtin_return_address(0)); }
    __attribute__((noinline)) tvec(const base_t& b) : v(b) { reg(__builtin_return_address(0)); }
    __attribute__((noinline)) tvec(const tvec& o) : Node(), v(o.v) { reg(__builtin_return_address(0)); }
    __attribute__((noinline)) tvec(tvec&& o) noexcept : Node(), v(std::move(o.v)) {
        if constexpr (leaf) o.snap.assign(o.v.begin(), o.v.end());
        reg(__builtin_return_address(0));
    }
    ~tvec() { unreg(); }
    tvec& operator=(const tvec& o) { sync(); v = o.v; relink(); return *this; }
    tvec& operator=(tvec&& o) noexcept { sync(); v = std::move(o.v); if constexpr (leaf) o.snap.assign(o.v.begin(), o.v.end()); relink(); return *this; }
    tvec& operator=(std::initializer_list<T> il) { sync(); v = il; relink(); return *this; }
    operator const base_t&() const { return v; }

    // ---------------------------------------------------------------- element access
    __attribute__((noinline)) reference operator[](size_type i) { access(i, __builtin_return_address(0)); return v[i]; }
    __attribute__((noinline)) const_reference operator[](size_type i) const { access(i, __builtin_return_address(0)); return v[i]; }
    __attribute__((noinline)) reference at(size_type i) { access(i, __builtin_return_address(0)); return v[i]; }
    __attribute__((noinline)) const_reference at(size_type i) const { access(i, __builtin_return_address(0)); return v[i]; }
    __attribute__((noinline)) reference front() { access(0, __builtin_return_address(0)); return v.front(); }
    __attribute__((noinline)) reference back() { access(v.empty() ? 0 : v.size() - 1, __builtin_return_address(0)); return v.back(); }
    __attribute__((noinline)) const_reference front() const { access(0, __builtin_return_address(0)); return v.front(); }
    __attribute__((noinline)) const_reference back() const { access(v.empty() ? 0 : v.size() - 1, __builtin_return_address(0)); return v.back(); }
    T* data() { return v.data(); }
    const T* data() const { return v.data(); }

    // ---------------------------------------------------------------- iterators / capacity
    iterator begin() { sync(); return v.begin(); }
    iterator end() { return v.end(); }
    const_iterator begin() const { sync(); return v.begin(); }
    const_iterator end() const { return v.end(); }
    const_iterator cbegin() const { sync(); return v.cbegin(); }
    const_iterator cend() const { return v.cend(); }
    reverse_iterator rbegin() { sync(); return v.rbegin(); }
    reverse_iterator rend() { return v.rend(); }
    const_reverse_iterator rbegin() const { sync(); return v.rbegin(); }
    const_reverse_iterator rend() const { return v.rend(); }
    size_type size() const { return v.size(); }
    bool empty() const { return v.empty(); }
    void reserve(size_type n) { v.reserve(n); }
    size_type capacity() const { return v.capacity(); }

    // ---------------------------------------------------------------- modifiers
    __attribute__((noinline)) void push_back(const T& x) { sync(); R().last_ra = __builtin_return_address(0); v.push_back(x); relink(); sync(); }
    __attribute__((noinline)) void push_back(T&& x) { sync(); R().last_ra = __builtin_return_address(0); v.push_back(std::move(x)); relink(); sync(); }
    template <class... Args>
    __attribute__((noinline)) reference emplace_back(Args&&... a) { sync(); R().last_ra = __builtin_return_address(0); v.emplace_back(std::forward<Args>(a)...); relink(); sync(); return v.back(); }
    __attribute__((noinline)) void pop_back() { sync(); R().last_ra = __builtin_return_address(0); v.pop_back(); sync(); }
    __attribute__((noinline)) void resize(size_type n) { sync(); R().last_ra = __builtin_return_address(0); v.resize(n); relink(); sync(); }
    __attribute__((noinline)) void resize(size_type n, const T& x) { sync(); R().last_ra = __builtin_return_address(0); v.resize(n, x); relink(); sync(); }
    __attribute__((noinline)) void assign(size_type n, const T& x) { sync(); R().last_ra = __builtin_return_address(0); v.assign(n, x); relink(); sync(); }
    template <class It, class = std::enable_if_t<!std::is_integral_v<It>>>
    void assign(It a, It b) { sync(); v.assign(a, b); relink(); sync(); }
    void clear() { sync(); v.clear(); sync(); }
    iterator insert(const_iterator p, const T& x) { sync(); auto it = v.insert(p, x); relink(); sync(); return it; }
    template <class It> iterator insert(const_iterator p, It a, It b) { sync(); auto it = v.insert(p, a, b); relink(); sync(); return it; }
    iterator erase(const_iterator p) { sync(); auto it = v.erase(p); relink(); sync(); return it; }
    iterator erase(const_iterator a, const_iterator b) { sync(); auto it = v.erase(a, b); relink(); sync(); return it; }
    void swap(tvec& o) { sync(); v.swap(o.v); relink(); o.relink(); sync(); }

    friend bool operator==(const tvec& a, const tvec& b) { return a.v == b.v; }
    friend bool operator!=(const tvec& a, const tvec& b) { return a.v != b.v; }
    friend bool operator<(const tvec& a, const tvec& b) { return a.v < b.v; }
};
template <class T, class A> struct is_tvec<tvec<T, A>> : std::true_type {};

// ---------------------------------------------------------------- maps (memoization)
template <class M>
struct tmap : Node {
    using base_t = M;
    using key_type = typename M::key_type;
    using mapped_type = typename M::mapped_type;
    using value_type = typename M::value_type;
    using iterator = typename M::iterator;
    using const_iterator = typename M::const_iterator;
    using size_type = typename M::size_type;
    M m;
    M snap;

    __attribute__((noinline, no_instrument_function)) void reg(void* ra) {
        id = R().next++;
        if (active()) { sync(); emit("{\"e\":\"newmap\",\"id\":" + std::to_string(id) + ",\"ra\":" + hex(ra) + "}"); }
        snap = m;
        R().live.push_back(this);
    }
    void diff() override {
        if (m.size() == snap.size()) {
            bool same = true;
            for (auto& kv : m) { auto it = snap.find(kv.first); if (it == snap.end() || !(it->second == kv.second)) { same = false; break; } }
            if (same) return;
        }
        for (auto& kv : m) {
            auto it = snap.find(kv.first);
            if (it == snap.end() || !(it->second == kv.second))
                emit("{\"e\":\"mwr\",\"id\":" + std::to_string(id) + ",\"k\":" + key(kv.first) + ",\"old\":" +
                     (it == snap.end() ? std::string("null") : js(it->second)) + ",\"new\":" + js(kv.second) +
                     ",\"ra\":" + hex(R().last_ra) + "}");
        }
        snap = m;
    }
    __attribute__((noinline, no_instrument_function)) void access(const key_type& k, void* ra, const char* how) const {
        sync();
        R().last_ra = ra;
        auto it = m.find(k);
        emit("{\"e\":\"mrd\",\"id\":" + std::to_string(id) + ",\"k\":" + key(k) + ",\"hit\":" + (it != m.end() ? "1" : "0") +
             ",\"v\":" + (it != m.end() ? js(it->second) : std::string("null")) + ",\"how\":\"" + how + "\",\"ra\":" + hex(ra) + "}");
    }
    __attribute__((noinline)) tmap() { reg(__builtin_return_address(0)); }
    __attribute__((noinline)) tmap(const tmap& o) : Node(), m(o.m) { reg(__builtin_return_address(0)); }
    ~tmap() { auto& L = R().live; if (R().on) sync(); L.erase(std::remove(L.begin(), L.end(), this), L.end()); }
    tmap& operator=(const tmap& o) { sync(); m = o.m; return *this; }

    __attribute__((noinline)) mapped_type& operator[](const key_type& k) { access(k, __builtin_return_address(0), "[]"); return m[k]; }
    __attribute__((noinline)) mapped_type& at(const key_type& k) { access(k, __builtin_return_address(0), "at"); return m.at(k); }
    __attribute__((noinline)) size_type count(const key_type& k) const { access(k, __builtin_return_address(0), "count"); return m.count(k); }
    __attribute__((noinline)) bool contains(const key_type& k) const { access(k, __builtin_return_address(0), "contains"); return m.count(k) > 0; }
    __attribute__((noinline)) iterator find(const key_type& k) { access(k, __builtin_return_address(0), "find"); return m.find(k); }
    __attribute__((noinline)) const_iterator find(const key_type& k) const { access(k, __builtin_return_address(0), "find"); return m.find(k); }
    template <class... Args> auto insert(Args&&... a) { sync(); auto r = m.insert(std::forward<Args>(a)...); return r; }
    template <class... Args> auto emplace(Args&&... a) { sync(); auto r = m.emplace(std::forward<Args>(a)...); return r; }
    size_type erase(const key_type& k) { sync(); return m.erase(k); }
    iterator begin() { sync(); return m.begin(); }
    iterator end() { return m.end(); }
    const_iterator begin() const { sync(); return m.begin(); }
    const_iterator end() const { return m.end(); }
    size_type size() const { return m.size(); }
    bool empty() const { return m.empty(); }
    void clear() { sync(); m.clear(); }
};

template <class K, class V, class C = std::less<K>, class Al = std::allocator<std::pair<const K, V>>>
using tmap_ordered = tmap<std::map<K, V, C, Al>>;
template <class K, class V, class H = std::hash<K>, class E = std::equal_to<K>,
          class Al = std::allocator<std::pair<const K, V>>>
using tmap_hash = tmap<std::unordered_map<K, V, H, E, Al>>;

// ---------------------------------------------------------------- function entry / exit
extern "C" {
__attribute__((no_instrument_function, used)) void __cyg_profile_func_enter(void* fn, void* site) {
    if (!active()) return;
    sync();
    R().events++;
    std::fprintf(out(), "{\"e\":\"call\",\"fn\":\"%p\",\"ra\":\"%p\"}\n", fn, site);
}
__attribute__((no_instrument_function, used)) void __cyg_profile_func_exit(void* fn, void* site) {
    if (!active()) return;
    sync();
    R().events++;
    std::fprintf(out(), "{\"e\":\"ret\",\"fn\":\"%p\",\"ra\":\"%p\"}\n", fn, site);
}
}

// Announce an input container (built before tracing started) under its parameter name.
template <class T, class A>
void announce(const tvec<T, A>& c, const std::string& name) {
    if (!active()) return;
    std::string s = "{\"e\":\"new\",\"id\":" + std::to_string(c.id) + ",\"ra\":\"0x0\",\"param\":" + q(name) +
                    ",\"leaf\":" + (tvec<T, A>::leaf ? "1" : "0") + ",\"vals\":[";
    if constexpr (tvec<T, A>::leaf)
        for (size_t i = 0; i < c.v.size(); ++i) s += (i ? "," : "") + js(static_cast<T>(c.v[i]));
    emit(s + "],\"n\":" + std::to_string(c.v.size()) + "}");
    if constexpr (!tvec<T, A>::leaf)
        for (size_t i = 0; i < c.v.size(); ++i) {
            announce(c.v[i], name + "[" + std::to_string(i) + "]");
            emit("{\"e\":\"link\",\"id\":" + std::to_string(c.v[i].id) + ",\"parent\":" + std::to_string(c.id) +
                 ",\"idx\":" + std::to_string(i) + "}");
        }
}
template <class T> void announce(const T&, const std::string&) {}

// ---------------------------------------------------------------- control-flow hooks (algoviz)
// Inserted into the submitted code by algoviz/instrument.py. `s` is a site number; the Python side keeps
// a table site -> (line, kind, source text). Each hook flushes pending container writes first, so the
// event order matches the execution order.
template <class C>
__attribute__((no_instrument_function)) inline bool br(int s, C&& c) {
    bool b = static_cast<bool>(c);
    if (active()) { sync(); emit("{\"e\":\"br\",\"s\":" + std::to_string(s) + ",\"v\":" + (b ? "1" : "0") + "}"); }
    return b;
}
template <class V, class C>
__attribute__((no_instrument_function)) inline bool loop(int s, const V& var, C&& c) {
    bool b = static_cast<bool>(c);
    if (active()) {
        sync();
        emit("{\"e\":\"lp\",\"s\":" + std::to_string(s) + ",\"x\":" + js(var) + ",\"v\":" + (b ? "1" : "0") + "}");
    }
    return b;
}
template <class C>
__attribute__((no_instrument_function)) inline bool loop0(int s, C&& c) {
    bool b = static_cast<bool>(c);
    if (active()) { sync(); emit("{\"e\":\"lp\",\"s\":" + std::to_string(s) + ",\"v\":" + (b ? "1" : "0") + "}"); }
    return b;
}
struct Frame {
    int s;
    template <class... A>
    __attribute__((no_instrument_function)) explicit Frame(int site, const A&... a) : s(site) {
        if (!active()) return;
        sync();
        std::string args;
        ((args += (args.empty() ? "" : ",") + js(a)), ...);
        emit("{\"e\":\"fn\",\"s\":" + std::to_string(s) + ",\"a\":[" + args + "]}");
    }
    __attribute__((no_instrument_function)) ~Frame() {
        if (active()) { sync(); emit("{\"e\":\"fx\",\"s\":" + std::to_string(s) + "}"); }
    }
};
template <class V>
__attribute__((no_instrument_function)) inline void var(int s, const V& v) {
    if (active()) { sync(); emit("{\"e\":\"var\",\"s\":" + std::to_string(s) + ",\"x\":" + js(v) + "}"); }
}
template <class T>
__attribute__((no_instrument_function)) inline decltype(auto) ret(int s, T&& x) {
    if (active()) { sync(); emit("{\"e\":\"rv\",\"s\":" + std::to_string(s) + ",\"x\":" + js(x) + "}"); }
    return std::forward<T>(x);
}

inline void start(const char* path) {
    out() = std::fopen(path, "w");
    R().on = true;
}
inline void stop() {
    if (!out()) return;
    sync();
    if (R().events >= R().limit) std::fprintf(out(), "{\"e\":\"truncated\"}\n");
    R().on = false;
    std::fflush(out());
}

}  // namespace dpt

namespace std {
template <class T, class A = allocator<T>> using dpt_vector = ::dpt::tvec<T, A>;
template <class K, class V, class C = less<K>, class Al = allocator<pair<const K, V>>>
using dpt_map = ::dpt::tmap_ordered<K, V, C, Al>;
template <class K, class V, class H = hash<K>, class E = equal_to<K>, class Al = allocator<pair<const K, V>>>
using dpt_unordered_map = ::dpt::tmap_hash<K, V, H, E, Al>;
}  // namespace std

#define vector dpt_vector
#define map dpt_map
#define unordered_map dpt_unordered_map