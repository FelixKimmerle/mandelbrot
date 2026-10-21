#pragma once
// Minimal arbitrary-precision signed fixed-point number for deep zooms.
//
// Sign-magnitude, base 2^32 limbs, little-endian: mag_[n-1] is the integer
// part (|value| < 2^32), mag_[i] is weighted 2^(-32 * (n-1-i)). The limb count
// is chosen per number; mixed operations promote to the larger one.
// Only what the renderer needs: + - * and conversion from/to double.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>

class BigFixed {
public:
    static constexpr int kMaxLimbs = 40;  // ~1240 fractional bits

    BigFixed() = default;
    explicit BigFixed(double v, int limbs = kMaxLimbs) : n_(std::clamp(limbs, 2, kMaxLimbs)) {
        neg_ = v < 0.0;
        double a = std::fabs(v);
        double ip = std::floor(a);
        mag_[n_ - 1] = static_cast<uint32_t>(ip);
        a -= ip;
        for (int i = n_ - 2; i >= 0 && a > 0.0; --i) {
            a = std::ldexp(a, 32);
            const double limb = std::floor(a);
            mag_[i] = static_cast<uint32_t>(limb);
            a -= limb;
        }
        normalizeZero();
    }

    // Parses a plain decimal like "-0.743643887037158704752191506114774" with
    // full precision (no exponent notation).
    static std::optional<BigFixed> parse(std::string_view s, int limbs = kMaxLimbs) {
        bool neg = false;
        if (!s.empty() && (s[0] == '-' || s[0] == '+')) {
            neg = s[0] == '-';
            s.remove_prefix(1);
        }
        const size_t dot = s.find('.');
        const std::string_view ip = s.substr(0, dot);
        const std::string_view fp = dot == std::string_view::npos ? std::string_view{} : s.substr(dot + 1);
        if (ip.empty() && fp.empty()) return std::nullopt;

        BigFixed r(0.0, limbs);
        uint64_t integer = 0;
        for (char ch : ip) {
            if (ch < '0' || ch > '9' || integer > 0xffffffffull / 10) return std::nullopt;
            integer = integer * 10 + (ch - '0');
        }
        // Fraction from the last digit backwards: f = (f + digit) / 10.
        for (auto it = fp.rbegin(); it != fp.rend(); ++it) {
            if (*it < '0' || *it > '9') return std::nullopt;
            r.mag_[r.n_ - 1] = static_cast<uint32_t>(*it - '0');
            r.divideSmall(10);
        }
        r.mag_[r.n_ - 1] = static_cast<uint32_t>(integer);
        r.neg_ = neg;
        r.normalizeZero();
        return r;
    }

    // Fractional limbs needed so that `scale`-sized features keep ~96 spare bits.
    static int limbsForScale(double scale) {
        const double bits = std::max(0.0, -std::log2(scale)) + 96.0;
        return std::clamp(1 + static_cast<int>(std::ceil(bits / 32.0)), 3, kMaxLimbs);
    }

    int limbs() const { return n_; }

    BigFixed withLimbs(int limbs) const {
        limbs = std::clamp(limbs, 2, kMaxLimbs);
        BigFixed r;
        r.n_ = limbs;
        r.neg_ = neg_;
        const int shift = limbs - n_;  // > 0: append low limbs, < 0: truncate
        for (int i = 0; i < limbs; ++i) {
            const int src = i - shift;
            r.mag_[i] = (src >= 0 && src < n_) ? mag_[src] : 0u;
        }
        r.normalizeZero();
        return r;
    }

    double toDouble() const {
        double r = 0.0;
        for (int i = n_ - 1; i >= 0; --i) {
            if (mag_[i]) r += std::ldexp(static_cast<double>(mag_[i]), -32 * (n_ - 1 - i));
        }
        return neg_ ? -r : r;
    }

    BigFixed operator-() const {
        BigFixed r = *this;
        r.neg_ = !neg_;
        r.normalizeZero();
        return r;
    }

    friend BigFixed operator+(const BigFixed& a, const BigFixed& b) { return addSigned(a, b, false); }
    friend BigFixed operator-(const BigFixed& a, const BigFixed& b) { return addSigned(a, b, true); }
    friend BigFixed operator+(const BigFixed& a, double b) { return a + BigFixed(b, a.n_); }
    friend BigFixed operator-(const BigFixed& a, double b) { return a - BigFixed(b, a.n_); }
    BigFixed& operator+=(double b) { return *this = *this + b; }
    BigFixed& operator-=(double b) { return *this = *this - b; }

    friend BigFixed operator*(const BigFixed& a, const BigFixed& b) {
        const int n = std::max(a.n_, b.n_);
        const BigFixed x = a.withLimbs(n), y = b.withLimbs(n);
        // Full 2n-limb product, then keep limbs [n-1, 2n-2] (drop the extra
        // fractional scaling of 2^(-32(n-1)); integer overflow is ignored).
        std::array<uint32_t, 2 * kMaxLimbs> p{};
        for (int i = 0; i < n; ++i) {
            if (!x.mag_[i]) continue;
            uint64_t carry = 0;
            for (int j = 0; j < n; ++j) {
                const uint64_t t = uint64_t(x.mag_[i]) * y.mag_[j] + p[i + j] + carry;
                p[i + j] = static_cast<uint32_t>(t);
                carry = t >> 32;
            }
            p[i + n] = static_cast<uint32_t>(carry);
        }
        BigFixed r;
        r.n_ = n;
        r.neg_ = a.neg_ != b.neg_;
        for (int i = 0; i < n; ++i) r.mag_[i] = p[i + n - 1];
        r.normalizeZero();
        return r;
    }

    BigFixed doubled() const {
        BigFixed r = *this;
        uint32_t carry = 0;
        for (int i = 0; i < n_; ++i) {
            const uint32_t next = r.mag_[i] >> 31;
            r.mag_[i] = (r.mag_[i] << 1) | carry;
            carry = next;
        }
        return r;
    }

private:
    void divideSmall(uint32_t d) {
        uint64_t rem = 0;
        for (int i = n_ - 1; i >= 0; --i) {
            const uint64_t cur = (rem << 32) | mag_[i];
            mag_[i] = static_cast<uint32_t>(cur / d);
            rem = cur % d;
        }
    }

    static int cmpMag(const BigFixed& a, const BigFixed& b, int n) {
        for (int i = n - 1; i >= 0; --i) {
            if (a.mag_[i] != b.mag_[i]) return a.mag_[i] < b.mag_[i] ? -1 : 1;
        }
        return 0;
    }

    static BigFixed addSigned(const BigFixed& a, const BigFixed& bIn, bool negateB) {
        const int n = std::max(a.n_, bIn.n_);
        const BigFixed x = a.withLimbs(n);
        BigFixed y = bIn.withLimbs(n);
        if (negateB) y.neg_ = !y.neg_;

        BigFixed r;
        r.n_ = n;
        if (x.neg_ == y.neg_) {
            uint64_t carry = 0;
            for (int i = 0; i < n; ++i) {
                const uint64_t t = uint64_t(x.mag_[i]) + y.mag_[i] + carry;
                r.mag_[i] = static_cast<uint32_t>(t);
                carry = t >> 32;
            }
            r.neg_ = x.neg_;
        } else {
            const bool xBigger = cmpMag(x, y, n) >= 0;
            const BigFixed& big = xBigger ? x : y;
            const BigFixed& small = xBigger ? y : x;
            int64_t borrow = 0;
            for (int i = 0; i < n; ++i) {
                int64_t t = int64_t(big.mag_[i]) - small.mag_[i] - borrow;
                borrow = t < 0;
                if (t < 0) t += (int64_t(1) << 32);
                r.mag_[i] = static_cast<uint32_t>(t);
            }
            r.neg_ = big.neg_;
        }
        r.normalizeZero();
        return r;
    }

    void normalizeZero() {
        for (int i = 0; i < n_; ++i) {
            if (mag_[i]) return;
        }
        neg_ = false;
    }

    bool neg_ = false;
    int n_ = 2;
    std::array<uint32_t, kMaxLimbs> mag_{};
};
