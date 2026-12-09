// Request-local DRY history. Only accepted tokens persist between verify windows.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

namespace strata::core {
struct DryHistory {
    double multiplier = 0, base = 1.75;
    int allowed = 2, last_n = -1;
    std::vector<int32_t> breakers;
    std::vector<int32_t> tokens;
    std::unordered_map<int32_t, std::vector<int>> positions;
    std::vector<int> boundaries;
    using Penalties = std::map<int32_t, float>;

    bool active() const { return multiplier > 0 && last_n != 0; }
    bool breaker(int token) const { return std::find(breakers.begin(), breakers.end(), token) != breakers.end(); }
    void push(int token) {
        int pos = static_cast<int>(tokens.size());
        positions[token].push_back(pos);
        if (breaker(token)) boundaries.push_back(pos);
        tokens.push_back(token);
    }
    void rewind(size_t size) {
        while (tokens.size() > size) {
            const int token = tokens.back();
            if (breaker(token)) boundaries.pop_back();
            auto entry = positions.find(token);
            entry->second.pop_back();
            if (entry->second.empty()) positions.erase(entry);
            tokens.pop_back();
        }
    }
    Penalties penalties() const {
        Penalties result;
        int n = static_cast<int>(tokens.size());
        int start = last_n < 0 ? 0 : std::max(0, n - last_n);
        int suffix = boundaries.empty() ? start : std::max(start, boundaries.back() + 1);
        int minimum = std::max(1, allowed);
        if (!active() || n - suffix < minimum || n - start <= minimum) return result;
        const auto& ends = positions.at(tokens.back());
        // Saturating before conversion keeps long repeated sequences finite in the GPU sampler.
        constexpr double max_penalty = 1.e30;
        double log_multiplier = std::log(multiplier), log_base = std::log(base);
        int useful = minimum;
        if (base > 1 && multiplier < max_penalty) {
            double stop = allowed + std::ceil((std::log(max_penalty) - log_multiplier) / log_base);
            useful = static_cast<int>(std::min<double>(n, std::max<double>(minimum, stop)));
        }
        for (auto it = std::lower_bound(ends.begin(), ends.end(), start + minimum - 1);
             it != ends.end() && *it < n - 1; ++it) {
            const int end = *it, next = tokens[end + 1];
            if (breaker(next)) continue;
            const int cap = std::min({useful, n - suffix, end + 1 - start});
            int matched = 1;
            while (matched < cap && tokens[end - matched] == tokens[n - 1 - matched]) ++matched;
            if (matched >= minimum) {
                float penalty = static_cast<float>(std::exp(std::min(std::log(max_penalty),
                                                log_multiplier + (matched - allowed) * log_base)));
                result[next] = std::max(result[next], penalty);
            }
        }
        return result;
    }

    // All rows verified together must see the same adjustment. Keep the longest compatible prefix.
    int window(const std::vector<int32_t>& accepted, const int32_t* rows, int count, Penalties& first) {
        while (tokens.size() < accepted.size()) push(accepted[tokens.size()]);
        const size_t committed = tokens.size();
        int take = 0;
        for (; take < count; ++take) {
            push(rows[take]);
            auto row = penalties();
            if (take == 0) first = std::move(row);
            else if (row != first) break;
        }
        rewind(committed);
        return take;
    }
};
} // namespace strata::core
