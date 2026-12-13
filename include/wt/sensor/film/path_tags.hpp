/*
*
* wave tracer
* Copyright  Shlomi Steinberg
*
* LICENSE: Creative Commons Attribution-NonCommercial 4.0 International
*
*/

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <wt/math/common.hpp>
#include <wt/math/direction_bins.hpp>
#include <wt/wt_context.hpp>

#include <wt/util/thread_pool/tpool.hpp>
#include <wt/util/thread_pool/tpool_worker_arena.hpp>

namespace wt::sensor {

/** @brief The tag of a deposit that is not tagged. */
inline constexpr std::uint32_t no_path_tag = ~std::uint32_t(0);

/**
 * @brief Path tags: attributes of the path a deposit comes from, binned. A deposit's tag is
 *        \f$ t = d \cdot N_L + l \f$, of
 *        - its direction bin \f$ d \f$: the bin (see `direction_bins_t`) of the direction of the path's first segment,
 *          as it leaves the emitter, and
 *        - its path-length bin \f$ l = \min(\lfloor L / w \rfloor, N_L-1) \f$: \f$ L \f$ is the total length of
 *          the path from the emitter to the deposit's position (the sum of its segments' lengths), \f$ w \f$ the
 *          bin width and \f$ N_L \f$ the bin count. Longer paths fall into the last bin, so every deposit is
 *          tagged.
 */
struct path_tags_t {
    direction_bins_t directions;
    /** @brief Path-length bin width, in metres. */
    double path_length_bin_width = 1;
    std::uint32_t path_length_bins = 1;

    /** @brief Tags count: direction bins × path-length bins. */
    [[nodiscard]] inline std::uint32_t count() const noexcept { return directions.count()*path_length_bins; }

    /** @brief The path-length bin of a path length, in metres. */
    [[nodiscard]] inline std::uint32_t path_length_bin(double length_m) const noexcept {
        const auto l = std::floor(length_m / path_length_bin_width);
        if (!(l>=0)) return 0;
        return l>=double(path_length_bins) ? path_length_bins-1 : std::uint32_t(l);
    }

    /**
     * @brief The tag of a deposit, from the first tag of its path's direction bin (see `first_tag()`).
     * @param length_m total path length from the emitter to the deposit, in metres
     */
    [[nodiscard]] inline std::uint32_t tag(std::uint32_t first_tag, double length_m) const noexcept {
        return first_tag + path_length_bin(length_m);
    }
    /**
     * @brief The first tag of a path: of its direction bin and path-length bin 0.
     * @param launch_dir direction of the path's first segment
     */
    [[nodiscard]] inline std::uint32_t first_tag(const vec3_t& launch_dir) const noexcept {
        return directions.bin(launch_dir)*path_length_bins;
    }

    /**
     * @brief The tag of a deposit.
     * @param launch_dir direction of the path's first segment
     * @param length_m total path length from the emitter to the deposit, in metres
     */
    [[nodiscard]] inline std::uint32_t tag(const vec3_t& launch_dir, double length_m) const noexcept {
        return directions.bin(launch_dir)*path_length_bins + path_length_bin(length_m);
    }
};

/**
 * @brief The path-tagged sums of a film's direct splats, and their per-element sample statistics (see
 *        `film_statistics_t`), for the tagged values that any path reached.
 *
 *        A tagged value is a film element (cell) component and a tag (see `path_tags_t`). Its index is
 *        ``(element*components + component)*tags + tag``, with the element's linear index x fastest, laid out as
 *        the developed film. Per tagged value, with \f$ x_i \f$ the sum of path \f$ i \f$'s deposits of that tag
 *        into that element component: `sum` \f$ = \sum_i x_i \f$, `sum_of_squares` \f$ = \sum_i x_i^2 \f$, and
 *        `count` the number of paths with \f$ x_i \neq 0 \f$. Over the tags, the sums add up to the film's own
 *        sums (up to floating-point rounding). The developed value is `scale` × `sum`; its variance estimate is
 *        \f$ s^2 N/(N-1)\,(S_2 - S_1^2/N) \f$ with N = `samples`.
 *        Polarimetric films tag the intensity (Stokes I) only.
 */
struct path_tag_statistics_t {
    /** @brief Film elements per dimension (1 for unused dimensions). */
    vec3u32_t size;
    /** @brief Components (channels) per element. */
    std::uint32_t components;
    path_tags_t tags;

    /** @brief Indices of the tagged values reached, ascending. */
    std::vector<std::uint64_t> index;
    std::vector<double> sum;
    std::vector<double> sum_of_squares;
    std::vector<std::uint64_t> count;

    /** @brief N: samples (paths). */
    std::uint64_t samples;
    /** @brief The developed value of a tagged value is `scale` times its `sum`. */
    double scale;
};

/**
 * @brief Storage of path-tagged deposits: dense sums, sums of squares and path counts per tagged value (24 bytes
 *        each, together), shared by the thread pool's workers, and each worker's deposits of its path in progress.
 */
class path_tag_store_t {
public:
    path_tag_store_t(const wt_context_t& ctx, std::size_t element_components, path_tags_t tags)
        : tags(std::move(tags)),
          values(element_components * std::size_t(this->tags.count())),
          accumulators(values),
          scratch(ctx.threadpool->create_worker_arena(path_scratch_t{}))
    {}

    [[nodiscard]] inline const auto& get_tags() const noexcept { return tags; }
    [[nodiscard]] inline std::uint32_t tags_count() const noexcept { return tags.count(); }

    /**
     * @brief Adds a deposit to the calling worker's path in progress.
     * @param element_component (element linear index)*components + component
     * (thread safe; from thread pool workers only)
     */
    inline void deposit(std::size_t element_component, std::uint32_t tag, double value) noexcept {
        if (value==0) return;
        scratch.get().deposits.emplace_back(element_component*tags_count() + tag, value);
    }

    /**
     * @brief Completes the calling worker's path: adds its per-tagged-value contributions to the sums.
     * (thread safe; from thread pool workers only)
     */
    inline void complete_path() noexcept {
        auto& s = scratch.get();
        ++s.paths;
        auto& d = s.deposits;
        if (d.empty()) return;

        std::sort(d.begin(), d.end(), [](const auto& a, const auto& b) { return a.first<b.first; });
        for (std::size_t i=0; i<d.size();) {
            const auto idx = d[i].first;
            double x = 0;
            for (; i<d.size() && d[i].first==idx; ++i)
                x += d[i].second;
            auto& a = accumulators[idx];
            std::atomic_ref<double>(a.sum).fetch_add(x, std::memory_order_relaxed);
            std::atomic_ref<double>(a.sum_of_squares).fetch_add(x*x, std::memory_order_relaxed);
            std::atomic_ref<std::uint64_t>(a.count).fetch_add(1, std::memory_order_relaxed);
        }
        d.clear();
    }

    /**
     * @brief The tagged values reached so far.
     * @param element_map maps an element's storage linear index to its index in the developed layout
     */
    template <typename F>
    [[nodiscard]] path_tag_statistics_t statistics(const vec3u32_t& size,
                                                   std::uint32_t components,
                                                   std::size_t samples_per_element,
                                                   F&& element_map) const {
        path_tag_statistics_t ret{
            .size = size,
            .components = components,
            .tags = tags,
            .samples = 0,
            .scale = samples_per_element>0 ? 1/double(samples_per_element) : 0,
        };
        for (const auto& s : scratch)
            ret.samples += s.paths;

        const auto ntags = std::size_t(tags_count());
        const auto per_element = std::size_t(components)*ntags;
        for (std::size_t i=0; i<values; ++i) {
            auto& a = const_cast<accumulator_t&>(accumulators[i]);
            const auto n = std::atomic_ref<std::uint64_t>(a.count).load(std::memory_order_relaxed);
            if (n==0) continue;
            const auto element = i / per_element;
            const auto rest = i % per_element;
            ret.index.push_back(std::uint64_t(element_map(element))*per_element + rest);
            ret.sum.push_back(std::atomic_ref<double>(a.sum).load(std::memory_order_relaxed));
            ret.sum_of_squares.push_back(std::atomic_ref<double>(a.sum_of_squares).load(std::memory_order_relaxed));
            ret.count.push_back(n);
        }

        // ascending in the developed layout
        std::vector<std::size_t> order(ret.index.size());
        for (std::size_t i=0;i<order.size();++i) order[i] = i;
        if (!std::is_sorted(ret.index.begin(), ret.index.end())) {
            std::sort(order.begin(), order.end(), [&](auto a, auto b) { return ret.index[a]<ret.index[b]; });
            const auto permute = [&](auto& v) {
                auto w = v;
                for (std::size_t i=0;i<order.size();++i) w[i] = v[order[i]];
                v = std::move(w);
            };
            permute(ret.index);
            permute(ret.sum);
            permute(ret.sum_of_squares);
            permute(ret.count);
        }
        return ret;
    }

private:
    struct path_scratch_t {
        std::vector<std::pair<std::uint64_t, double>> deposits;
        std::uint64_t paths = 0;
    };

    // a tagged value's sums and path count, together (one cache line access per update)
    struct accumulator_t {
        double sum = 0, sum_of_squares = 0;
        std::uint64_t count = 0;
    };

    path_tags_t tags;
    std::size_t values;
    std::vector<accumulator_t> accumulators;
    thread_pool::tpool_worker_arena_t<path_scratch_t> scratch;
};

}
