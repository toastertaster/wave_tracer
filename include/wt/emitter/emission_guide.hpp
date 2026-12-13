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
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <wt/math/common.hpp>
#include <wt/math/direction_bins.hpp>
#include <wt/sampler/sampler.hpp>

namespace wt::emitter {

/**
 * @brief A distribution of emission directions: a mixture of a piecewise-constant table over equal-area direction
 *        bins (see `direction_bins_t`), uniform within each bin, and the uniform distribution over the sphere.
 *        With table weights \f$ w_b \f$ normalized to \f$ p_b = w_b / \sum w \f$, \f$ N \f$ bins of solid angle
 *        \f$ 4\pi/N \f$ each, and uniform weight \f$ \beta \f$, the density of a direction in bin \f$ b \f$ is
 *        \f[ p(\hat{k}) = \frac{1}{4\pi}\left( (1-\beta)\, N p_b + \beta \right) \quad \text{sr}^{-1} . \f]
 */
class emission_guide_t {
public:
    struct sample_t {
        vec3_t dir;
        /** @brief Density, per steradian. */
        f_t pdf;
    };

private:
    direction_bins_t directions;
    std::vector<double> pmf;
    // cumulative pmf, size bins+1
    std::vector<double> cdf;
    double uniform_weight;

public:
    /**
     * @brief Throws if ``weights`` does not have one weight per bin, a weight is negative or not finite, the
     *        weights sum to 0 while ``uniform_weight`` < 1, or ``uniform_weight`` is not in [0,1].
     * @param weights non-negative weight of each direction bin (need not be normalized)
     * @param uniform_weight the probability of drawing from the uniform distribution
     */
    emission_guide_t(direction_bins_t directions,
                     const std::vector<double>& weights,
                     double uniform_weight)
        : directions(std::move(directions)), uniform_weight(uniform_weight)
    {
        const auto n = this->directions.count();
        if (weights.size()!=n)
            throw std::invalid_argument("(emission guide) the table must have one weight per direction bin (" +
                                        std::to_string(n) + "), got " + std::to_string(weights.size()));
        if (!(uniform_weight>=0 && uniform_weight<=1))
            throw std::invalid_argument("(emission guide) the uniform weight must lie in [0,1]");
        double total = 0;
        for (const auto w : weights) {
            if (!(w>=0) || !std::isfinite(w))
                throw std::invalid_argument("(emission guide) table weights must be finite and non-negative");
            total += w;
        }
        if (!(total>0)) {
            if (uniform_weight<1)
                throw std::invalid_argument("(emission guide) table weights must not all be 0 unless the uniform "
                                            "weight is 1");
            pmf.assign(n, 1/double(n));
        } else {
            pmf.resize(n);
            for (std::size_t i=0;i<n;++i) pmf[i] = weights[i]/total;
        }
        cdf.resize(n+1);
        cdf[0] = 0;
        for (std::size_t i=0;i<n;++i) cdf[i+1] = cdf[i] + pmf[i];
        cdf[n] = 1;
    }

    [[nodiscard]] inline const auto& bins() const noexcept { return directions; }
    [[nodiscard]] inline const auto& table() const noexcept { return pmf; }
    [[nodiscard]] inline double get_uniform_weight() const noexcept { return uniform_weight; }

    /** @brief Density of a direction drawn from bin ``bin``, per steradian. */
    [[nodiscard]] inline f_t pdf_of_bin(std::uint32_t bin) const noexcept {
        return f_t(((1-uniform_weight) * double(directions.count()) * pmf[bin] + uniform_weight) /
                   (4*std::numbers::pi));
    }
    /** @brief Density of a direction, per steradian. */
    [[nodiscard]] inline f_t pdf(const vec3_t& dir) const noexcept {
        return pdf_of_bin(directions.bin(dir));
    }

    [[nodiscard]] inline sample_t sample(sampler::sampler_t& sampler) const noexcept {
        const auto u = sampler.r();
        if (u<uniform_weight) {
            const auto d = vec3_t{ sampler.uniform_sphere() };
            return { .dir = d, .pdf = pdf(d) };
        }
        // a bin from the table, then uniformly within it
        const auto ub = double(sampler.r());
        auto bin = std::uint32_t(std::upper_bound(cdf.begin(), cdf.end(), ub) - cdf.begin());
        bin = std::clamp<std::uint32_t>(bin, 1, directions.count()) - 1;
        // skip bins of no probability (u may equal a cumulative value)
        while (pmf[bin]==0 && bin+1<directions.count()) ++bin;
        while (pmf[bin]==0 && bin>0) --bin;
        const auto d = directions.direction(bin, sampler.r2());
        return { .dir = d, .pdf = pdf_of_bin(bin) };
    }
};

}
