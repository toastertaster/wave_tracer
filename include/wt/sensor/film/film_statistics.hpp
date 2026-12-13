/*
*
* wave tracer
* Copyright  Shlomi Steinberg
*
* LICENSE: Creative Commons Attribution-NonCommercial 4.0 International
*
*/

#pragma once

#include <cstdint>
#include <vector>

#include <wt/math/common.hpp>

namespace wt::sensor {

/**
 * @brief Per-element sample statistics of a film's direct splats (forward transport), from which the Monte Carlo
 *        variance of each element's developed value follows.
 *
 *        A sample is one path traced by the integrator. Forward transport traces N paths, each from an emitter,
 *        and every path may deposit into any number of elements (several times into the same element, e.g. from
 *        several of its segments, and spread over neighbouring elements by the reconstruction filter). The
 *        contribution \f$ x_{i,e} \f$ of path \f$ i \f$ to element (and component) \f$ e \f$ is the sum of all of
 *        its deposits into \f$ e \f$; it is 0 for paths that do not reach \f$ e \f$, which still count among the N
 *        samples of every element. The film records, per element and component,
 *        \f[ S_1 = \sum_{i=1}^N x_{i,e}, \qquad S_2 = \sum_{i=1}^N x_{i,e}^2 , \f]
 *        and N, the paths traced (the same for every element). The developed value is \f$ F = s S_1 \f$, with
 *        `scale` \f$ s \f$ (one over the samples per element). As \f$ F = \frac{1}{N}\sum_i Y_i \f$ with i.i.d.
 *        \f$ Y_i = N s\, x_{i,e} \f$, the unbiased estimate of the variance of \f$ F \f$ is
 *        \f[ \widehat{\mathrm{Var}}[F] = \frac{s^2 N}{N-1}\left( S_2 - \frac{S_1^2}{N} \right) , \f]
 *        and the standard error of \f$ F \f$ is its square root.
 *
 *        Polarimetric films record each Stokes parameter separately (squares of each parameter).
 */
struct film_statistics_t {
    /** @brief Film elements per dimension (1 for unused dimensions). */
    vec3u32_t size;
    /** @brief Film dimensions: 1, 2 or 3. */
    std::uint32_t dimensions;
    /** @brief Components (channels) per element. */
    std::uint32_t components;
    /** @brief Values per component: 4 (Stokes parameters) for polarimetric films, otherwise 1. */
    std::uint32_t values_per_component;

    /**
     * @brief \f$ S_1 \f$: sums of the paths' contributions. Element ``p`` (linear index, x fastest, laid out as the
     *        developed film, i.e. after any flip) component ``c`` is ``sum[p*components + c]``; for a polarimetric
     *        film, its Stokes parameters are ``sum[(p*components + c)*4 + i]``.
     */
    std::vector<double> sum;
    /** @brief \f$ S_2 \f$: sums of the squares of the paths' contributions, laid out as `sum`. */
    std::vector<double> sum_of_squares;

    /** @brief N: samples (paths) of every element. */
    std::uint64_t samples;
    /** @brief The developed value of an element is `scale` times its `sum`. */
    double scale;
};

}
