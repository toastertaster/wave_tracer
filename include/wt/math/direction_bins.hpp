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

#include <wt/math/common.hpp>

namespace wt {

/**
 * @brief An equal-area binning of the unit sphere of directions: `azimuth_bins` azimuths × `elevation_bins` bands
 *        of equal sin(elevation), in a frame given by an up axis \f$ \hat{u} \f$ and an azimuth-zero axis.
 *
 *        Frame: \f$ \hat{e} \f$ is the azimuth-zero axis made orthogonal to \f$ \hat{u} \f$ and normalized
 *        (\f$ \hat{e} \propto z - (z\cdot\hat{u})\,\hat{u} \f$), and \f$ \hat{n} = \hat{u} \times \hat{e} \f$.
 *        For a unit direction \f$ \hat{k} \f$:
 *        \f[ s = \hat{k}\cdot\hat{u} \in [-1,1], \qquad
 *            \phi = \operatorname{atan2}(\hat{k}\cdot\hat{n},\, \hat{k}\cdot\hat{e}) \bmod 2\pi \in [0,2\pi) , \f]
 *        \f[ a = \min\!\left(\left\lfloor \frac{\phi}{2\pi} N_{az} \right\rfloor, N_{az}-1\right), \qquad
 *            b = \min\!\left(\left\lfloor \frac{s+1}{2} N_{el} \right\rfloor, N_{el}-1\right), \f]
 *        and the bin is \f$ b N_{az} + a \f$. Band 0 is the band about \f$ -\hat{u} \f$. Every bin subtends the
 *        same solid angle, \f$ 4\pi/(N_{az} N_{el}) \f$. Computed in double precision.
 */
struct direction_bins_t {
    std::uint32_t azimuth_bins = 1;
    std::uint32_t elevation_bins = 1;
    // orthonormal frame, double precision
    double up[3] = { 0,1,0 };
    double east[3] = { 1,0,0 };
    double north[3] = { 0,0,-1 };

    direction_bins_t() noexcept = default;

    /**
     * @brief Throws if a count is 0, an axis is not finite or vanishes, or the azimuth-zero axis is parallel to
     *        the up axis.
     */
    direction_bins_t(std::uint32_t azimuth_bins, std::uint32_t elevation_bins,
                     const vec3_t& up_axis, const vec3_t& azimuth_zero_axis)
        : azimuth_bins(azimuth_bins), elevation_bins(elevation_bins)
    {
        if (azimuth_bins==0 || elevation_bins==0)
            throw std::invalid_argument("(direction bins) bin counts must be positive");

        double u[3] = { double(up_axis.x), double(up_axis.y), double(up_axis.z) };
        double z[3] = { double(azimuth_zero_axis.x), double(azimuth_zero_axis.y), double(azimuth_zero_axis.z) };
        const auto ul = std::sqrt(dot(u,u));
        if (!(ul>0) || !std::isfinite(ul))
            throw std::invalid_argument("(direction bins) the up axis must be finite and non-zero");
        for (auto& x : u) x /= ul;

        const auto zu = dot(z,u);
        double e[3] = { z[0]-zu*u[0], z[1]-zu*u[1], z[2]-zu*u[2] };
        const auto el = std::sqrt(dot(e,e));
        if (!(el>1e-9*std::sqrt(dot(z,z))) || !std::isfinite(el))
            throw std::invalid_argument("(direction bins) the azimuth-zero axis must be finite and not parallel to "
                                        "the up axis");
        for (auto& x : e) x /= el;

        for (int i=0;i<3;++i) { up[i] = u[i]; east[i] = e[i]; }
        // n = u × e
        north[0] = u[1]*e[2] - u[2]*e[1];
        north[1] = u[2]*e[0] - u[0]*e[2];
        north[2] = u[0]*e[1] - u[1]*e[0];
    }

    [[nodiscard]] inline std::uint32_t count() const noexcept { return azimuth_bins*elevation_bins; }

    /** @brief Solid angle of each bin, in steradians. */
    [[nodiscard]] inline double bin_solid_angle() const noexcept {
        return 4*std::numbers::pi / double(count());
    }

    /**
     * @brief The bin of a direction (need not be normalized; a zero direction falls in bin 0).
     */
    [[nodiscard]] inline std::uint32_t bin(const vec3_t& dir) const noexcept {
        const double k[3] = { double(dir.x), double(dir.y), double(dir.z) };
        const auto len = std::sqrt(dot(k,k));
        if (!(len>0))
            return 0;
        const auto s = std::clamp(dot(k,up)/len, -1.0, 1.0);
        auto phi = std::atan2(dot(k,north), dot(k,east));
        if (phi<0) phi += 2*std::numbers::pi;

        const auto a = std::min<std::uint32_t>(
                std::uint32_t(std::max(0.0, std::floor(phi / (2*std::numbers::pi) * azimuth_bins))),
                azimuth_bins-1);
        const auto b = std::min<std::uint32_t>(
                std::uint32_t(std::max(0.0, std::floor((s+1)/2 * elevation_bins))),
                elevation_bins-1);
        return b*azimuth_bins + a;
    }

    /**
     * @brief The direction of bin ``bin`` at fractional position ``u`` within it: ``u.x`` in azimuth, ``u.y`` in
     *        sin(elevation). Uniform ``u`` in [0,1)² gives directions uniformly distributed (w.r.t. solid angle)
     *        within the bin; ``u`` = (½,½) gives the bin's centre: azimuth \f$ (a+\frac12)\,2\pi/N_{az} \f$ and
     *        \f$ s = -1 + (b+\frac12)\,2/N_{el} \f$.
     */
    [[nodiscard]] inline vec3_t direction(std::uint32_t bin, const vec2_t& u) const noexcept {
        const auto a = bin % azimuth_bins;
        const auto b = bin / azimuth_bins;
        const auto phi = (double(a) + double(u.x)) * 2*std::numbers::pi / azimuth_bins;
        const auto s = std::clamp(-1 + (double(b) + double(u.y)) * 2 / elevation_bins, -1.0, 1.0);
        const auto c = std::sqrt(std::max(0.0, 1-s*s));
        const auto cp = std::cos(phi), sp = std::sin(phi);
        return vec3_t{
            f_t(c*(cp*east[0] + sp*north[0]) + s*up[0]),
            f_t(c*(cp*east[1] + sp*north[1]) + s*up[1]),
            f_t(c*(cp*east[2] + sp*north[2]) + s*up[2]),
        };
    }

    /** @brief The centre direction of a bin. */
    [[nodiscard]] inline vec3_t centre(std::uint32_t bin) const noexcept {
        return direction(bin, vec2_t{ f_t(.5), f_t(.5) });
    }

    [[nodiscard]] inline vec3_t up_axis() const noexcept { return vec3_t{ f_t(up[0]), f_t(up[1]), f_t(up[2]) }; }
    [[nodiscard]] inline vec3_t azimuth_zero_axis() const noexcept {
        return vec3_t{ f_t(east[0]), f_t(east[1]), f_t(east[2]) };
    }

private:
    static inline double dot(const double* a, const double* b) noexcept {
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
    }
};

}
