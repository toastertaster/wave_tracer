/*
*
* wave tracer
* Copyright  Shlomi Steinberg
*
* LICENSE: Creative Commons Attribution-NonCommercial 4.0 International
*
*/

#pragma once

#include <string>
#include <memory>
#include <optional>
#include <vector>

#include <wt/sensor/sensor/film_backed_sensor.hpp>
#include <wt/sensor/sensor/virtual_sensor.hpp>
#include <wt/sensor/film/film.hpp>
#include <wt/sensor/film/path_tags.hpp>
#include <wt/sensor/sensor_sample.hpp>

#include <wt/beam/beam.hpp>
#include <wt/sampler/sampler.hpp>
#include <wt/spectrum/spectrum.hpp>

#include <wt/math/common.hpp>
#include <wt/math/range.hpp>
#include <wt/math/shapes/aabb.hpp>
#include <wt/math/shapes/ray.hpp>

#include <wt/wt_context.hpp>

namespace wt {

class scene_t;

namespace sensor {

/**
 * @brief A three-dimensional virtual volume sensor that records fluence.
 *        The sensor is an axis-aligned box in world space, divided into a grid of cells: `width` × `height` cells
 *        in x and y (the film's width and height), and a list of z layers (the film's depth). The layers either
 *        divide the box's z extent uniformly, or are given explicitly as z ranges (layers may be separated by
 *        gaps, which are not recorded).
 *
 *        Each cell records the fluence rate (the scalar flux): the spectral radiant flux per area integrated over
 *        all directions, i.e. the time-averaged power crossing a small sphere per its cross-sectional area. Fluence
 *        is isotropic, so a cell's reading equals that of an isotropic point detector averaged over the cell.
 *        In free space, at distance \f$ r \f$ from an isotropic point emitter of radiant intensity \f$ I \f$ (total
 *        power \f$ 4\pi I \f$), the fluence rate is \f$ I/r^2 \f$. Film values are in W/m² (for a discrete emission
 *        spectrum, of the emitter's spectral value in W/sr per unit spectral measure, as for other sensors).
 *
 *        Estimator (track length): every beam segment of a forward-transport path deposits, into each cell its
 *        central ray crosses, the beam's carried power times the length of the central ray inside the cell, per
 *        cell volume. The segment is clipped to its propagation range. The beam's finite envelope does not enter:
 *        a beam's power is a Monte Carlo sample of the radiance field, whose central ray is distributed over
 *        positions and directions as the field is, so the track length of the central ray estimates the cell-
 *        averaged fluence without bias, exactly as `virtual_plane_sensor_t` estimates irradiance from the crossing
 *        of the central ray (spreading the power over the envelope would act as a spatial blur).
 *
 *        Only forward transport writes to this sensor (forward `plt_path`): it supports direct splats only.
 *        No reconstruction filter is applied; each cell receives exactly its track-length deposits.
 *
 *        Path tags (optional, see `path_tags_t`): each deposit may also be recorded per the direction bin of its
 *        path's first segment and per the bin of its path length from the emitter to the deposit's position (the
 *        midpoint of the segment's track through the cell). The film then also holds, per cell and tag, the sum,
 *        the sum of squares and the count of the paths' contributions (see `path_tag_statistics_t`), in dense
 *        arrays of 24 bytes per cell, channel and tag.
 */
class virtual_volume_sensor_t final : public film_backed_sensor_scalar_t<3>, public virtual_coverage_sensor_t {
    friend class wt::scene_t;

    // the spatial standard deviation of a sourced beam, w.r.t. sensor element size
    static constexpr f_t beam_source_spatial_stddev = .25;

public:
    /** @brief Most tagged values (cells × channels × tags) supported: 2^28 (6 GiB of storage). */
    static constexpr std::uint64_t max_tagged_values = std::uint64_t(1)<<28;

private:
    aabb_t box;
    // z ranges of the layers, in ascending order, non-overlapping
    std::vector<pqrange_t<>> layer_ranges;

    // in metres, relative to box.min
    vec2_t cell_extent_m, recp_cell_extent_m;
    struct layer_t {
        f_t z0, z1;         // metres, relative to box.min.z
        f_t recp_norm;      // 1 / (total sensor elements × cell volume), 1/m³
    };
    std::vector<layer_t> layers;

    std::optional<path_tags_t> tags;

public:
    virtual_volume_sensor_t(const wt_context_t &ctx,
                            std::string id,
                            const aabb_t& box,
                            std::vector<pqrange_t<>> layer_ranges,
                            film_t film,
                            std::uint32_t samples_per_element,
                            bool ray_trace,
                            std::optional<path_tags_t> tags = std::nullopt);
    virtual_volume_sensor_t(virtual_volume_sensor_t&&) = default;

    /**
     * @brief The sensor's box.
     */
    [[nodiscard]] inline const auto& box_bounds() const noexcept { return box; }
    /**
     * @brief The z ranges of the layers.
     */
    [[nodiscard]] inline const auto& layer_bounds() const noexcept { return layer_ranges; }
    /**
     * @brief Extent of a cell in x and y.
     */
    [[nodiscard]] inline pqvec2_t cell_extent() const noexcept { return pqvec2_t{ cell_extent_m * u::m }; }

    /**
     * @brief Volume of a cell in a layer.
     */
    [[nodiscard]] inline volume_t cell_volume(std::uint32_t layer) const noexcept {
        return m::prod(cell_extent()) * layer_ranges[layer].length();
    }

    /**
     * @brief The path tags the sensor's films record, if any.
     */
    [[nodiscard]] inline const auto& path_tags() const noexcept { return tags; }

    /**
     * @brief Creates the sensor storage, which records the path tags, if any.
     */
    [[nodiscard]] std::unique_ptr<film_storage_handle_t> create_sensor_film(
            const wt_context_t &context,
            sensor_write_flags_e flags,
            bool statistics = false) const override;

    /**
     * @brief Total number of sensor elements (cells), per dimension.
     */
    [[nodiscard]] inline vec3u32_t sensor_elements() const noexcept override {
        return resolution();
    }

    /**
     * @brief Returns the world position of an element (cell): its centre, displaced by the fractional offset
     *        (in cell units).
     */
    [[nodiscard]] pqvec3_t position_for_element(const sensor::sensor_element_sample_t& element) const noexcept override;

    /**
     * @brief Returns the film element (cell) containing a world position. Positions outside the box or in a gap
     *        between layers are clamped to the nearest cell.
     */
    [[nodiscard]] sensor::sensor_element_sample_t element_for_position(const pqvec3_t& wp) const noexcept override;

    [[nodiscard]] bool is_delta_position() const noexcept override  { return false; }
    [[nodiscard]] bool is_delta_direction() const noexcept override { return false; }

    /**
     * @brief Only forward transport (direct splats).
     */
    [[nodiscard]] sensor_write_flags_e supported_write_flags() const noexcept override {
        return sensor_write_flags_e::writes_direct_splats;
    }

    [[nodiscard]] beam::sourcing_geometry_t sourcing_geometry(const wavenumber_t k) const noexcept;

    [[nodiscard]] inline beam::phase_space_extent_t sourcing_beam_extent(const wavenumber_t k) const noexcept override {
        return sourcing_geometry(k).phase_space_extent();
    }

    /**
     * @brief Unsupported (see `supported_write_flags()`): returns a sample of no importance.
     */
    [[nodiscard]] sensor_sample_t sample(sampler::sampler_t& sampler,
                                         const vec3u32_t& sensor_element,
                                         const wavenumber_t k) const noexcept override;

    /**
     * @brief No point connections: returns a sample of no importance. The fluence is estimated from the beam
     *        segments that cross the volume (see `integrate()`).
     */
    [[nodiscard]] sensor_direct_sample_t sample_direct(sampler::sampler_t& sampler,
                                                       const pqvec3_t& wp,
                                                       const wavenumber_t k) const noexcept override;

    /**
     * @brief No single-element connections: returns nothing. See `integrate()`.
     */
    [[nodiscard]] std::optional<sensor_direct_connection_t> Si(
            const spectral_radiant_flux_beam_t& beam,
            const pqrange_t<>& range) const noexcept override {
        return std::nullopt;
    }

    /**
     * @brief Integrates a beam segment over the volume: deposits, into each cell that the beam's central ray
     *        crosses within ``range``, the beam's power times the length of the ray inside the cell, per cell volume
     *        (and per total number of cells, the normalization of forward transport, which traces
     *        samples × elements paths).
     */
    void integrate(const spectral_radiant_flux_beam_t& beam,
                   const pqrange_t<>& range,
                   deposit_visitor_t& visitor) const noexcept override;

    /**
     * @brief Unsupported (see `supported_write_flags()`): returns 0.
     */
    [[nodiscard]] area_sampling_pd_t pdf_position(const pqvec3_t& p) const noexcept override {
        return area_sampling_pd_t{ area_density_t::zero() };
    }
    /**
     * @brief Unsupported (see `supported_write_flags()`): returns 0.
     */
    [[nodiscard]] solid_angle_sampling_pd_t pdf_direction(const pqvec3_t& p, const dir3_t& dir) const noexcept override {
        return solid_angle_density_t::zero();
    }

    [[nodiscard]] scene::element::info_t description() const override;

public:
    /**
     * @brief Loads a `<sensor type="virtual_volume">`.
     *        Attributes: ``min``, ``max`` (points, the box's corners), optional ``layers`` (string, a comma
     *        separated list of z ranges, e.g. "1m..2m, 10m..30m"; their count must equal the film's depth; default:
     *        the film's depth uniform layers spanning the box), ``samples``, ``ray_trace_only``, and a
     *        3-dimensional ``film`` (width × height × depth cells).
     *        Path tags (recorded if any of these is given): ``direction_azimuth_bins`` and
     *        ``direction_elevation_bins`` (integers, default 1), ``direction_up`` and ``direction_azimuth_zero``
     *        (vectors, default (0,1,0) and (1,0,0)), ``path_length_bins`` (integer, default 1) and
     *        ``path_length_bin_width`` (length; needed for more than 1 path-length bin).
     */
    static std::shared_ptr<virtual_volume_sensor_t> load(
            std::string id,
            scene::loader::loader_t* loader,
            const scene::loader::node_t& node,
            const wt::wt_context_t &context);
};

}
}
