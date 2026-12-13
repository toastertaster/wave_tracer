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
#include <memory>
#include <vector>

#include <wt/wt_context.hpp>
#include <wt/ads/ads.hpp>
#include <wt/sensor/film/film_storage.hpp>

#include "scene.hpp"
#include "render_results.hpp"

namespace wt {

class scene_renderer_t;

namespace gpu {
class geometry_t;
class renderer_t;
struct film_accumulators_t;
}

namespace scene {

/**
 * @brief Creates a sensor's film storage for rendering the scene with its integrator. The storage records
 *        per-element sample statistics (see `sensor::film_statistics_t`) if ``statistics`` is set or the sensor's
 *        film asks for them; throws if it would and the integrator cannot (see
 *        `integrator::integrator_t::completes_direct_samples()`).
 */
[[nodiscard]] std::unique_ptr<sensor::film_storage_handle_t> create_render_film(
        const scene_t& scene,
        const sensor::sensor_t& sensor,
        const wt_context_t& ctx,
        bool statistics);

/**
 * @brief Options of `render_accumulators_t`.
 */
struct render_accumulators_opts_t {
    /** @brief Record per-element sample statistics in every sensor's film (see `sensor::film_statistics_t`). Films
     *         whose ``statistics`` attribute is set record them regardless. */
    bool film_statistics = false;
};

/**
 * @brief Persistent render targets of a scene: one film storage per sensor (of a positive samples count), which
 *        renders add samples to, and which can be developed, and their statistics read, at any point between
 *        renders.
 *
 *        Render into the accumulators with a `scene_renderer_t` whose `render_opts_t::accumulators` points to
 *        them: such a render adds `render_opts_t::samples_per_element` (default: each sensor's requested samples
 *        per element) samples per element to each sensor's film, and develops the films with all samples
 *        accumulated. Each render is an increment: k renders of n samples per element accumulate the same
 *        estimate as one render of k·n samples per element (paths are independent; on the CPU the random
 *        numbers differ from those of a single render, so the films agree statistically, not exactly).
 *        GPU renders draw the random numbers of sample s of element e from its index (paths are indexed
 *        s·elements + e), continuing from the samples accumulated so far, so that for sensors of a single
 *        wavelength k increments trace the same paths as one render (up to the order in which the GPU adds
 *        them up); `reset()` restarts at sample 0. GPU renders do not record film statistics.
 *
 *        The scene's emitters may change between renders (e.g. `emitter::point_t::set_position()` or
 *        `emitter::point_t::set_emission_guide()`, followed by `scene_t::emitters_changed()`): call `emitters_changed()` before rendering again, keeping the samples
 *        accumulated so far or resetting them. The scene's geometry and acceleration structure are unaffected.
 *
 *        Not thread safe; the scene, its ADS and the context must outlive the accumulators, and must not be
 *        changed while rendering.
 */
class render_accumulators_t {
    friend class wt::scene_renderer_t;

public:
    /**
     * @brief A sensor's accumulators.
     */
    struct sensor_accumulators_t {
        const sensor::sensor_t* sensor;
        std::unique_ptr<sensor::film_storage_handle_t> film;
        /** @brief Samples per element accumulated. */
        std::size_t samples_per_element = 0;

        // GPU rendering: the renderer, which accumulates on the GPU (created by the first GPU render), the
        // accumulators read back from earlier renderers (kept over emitter changes), and the index of the
        // next sample the GPU traces
        std::unique_ptr<gpu::renderer_t> gpu_renderer;
        std::unique_ptr<gpu::film_accumulators_t> gpu_committed;
        std::uint64_t gpu_next_sample = 0;

        sensor_accumulators_t(const sensor::sensor_t* sensor,
                              std::unique_ptr<sensor::film_storage_handle_t> film) noexcept;
        sensor_accumulators_t(sensor_accumulators_t&&) noexcept;
        sensor_accumulators_t& operator=(sensor_accumulators_t&&) noexcept;
        ~sensor_accumulators_t() noexcept;

        /** @brief GPU: writes the samples accumulated on the GPU (and committed earlier) into `film`. */
        void update_film_from_gpu() const;
    };

private:
    const scene_t* scene;
    const wt_context_t* ctx;
    const ads::ads_t* ads;
    render_accumulators_opts_t opts;

    std::vector<sensor_accumulators_t> sensors;

    [[nodiscard]] sensor_accumulators_t* find(const sensor::sensor_t* sensor) noexcept;

public:
    /**
     * @brief Creates empty accumulators for the scene's sensors. Throws if film statistics are requested and
     *        the scene's integrator cannot record them (see `integrator_t::completes_direct_samples()`).
     */
    render_accumulators_t(const scene_t& scene,
                          const wt_context_t& ctx,
                          const ads::ads_t& ads,
                          render_accumulators_opts_t opts = {});
    render_accumulators_t(const render_accumulators_t&) = delete;
    render_accumulators_t& operator=(const render_accumulators_t&) = delete;
    ~render_accumulators_t() noexcept;

    [[nodiscard]] const auto& get_scene() const noexcept { return *scene; }
    [[nodiscard]] const auto& options() const noexcept { return opts; }

    /**
     * @brief Samples per element accumulated for a sensor (0 for sensors that are not rendered).
     */
    [[nodiscard]] std::size_t samples_per_element(const std::string& sensor_id) const noexcept;

    /**
     * @brief Discards all samples accumulated.
     */
    void reset();

    /**
     * @brief Call after the scene's emitters changed (see `scene_t::emitters_changed()`), before rendering again.
     * @param keep_samples keep the samples accumulated so far (rendered with the emitters as they were), or
     *                     discard them (as `reset()`)
     */
    void emitters_changed(bool keep_samples);

    /**
     * @brief Develops every sensor's film with the samples accumulated so far, with its statistics if recorded.
     */
    [[nodiscard]] render_result_t develop() const;
};

}
}
