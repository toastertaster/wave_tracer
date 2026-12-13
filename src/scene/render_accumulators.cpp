/*
*
* wave tracer
* Copyright  Shlomi Steinberg
*
* LICENSE: Creative Commons Attribution-NonCommercial 4.0 International
*
*/

#include <stdexcept>

#include <wt/scene/render_accumulators.hpp>
#include <wt/gpu/renderer.hpp>
#include <wt/integrator/integrator.hpp>

using namespace wt;
using namespace wt::scene;


render_accumulators_t::sensor_accumulators_t::sensor_accumulators_t(
        const sensor::sensor_t* sensor,
        std::unique_ptr<sensor::film_storage_handle_t> film) noexcept
    : sensor(sensor), film(std::move(film))
{}
render_accumulators_t::sensor_accumulators_t::sensor_accumulators_t(sensor_accumulators_t&&) noexcept = default;
render_accumulators_t::sensor_accumulators_t& render_accumulators_t::sensor_accumulators_t::operator=(
        sensor_accumulators_t&&) noexcept = default;
render_accumulators_t::sensor_accumulators_t::~sensor_accumulators_t() noexcept = default;

void render_accumulators_t::sensor_accumulators_t::update_film_from_gpu() const {
    if (!gpu_renderer && !gpu_committed)
        return;

    gpu::film_accumulators_t accumulated;
    if (gpu_committed)
        accumulated = *gpu_committed;
    if (gpu_renderer)
        accumulated.add(gpu_renderer->read_accumulators());
    if (!accumulated.empty())
        accumulated.write(*film);
}


std::unique_ptr<sensor::film_storage_handle_t> wt::scene::create_render_film(
        const scene_t& scene,
        const sensor::sensor_t& sensor,
        const wt_context_t& ctx,
        bool statistics) {
    const auto& integrator = scene.integrator();
    const auto unsupported = [&]() {
        return std::runtime_error("(scene_renderer) sensor <" + sensor.get_id() + ">: film statistics are "
                                  "recorded for integrators that complete each path as a sample of direct splats "
                                  "(forward plt_path); integrator <" + integrator.get_id() + "> does not");
    };
    if (statistics && !integrator.completes_direct_samples())
        throw unsupported();

    auto film = sensor.create_sensor_film(ctx, integrator.sensor_write_flags(), statistics);
    if (film->records_statistics() && !integrator.completes_direct_samples())
        throw unsupported();
    if (film->records_path_tags() && !integrator.completes_direct_samples())
        throw std::runtime_error("(scene_renderer) sensor <" + sensor.get_id() + ">: path tags are recorded for "
                                 "integrators that complete each path as a sample of direct splats (forward "
                                 "plt_path); integrator <" + integrator.get_id() + "> does not");
    return film;
}


render_accumulators_t::render_accumulators_t(const scene_t& scene,
                                             const wt_context_t& ctx,
                                             const ads::ads_t& ads,
                                             render_accumulators_opts_t opts)
    : scene(&scene), ctx(&ctx), ads(&ads), opts(opts)
{
    reset();
}

render_accumulators_t::~render_accumulators_t() noexcept = default;

render_accumulators_t::sensor_accumulators_t* render_accumulators_t::find(const sensor::sensor_t* sensor) noexcept {
    for (auto& s : sensors)
        if (s.sensor==sensor)
            return &s;
    return nullptr;
}

std::size_t render_accumulators_t::samples_per_element(const std::string& sensor_id) const noexcept {
    for (const auto& s : sensors)
        if (s.sensor->get_id()==sensor_id)
            return s.samples_per_element;
    return 0;
}

void render_accumulators_t::reset() {
    // new films, created before the old are released, so that a failure leaves the accumulators as they were
    std::vector<sensor_accumulators_t> fresh;
    for (const auto& scs : scene->sensors()) {
        const auto* s = scs.get_sensor();
        // sensors of no samples are not rendered
        if (s->requested_samples_per_element()==0) continue;
        fresh.emplace_back(s, create_render_film(*scene, *s, *ctx, opts.film_statistics));
    }
    sensors = std::move(fresh);
}

void render_accumulators_t::emitters_changed(bool keep_samples) {
    if (!keep_samples) {
        reset();
        return;
    }

    // GPU renderers compile the emitters: fold what they accumulated into the committed accumulators, and
    // render with new renderers (on the same uploaded geometry), continuing the sample indices
    for (auto& s : sensors) {
        if (!s.gpu_renderer) continue;
        s.gpu_renderer->finish();
        auto accumulated = s.gpu_renderer->read_accumulators();
        if (s.gpu_committed)
            accumulated.add(*s.gpu_committed);
        s.gpu_committed = std::make_unique<gpu::film_accumulators_t>(std::move(accumulated));
        s.gpu_renderer.reset();
    }
}
