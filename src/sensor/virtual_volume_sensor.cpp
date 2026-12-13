/*
*
* wave tracer
* Copyright  Shlomi Steinberg
*
* LICENSE: Creative Commons Attribution-NonCommercial 4.0 International
*
*/

#include <string>
#include <sstream>
#include <optional>
#include <utility>
#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>

#include <wt/scene/loader/node.hpp>
#include <wt/scene/element/attributes.hpp>

#include <wt/sensor/sensor/virtual_volume_sensor.hpp>
#include <wt/sensor/film/film.hpp>

#include <wt/util/format/parse_quantity.hpp>
#include <wt/util/format/utils.hpp>

#include <wt/scene/loader/node_readers.hpp>

#include <wt/math/intersect/ray.hpp>

using namespace wt;
using namespace wt::sensor;


virtual_volume_sensor_t::virtual_volume_sensor_t(const wt_context_t &ctx,
                                                 std::string id,
                                                 const aabb_t& box,
                                                 std::vector<pqrange_t<>> layer_ranges,
                                                 film_t film,
                                                 std::uint32_t samples_per_element,
                                                 bool ray_trace,
                                                 std::optional<path_tags_t> tags)
    : film_backed_sensor_t(ctx,
                           std::move(id),
                           std::move(film),
                           samples_per_element,
                           ray_trace),
      box(box),
      layer_ranges(std::move(layer_ranges)),
      tags(std::move(tags))
{
    const auto res = resolution();
    assert(this->layer_ranges.size()==res.z);

    const auto box_extent = u::to_m(box.max - box.min);
    cell_extent_m = vec2_t{ box_extent.x, box_extent.y } / vec2_t{ res.x, res.y };
    recp_cell_extent_m = f_t(1) / cell_extent_m;

    const auto elements = f_t(res.x) * f_t(res.y) * f_t(res.z);
    const auto zmin = u::to_m(box.min.z);
    layers.reserve(this->layer_ranges.size());
    for (const auto& r : this->layer_ranges) {
        const auto z0 = u::to_m(r.min) - zmin;
        const auto z1 = u::to_m(r.max) - zmin;
        const auto volume = cell_extent_m.x * cell_extent_m.y * (z1-z0);
        layers.push_back(layer_t{ .z0 = z0, .z1 = z1, .recp_norm = f_t(1) / (elements * volume) });
    }
}

std::unique_ptr<film_storage_handle_t> virtual_volume_sensor_t::create_sensor_film(
        const wt_context_t &context,
        sensor_write_flags_e flags,
        bool statistics) const {
    auto storage = film_backed_sensor_scalar_t<3>::create_sensor_film(context, flags, statistics);
    if (tags)
        storage->record_path_tags(context, *tags);
    return storage;
}

pqvec3_t virtual_volume_sensor_t::position_for_element(const sensor::sensor_element_sample_t& element) const noexcept {
    const auto& e = element.element;
    const auto& o = element.offset;
    const auto layer = m::min<std::uint32_t>(e.z, (std::uint32_t)layers.size()-1);
    const auto& l = layers[layer];
    const auto local = vec3_t{
        (e.x + o.x + f_t(.5)) * cell_extent_m.x,
        (e.y + o.y + f_t(.5)) * cell_extent_m.y,
        l.z0 + (o.z + f_t(.5)) * (l.z1-l.z0),
    };
    return box.min + local * u::m;
}

sensor::sensor_element_sample_t virtual_volume_sensor_t::element_for_position(const pqvec3_t& wp) const noexcept {
    const auto res = resolution();
    const auto p = u::to_m(wp - box.min);

    const auto fx = p.x * recp_cell_extent_m.x;
    const auto fy = p.y * recp_cell_extent_m.y;
    const auto ix = (std::uint32_t)m::clamp(m::floor(fx), f_t(0), f_t(res.x-1));
    const auto iy = (std::uint32_t)m::clamp(m::floor(fy), f_t(0), f_t(res.y-1));

    // the layer containing z, or the nearest one
    std::uint32_t iz = 0;
    f_t best = limits<f_t>::infinity();
    for (std::uint32_t l=0; l<layers.size(); ++l) {
        const auto d = p.z<layers[l].z0 ? layers[l].z0-p.z : p.z>layers[l].z1 ? p.z-layers[l].z1 : 0;
        if (d<best) { best = d; iz = l; }
    }
    const auto& l = layers[iz];
    const auto fz = (m::clamp(p.z, l.z0, l.z1) - l.z0) / (l.z1-l.z0);

    return {
        .element = vec3u32_t{ ix, iy, iz },
        .offset  = vec3_t{ fx - ix - f_t(.5), fy - iy - f_t(.5), fz - f_t(.5) },
    };
}

beam::sourcing_geometry_t virtual_volume_sensor_t::sourcing_geometry(const wavenumber_t k) const noexcept {
    const auto initial_spatial_extent =
        (cell_extent_m.x + cell_extent_m.y)/2 * u::m *
        beam_source_spatial_stddev * beam::gaussian_wavefront_t::beam_cross_section_envelope;
    return beam::sourcing_geometry_t::source_mub_from(initial_spatial_extent, k);
}

void virtual_volume_sensor_t::integrate(const spectral_radiant_flux_beam_t& beam,
                                        const pqrange_t<>& range,
                                        deposit_visitor_t& visitor) const noexcept {
    const auto& ray = beam.get_envelope().ray();

    // clip the segment to the box
    const auto clipped = intersect::intersect_ray_aabb(ray, box, range);
    if (clipped.empty() || !(clipped.max>clipped.min) || !m::isfinite(clipped.max))
        return;

    const auto& S = beam.radiometric_data().S;
    if (!(S.intensity()>zero))
        return;

    // work in metres, relative to the box's corner
    const auto o = u::to_m(ray.o - box.min);
    const auto d = vec3_t{ ray.d };
    const auto t0 = u::to_m(clipped.min);
    const auto t1 = u::to_m(clipped.max);

    const auto res = resolution();
    const auto nx = (std::int32_t)res.x;
    const auto ny = (std::int32_t)res.y;

    // 2D DDA (Amanatides–Woo) in x and y, per layer
    const auto step_x = d.x>0 ? 1 : -1;
    const auto step_y = d.y>0 ? 1 : -1;
    const auto recp_dx = d.x!=0 ? 1/d.x : limits<f_t>::infinity();
    const auto recp_dy = d.y!=0 ? 1/d.y : limits<f_t>::infinity();
    const auto tdelta_x = d.x!=0 ? m::abs(cell_extent_m.x * recp_dx) : limits<f_t>::infinity();
    const auto tdelta_y = d.y!=0 ? m::abs(cell_extent_m.y * recp_dy) : limits<f_t>::infinity();

    for (std::uint32_t layer=0; layer<layers.size(); ++layer) {
        const auto& l = layers[layer];

        // parametric range of the ray inside the layer's slab
        auto a = t0, b = t1;
        if (d.z!=0) {
            auto za = (l.z0 - o.z) / d.z;
            auto zb = (l.z1 - o.z) / d.z;
            if (za>zb) std::swap(za,zb);
            a = m::max(a, za);
            b = m::min(b, zb);
        } else if (o.z<l.z0 || o.z>l.z1) {
            continue;
        }
        if (!(b>a))
            continue;

        // starting cell
        const auto p = o + a*d;
        auto ix = (std::int32_t)m::clamp(m::floor(p.x * recp_cell_extent_m.x), f_t(0), f_t(nx-1));
        auto iy = (std::int32_t)m::clamp(m::floor(p.y * recp_cell_extent_m.y), f_t(0), f_t(ny-1));

        // ray parameters of the next cell boundaries in x and y
        auto tmax_x = d.x!=0 ?
            ((ix + (step_x>0 ? 1 : 0)) * cell_extent_m.x - o.x) * recp_dx :
            limits<f_t>::infinity();
        auto tmax_y = d.y!=0 ?
            ((iy + (step_y>0 ? 1 : 0)) * cell_extent_m.y - o.y) * recp_dy :
            limits<f_t>::infinity();

        auto t = a;
        while (t<b) {
            const auto tnext = m::min(b, m::min(tmax_x, tmax_y));
            const auto length = tnext - t;
            if (length>0) {
                visitor(
                    sensor_element_sample_t{
                        .element = vec3u32_t{ (std::uint32_t)ix, (std::uint32_t)iy, layer },
                        .offset  = vec3_t{ 0 },
                    },
                    S * (length * l.recp_norm),
                    box.min + (o + (t+tnext)/2 * d) * u::m);
            }
            t = tnext;
            if (t>=b)
                break;

            if (tmax_x<tmax_y) {
                ix += step_x;
                tmax_x += tdelta_x;
            } else {
                iy += step_y;
                tmax_y += tdelta_y;
            }
            if (ix<0 || ix>=nx || iy<0 || iy>=ny)
                break;
        }
    }
}

sensor_sample_t virtual_volume_sensor_t::sample(sampler::sampler_t& sampler,
                                                const vec3u32_t& sensor_element,
                                                const wavenumber_t k) const noexcept {
    const auto element = sensor_element_sample_t{ .element = sensor_element, .offset = vec3_t{ 0 } };
    const auto p = position_for_element(element);
    return sensor_sample_t{
        .sensor = this,
        .beam = importance_flux_beam_t{ ray_t{ p, dir3_t{ 0,0,1 } }, QE_flux_t::zero(), k, sourcing_geometry(k) },
        .ppd = area_sampling_pd_t::discrete(1),
        .dpd = solid_angle_sampling_pd_t::discrete(1),
        .element = element,
    };
}

sensor_direct_sample_t virtual_volume_sensor_t::sample_direct(sampler::sampler_t& sampler,
                                                              const pqvec3_t& wp,
                                                              const wavenumber_t k) const noexcept {
    return sensor_direct_sample_t{
        .sensor = this,
        .beam = importance_beam_t{ ray_t{ wp, dir3_t{ 0,0,1 } }, QE_t::zero(), k, sourcing_geometry(k) },
        .dpd = solid_angle_sampling_pd_t::discrete(1),
        .element = {},
    };
}


scene::element::info_t virtual_volume_sensor_t::description() const {
    using namespace scene::element;

    auto film_info = film().description();
    auto film_desc = std::move(film_info.attribs);
    film_desc.emplace("cls", attributes::make_string(film_info.cls));

    std::vector<attribute_ptr> layers_desc;
    for (const auto& r : layer_ranges)
        layers_desc.emplace_back(attributes::make_vector(pqvec2_t{ r.min, r.max }));

    auto attribs = std::map<std::string, attribute_ptr>{
        { "min",         attributes::make_vector(box.min) },
        { "max",         attributes::make_vector(box.max) },
        { "cell extent", attributes::make_vector(cell_extent()) },
        { "layers",      attributes::make_array(std::move(layers_desc)) },
        { "film",        attributes::make_map(std::move(film_desc)) },
    };
    if (tags) {
        attribs.emplace("direction azimuth bins",   attributes::make_scalar(tags->directions.azimuth_bins));
        attribs.emplace("direction elevation bins", attributes::make_scalar(tags->directions.elevation_bins));
        attribs.emplace("direction up",             attributes::make_vector(tags->directions.up_axis()));
        attribs.emplace("direction azimuth zero",   attributes::make_vector(tags->directions.azimuth_zero_axis()));
        attribs.emplace("path length bins",         attributes::make_scalar(tags->path_length_bins));
        attribs.emplace("path length bin width",    attributes::make_scalar(f_t(tags->path_length_bin_width) * u::m));
    }
    return info_for_scene_element(*this, "virtual_volume", std::move(attribs));
}


namespace {

std::vector<pqrange_t<>> parse_layers(const std::string& str) {
    std::vector<pqrange_t<>> layers;
    std::stringstream ss{ str };
    std::string token;
    while (std::getline(ss, token, ',')) {
        const auto t = format::trim(token);
        if (t.empty())
            continue;
        pqrange_t<> r;
        parse_range(t, r);
        layers.push_back(r);
    }
    return layers;
}

}

std::shared_ptr<virtual_volume_sensor_t> virtual_volume_sensor_t::load(
        std::string id,
        scene::loader::loader_t* loader,
        const scene::loader::node_t& node,
        const wt::wt_context_t &context) {
    if (node["type"]!="virtual_volume")
        throw scene_loading_exception_t("(virtual_volume sensor loader) unsupported sensor type", node);

    std::optional<pqvec3_t> min, max;
    std::optional<std::string> layers_str;

    std::uint32_t samples_per_element = 1;
    std::optional<film_t> film;

    bool ray_trace = false;

    // path tags
    std::optional<std::uint32_t> dir_az, dir_el, length_bins;
    std::optional<vec3_t> dir_up, dir_zero;
    std::optional<length_t> length_bin_width;

    for (auto& item : node.children_view()) {
    try {
        if (item.name() == "film") {
            // no reconstruction filter: deposits are exact per cell
            film.emplace(film_t::load(loader, item, 0, context));
        }
        else if (!scene::loader::read_attribute(item, "samples", samples_per_element) &&
                 !scene::loader::read_attribute(item, "min", min) &&
                 !scene::loader::read_attribute(item, "max", max) &&
                 !scene::loader::read_attribute(item, "layers", layers_str) &&
                 !scene::loader::read_attribute(item, "ray_trace_only", ray_trace) &&
                 !scene::loader::read_attribute(item, "direction_azimuth_bins", dir_az) &&
                 !scene::loader::read_attribute(item, "direction_elevation_bins", dir_el) &&
                 !scene::loader::read_attribute(item, "direction_up", dir_up) &&
                 !scene::loader::read_attribute(item, "direction_azimuth_zero", dir_zero) &&
                 !scene::loader::read_attribute(item, "path_length_bins", length_bins) &&
                 !scene::loader::read_attribute(item, "path_length_bin_width", length_bin_width))
            logger::cwarn()
                << loader->node_description(item)
                << "(virtual_volume sensor loader) unqueried node type " << item.name() << " (\"" << item["name"] << "\")" << '\n';
    } catch(const std::format_error& exp) {
        throw scene_loading_exception_t("(virtual_volume sensor loader) " + std::string{ exp.what() }, item);
    }
    }

    if (!film)
        throw scene_loading_exception_t("(virtual_volume sensor loader) film must be provided", node);
    if (!min || !max)
        throw scene_loading_exception_t("(virtual_volume sensor loader) 'min' and 'max' must be provided", node);
    if (m::any(*max <= *min))
        throw scene_loading_exception_t("(virtual_volume sensor loader) 'max' must exceed 'min' in every dimension", node);

    const auto box = aabb_t{ *min, *max };
    const auto depth = film->elements().z;

    std::vector<pqrange_t<>> layers;
    if (layers_str) {
        try {
            layers = parse_layers(*layers_str);
        } catch(const std::exception& exp) {
            throw scene_loading_exception_t("(virtual_volume sensor loader) malformed 'layers': " + std::string{ exp.what() }, node);
        }
        if (layers.size()!=depth)
            throw scene_loading_exception_t("(virtual_volume sensor loader) the count of 'layers' must equal the film's depth", node);
        for (std::size_t l=0; l<layers.size(); ++l) {
            if (!(layers[l].max>layers[l].min))
                throw scene_loading_exception_t("(virtual_volume sensor loader) each layer must have positive thickness", node);
            if (l>0 && layers[l].min<layers[l-1].max)
                throw scene_loading_exception_t("(virtual_volume sensor loader) layers must be ascending and must not overlap", node);
            if (layers[l].min<box.min.z || layers[l].max>box.max.z)
                throw scene_loading_exception_t("(virtual_volume sensor loader) layers must lie within the box's z extent", node);
        }
    } else {
        const auto h = (box.max.z - box.min.z) / f_t(depth);
        for (std::uint32_t l=0; l<depth; ++l)
            layers.push_back(pqrange_t<>{ box.min.z + f_t(l)*h,
                                          l+1==depth ? box.max.z : box.min.z + f_t(l+1)*h });
    }

    std::optional<path_tags_t> tags;
    if (dir_az || dir_el || dir_up || dir_zero || length_bins || length_bin_width) {
        path_tags_t t;
        try {
            t.directions = direction_bins_t{ dir_az.value_or(1), dir_el.value_or(1),
                                             dir_up.value_or(vec3_t{ 0,1,0 }),
                                             dir_zero.value_or(vec3_t{ 1,0,0 }) };
        } catch (const std::exception& exp) {
            throw scene_loading_exception_t("(virtual_volume sensor loader) " + std::string{ exp.what() }, node);
        }
        t.path_length_bins = length_bins.value_or(1);
        if (t.path_length_bins==0)
            throw scene_loading_exception_t("(virtual_volume sensor loader) 'path_length_bins' must be positive", node);
        if (length_bin_width) {
            t.path_length_bin_width = double(u::to_m(*length_bin_width));
            if (!(t.path_length_bin_width>0) || !std::isfinite(t.path_length_bin_width))
                throw scene_loading_exception_t("(virtual_volume sensor loader) 'path_length_bin_width' must be positive and finite", node);
        } else if (t.path_length_bins>1) {
            throw scene_loading_exception_t("(virtual_volume sensor loader) 'path_length_bin_width' must be provided for more than 1 path-length bin", node);
        } else {
            t.path_length_bin_width = std::numeric_limits<double>::infinity();
        }

        // dense storage: 24 bytes per cell, channel and tag
        const auto values = double(film->elements().x) * film->elements().y * film->elements().z *
                            film->pixel_layout().components * double(t.count());
        if (values > double(max_tagged_values))
            throw scene_loading_exception_t(std::format(
                "(virtual_volume sensor loader) path tags need {} values (cells × channels × direction bins × "
                "path-length bins); at most {} are supported", values, max_tagged_values), node);
        tags = std::move(t);
    }

    return std::make_shared<virtual_volume_sensor_t>(
        context,
        std::move(id),
        box,
        std::move(layers),
        std::move(film).value(),
        samples_per_element,
        ray_trace || context.renderer_force_ray_tracing,
        std::move(tags)
    );
}
