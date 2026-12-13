point emitter
###########################

An isotropic point emitter.

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Attribute
     - Type
     - Description
   * - ``position``
     - point
     - The emitter's position (or ``to_world``, a transform of the origin).
   * - ``radiant_intensity``
     - spectrum
     - Radiant intensity, W/sr.
   * - ``spatial_extent``
     - quantity (length)
     - Spatial extent of the sourced beams (default: 10 wavelengths).
   * - ``phase_space_extent_scale``
     - float
     - Scales the sourced beams' phase-space extent (default 1).
   * - ``guide_weights``
     - string
     - Guided emission: comma-separated non-negative weights, one per direction bin (see below).
   * - ``guide_azimuth_bins``, ``guide_elevation_bins``
     - integer
     - Guided emission: :math:`N_{az}` and :math:`N_{el}` of the direction bins (default 1).
   * - ``guide_up``, ``guide_azimuth_zero``
     - vector
     - Guided emission: up and azimuth-zero axes of the direction bins (default ``0, 1, 0`` and ``1, 0, 0``).
   * - ``guide_uniform_weight``
     - float
     - Guided emission: :math:`\beta \in [0,1]`, the weight of the uniform distribution in the mixture (default 0).

Guided emission
***************

The directions of the beams the emitter sources in forward transport are drawn uniformly over the sphere, or, when guided, from a mixture of a piecewise-constant table over direction bins and the uniform distribution.
The direction bins are the equal-area bins of the ``virtual_volume`` sensor's path tags (see :doc:`../sensors/sensors/virtual_volume_sensor`): :math:`N = N_{az}N_{el}` bins of solid angle :math:`4\pi/N` each, in the frame of the up and azimuth-zero axes.
With the table weights :math:`w_b` normalized to :math:`p_b = w_b/\sum_{b^\prime} w_{b^\prime}`, a direction is drawn from the uniform distribution with probability :math:`\beta`, otherwise from bin :math:`b` with probability :math:`p_b`, uniformly in solid angle within the bin.
The density of a direction in bin :math:`b` is

.. math::

   p(\hat{k}) = \frac{(1-\beta)\, N p_b + \beta}{4\pi} \quad \mathrm{sr}^{-1},

and the sourced beam carries the radiant intensity divided by that density (:math:`4\pi` times the intensity for uniform emission).
Estimates are therefore unbiased wherever :math:`p(\hat{k}) > 0`: everywhere if :math:`\beta > 0` or all weights are positive; with :math:`\beta = 0`, directions of bins of weight 0 are never emitted.
The emitter's radiant intensity stays isotropic; only the distribution of its sampled directions, and so the variance of the estimates, changes.

The guide may be replaced between renders without reloading the scene (``wt::emitter::point_t::set_emission_guide()``, followed by ``wt::scene_t::emitters_changed()`` and, for persistent render targets, ``wt::scene::render_accumulators_t::emitters_changed()``), as the emitter's position may.
Guided emission is rendered on the CPU only; GPU rendering refuses guided emitters.

.. code-block:: xml

   <emitter type="point">
       <point name="position" value="0m, 2m, 0m" />
       <spectrum name="radiant_intensity" type="discrete" wavelength="1GHz" value="1" />

       <integer name="guide_azimuth_bins" value="4" />
       <integer name="guide_elevation_bins" value="2" />
       <string name="guide_weights" value="1, 1, 1, 1, 8, 1, 1, 1" />
       <float name="guide_uniform_weight" value="0.1" />
   </emitter>

.. doxygenclass:: wt::emitter::point_t
   :members:
   :undoc-members:

.. doxygenclass:: wt::emitter::emission_guide_t
   :members:
