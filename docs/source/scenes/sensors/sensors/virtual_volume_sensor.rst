
virtual volume sensor
###########################

An axis-aligned box in world space, divided into a grid of cells, that records the **fluence rate** (the scalar flux) in each cell: the spectral radiant flux per area integrated over all directions, i.e. the time-averaged power crossing a small sphere per its cross-sectional area.
Fluence is isotropic, so a cell's reading equals that of an isotropic point detector, averaged over the cell.
In free space, at distance :math:`r` from an isotropic point emitter of radiant intensity :math:`I` (total power :math:`4\pi I`), the fluence rate is :math:`I/r^2`.
Film values are in W/m².

The cells are the elements of a three-dimensional film: ``width`` × ``height`` cells divide the box in x and y, and the film's ``depth`` is the number of z layers.
The layers divide the box's z extent uniformly, or are given explicitly with the ``layers`` attribute as a comma-separated list of z ranges, ascending and not overlapping.
Layers may be separated by gaps, which are not recorded.

The reading is a track-length estimate: every beam segment deposits, into each cell its central ray crosses, the beam's power times the length of the ray inside the cell, per cell volume.
A segment that follows a free-space diffraction (``FSD`` of ``plt_path``) deposits the diffracted intensity evaluated at the midpoint of the ray's track through each cell, so that a cell's reading depends on the field in the cell only.
No reconstruction filter is applied.
Only forward transport (``plt_path`` with ``direction="forward"``) writes to this sensor.
Forward transport traces ``samples`` × (number of cells) paths in total.
With the film's ``statistics`` attribute set, each cell also records the sample statistics of its reading, from which its Monte Carlo variance follows (see :doc:`../film`).

The sensor renders on the GPU too (see :doc:`../../../gpu/usage`), with rays or beams, with or without free-space diffraction, depositing as the CPU does: the same cells, track lengths and per-cell diffraction intensities, including the last segment of a beam that leaves the scene.
GPU renders agree with CPU renders statistically.
GPU rendering does not record film statistics.

Without free-space diffraction the readings are unchanged when the emitter and the cell read exchange places (reciprocity), within Monte Carlo error.
With free-space diffraction this does not hold in general, as forward free-space diffraction is not reciprocal:
diffraction is sampled only where a beam propagates as a cone and its central ray misses the surfaces in its interaction region, not along a beam's ballistic (ray-traced) segments, such as those of a beam whose envelope overlaps a face all the way to the face's edge;
the diffracted beam starts at the centre of the interaction region, not on the edge;
and the diffracted intensity, the uniform theory of diffraction's edge diffraction coefficient for an incident plane wave (distance parameter :math:`L = s\sin^2\beta_0`, spreading :math:`1/s`), scales the incident beam's power, not the irradiance incident on the edge.
For example, with a black 90° wedge at 3 GHz, an emitter 3.2m in front of the edge and a cell 4.1m beyond it, in the edge's shadow, read 2.3 times the uniform theory of diffraction's fluence for a spherical incident wave (:math:`L = ss^\prime\sin^2\beta_0/(s+s^\prime)`), and 0.7 times it when the two exchange places;
an emitter 6° to 11° above the wedge's face, 9m to 10m from the edge, diffracts none to 1% of that fluence into the shadow.

.. code-block:: xml

   <integrator type="plt_path">
       <integer name="max_depth" value="8" />
       <string name="direction" value="forward"/>
   </integrator>

   <sensor type="virtual_volume" id="fluence">
       <point name="min" value="-20m, -20m, 0m" />
       <point name="max" value="20m, 20m, 70m" />
       <!-- optional: explicit layers (as many as the film's depth) -->
       <string name="layers" value="1m..2m, 10m..30m, 55m..65m" />

       <integer name="samples" value="16" />
       <film type="array">
           <integer name="width" value="40" />
           <integer name="height" value="40" />
           <integer name="depth" value="3" />
           <response type="monochromatic">
               <spectrum type="discrete" wavelength="1GHz" />
               <tonemap type="dB">
                   <range value="-100 .. -20" />
               </tonemap>
           </response>
       </film>
   </sensor>

The command line tool writes each layer as a separate image, suffixed ``_z<layer>``.

Path tags
*********

Optionally, the sensor also records every deposit per **path tag**: the direction bin of the path's first segment (the direction in which it left the emitter) and the bin of the path's total length from the emitter to the deposit.
Path tags are recorded if any of their attributes is given:

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Attribute
     - Type
     - Description
   * - ``direction_azimuth_bins``
     - integer
     - :math:`N_{az}`, azimuth bins (default 1).
   * - ``direction_elevation_bins``
     - integer
     - :math:`N_{el}`, bands of equal :math:`\sin(\text{elevation})` (default 1).
   * - ``direction_up``
     - vector
     - Up axis :math:`\hat{u}` of the direction bins (default ``0, 1, 0``).
   * - ``direction_azimuth_zero``
     - vector
     - Azimuth-zero axis :math:`z` of the direction bins (default ``1, 0, 0``); made orthogonal to the up axis.
   * - ``path_length_bins``
     - integer
     - :math:`N_L`, path-length bins (default 1).
   * - ``path_length_bin_width``
     - quantity (length)
     - :math:`w`, the width of a path-length bin; required for more than one bin.

**Direction bins.**
The bins are an equal-area grid of the sphere of directions.
With :math:`\hat{e} = (z - (z\cdot\hat{u})\,\hat{u}) / \lVert z - (z\cdot\hat{u})\,\hat{u} \rVert` and :math:`\hat{n} = \hat{u}\times\hat{e}`, a unit direction :math:`\hat{k}` has

.. math::

   s = \hat{k}\cdot\hat{u}, \qquad
   \phi = \operatorname{atan2}(\hat{k}\cdot\hat{n},\; \hat{k}\cdot\hat{e}) \bmod 2\pi \;\in [0, 2\pi),

   a = \min\!\left(\left\lfloor \tfrac{\phi}{2\pi} N_{az} \right\rfloor,\; N_{az}-1\right), \qquad
   b = \min\!\left(\left\lfloor \tfrac{s+1}{2} N_{el} \right\rfloor,\; N_{el}-1\right),

and its direction bin is :math:`d = b\,N_{az} + a`.
The azimuth increases from :math:`\hat{e}` towards :math:`\hat{u}\times\hat{e}` (with the defaults, from :math:`+x` towards :math:`-z`), and band 0 is the band about :math:`-\hat{u}`.
Every bin subtends the solid angle :math:`4\pi/(N_{az}N_{el})`.
The centre of bin :math:`d` is at azimuth :math:`(a+\frac12)\,2\pi/N_{az}` and :math:`s = -1 + (b+\frac12)\,2/N_{el}`, i.e. :math:`\hat{k} = \sqrt{1-s^2}\,(\cos\phi\,\hat{e} + \sin\phi\,\hat{n}) + s\,\hat{u}`.
The bins are computed in double precision.

**Path-length bins.**
The path length :math:`L` of a deposit is the sum of the lengths of the path's segments from the emitter to the deposit's position, the midpoint of the segment's track through the cell (so it resolves path lengths to about a cell's size).
Its bin is :math:`l = \min(\lfloor L/w \rfloor,\; N_L - 1)`: paths longer than :math:`(N_L-1)\,w` are recorded in the last bin, so that every deposit is tagged and, per cell, the tagged values add up to the cell's reading.

The tag of a deposit is :math:`t = d\,N_L + l`.
For each cell, channel and tag, the film records the sum :math:`S_1` and the sum of squares :math:`S_2` of the paths' contributions and the number of paths that contributed, as the film's sample statistics do for each cell (see :doc:`../film`); the developed value of a tagged value is :math:`S_1` over the samples per element.
Renders return the tagged values that some path reached (``wt::scene::sensor_render_result_t::path_tags``, a ``wt::sensor::path_tag_statistics_t``), indexed :math:`(\text{cell}\cdot\text{channels} + \text{channel})\cdot N_{tags} + t` with the cell's linear index x fastest, as the developed film.

**Memory.**
The storage is dense: 24 bytes per cell, channel and tag, e.g. 201 MB for 32×32×4 cells × 64 direction bins × 32 path-length bins; at most :math:`2^{28}` tagged values (6 GiB) are supported.
Each render thread also keeps the deposits of its path in progress.
Path tags are recorded by forward ``plt_path`` on the CPU only; GPU rendering refuses films that record them.
Polarimetric films tag the intensity only.

.. code-block:: xml

   <sensor type="virtual_volume" id="fluence">
       <point name="min" value="-20m, -20m, 0m" />
       <point name="max" value="20m, 20m, 8m" />

       <integer name="direction_azimuth_bins" value="16" />
       <integer name="direction_elevation_bins" value="4" />
       <vector name="direction_up" value="0, 0, 1" />
       <vector name="direction_azimuth_zero" value="1, 0, 0" />
       <integer name="path_length_bins" value="32" />
       <quantity name="path_length_bin_width" value="2m" />

       <integer name="samples" value="16" />
       <film type="array">
           <integer name="width" value="32" />
           <integer name="height" value="32" />
           <integer name="depth" value="4" />
           <response type="monochromatic">
               <spectrum type="discrete" wavelength="1GHz" />
           </response>
       </film>
   </sensor>

.. doxygenstruct:: wt::direction_bins_t
   :members:

.. doxygenstruct:: wt::sensor::path_tags_t
   :members:

.. doxygenstruct:: wt::sensor::path_tag_statistics_t
   :members:

.. doxygenclass:: wt::sensor::virtual_volume_sensor_t
   :members:
   :undoc-members:
