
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
Only forward transport (``plt_path`` with ``direction="forward"``) writes to this sensor; GPU rendering does not support it.
Forward transport traces ``samples`` × (number of cells) paths in total.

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

.. doxygenclass:: wt::sensor::virtual_volume_sensor_t
   :members:
   :undoc-members:
