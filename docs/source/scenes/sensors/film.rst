film
###########################

A sensor's ``film`` is an array of sensor elements (1, 2 or 3 dimensional), with a sensor response function.

.. list-table::
   :widths: 20 15 65
   :header-rows: 1

   * - Attribute
     - Type
     - Description
   * - ``width``, ``height``, ``depth``
     - integer
     - Elements per dimension (``height`` for 2D and 3D films, ``depth`` for 3D films).
   * - ``rfilter_scale``
     - float
     - Scales the reconstruction filter's footprint (default 1).
   * - ``flip``
     - string
     - Axes to flip, e.g. ``"y"``.
   * - ``statistics``
     - boolean
     - Record per-element sample statistics (default ``false``), see below.

Sample statistics
---------------------------

With ``statistics`` set, the film records, besides the sum of each element's samples, the number of samples and the sum of the squares of the samples, from which the Monte Carlo variance of each element's developed value follows.
Statistics are recorded for films written by direct splats, i.e. by forward transport (``plt_path`` with ``direction="forward"``), on the CPU; other integrators fail to render with them, and so does GPU rendering (of any sensor, ``virtual_volume`` included).
Without ``statistics``, nothing is recorded and rendering is unchanged.

.. code-block:: xml

   <film type="array">
       <integer name="width" value="40" />
       <integer name="height" value="40" />
       <boolean name="statistics" value="true" />
       ...
   </film>

A sample is one path.
Forward transport traces :math:`N` paths (``samples`` × the number of elements), each from an emitter; a path may deposit into any number of elements, several times into the same element (e.g. from several of its segments), and spread over neighbouring elements by the reconstruction filter.
The contribution :math:`x_{i,e}` of path :math:`i` to element (and channel) :math:`e` is the sum of all of its deposits into :math:`e`, and is 0 for paths that do not reach :math:`e`, which still count among the :math:`N` samples of every element.
Per element and channel, the film records

.. math::

   S_1 = \sum_{i=1}^N x_{i,e} , \qquad S_2 = \sum_{i=1}^N x_{i,e}^2 ,

and :math:`N`, the same for every element.
The developed value is :math:`F = s S_1`, where the scale :math:`s` is one over the samples per element.
As :math:`F = \frac{1}{N}\sum_i Y_i` is the mean of the i.i.d. :math:`Y_i = N s\, x_{i,e}`, the unbiased estimate of its variance is

.. math::

   \widehat{\mathrm{Var}}[F] = \frac{s^2 N}{N-1}\left( S_2 - \frac{S_1^2}{N} \right) ,

and the standard error of :math:`F` is its square root.
Polarimetric films record each Stokes parameter separately.

Renders return the statistics with the developed film (``wt::scene::sensor_render_result_t::statistics``, a ``wt::sensor::film_statistics_t``).
Statistics may also be requested for all of a render's films (``wt::scene::render_opts_t::film_statistics``), or for persistent render targets (``wt::scene::render_accumulators_t``), which accumulate the samples of successive renders.

.. doxygenstruct:: wt::sensor::film_statistics_t
   :members:

---------------------------

.. doxygenclass:: wt::sensor::film_t
   :members:
   :undoc-members:
