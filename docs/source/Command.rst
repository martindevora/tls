Command line interface
=========================

This describes the command line interface to TLS. After installation, you can call it from the command line as a module (the package does not install a ``transitleastsquares`` command).

Usage
------------------------

Syntax:
::

    python -m foldedleastsquares.command_line [-h] [-o OUTPUT] [-c CONFIG] lightcurve

The light curve is a text file with the values separated by commas and one row per point: time, flux and, optionally, the uncertainty
of the flux. ``--output`` is a directory that must exist; the command writes ``<lightcurve>_statistics.csv`` (SDE, period, depth, ...)
and ``<lightcurve>_power.csv`` (the periodogram) into it, or next to the light curve if it is not given.

Minimum example:
::

    python -m foldedleastsquares.command_line test_data.csv

Writing the results into an existing directory:
::

    python -m foldedleastsquares.command_line test_data.csv --output=results

.. warning::

   **Known issue: ``--config`` does not work.** The configuration file is rejected and the search runs with its default values (the message
   ``Using default values because of broken or missing configuration file`` says so). The ``delimiter`` of the ``[File]`` section is read as
   an integer, which ``,`` is not, and a valid value would then fail because the program reads ``args.delimiter``, which does not exist.
   Use the Python interface to search with other values.

.. warning::

   Without ``use_threads`` the search starts ``multiprocessing.cpu_count()`` processes, which ignores the CPU affinity and the limits of a
   container (the command prints ``Using all N CPU threads``). The command line has no option to change it.

.. note::

   In the current TLS version, custom transit shapes can not be defined with the command line interface. If you have a use case for more complex searches using the command line interface, please `open an issue on Github <https://github.com/hippke/tls/issues/new/choose>`_ and I will add it to the next version.


Config file
------------------------

.. warning::

   The command currently rejects this file (see the known issue above): the search runs with its default values.

Syntax:

::

    [Grid]
    R_star = 1
    R_star_min = 0.8
    R_star_max = 1.2
    M_star = 1
    M_star_min = 0.8
    M_star_max = 1.2
    period_min = 0
    period_max = 1e10
    n_transits_min = 3

    [Template]
    transit_template = default

    [Speed]
    duration_grid_step = 1.1
    transit_depth_min = 10e-6
    oversampling_factor = 2
    T0_fit_margin = 0.01
    use_threads = 4

    [File]
    delimiter = ,


Output
------------------------

After a successful TLS run, 2 files are generated, in the directory given with ``--output`` or next to the light curve:
:statistics:  ``lightcurve filename + _statistics.csv``
:SDE-ogram: ``lightcurve filename + _power.csv``
