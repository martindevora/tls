from __future__ import division, print_function
import multiprocessing
import time

import numpy
import sys
import warnings
from functools import partial
import cupy
import torch
from numba import float32
from numba import cuda
import gpu
from foldedleastsquares.core import foldfast
from tqdm import tqdm

from gpu import gpu_foldfast, GPU_TPB, gpu_edge_effect_correction
# TLS parts
from .template_generator.tailed_transit_template_generator import TailedTransitTemplateGenerator
from .template_generator.default_transit_template_generator import DefaultTransitTemplateGenerator
from . import tls_constants
from .core import (
    search_period,
)
from .validate import validate_inputs, validate_args



class transitleastsquares(object):
    """Compute the transit least squares of limb-darkened transit models"""

    def __init__(self, t, y, dy=None):
        self.t, self.y, self.dy = validate_inputs(t, y, dy)
        default_transit_template_generator = DefaultTransitTemplateGenerator()
        self.transit_template_generators = {"default": default_transit_template_generator,
                               "grazing": default_transit_template_generator,
                               "box": default_transit_template_generator,
                               "tailed": TailedTransitTemplateGenerator()}

    def power(self, **kwargs):
        """Compute the periodogram for a set of user-defined parameters"""

        print(tls_constants.TLS_VERSION)
        self, kwargs = validate_args(self, kwargs)
        transit_template_generator = self.transit_template_generators[self.transit_template]
        periods = self.period_grid if self.period_grid is not None else transit_template_generator.period_grid(
            R_star=self.R_star,
            M_star=self.M_star,
            time_span=numpy.max(self.t) - numpy.min(self.t),
            period_min=self.period_min,
            period_max=self.period_max,
            oversampling_factor=self.oversampling_factor,
            n_transits_min=self.n_transits_min,
        )

        durations = transit_template_generator.duration_grid(
            periods, shortest=1 / len(self.t), log_step=self.duration_grid_step
        )

        maxwidth_in_samples = int(numpy.max(durations) * numpy.size(self.y))
        if maxwidth_in_samples % 2 != 0:
            maxwidth_in_samples = maxwidth_in_samples + 1
        lc_cache_overview, lc_arr = transit_template_generator.get_cache(
            period_grid=periods,
            durations=durations,
            maxwidth_in_samples=maxwidth_in_samples,
            per=self.per,
            rp=self.rp,
            a=self.a,
            inc=self.inc,
            ecc=self.ecc,
            w=self.w,
            u=self.u,
            limb_dark=self.limb_dark,
        )

        print(
            "Searching "
            + str(len(self.y))
            + " data points, "
            + str(len(periods))
            + " periods from "
            + str(round(min(periods), 3))
            + " to "
            + str(round(max(periods), 3))
            + " days"
        )

        # Python 2 multiprocessing with "partial" doesn't work
        # For now, only single-threading in Python 2 is supported
        if sys.version_info[0] < 3:
            self.use_threads = 1
            warnings.warn("This TLS version supports no multithreading on Python 2")

        if not self.use_gpu:
            if self.use_threads == multiprocessing.cpu_count():
                print("Using all " + str(self.use_threads) + " CPU threads")
            else:
                print(
                    "Using "
                    + str(self.use_threads)
                    + " of "
                    + str(multiprocessing.cpu_count())
                    + " CPU threads"
                )
        else:
            free_memory, all_memory = gpu.get_memory_mb()
            print(f"Using GPU with free {free_memory}/{all_memory} MB")
        if self.show_progress_bar:
            bar_format = "{desc}{percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} periods | {elapsed}<{remaining}"
            pbar = tqdm(total=numpy.size(periods), smoothing=0.3, bar_format=bar_format)

        if tls_constants.PERIODS_SEARCH_ORDER == "ascending":
            periods = reversed(periods)
        elif tls_constants.PERIODS_SEARCH_ORDER == "descending":
            pass  # it already is
        elif tls_constants.PERIODS_SEARCH_ORDER == "shuffled":
            periods = numpy.random.permutation(periods)
        else:
            raise ValueError("Unknown PERIODS_SEARCH_ORDER")

        # Result lists now (faster), convert to numpy array later
        test_statistic_periods = []
        test_statistic_residuals = []
        test_statistic_rows = []
        test_statistic_depths = []
        st = time.time()
        if self.use_threads > 1 and not self.use_gpu:  # Run multi-core search
            pool = multiprocessing.Pool(processes=self.use_threads)
            params = partial(
                search_period,
                transit_template_generator,
                t=self.t,
                y=self.y,
                dy=self.dy,
                transit_depth_min=self.transit_depth_min,
                R_star_min=self.R_star_min,
                R_star_max=self.R_star_max,
                M_star_min=self.M_star_min,
                M_star_max=self.M_star_max,
                lc_arr=lc_arr,
                lc_cache_overview=lc_cache_overview,
                T0_fit_margin=self.T0_fit_margin,
            )
            for data in pool.imap_unordered(params, periods):
                test_statistic_periods.append(data[0])
                test_statistic_residuals.append(data[1])
                test_statistic_rows.append(data[2])
                test_statistic_depths.append(data[3])
                if self.show_progress_bar:
                    pbar.update(1)
            pool.close()
        elif not self.use_gpu:
            for period in periods:
                data = search_period(
                    transit_template_generator,
                    period=period,
                    t=self.t,
                    y=self.y,
                    dy=self.dy,
                    transit_depth_min=self.transit_depth_min,
                    R_star_min=self.R_star_min,
                    R_star_max=self.R_star_max,
                    M_star_min=self.M_star_min,
                    M_star_max=self.M_star_max,
                    lc_arr=lc_arr,
                    lc_cache_overview=lc_cache_overview,
                    T0_fit_margin=self.T0_fit_margin,
                    use_gpu=self.use_gpu
                )
                test_statistic_periods.append(data[0])
                test_statistic_residuals.append(data[1])
                test_statistic_rows.append(data[2])
                test_statistic_depths.append(data[3])
                if self.show_progress_bar:
                    pbar.update(1)
        else:
            periods_f32 = periods.astype('float32')
            periods_f32 = numpy.sort(periods_f32)
            periods_len = len(periods_f32)
            gpu.change_periods_len(periods_f32)
            original_flux_len = len(self.y)
            time_span = max(self.t) - min(self.t)
            durations_in_samples = numpy.unique(lc_cache_overview["width_in_samples"])
            max_duration_in_samples = int(max(durations_in_samples))
            if max_duration_in_samples % 2 != 0:
                max_duration_in_samples = max_duration_in_samples + 1
            max_sample_signal_len_samples = max([len(signal) for signal in lc_arr])
            standardized_lc_arr = numpy.zeros((lc_arr.shape[0], max_sample_signal_len_samples))
            for index, signal in enumerate(lc_arr):
                signal_len = len(signal)
                half_signal_padding = (max_sample_signal_len_samples - signal_len) // 2
                standardized_lc_arr[index] = numpy.pad(lc_arr[index], (half_signal_padding,
                                          max_sample_signal_len_samples - signal_len - half_signal_padding),
                              constant_values=(1, 1))
            standardized_lc_arr = cuda.to_device(standardized_lc_arr)
            # TODO parallelize this
            periods_durations_in_samples = []
            for index, period in enumerate(periods_f32):
                duration_max = int(numpy.ceil(
                    transit_template_generator.max_duration(period, self.R_star_max, self.M_star_max) *
                    original_flux_len * ((time_span / period + 1) / (time_span / period))))
                duration_min = int(numpy.floor(
                    transit_template_generator.min_duration(period, self.R_star_min, self.M_star_min) *
                    original_flux_len))
                valid_durations_in_samples_indexes = numpy.argwhere((durations_in_samples < duration_min) &
                                                                    (durations_in_samples > duration_max))
                period_durations_in_samples = durations_in_samples + 0
                period_durations_in_samples[valid_durations_in_samples_indexes] = 0
                periods_durations_in_samples = periods_durations_in_samples + [period_durations_in_samples]
            periods_durations_in_samples = cuda.to_device(numpy.array(periods_durations_in_samples, dtype=numpy.int32))
            transit_widths_in_samples = cuda.to_device(lc_cache_overview["width_in_samples"].astype('int32'))
            overshoots = cuda.to_device(lc_cache_overview["overshoot"].astype('float32'))
            gpu.change_data_len(original_flux_len)
            patched_data_len = gpu.get_data_len() + max_duration_in_samples
            gpu.change_patched_data_len(patched_data_len)
            gpu.change_transit_min_depth(self.transit_depth_min)
            time_f32 = cuda.to_device(self.t.astype('float32'))
            periods_f32 = cuda.to_device(periods_f32)
            partitions, mem_per_partition = gpu.gpu_compute_partitions_by_bytes(periods_len * 4, #periods_f32
                                                             original_flux_len * 4, #time_f32
                                                             periods_len * original_flux_len * 4, # time_folded
                                                             periods_len * original_flux_len * 4, # flux_folded
                                                             periods_len * original_flux_len * 4, # dy_folded
                                                             periods_len * original_flux_len * 4, # sort_indexes
                                                             periods_len * patched_data_len * 4, # flux_data
                                                             periods_len * patched_data_len * 4, # patched_data
                                                             periods_len * patched_data_len * 4, # folded_patched_flux
                                                             periods_len * patched_data_len * 4, # folded_patched_dy
                                                             periods_len * patched_data_len * 4, # folded_inverse_squared_patched_folded_dy
                                                             periods_len * patched_data_len * 4, # folded_inverse_squared_patched_folded_dy
                                                             periods_len * 4, #edge_effect
                                                             periods_len * len(durations_in_samples) * 4, #periods_durations_in_samples
                                                             periods_len * len(durations) * patched_data_len * 4, #running_means
                                                             periods_len * len(durations) * patched_data_len * 4, #oot_residuals
                                                             periods_len * 3 * 4, #residuals_data
                                                             )
            partitions = int(partitions * 1.5 // 1)
            residuals_data = numpy.zeros((periods_len, 3), dtype=numpy.float32)
            partition_periods_len = periods_len // partitions
            gpu.change_periods_len(partition_periods_len)
            time_folded = cuda.device_array((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            time_folded_cpu = numpy.zeros((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            flux_folded_gpu = cuda.device_array((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            dy_folded_gpu = cuda.device_array((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            sort_indexes = numpy.zeros((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            flux_folded = numpy.array([self.y] * partition_periods_len, dtype=numpy.float32)
            dy_folded = numpy.array([self.dy] * partition_periods_len, dtype=numpy.float32)
            flux_data = cuda.device_array((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            patched_data = cuda.device_array((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32)
            folded_patched_flux = cuda.device_array((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32)
            folded_patched_dy = cuda.device_array((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32)
            folded_inverse_squared_patched_folded_dy = cuda.device_array((partition_periods_len, gpu.get_patched_len()),
                            dtype=numpy.float32)
            folded_patched_flux_deviation_corrected = cuda.device_array((partition_periods_len, gpu.get_patched_len()),
                            dtype=numpy.float32)
            edge_effect = cuda.device_array(partition_periods_len, dtype=numpy.float32)
            running_means = cuda.device_array((partition_periods_len, len(durations), patched_data_len), dtype=numpy.float32)
            oot_residuals = cuda.device_array((partition_periods_len, len(durations), patched_data_len), dtype=numpy.float32)
            partition_residuals_data_gpu = cuda.device_array((partition_periods_len, 3), dtype=numpy.float32)
            full_residuals_sum = cuda.device_array(partition_periods_len, dtype=numpy.float32)
            partition_residuals_data = numpy.zeros((partitions, partition_periods_len, 3), dtype=numpy.float32)
            partition_period_min = 0
            partitions = numpy.arange(0, partitions)
            streams = []
            with cuda.pinned(partition_residuals_data, time_folded_cpu):
                stream = cuda.stream()
                for partition in partitions:
                    # Variables
                    streams = streams + [stream]
                    sort_indexes = numpy.zeros((partition_periods_len, gpu.get_data_len()))
                    flux_folded = numpy.array([self.y] * partition_periods_len, dtype=numpy.float32) # can't sort on device array
                    dy_folded = numpy.array([self.dy] * partition_periods_len, dtype=numpy.float32) #
                    if partition == partitions[-1]:
                        time_folded = cuda.to_device(numpy.zeros((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32), stream=stream)
                        flux_data = cuda.to_device(numpy.zeros((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32), stream=stream)
                        patched_data = cuda.to_device(numpy.zeros((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32), stream=stream)
                        folded_patched_flux = cuda.to_device(numpy.zeros((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32), stream=stream)
                        folded_patched_dy = cuda.to_device(numpy.zeros((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32), stream=stream)
                        folded_inverse_squared_patched_folded_dy = cuda.to_device(numpy.zeros((partition_periods_len, gpu.get_patched_len()),
                                                                               dtype=numpy.float32), stream=stream)
                        folded_patched_flux_deviation_corrected = cuda.to_device(numpy.zeros((partition_periods_len, gpu.get_patched_len()),
                                                                        dtype=numpy.float32), stream=stream)
                        edge_effect = cuda.to_device(numpy.zeros(partition_periods_len, dtype=numpy.float32), stream=stream)
                        running_means = cuda.to_device(numpy.zeros((partition_periods_len, len(durations), patched_data_len), dtype=numpy.float32), stream=stream)
                        oot_residuals = cuda.to_device(numpy.zeros((partition_periods_len, len(durations), patched_data_len), dtype=numpy.float32), stream=stream)
                        partition_residuals_data_gpu = cuda.to_device(numpy.zeros((partition_periods_len, 3), dtype=numpy.float32), stream=stream)
                    else:
                        time_folded.copy_to_device(numpy.zeros((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32), stream=stream)
                        flux_data.copy_to_device(
                            numpy.zeros((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32), stream=stream)
                        patched_data.copy_to_device(
                            numpy.zeros((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32), stream=stream)
                        folded_patched_flux.copy_to_device(
                            numpy.zeros((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32), stream=stream)
                        folded_patched_dy.copy_to_device(
                            numpy.zeros((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32), stream=stream)
                        folded_inverse_squared_patched_folded_dy.copy_to_device(
                            numpy.zeros((partition_periods_len, gpu.get_patched_len()),
                                        dtype=numpy.float32), stream=stream)
                        folded_patched_flux_deviation_corrected.copy_to_device(
                            numpy.zeros((partition_periods_len, gpu.get_patched_len()),
                                        dtype=numpy.float32), stream=stream)
                        edge_effect.copy_to_device(numpy.zeros(partition_periods_len, dtype=numpy.float32), stream=stream)
                        running_means.copy_to_device(
                            numpy.zeros((partition_periods_len, len(durations), patched_data_len), dtype=numpy.float32), stream=stream)
                        oot_residuals.copy_to_device(
                            numpy.zeros((partition_periods_len, len(durations), patched_data_len), dtype=numpy.float32), stream=stream)
                        partition_residuals_data_gpu.copy_to_device(
                            numpy.zeros((partition_periods_len, 3), dtype=numpy.float32), stream=stream)
                    # Partition logic
                    partition_period_max = partition_period_min + partition_periods_len
                    partition_period_max = partition_period_max if partition_period_max <= periods_len \
                        else periods_len
                    # Core logic
                    blockspergrid = (gpu.get_periods_len(), (gpu.get_data_len() + GPU_TPB) // GPU_TPB)
                    time0 = time.time()
                    gpu_foldfast[blockspergrid, (GPU_TPB, GPU_TPB), stream](periods_f32[partition_period_min:partition_period_max],
                                                                    time_f32, time_folded)
                    stream.synchronize()
                    time_foldfast = time.time() - time0
                    time0 = time.time()
                    time_folded.copy_to_host(time_folded_cpu, stream=stream)
                    time_foldfast_copy = time.time() - time0
                    time0 = time.time()
                    sort_indexes = cupy.argsort(time_folded_cpu, 1)
                    time_argsort = time.time() - time0
                    if partition == partitions[-1]:
                        flux_folded_gpu = cuda.to_device(numpy.take_along_axis(flux_folded, sort_indexes, axis=1).astype('float32'), stream=stream)
                        dy_folded_gpu = cuda.to_device(numpy.take_along_axis(dy_folded, sort_indexes, axis=1).astype('float32'), stream=stream)
                    else:
                        flux_folded_gpu.copy_to_device(numpy.take_along_axis(flux_folded, sort_indexes, axis=1).astype('float32'), stream=stream)
                        dy_folded_gpu.copy_to_device(numpy.take_along_axis(dy_folded, sort_indexes, axis=1).astype('float32'), stream=stream)
                    blockspergrid = (gpu.get_periods_len(), (gpu.get_patched_len() + GPU_TPB) // GPU_TPB)
                    # from foldedleastsquares.core import edge_effect_correction
                    # ee = edge_effect_correction(flux_folded[0], folded_patched_flux[0], dy_folded[0],
                    #                             folded_inverse_squared_patched_folded_dy[0])
                    time0 = time.time()
                    gpu_edge_effect_correction[blockspergrid, (1, GPU_TPB), stream]\
                        (flux_folded_gpu, dy_folded_gpu, flux_data, patched_data, folded_patched_flux, folded_patched_dy,
                         folded_inverse_squared_patched_folded_dy, folded_patched_flux_deviation_corrected, edge_effect)
                    stream.synchronize()
                    time_edge_effect = time.time() - time0
                    if partition == partitions[-1]:
                        full_residuals_sum = cuda.to_device(cupy.sum(folded_patched_flux_deviation_corrected.copy_to_host(), 1).astype("float32"), stream=stream)
                    else:
                        full_residuals_sum.copy_to_device(cupy.sum(folded_patched_flux_deviation_corrected.copy_to_host(), 1).astype("float32"), stream=stream)
                    blockspergrid = (gpu.get_periods_len(), gpu.get_durations_len(), (gpu.get_patched_len() + GPU_TPB) // GPU_TPB)
                    time0 = time.time()
                    gpu.gpu_running_means_and_oot_residuals[blockspergrid, (1, 1, GPU_TPB), stream](folded_patched_flux,
                                folded_patched_flux_deviation_corrected, periods_durations_in_samples, full_residuals_sum,
                                oot_residuals, running_means)
                    stream.synchronize()
                    time_oot_residuals = time.time() - time0
                    blockspergrid = (gpu.get_periods_len(), gpu.get_durations_len(), (gpu.get_patched_len() + GPU_TPB) // GPU_TPB)
                    time0 = time.time()
                    gpu.gpu_period_duration_residuals[blockspergrid, (1, 1, GPU_TPB), stream] \
                        (transit_widths_in_samples, overshoots, standardized_lc_arr, periods_durations_in_samples,
                         edge_effect, folded_patched_flux, folded_inverse_squared_patched_folded_dy, running_means,
                         oot_residuals, partition_residuals_data_gpu)
                    stream.synchronize()
                    time_residuals_data = time.time() - time0
                    time0 = time.time()
                    partition_residuals_data_gpu.copy_to_host(partition_residuals_data[partition], stream=stream)
                    time_residuals_data_copy = time.time() - time0
                    if self.show_progress_bar:
                        pbar.update(partition_period_max - partition_period_min)
                    partition_period_min = partition_period_max
            for index, stream in enumerate(streams):
                stream.synchronize()
                residuals_data[index * partition_periods_len:index * partition_periods_len + partition_periods_len] = partition_residuals_data[index]
            test_statistic_periods = periods_f32
            test_statistic_residuals = residuals_data[:, 0]
            test_statistic_rows = residuals_data[:, 1]
            test_statistic_depths = residuals_data[:, 2]
        total_time = time.time() - st
        print("Total Time " + str(total_time / 60))
        test_statistic_periods = numpy.array(test_statistic_periods)
        sort_index = numpy.argsort(test_statistic_periods)
        test_statistic_periods = test_statistic_periods[sort_index]
        test_statistic_residuals = numpy.array(test_statistic_residuals)[sort_index]
        test_statistic_rows = numpy.array(test_statistic_rows)[sort_index]
        test_statistic_depths = numpy.array(test_statistic_depths)[sort_index]
        idx_best = numpy.argmin(test_statistic_residuals)
        best_row = int(test_statistic_rows[idx_best])
        duration = lc_cache_overview["duration"][best_row]
        maxwidth_in_samples = int(numpy.max(durations) * numpy.size(self.t))
        if max(test_statistic_residuals) == min(test_statistic_residuals) and len(test_statistic_residuals) > 1:
            no_transits_were_fit = True
            warnings.warn('No transit were fit. Try smaller "transit_depth_min"')
        else:
            no_transits_were_fit = False
        # Power spectra variants
        chi2 = test_statistic_residuals
        degrees_of_freedom = 4
        chi2red = test_statistic_residuals / (len(self.t) - degrees_of_freedom)
        chi2_min = numpy.min(chi2)
        chi2red_min = numpy.min(chi2red)

        return transit_template_generator.calculate_results(no_transits_were_fit, chi2, chi2red, chi2_min,
                                                            chi2red_min, test_statistic_periods, test_statistic_depths,
                                                            self, lc_arr, best_row, periods,
                                                            durations, duration, maxwidth_in_samples, len(self.y))

