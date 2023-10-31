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

from gpu import gpu_foldfast, GPU_TPB, gpu_edge_effect_correction, sum_value, multiply_by_position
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
            time_before = time.time()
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
            standardized_lc_arr = numpy.zeros((lc_arr.shape[0], max_sample_signal_len_samples), dtype=numpy.float32)
            for index, signal in enumerate(lc_arr):
                standardized_lc_arr[index][0:len(signal)] = (1 - lc_arr[index]) / tls_constants.SIGNAL_DEPTH
            standardized_lc_arr = cupy.asarray(cuda.to_device(standardized_lc_arr))
            standardized_lc_arr_pow = cupy.asarray(cuda.to_device(standardized_lc_arr))
            blockspergrid = ((periods_len + GPU_TPB) // GPU_TPB, (len(durations_in_samples) + GPU_TPB) // GPU_TPB)
            multiply_by_position[blockspergrid, (GPU_TPB, GPU_TPB)]\
                (standardized_lc_arr, standardized_lc_arr, standardized_lc_arr_pow)
            cuda.synchronize()
            periods_durations_in_samples = cuda.to_device(numpy.zeros((periods_len, len(durations_in_samples)), dtype=numpy.int32))
            time_periods_durations = time.time()
            gpu.periods_durations_in_samples[blockspergrid, (GPU_TPB, GPU_TPB)](cuda.to_device(periods_f32),
                                                                                cuda.to_device(durations_in_samples),
                                                            self.R_star_max, self.M_star_max, self.R_star_min,
                                                            self.R_star_min,
                                                            tls_constants.FRACTIONAL_TRANSIT_DURATION_MAX,
                                                            original_flux_len,
                                                            time_span, periods_durations_in_samples)
            cuda.synchronize()
            time_periods_durations = time.time() - time_periods_durations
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
                                                             periods_len * patched_data_len * 4, # folded_patched_flux
                                                             periods_len * patched_data_len * 4, # folded_patched_flux_pow_cum
                                                             periods_len * patched_data_len * 4, # folded_patched_dy
                                                             periods_len * patched_data_len * 4, # folded_inverse_squared_patched_folded_dy
                                                             periods_len * patched_data_len * 4, # folded_patched_flux_deviation_corrected
                                                             periods_len * 4, #edge_effect
                                                             periods_len * patched_data_len * 4, #folded_running_means
                                                             periods_len * len(durations_in_samples) * 4, #periods_durations_in_samples
                                                             periods_len * 3 * 4, #residuals_data
                                                             )
            partitions = int(partitions)
            partition_periods_len = periods_len // partitions
            gpu.change_periods_len(partition_periods_len)
            gpu.change_durations_len(len(durations_in_samples))
            # Variables declaration
            residuals_data = numpy.full((periods_len, 3), patched_data_len, dtype=numpy.float32)
            time_folded = cuda.device_array((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            time_folded_cpu = numpy.zeros((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            flux_folded_gpu = cuda.device_array((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            dy_folded_gpu = cuda.device_array((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            sort_indexes = numpy.zeros((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32)
            flux_folded = numpy.array([self.y] * partition_periods_len, dtype=numpy.float32)
            dy_folded = numpy.array([self.dy] * partition_periods_len, dtype=numpy.float32)
            folded_patched_flux = cuda.device_array((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32)
            folded_patched_flux_pow = cuda.device_array((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32)
            folded_patched_dy = cuda.device_array((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32)
            folded_inverse_squared_patched_folded_dy = cuda.device_array((partition_periods_len, gpu.get_patched_len()),
                                                                         dtype=numpy.float32)
            folded_patched_flux_deviation_corrected = cuda.device_array((partition_periods_len, gpu.get_patched_len()),
                                                                        dtype=numpy.float32)
            edge_effect = cuda.device_array(partition_periods_len, dtype=numpy.float32)
            folded_running_means = cuda.device_array((partition_periods_len, gpu.get_patched_len()),
                                                     dtype=numpy.float32)
            partition_residuals_data_gpu = cuda.device_array((partition_periods_len, 3), dtype=numpy.float32)
            full_residuals_sum = cuda.device_array(partition_periods_len, dtype=numpy.float32)
            partition_residuals_data = numpy.full((partitions, partition_periods_len, 3), patched_data_len,
                                                  dtype=numpy.float32)
            partition_period_min = 0
            partitions = numpy.arange(0, partitions)
            time_before = time.time() - time_before
            with cuda.pinned(partition_residuals_data):
                stream = cuda.stream()
                for partition in partitions:
                    time_prep = time.time()
                    sort_indexes = numpy.zeros((partition_periods_len, gpu.get_data_len()))
                    flux_folded = numpy.array([self.y] * partition_periods_len,
                                              dtype=numpy.float32)  # can't sort on device array
                    dy_folded = numpy.array([self.dy] * partition_periods_len, dtype=numpy.float32)  #
                    time_folded.copy_to_device(
                        numpy.zeros((partition_periods_len, gpu.get_data_len()), dtype=numpy.float32),
                        stream=stream)
                    folded_patched_flux.copy_to_device(
                        numpy.zeros((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32),
                        stream=stream)
                    folded_patched_flux_pow.copy_to_device(
                        numpy.zeros((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32),
                        stream=stream)
                    folded_patched_dy.copy_to_device(
                        numpy.zeros((partition_periods_len, gpu.get_patched_len()), dtype=numpy.float32),
                        stream=stream)
                    folded_inverse_squared_patched_folded_dy.copy_to_device(
                        numpy.zeros((partition_periods_len, gpu.get_patched_len()),
                                    dtype=numpy.float32), stream=stream)
                    folded_patched_flux_deviation_corrected.copy_to_device(
                        numpy.zeros((partition_periods_len, gpu.get_patched_len()),
                                    dtype=numpy.float32), stream=stream)
                    edge_effect.copy_to_device(numpy.zeros(partition_periods_len, dtype=numpy.float32),
                                               stream=stream)
                    partition_residuals_data_gpu.copy_to_device(
                        numpy.full((partition_periods_len, 3), patched_data_len, dtype=numpy.float32),
                        stream=stream)
                    # Partition logic
                    partition_period_max = partition_period_min + partition_periods_len
                    partition_period_max = partition_period_max if partition_period_max <= periods_len \
                        else periods_len
                    stream.synchronize()
                    # Core logic
                    time_prep = time.time() - time_prep
                    time_foldfast = time.time()
                    blockspergrid = ((gpu.get_periods_len() + GPU_TPB) // GPU_TPB,
                                     (gpu.get_data_len() + GPU_TPB) // GPU_TPB)
                    gpu_foldfast[blockspergrid, (GPU_TPB, GPU_TPB), stream]\
                        (periods_f32[partition_period_min:partition_period_max], time_f32, time_folded)
                    stream.synchronize()
                    time_foldfast = time.time() - time_foldfast
                    time_argsort = time.time()
                    sort_indexes = cupy.argsort(time_folded.copy_to_host(stream=stream), axis=1)
                    stream.synchronize()
                    time_argsort = time.time() - time_argsort
                    time_flux_folded = time.time()
                    if partition == partitions[-1]:
                        flux_folded = cupy.take_along_axis(cupy.asarray(flux_folded), sort_indexes, axis=1).astype('float32')
                        dy_folded = cupy.take_along_axis(cupy.asarray(dy_folded), sort_indexes, axis=1).astype('float32')
                    else:
                        flux_folded = cupy.take_along_axis(cupy.asarray(flux_folded), sort_indexes, axis=1).astype('float32')
                        dy_folded = cupy.take_along_axis(cupy.asarray(dy_folded), sort_indexes, axis=1).astype('float32')
                    stream.synchronize()
                    time_flux_folded = time.time() - time_flux_folded
                    time_edge_effect = time.time()
                    blockspergrid = ((gpu.get_periods_len() + GPU_TPB) // GPU_TPB,
                                     (gpu.get_patched_len() + GPU_TPB) // GPU_TPB)
                    gpu_edge_effect_correction[blockspergrid, (GPU_TPB, GPU_TPB), stream]\
                        (flux_folded, dy_folded, folded_patched_flux_deviation_corrected,
                         folded_inverse_squared_patched_folded_dy,
                         folded_patched_flux, folded_patched_dy,
                         edge_effect)
                    stream.synchronize()
                    time_edge_effect = time.time() - time_edge_effect
                    time_full_residuals = time.time()
                    if partition == partitions[-1]:
                        full_residuals_sum = cupy.sum(cupy.asarray(folded_patched_flux_deviation_corrected), axis=1).astype("float32")
                    else:
                        full_residuals_sum = cupy.sum(cupy.asarray(folded_patched_flux_deviation_corrected), axis=1).astype("float32")
                    full_residuals_sum = cupy.subtract(full_residuals_sum, cupy.asarray(edge_effect))
                    time_full_residuals = time.time() - time_full_residuals
                    time_running_mean = time.time()
                    folded_running_means = cupy.cumsum(cupy.asarray(folded_patched_flux), axis=1).astype("float32")
                    time_running_mean = time.time() - time_running_mean
                    time_sum_1 = time.time()
                    sum_value[blockspergrid, (GPU_TPB, GPU_TPB)](folded_patched_flux, -1)
                    multiply_by_position[blockspergrid, (GPU_TPB, GPU_TPB)]\
                        (folded_patched_flux, folded_patched_flux, folded_patched_flux_pow)
                    stream.synchronize()
                    time_sum_1 = time.time() - time_sum_1
                    time_residuals_data = time.time()
                    blockspergrid = ((gpu.get_periods_len() + GPU_TPB) // GPU_TPB,
                                     (gpu.get_patched_len() + GPU_TPB) // GPU_TPB,
                                     gpu.get_durations_len())
                    gpu.gpu_residuals[blockspergrid, (GPU_TPB, GPU_TPB, 1), stream]\
                        (folded_patched_flux,
                         cupy.cumsum(cupy.asarray(folded_patched_flux_pow), axis=1).astype("float32"),
                         cupy.cumsum(cupy.asarray(folded_patched_flux_deviation_corrected), axis=1),
                         cupy.cumsum(cupy.asarray(folded_inverse_squared_patched_folded_dy), axis=1),
                         periods_durations_in_samples, full_residuals_sum,
                         folded_running_means, overshoots,
                         standardized_lc_arr,
                         cupy.cumsum(cupy.asarray(standardized_lc_arr_pow), axis=1).astype("float32"),
                         partition_residuals_data_gpu)
                    # gpu.gpu_residuals_old[blockspergrid, (GPU_TPB, GPU_TPB, 1), stream](
                    #     folded_patched_flux,
                    #     cupy.cumsum(cupy.asarray(folded_patched_flux_deviation_corrected), axis=1),
                    #     cupy.cumsum(cupy.asarray(folded_inverse_squared_patched_folded_dy), axis=1),
                    #     periods_durations_in_samples,
                    #     full_residuals_sum,
                    #     folded_running_means,
                    #     overshoots, standardized_lc_arr,
                    #     partition_residuals_data_gpu)
                    stream.synchronize()
                    time_residuals_data = time.time() - time_residuals_data
                    time_residuals_to_host = time.time()
                    partition_residuals_data_gpu.copy_to_host(partition_residuals_data[partition], stream=stream)
                    stream.synchronize()
                    time_residuals_to_host = time.time() - time_residuals_to_host
                    if self.show_progress_bar:
                        pbar.update(partition_period_max - partition_period_min)
                    partition_period_min = partition_period_max
                    # 1.2246053, 36.0, 0.9999846
                    # 1.2259552, 14.0, 0.9994352
                    # 1.2270846, 32.0, 0.9997461
                    # 1.2257838, 15.0, 0.9989301
                    # 1.2261047, 18.0, 0.99940634
                    # 1.2242824, 8.0, 0.996637
                    # 1.2260753, 6.0, 0.99982494
                    # 1.2255647, 17.0, 0.9987137
                    # 1.2261189, 16.0, 0.9990122

                    # 1.2246054, 36.0, 0.9999846
                    # 1.2259631, 14.0, 0.9994352
                    # 1.2270924, 32.0, 0.9997461
                    # 1.2258143, 15.0, 0.9989301
                    # 1.2261169, 18.0, 0.99940634
                    # 1.2244475, 8.0, 0.99663895
                    # 1.2260756, 6.0, 0.99982494
                    # 1.2256169, 17.0, 0.9987137
                    # 1.2261384, 18.0, 0.99991435

            for index, partition_residuals in enumerate(partition_residuals_data):
                residuals_data[index * partition_periods_len:index * partition_periods_len + partition_periods_len] = partition_residuals[index]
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

