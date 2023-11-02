import math
import cupy
import numba
import numpy as np
import torch
from numba import cuda, float32

GPU_TPB = 32
DATA_LEN = 1000
PERIODS_LEN = 1
PATCHED_DATA_LEN = DATA_LEN + 1
DURATIONS_LEN = 30
MAX_DURATION = 5
TRANSIT_DEPTH_MIN = 1e-6
GPU_ORIGINAL_FLUX_LEN = 1000
T0_FIT_MARGIN = 0.01
G = 6.673e-11  # gravitational constant [m^3 / kg / s^2]
R_sun = 695508000  # radius of the Sun [m]
R_earth = 6371000  # radius of the Earth [m]
R_jup = 69911000  # radius of Jupiter [m]
M_sun = 1.989 * 10 ** 30  # mass of the Sun [kg]
SECONDS_PER_DAY = 86400
pi = 3.141592653589793
SIGNAL_DEPTH = 0.5


def print_device_info():
    gpu = cuda.get_current_device()
    print("name = %s" % gpu.name)
    print("maxThreadsPerBlock = %s" % str(gpu.MAX_THREADS_PER_BLOCK))
    print("maxBlockDimX = %s" % str(gpu.MAX_BLOCK_DIM_X))
    print("maxBlockDimY = %s" % str(gpu.MAX_BLOCK_DIM_Y))
    print("maxBlockDimZ = %s" % str(gpu.MAX_BLOCK_DIM_Z))
    print("maxGridDimX = %s" % str(gpu.MAX_GRID_DIM_X))
    print("maxGridDimY = %s" % str(gpu.MAX_GRID_DIM_Y))
    print("maxGridDimZ = %s" % str(gpu.MAX_GRID_DIM_Z))
    print("maxSharedMemoryPerBlock = %s" % str(gpu.MAX_SHARED_MEMORY_PER_BLOCK))
    print("asyncEngineCount = %s" % str(gpu.ASYNC_ENGINE_COUNT))
    print("canMapHostMemory = %s" % str(gpu.CAN_MAP_HOST_MEMORY))
    print("multiProcessorCount = %s" % str(gpu.MULTIPROCESSOR_COUNT))
    print("warpSize = %s" % str(gpu.WARP_SIZE))
    print("unifiedAddressing = %s" % str(gpu.UNIFIED_ADDRESSING))
    print("pciBusID = %s" % str(gpu.PCI_BUS_ID))
    print("pciDeviceID = %s" % str(gpu.PCI_DEVICE_ID))

def change_data_len(value):
    global DATA_LEN
    DATA_LEN = value


def change_patched_data_len(value):
    global PATCHED_DATA_LEN
    PATCHED_DATA_LEN = value


def change_durations_len(value):
    global DURATIONS_LEN
    DURATIONS_LEN = value


def change_max_durations(value):
    global MAX_DURATION
    MAX_DURATION = value


def change_periods_len(value):
    global PERIODS_LEN
    PERIODS_LEN = value

def change_transit_min_depth(value):
    global TRANSIT_DEPTH_MIN
    TRANSIT_DEPTH_MIN = value

def change_t0_fit_margin(value):
    global T0_FIT_MARGIN
    T0_FIT_MARGIN = value


def get_data_len():
    return DATA_LEN

def get_patched_len():
    return PATCHED_DATA_LEN


def get_durations_len():
    return DURATIONS_LEN

def get_periods_len():
    return PERIODS_LEN

def gpu_compute_partitions(*arrays_args):
    used_bytes = [arrays_arg.size * 4 if arrays_args.dtype == np.float32 else arrays_args * 8
                  for arrays_arg in arrays_args]
    return gpu_compute_partitions_by_bytes(used_bytes)

def gpu_compute_partitions_by_bytes(periods_len, *byte_values):
    used_bytes = [arrays_arg for arrays_arg in byte_values]
    gp_mem_tuple = torch.cuda.mem_get_info()
    used_bytes = np.sum(used_bytes)
    partitions = used_bytes // gp_mem_tuple[0] + 1
    mem_per_partition = used_bytes / partitions
    return partitions, mem_per_partition

def compute_duration_partitions(durations_len, max_duration_in_samples):
    duration_tuples = [0]
    durations_len_boundary = 0
    block_size_threshold = 2**16 - 1
    while durations_len_boundary < durations_len:
        if durations_len_boundary + block_size_threshold // max_duration_in_samples < durations_len:
            durations_len_boundary = durations_len_boundary + block_size_threshold // max_duration_in_samples
        else:
            durations_len_boundary = durations_len
        duration_tuples = duration_tuples + [durations_len_boundary]
    return duration_tuples


def get_memory_mb():
    free_memory, all_memory = torch.cuda.mem_get_info()
    return free_memory // 1e6, all_memory // 1e6



device = True
inline = True


@cuda.jit(device=device, inline=inline)
def partition(arr, ids, l, h):
    """
    Partition using pivot.

    Function takes last element as pivot, places the pivot element at its correct
    position in sorted array, and places all smaller (smaller than pivot) to left of
    pivot and all greater elements to right of pivot

    Source: Modified from https://www.geeksforgeeks.org/iterative-quick-sort/
    which was contributed by Mohit Kumra.

    Parameters
    ----------
    arr : vector of floats
        The array to be sorted.
    ids : vector of ints
        The unsorted IDs corresponding to arr, in other words range(len(arr)).
    l : int
        Starting index for sorting.
    h : int
        Ending index for sorting.

    Returns
    -------
    int
        the new pivot?

    """
    # index of smaller element
    i = l - 1

    pivot = arr[h]

    for j in range(l, h):

        # If current element is smaller than or equal to pivot
        if arr[j] <= pivot:

            # increment index of smaller element
            i += 1
            arr[i], arr[j] = arr[j], arr[i]
            ids[i], ids[j] = ids[j], ids[i]

    arr[i + 1], arr[h] = arr[h], arr[i + 1]
    ids[i + 1], ids[h] = ids[h], ids[i + 1]

    return i + 1


@cuda.jit(device=device, inline=inline)
def quickSortIterative(arr, stack, ids):
    """
    Perform iterative quicksort on array and an unsorted ID list of the array.

    Source: Modified from https://www.geeksforgeeks.org/iterative-quick-sort/
    which was contributed by Mohit Kumra.

    Parameters
    ----------
    arr : vector of floats
        The array to be sorted.
    stack : vector of ints
        Array initialized with 0's
    ids : vector of ints
        The unsorted IDs corresponding to arr, in other words range(len(arr)).

    Returns
    -------
    None.

    """
    # low and high indices.
    l, h = (0, len(arr) - 1)
    # stack = [0] * size
    # ids = list(range(len(arr)))

    # initialize top of stack
    top = -1

    # fill ids with range(len(arr))
    for i in range(len(arr)):
        ids[i] = i
        stack[i] = 0

    # push initial values of l and h to stack
    top = top + 1
    stack[top] = l
    top = top + 1
    stack[top] = h

    # Keep popping from stack while is not empty
    while top >= 0:

        # Pop h and l
        h = stack[top]
        top = top - 1
        l = stack[top]
        top = top - 1

        # Set pivot element at its correct position in
        # sorted array
        p = partition(arr, ids, l, h)

        # If there are elements on left side of pivot,
        # then push left side to stack
        if p - 1 > l:
            top = top + 1
            stack[top] = l
            top = top + 1
            stack[top] = p - 1

        # If there are elements on right side of pivot,
        # then push right side to stack
        if p + 1 < h:
            top = top + 1
            stack[top] = p + 1
            top = top + 1
            stack[top] = h

@cuda.jit
def periods_durations_in_samples(periods, durations_in_samples, R_s_max, M_s_max, R_s_min, M_s_min, upper_limit,
                                 original_flux_len, time_span, periods_durations_in_samples):
    x, y = cuda.grid(2)
    if x < periods.shape[0] and y < durations_in_samples.shape[0]:
        p = x * SECONDS_PER_DAY # seconds per day
        R_s_max = R_s_max * R_sun  # radius of the Sun [m]
        M_s_max = M_s_max * M_sun  # mass of the Sun [kg]
        R_s_min = R_s_min * R_sun  # radius of the Sun [m]
        M_s_min = M_s_min * M_sun  # mass of the Sun [kg]
        T14min = R_s_min * ((4 * p) / (pi * G * M_s_min)) ** (1 / 3)
        T14max = (R_s_max + 2 * R_jup) * ((4 * p) / (pi * G * M_s_max)) ** (1 / 3)
        duration_max = T14max / p
        if duration_max > upper_limit:
            duration_max = upper_limit
        duration_max = duration_max * original_flux_len * ((time_span / p + 1) / (time_span / p))
        duration_min = T14min / p
        if duration_min > upper_limit:
            duration_min = upper_limit
        duration_min = duration_min * original_flux_len
        if durations_in_samples[y] >= duration_min and durations_in_samples[y] <= duration_max:
            periods_durations_in_samples[x, y] = int(durations_in_samples[y])

@cuda.jit
def gpu_foldfast(periods, time, time_folded):
    x, y = cuda.grid(2)
    if x < len(periods) and y < len(time_folded[x]):
        time_folded[x][y] = time[y] / periods[x] - math.floor(time[y] / periods[x])
    #cuda.syncthreads()
    # if x == 0:
    #     result[period_index] = sort(time_folded[period_index])

@cuda.reduce
def gpu_sum_reduce(a, b):
    return a + b

@cuda.jit
def gpu_edge_effect_correction_old(folded_flux, folded_dy, folded_patched_flux_deviation_corrected,
                               folded_inverse_squared_patched_folded_dy,
                               folded_patched_flux, patched_folded_dy, edge_effect):
    x, y = cuda.grid(2)
    if x < folded_patched_flux.shape[0]:
        if y < folded_flux.shape[1]:
            folded_patched_flux[x][y] = folded_flux[x][y]
            patched_folded_dy[x][y] = folded_dy[x][y]
            folded_inverse_squared_patched_folded_dy[x][y] = 1 / folded_dy[x][y] ** 2
            folded_patched_flux_deviation_corrected[x][y] = (1 - folded_flux[x][y]) ** 2 * folded_dy[x][y]
        else:
            folded_patched_flux[x][y] = folded_flux[x][y - folded_flux.shape[1]]
            patched_folded_dy[x][y] = folded_dy[x][y - folded_flux.shape[1]]
            folded_inverse_squared_patched_folded_dy[x][y] = 1 / folded_dy[x][y - folded_flux.shape[1]] ** 2
            folded_patched_flux_deviation_corrected[x][y] = (1 - folded_flux[x][y - folded_flux.shape[1]]) ** 2 * \
                                                            folded_dy[x][y - folded_flux.shape[1]]
            cuda.atomic.add(edge_effect, x, ((1 - (folded_patched_flux[x][y])) ** 2) * folded_inverse_squared_patched_folded_dy[x][y])
        #folded_patched_zero_flux[x][y] = folded_patched_flux[x][y] - 1

@cuda.jit
def gpu_edge_effect_correction(folded_flux, folded_dy, folded_patched_flux_deviation_corrected,
                               folded_inverse_squared_patched_folded_dy,
                               folded_patched_flux, patched_folded_dy, edge_effect):
    x, y = cuda.grid(2)
    if x < folded_patched_flux.shape[0]:
        if y < folded_flux.shape[1]:
            folded_patched_flux[x][y] = folded_flux[x][y]
            patched_folded_dy[x][y] = folded_dy[x][y]
            folded_inverse_squared_patched_folded_dy[x][y] = 1 / folded_dy[x][y] ** 2
            folded_patched_flux_deviation_corrected[x][y] = (1 - folded_flux[x][y]) ** 2 * \
                                                            folded_inverse_squared_patched_folded_dy[x][y]
        else:
            #numpy.sum(((1 - patched_data) ** 2) * inverse_squared_patched_dy)
            folded_patched_flux[x][y] = folded_flux[x][y - folded_flux.shape[1]]
            patched_folded_dy[x][y] = folded_dy[x][y - folded_flux.shape[1]]
            folded_inverse_squared_patched_folded_dy[x][y] = 1 / patched_folded_dy[x][y] ** 2
            folded_patched_flux_deviation_corrected[x][y] = (1 - folded_patched_flux[x][y]) ** 2 * \
                                                            folded_inverse_squared_patched_folded_dy[x][y]
            cuda.atomic.add(edge_effect, x, ((1 - (folded_patched_flux[x][y])) ** 2) * folded_inverse_squared_patched_folded_dy[x][y])
        #folded_patched_zero_flux[x][y] = folded_patched_flux[x][y] - 1

@cuda.jit
def gpu_residuals_original(patched_flux, folded_patched_flux_deviation_corrected,
                  inverse_squared_patched_folded_dy,
                  periods_durations_in_samples, fullsum, folded_running_means, overshoots,
                  lc_arr, edge_effect, residuals_data):
    x, z, y = cuda.grid(3)
    best_residuals = cuda.shared.array((MAX_DURATION), dtype=numba.float32)
    if x < patched_flux.shape[0] and y < periods_durations_in_samples.shape[1]:
        duration_in_samples = periods_durations_in_samples[x][y]
        if duration_in_samples > 0 and z >= duration_in_samples and z < patched_flux.shape[1] - duration_in_samples:
            mean = 1 - ((folded_running_means[x, z + duration_in_samples] -
                    folded_running_means[x, z]) / float(duration_in_samples))
            this_residual = DATA_LEN
            this_depth = 0
            xth_point = 1  # How many cadences the template shifts forward in each step
            if duration_in_samples > T0_FIT_MARGIN:
                xth_point = int(duration_in_samples * T0_FIT_MARGIN)
                if xth_point < 1:
                    xth_point = 1
            if mean > TRANSIT_DEPTH_MIN and z % xth_point == 0:
                target_depth = mean * overshoots[y]
                rescale = target_depth / SIGNAL_DEPTH
                #current_stat = fullsum[x]
                current_stat = fullsum[x] - edge_effect[x]
                for index_width in range(z, z + duration_in_samples):
                    # current_stat = current_stat + (patched_flux[x, index_width] + \
                    #                (lc_arr[y][index_width - z] * target_depth)) ** 2 \
                    #                * inverse_squared_patched_folded_dy[x, index_width] \
                    #                - folded_patched_flux_deviation_corrected[x, index_width] # subtracting residuals from oot
                    current_stat = current_stat + (patched_flux[x, index_width] - \
                                   (1 - (1 - lc_arr[y][index_width - z]) * rescale)) ** 2 \
                                   * inverse_squared_patched_folded_dy[x, index_width] \
                                   - folded_patched_flux_deviation_corrected[x, index_width] # subtracting residuals from oot
                if current_stat < cuda.atomic.min(residuals_data, (x, 0), current_stat):
                    residuals_data[x, 0] = current_stat
                    residuals_data[x, 1] = y
                    residuals_data[x, 2] = 1 - target_depth

@cuda.jit
def gpu_residuals_old(patched_flux, folded_patched_flux_deviation_corrected,
                  inverse_squared_patched_folded_dy,
                  periods_durations_in_samples, fullsum, folded_running_means, overshoots,
                  lc_arr, residuals_data):
    x, z, y = cuda.grid(3)
    best_residuals = cuda.shared.array((MAX_DURATION), dtype=numba.float32)
    if x < patched_flux.shape[0] and y < periods_durations_in_samples.shape[1]:
        duration_in_samples = periods_durations_in_samples[x][y]
        if duration_in_samples > 0 and z >= duration_in_samples and z < patched_flux.shape[1] - duration_in_samples:
            mean = 1 - ((folded_running_means[x, z + duration_in_samples] -
                    folded_running_means[x, z]) / float(duration_in_samples))
            this_residual = DATA_LEN
            this_depth = 0
            xth_point = 1  # How many cadences the template shifts forward in each step
            if duration_in_samples > T0_FIT_MARGIN:
                xth_point = int(duration_in_samples * T0_FIT_MARGIN)
                if xth_point < 1:
                    xth_point = 1
            if mean > TRANSIT_DEPTH_MIN and z % xth_point == 0:
                target_depth = mean * overshoots[y]
                duration_limit = z + duration_in_samples
                current_stat = fullsum[x] - \
                               (folded_patched_flux_deviation_corrected[x, duration_limit] # subtracting residuals from oot
                                - folded_patched_flux_deviation_corrected[x, z])
                avg_inverse_squared_patched_folded_dy = (inverse_squared_patched_folded_dy[x, duration_limit] # subtracting residuals from oot
                                - inverse_squared_patched_folded_dy[x, z]) / duration_in_samples
                window_stat = 0
                for index_width in range(z, duration_limit):
                    window_stat = window_stat + \
                                   (patched_flux[x, index_width] + (lc_arr[y][index_width - z] * target_depth)) ** 2
                current_stat = current_stat + window_stat * avg_inverse_squared_patched_folded_dy
                if current_stat < cuda.atomic.min(residuals_data, (x, 0), current_stat):
                    residuals_data[x, 0] = current_stat
                    residuals_data[x, 1] = y
                    residuals_data[x, 2] = 1 - target_depth

@cuda.jit
def sum_value(array, value):
    x, y = cuda.grid(2)
    if x < array.shape[0] and y < array.shape[1]:
        array[x, y] = array[x, y] + value

@cuda.jit
def multiply_by_value(array, value):
    x, y = cuda.grid(2)
    if x < array.shape[0] and y < array.shape[1]:
        array[x, y] = array[x, y] * value

@cuda.jit
def multiply_by_position(array1, array2, array3):
    x, y = cuda.grid(2)
    if x < array1.shape[0] and y < array1.shape[1]:
        array3[x, y] = array1[x, y] * array2[x, y]

@cuda.jit
def gpu_residuals(patched_flux, patched_flux_pow, folded_patched_flux_deviation_corrected,
                  inverse_squared_patched_folded_dy,
                  periods_durations_in_samples, fullsum, folded_running_means, overshoots,
                  lc_arr, lc_arr_pow, residuals_data):
    x, z, y = cuda.grid(3)
    if x < patched_flux.shape[0] and y < periods_durations_in_samples.shape[1]:
        duration_in_samples = periods_durations_in_samples[x][y]
        if duration_in_samples > 0 and z >= duration_in_samples and z < patched_flux.shape[1] - duration_in_samples:
            mean = 1 - ((folded_running_means[x, z + duration_in_samples] -
                    folded_running_means[x, z]) / float32(duration_in_samples))
            xth_point = 1  # How many cadences the template shifts forward in each step
            if duration_in_samples > T0_FIT_MARGIN:
                xth_point = int(duration_in_samples * T0_FIT_MARGIN)
                if xth_point < 1:
                    xth_point = 1
            if mean > TRANSIT_DEPTH_MIN and z % xth_point == 0:
                target_depth = mean * overshoots[y]
                target_depth_pow = target_depth * target_depth
                duration_limit = z + duration_in_samples
                current_stat = float32(fullsum[x] - \
                               (folded_patched_flux_deviation_corrected[x, duration_limit] # subtracting residuals from oot
                                - folded_patched_flux_deviation_corrected[x, z]))
                avg_inverse_squared_patched_folded_dy = (inverse_squared_patched_folded_dy[x, duration_limit] # subtracting residuals from oot
                                - inverse_squared_patched_folded_dy[x, z]) / duration_in_samples
                # window_stat = sum((pf + lc_arr * dep) ** 2) = sum(pf ** 2 + lcarr ** 2 * dep ** 2 + 2 * pf * lcarr * dep) =
                # sum(pf ** 2) + sum(lcarr ** 2 * dep ** 2) + sum(2 * pdf * lcarr * dep) =
                # sum(pf ** 2) + sum(lcarr ** 2 * dep ** 2) + 2 * dept * sum(pdf * lcarr)

                # window_stat = 0
                # for index_width in range(z, duration_limit):
                #     window_stat = window_stat + \
                #                   (patched_flux[x, index_width] + (lc_arr[y][index_width - z] * target_depth)) ** 2
                # current_stat = current_stat + window_stat * avg_inverse_squared_patched_folded_dy

                # window_stat = 0
                # for index_width in range(z, duration_limit):
                #     window_stat = window_stat + \
                #                   patched_flux[x, index_width] ** 2 + \
                #                   (lc_arr[y][index_width - z] * target_depth) ** 2 + \
                #                   2 * patched_flux[x, index_width] * lc_arr[y][index_width - z] * target_depth
                # current_stat = current_stat + window_stat * avg_inverse_squared_patched_folded_dy
                stat1 = float32(0)
                for index_width in range(z, duration_limit):
                    stat1 = stat1 + patched_flux[x, index_width] * lc_arr[y, index_width - z]
                current_stat = current_stat + avg_inverse_squared_patched_folded_dy * (
                    (patched_flux_pow[x, duration_limit - 1] - patched_flux_pow[x, z - 1]) +
                    lc_arr_pow[y, duration_in_samples - 1] * target_depth_pow +
                    2 * target_depth * stat1
                )
                if current_stat < cuda.atomic.min(residuals_data, (x, 0), current_stat):
                    residuals_data[x, 0] = current_stat
                    residuals_data[x, 1] = y
                    residuals_data[x, 2] = 1 - target_depth

@cuda.jit
def gpu_running_means_and_oot_residuals_exp(duration_index, patched_flux, folded_patched_flux_deviation_corrected,
                                            periods_durations_in_samples, fullsum, chi2, running_means):
    x, y, z = cuda.grid(3)
    if x < patched_flux.shape[0]:
        duration_in_samples = periods_durations_in_samples[x][duration_index]
        if z < duration_in_samples and duration_in_samples > 0:
            index_width = y + z - duration_in_samples // 2
            if index_width >= 0 and index_width < patched_flux.shape[1]:
                cuda.atomic.add(running_means, (duration_index, x, y), patched_flux[x, index_width])
                cuda.atomic.add(chi2, (duration_index, x, y), fullsum[x] - folded_patched_flux_deviation_corrected[x, index_width])
                    # running_means[x, duration_index, z] = running_means[x, duration_index, z] + patched_flux[x, index_width]
                    # chi2[x, duration_index, z] = fullsum[x] - folded_patched_flux_deviation_corrected[x, index_width]
                # cuda.syncthreads()
                # if duration_cache_index == 0:
                #     running_means[x, duration_index, z] = running_means[x, duration_index, z] / duration_in_samples

@cuda.jit
def gpu_running_means_division(patched_flux, periods_durations_in_samples, running_means):
    x, y, z = cuda.grid(3)
    if x < patched_flux.shape[0] and y < periods_durations_in_samples.shape[1]:
        duration_in_samples = periods_durations_in_samples[x][y]
        if duration_in_samples > 0:
            running_means[x, y, z] = running_means[x, y, z] / duration_in_samples


@cuda.jit
def gpu_period_duration_residuals(transit_widths_in_samples, overshoots, lc_arr, periods_durations_in_samples,
                                  edge_effect_correction, folded_patched_flux, inverse_patched_squared_dy,
                                  running_means, oot_residuals, residuals_data):
    x, y, z = cuda.grid(3)
    if x < folded_patched_flux.shape[0] and y < periods_durations_in_samples.shape[1] and z < folded_patched_flux.shape[1]:
        tx = cuda.threadIdx.x
        ty = cuda.threadIdx.y
        bw = cuda.blockDim.x
        bh = cuda.blockDim.y
        best_residual = DATA_LEN
        duration_in_samples = periods_durations_in_samples[x][y]
        if duration_in_samples > 0:
            chosen_transit_row = 0
            while transit_widths_in_samples[chosen_transit_row] != duration_in_samples:
                chosen_transit_row += 1
            this_residual = DATA_LEN
            this_row = 0
            this_depth = 0
            mean = 1 - running_means[x][y][z]
            xth_point = 1  # How many cadences the template shifts forward in each step
            if T0_FIT_MARGIN > 0 and duration_in_samples > T0_FIT_MARGIN:
                xth_point = int(duration_in_samples * T0_FIT_MARGIN)
                if xth_point < 1:
                    xth_point = 1
            if (mean > TRANSIT_DEPTH_MIN) and (z % xth_point == 0):
                target_depth = mean * overshoots[chosen_transit_row]
                reverse_scale = 1 * target_depth / 0.5  # speed: one division now, many mults later
                # Scale model and calculate residuals
                current_stat = 0
                left_boundary = z
                right_boundary = z + duration_in_samples
                for index_width in range(left_boundary, right_boundary):
                    if index_width >= 0 and index_width < folded_patched_flux.shape[1]:
                        lc_arr_index = index_width - left_boundary + (lc_arr[chosen_transit_row].shape[0] + duration_in_samples) // 2
                        if lc_arr[chosen_transit_row][lc_arr_index] != 1:
                            lc_arr_index = lc_arr_index + 1
                        current_stat = current_stat + folded_patched_flux[x][index_width] - \
                                  ((1 - ((1 - lc_arr[chosen_transit_row][lc_arr_index]) * reverse_scale)) ** 2
                                   * inverse_patched_squared_dy[x][index_width])
                current_stat = current_stat + oot_residuals[x][y][z] - edge_effect_correction[x]
                if current_stat < this_residual:
                    this_residual = current_stat
                    this_row = chosen_transit_row
                    this_depth = 1 - target_depth
            if this_residual < best_residual:
                best_residual = this_residual
                residuals_data[x][0] = this_residual
                residuals_data[x][1] = this_row
                residuals_data[x][2] = this_depth

@cuda.jit
def gpu_period_duration_residuals_exp(duration_index, duration_in_samples, transit_widths_in_samples, overshoots, lc_arr, periods_durations_in_samples,
                                  edge_effect_correction, folded_patched_flux, inverse_patched_squared_dy,
                                  running_means, oot_residuals, residuals_per_duration):
    x, y, z = cuda.grid(3)
    duration_in_samples = periods_durations_in_samples[x][duration_index]
    if x < folded_patched_flux.shape[0] and y < folded_patched_flux.shape[1] and z < duration_in_samples:
        best_residual = DATA_LEN
        if duration_in_samples > 0:
            chosen_transit_row = 0
            while transit_widths_in_samples[chosen_transit_row] != duration_in_samples:
                chosen_transit_row += 1
            this_residual = DATA_LEN
            this_row = 0
            this_depth = 0
            mean = 1 - running_means[x][y][z]
            xth_point = 1  # How many cadences the template shifts forward in each step
            if T0_FIT_MARGIN > 0 and duration_in_samples > T0_FIT_MARGIN:
                xth_point = int(duration_in_samples * T0_FIT_MARGIN)
                if xth_point < 1:
                    xth_point = 1
            if (mean > TRANSIT_DEPTH_MIN) and (z % xth_point == 0):
                target_depth = mean * overshoots[chosen_transit_row]
                reverse_scale = 1 * target_depth / 0.5  # speed: one division now, many mults later
                # Scale model and calculate residuals
                residuals_per_duration = numpy.full((periods, patched_data_len, duration), dtype=numpy.float32)
                index_width = y + z
                if index_width >= 0 and index_width < folded_patched_flux.shape[1]:
                    lc_arr_index = index_width - left_boundary + (lc_arr[chosen_transit_row].shape[0] + duration_in_samples) // 2
                    if lc_arr[chosen_transit_row][lc_arr_index] != 1:
                        lc_arr_index = lc_arr_index + 1
                    cuda.atomic.add(residuals_per_duration, (x, y, z, 0), folded_patched_flux[x][index_width] - \
                              ((1 - ((1 - lc_arr[chosen_transit_row][lc_arr_index]) * reverse_scale)) ** 2
                               * inverse_patched_squared_dy[x][index_width]))
                if z == 0:
                    residuals_per_duration[x, y, z, 0] = residuals_per_duration[x, y, z] + oot_residuals[x][y][z] - edge_effect_correction[x]
                    if residuals_per_duration < this_residual:
                        this_residual = residuals_per_duration[0]
                        this_row = chosen_transit_row
                        this_depth = 1 - target_depth
