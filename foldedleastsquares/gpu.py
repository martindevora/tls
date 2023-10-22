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
TRANSIT_DEPTH_MIN = 1e-6
GPU_ORIGINAL_FLUX_LEN = 1000
T0_FIT_MARGIN = 0.01


def change_data_len(value):
    global DATA_LEN
    DATA_LEN = value


def change_patched_data_len(value):
    global PATCHED_DATA_LEN
    PATCHED_DATA_LEN = value


def change_durations_len(value):
    global DURATIONS_LEN
    DURATIONS_LEN = value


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

def gpu_compute_partitions_by_bytes(*byte_values):
    used_bytes = [arrays_arg for arrays_arg in byte_values]
    gp_mem_tuple = torch.cuda.mem_get_info()
    used_bytes = np.sum(used_bytes)
    partitions = used_bytes // gp_mem_tuple[0] + 1
    mem_per_partition = used_bytes / partitions
    return partitions, mem_per_partition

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
def gpu_edge_effect_correction(folded_flux, folded_dy, flux_data, patched_data,
                               folded_patched_flux, patched_folded_dy, folded_inverse_squared_patched_folded_dy,
                               folded_patched_flux_deviation_corrected, edge_effect):
    x, y = cuda.grid(2)
    if x < folded_patched_flux.shape[1]:
        if y < folded_flux.shape[1]:
            folded_patched_flux[x][y] = folded_flux[x][y]
            patched_folded_dy[x][y] = folded_dy[x][y]
            folded_inverse_squared_patched_folded_dy[x][y] = 1 / folded_dy[x][y] ** 2
            folded_patched_flux_deviation_corrected[x][y] = (1 - folded_flux[x][y]) ** 2 * folded_dy[x][y]
            flux_data[x][y] = ((1 - folded_flux[x][y]) ** 2) * folded_inverse_squared_patched_folded_dy[x][y]
            patched_data[x][y] = ((1 - folded_patched_flux[x][y]) ** 2) * folded_inverse_squared_patched_folded_dy[x][y]
        else:
            folded_patched_flux[x][y] = folded_flux[x][y - folded_flux.shape[1]]
            patched_folded_dy[x][y] = folded_dy[x][y - folded_flux.shape[1]]
            folded_inverse_squared_patched_folded_dy[x][y] = 1 / folded_dy[x][y - folded_flux.shape[1]] ** 2
            folded_patched_flux_deviation_corrected[x][y] = (1 - folded_flux[x][y - folded_flux.shape[1]]) ** 2 * \
                                                            folded_dy[x][y - folded_flux.shape[1]]
            patched_data[x][y] = ((1 - folded_patched_flux[x][y]) ** 2) * folded_inverse_squared_patched_folded_dy[x][y]
    cuda.syncthreads()
    # print("END per-value computation")
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    bx = cuda.blockIdx.x
    by = cuda.blockIdx.y
    bw = cuda.blockDim.x
    bh = cuda.blockDim.y
    #edge_buffer = cuda.shared.array(shape=0, dtype=numba.float32)
    # if x == 0 and y == 0:
    #     from pdb import set_trace
    #     set_trace()
    #print("Edge buffer size", edge_buffer.shape[0])
    if ty == 0:
        index_thread = 0
        block_sum = 0
        while index_thread < bh:
            y_index = by * bh + index_thread
            block_sum = block_sum + patched_data[x][y_index]
            if y_index < DATA_LEN:
                block_sum = block_sum - flux_data[x][y_index]
            index_thread = index_thread + 1
        cuda.atomic.add(edge_effect, x, block_sum)

@cuda.jit
def gpu_edge_value(flux, inverse_squared_dy, edge_data, result):
    idx = cuda.grid(1)
    edge_data[idx] = ((1 - flux[idx]) ** 2) * inverse_squared_dy[idx]
    cuda.syncthreads()
    tx = cuda.threadIdx.x
    bw = cuda.blockDim.x
    index_i = tx
    sum_buffer = cuda.shared.array(GPU_TPB, float32)
    length_regular = len(edge_data)
    sum = 0
    while index_i < length_regular:
        sum += edge_data[index_i]
        index_i += bw
    sum_buffer[tx] = sum
    cuda.syncthreads()
    sum = 0
    if tx == 0:
        result[0] = 0
        for i in range(0, bw):
            sum += sum_buffer[i]
        result[0] = sum

@cuda.jit
def gpu_running_means_and_oot_residuals(patched_flux, folded_patched_flux_deviation_corrected,
                                        periods_durations_in_samples, fullsum, chi2, running_means):
    x, y, z = cuda.grid(3)
    if x < patched_flux.shape[0]:
        duration = periods_durations_in_samples[x][y]
        if duration > 0:
            window_it_residuals = 0
            pos_sum = 0
            total_positions = 0
            half_width_signal = duration // 2
            left_boundary = z - half_width_signal
            right_boundary = z + half_width_signal
            for index_width in range(left_boundary, right_boundary):
                if index_width >= 0 or index_width < patched_flux.shape[1]:
                    window_it_residuals = window_it_residuals + folded_patched_flux_deviation_corrected[x, index_width]
                    pos_sum = pos_sum + patched_flux[x, index_width]
                    total_positions = total_positions + 1
            running_means[x, y, z] = pos_sum / total_positions
            chi2[x, y, z] = fullsum[x] - window_it_residuals
        else:
            running_means[x, y, z] = -1
            chi2[x, y, z] = -1

@cuda.jit
def gpu_period_duration_residuals(transit_widths_in_samples, overshoots, lc_arr, periods_durations_in_samples,
                                  edge_effect_correction, folded_patched_flux, inverse_patched_squared_dy,
                                  running_means, oot_residuals, residuals_data):
    x, y, z = cuda.grid(3)
    if x < folded_patched_flux.shape[0]:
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
                    if index_width >= 0 or index_width < folded_patched_flux.shape[1]:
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
